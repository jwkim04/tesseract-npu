#!/usr/bin/env python3
"""Report of a tsr-idxdump file: how many groups of the KV cache the QSA selection touches.

A QSA layer attends to the cells of the pools its indexer picked and to the cells of the incomplete pool at the end of the
sequence. The KV cache is read in groups of G cells (16: the unit of the device's KV streams). For every record (a layer and a
token) the report counts the groups that hold a picked or tail cell and compares that with the groups the token can see
(ceil((pos + 1) / G)). It prints, per layer and for all layers, the mean, the quantiles and the maximum of both counts and of
their ratio, for the tokens whose selection is active (more visible pools than the indexer keeps) and for all tokens, and per
range of positions.

The pools are mapped to cells as tsr-idxdump documents (pool p holds the cells [kpool p, kpool p + kpool)). The file also holds
the groups and cells of the attention mask the graph really built; the report checks them against the mapping and exits 1 if
they differ.

Usage: idxdump_report.py DUMP [--json FILE] [--min-pos N]
"""

from __future__ import annotations

import argparse
import json
import struct
import sys

import numpy as np

HEADER = struct.Struct("<8sIIIIIIII6I")        # magic, version, kpool, top_k, group_cells, n_prompt, n_gen, n_layer, n_qsa, reserved
RECORD = struct.Struct("<HHIIIIII")            # layer, n_live, pos, n_vis, mask_groups, mask_cells, n_tied, n_tied_picked
NO_MASK = 0xFFFFFFFF
QUANTILES = (0.5, 0.9, 0.99)


def read_dump(path: str) -> dict:
    buf = open(path, "rb").read()
    magic, version, kpool, top_k, group, n_prompt, n_gen, n_layer, n_qsa = HEADER.unpack_from(buf, 0)[:9]
    if magic != b"TQSIDX01" or version != 1:
        raise SystemExit(f"{path}: not a tsr-idxdump file (magic {magic!r}, version {version})")
    off = HEADER.size
    recs = []
    pools = []
    while off < len(buf):
        layer, n_live, pos, n_vis, m_groups, m_cells, n_tied, n_tied_picked = RECORD.unpack_from(buf, off)
        off += RECORD.size
        pools.append(np.frombuffer(buf, dtype="<u2", count=n_live, offset=off).astype(np.int64))
        off += 2 * n_live
        recs.append((layer, pos, n_vis, m_groups, m_cells, n_tied, n_tied_picked))
    if off != len(buf):
        raise SystemExit(f"{path}: truncated record at byte {off}")
    a = np.array(recs, dtype=np.int64).reshape(-1, 7)
    return {"kpool": kpool, "top_k": top_k, "group": group, "n_prompt": n_prompt, "n_gen": n_gen, "n_layer": n_layer, "n_qsa": n_qsa,
            "layer": a[:, 0], "pos": a[:, 1], "n_vis": a[:, 2], "mask_groups": a[:, 3], "mask_cells": a[:, 4], "n_tied": a[:, 5], "n_tied_picked": a[:, 6],
            "pools": pools}


def touched(d: dict) -> dict:
    """Per record: groups touched by the picked pools and the tail, cells kept, groups visible."""
    kpool, g = d["kpool"], d["group"]
    n = len(d["pos"])
    groups = np.zeros(n, np.int64)
    cells = np.zeros(n, np.int64)
    for i in range(n):
        p = d["pools"][i]
        n_vis, pos = int(d["n_vis"][i]), int(d["pos"][i])
        first = kpool * n_vis                          # the cells behind the complete pools: the incomplete pool, always kept
        tail = pos + 1 - first                         # 0 when the last visible pool ends at the token
        ids = [(kpool * p) // g, (kpool * p + kpool - 1) // g, np.arange(first // g, (pos // g + 1) if tail else first // g)]
        groups[i] = np.unique(np.concatenate(ids)).size
        cells[i] = kpool * p.size + tail
    return {"groups": groups, "cells": cells, "visible": (d["pos"] + g) // g}


def stats(x: np.ndarray) -> dict:
    if x.size == 0:
        return {"n": 0}
    out = {"n": int(x.size), "mean": float(x.mean())}
    for q in QUANTILES:
        out[f"p{round(q * 100)}"] = float(np.quantile(x, q))
    out["max"] = float(x.max())
    return out


def block(d: dict, t: dict, sel: np.ndarray) -> dict:
    if not sel.any():
        return {"n": 0}
    ratio = t["groups"][sel] / t["visible"][sel]
    return {"records": int(sel.sum()), "touched": stats(t["groups"][sel]), "visible": stats(t["visible"][sel]), "ratio": stats(ratio)}


def fmt(name: str, b: dict) -> str:
    if b.get("records", 0) == 0:
        return f"  {name:<28} no records"
    s = []
    for k in ("touched", "visible", "ratio"):
        v = b[k]
        f = "{:.3f}" if k == "ratio" else "{:.1f}"
        s.append(f"{k} " + "/".join(f.format(v[q]) for q in ("mean", "p50", "p90", "p99", "max")))
    return f"  {name:<28} {b['records']:>8} rec  " + "   ".join(s)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dump")
    ap.add_argument("--json", metavar="FILE", help="write the numbers as JSON")
    ap.add_argument("--min-pos", type=int, default=0, help="leave out the tokens before this position")
    a = ap.parse_args()
    d = read_dump(a.dump)
    t = touched(d)
    kpool, g = d["kpool"], d["group"]
    n_top = d["top_k"] // kpool
    keep = d["pos"] >= a.min_pos
    active = d["n_vis"] > n_top
    print(f"{a.dump}: {len(d['pos'])} records, {d['n_qsa']} QSA layers of {d['n_layer']}, {d['n_prompt']} prompt tokens + "
          f"{d['n_gen']} generated; kpool {kpool}, top_k {d['top_k']} ({n_top} pools), groups of {g} cells")
    print("each cell: mean / p50 / p90 / p99 / max; touched and visible in groups, ratio = touched / visible")

    # the mask the graph built against the mapping of the pools
    has_mask = d["mask_groups"] != NO_MASK
    bad_groups = int((has_mask & (d["mask_groups"] != t["groups"])).sum())
    bad_cells = int((has_mask & (d["mask_cells"] != t["cells"])).sum())
    print(f"mask check: {int(has_mask.sum())} of {len(has_mask)} records have the mask; groups differ in {bad_groups}, cells in {bad_cells}")

    # a selection is not unique when pools tie at the cut and only some of them were picked
    ambiguous = (d["n_tied_picked"] > 0) & (d["n_tied_picked"] < d["n_tied"])
    n_act = int((keep & active).sum())
    n_amb = int((keep & active & ambiguous).sum())
    print(f"ties at the cut: {n_amb} of {n_act} active selections are not unique (pools with the lowest picked score were left out)")

    res: dict = {"kpool": kpool, "top_k": d["top_k"], "group_cells": g, "n_top_pools": n_top,
                 "mask_groups_differ": bad_groups, "mask_cells_differ": bad_cells, "active_records": n_act, "ambiguous_records": n_amb, "layers": {}, "bins": {}}
    print("\nselection active (more visible pools than the indexer keeps):")
    res["all_layers_active"] = block(d, t, keep & active)
    print(fmt("all layers", res["all_layers_active"]))
    for il in sorted(set(d["layer"].tolist())):
        res["layers"][str(il)] = block(d, t, keep & active & (d["layer"] == il))
        print(fmt(f"layer {il}", res["layers"][str(il)]))
    print("\nall tokens (a short sequence has every pool selected):")
    res["all_layers_all_tokens"] = block(d, t, keep)
    print(fmt("all layers", res["all_layers_all_tokens"]))

    print("\nactive selection by position of the token:")
    lo = 0
    while lo <= int(d["pos"].max()):
        hi = max(2048, lo * 2) if lo else 2048
        sel = keep & active & (d["pos"] >= lo) & (d["pos"] < hi)
        if sel.any():
            res["bins"][f"{lo}-{hi}"] = block(d, t, sel)
            print(fmt(f"positions {lo}..{hi - 1}", res["bins"][f"{lo}-{hi}"]))
        lo = hi
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    return 1 if bad_groups or bad_cells else 0


if __name__ == "__main__":
    sys.exit(main())
