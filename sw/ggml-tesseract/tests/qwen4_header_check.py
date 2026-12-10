#!/usr/bin/env python3
"""Compare the header of a tiny Qwen4 GGUF (gen_tiny_models.py) with a real ggml-org Qwen4 GGUF, field by field.

Usage: python -I qwen4_header_check.py --tiny FILE [--variant q8_0|q4km|mtp] --real FILE [FILE ...]
       (numpy needed; gguf-py is the pinned llama.cpp's; -I because the real file is a download)

The real file is not in git, so this is a script, not a ctest. It checks
  - the metadata: the same keys (but split.*), the same value types, per-layer arrays of block_count entries, the PLE arrays
    of the head and n-gram counts;
  - the tensors: the names of the layers' roles (Gated DeltaNet, QSA, PLE, MoE, NextN) as qwen4exp.cpp loads them, each with
    its ggml shape computed from the file's own hyperparameters by the loader's formulas (the real file and the tiny one by the
    same function), the same rank, and the same type;
  - the types by name against the real file, for the variant that mirrors it (q4km: all; mtp: all; q8_0: it differs by design
    where the real Q4_K_M has BF16 or Q4_K, the differences are listed).
The shapes are those of src/models/qwen4exp.cpp load_arch_tensors.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

try:
    import gguf
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "third_party" / "llama.cpp" / "gguf-py"))
    import gguf


def read(paths: list[str]) -> tuple[dict, dict]:
    kv: dict = {}
    tensors: dict = {}
    for i, p in enumerate(paths):
        r = gguf.GGUFReader(p)
        if i == 0:
            kv = {k: f for k, f in r.fields.items() if not k.startswith(("GGUF.", "split."))}
        for t in r.tensors:
            tensors[t.name] = ([int(x) for x in t.shape], t.tensor_type.name)
    return kv, tensors


def val(kv: dict, key: str, default=None):
    f = kv.get(key)
    if f is None:
        return default
    c = f.contents()
    return c if isinstance(c, (list, str)) else c.item() if hasattr(c, "item") else c


def expected(kv: dict, n_vocab: int) -> dict:
    """{tensor name: ggml shape} the loader asks for, from the hyperparameters in the file. The gammas of [n_embd, hc] are stored
    flat ([hc * n_embd]) and ple_conv1d as [kernel, hc * n_embd]: the loader reshapes them (TENSOR_ALLOW_RESHAPE)."""
    g = lambda k: val(kv, "qwen4exp." + k)
    E, L_all, hc, lr = g("embedding_length"), g("block_count"), g("hyper_connection.count"), g("hyper_connection.low_rank")
    n_next = val(kv, "qwen4exp.nextn_predict_layers", 0)
    L = L_all - n_next
    HD = hc * E
    S, HK, HV = g("ssm.state_size"), g("ssm.group_count"), g("ssm.time_step_rank")
    key_dim, val_dim = S * HK, S * HV
    conv = 2 * key_dim + val_dim
    H, HKV, D = g("attention.head_count"), g("attention.head_count_kv"), g("attention.key_length")
    NIH, ID = g("attention.indexer.head_count"), g("attention.indexer.key_length")
    X, FX, FS = g("expert_count"), g("expert_feed_forward_length"), g("expert_shared_feed_forward_length")
    rec = val(kv, "qwen4exp.attention.recurrent_layers")
    ple = val(kv, "qwen4exp.ple.layers", [])
    t: dict = {"token_embd.weight": [E, n_vocab], "output.weight": [E, n_vocab]}
    if n_next == 0:
        t.update({"output_hc_norm.weight": [HD], "output_hc_down.weight": [HD, lr], "output_hc_up.weight": [lr, HD]})
    if ple:
        t["per_layer_token_embd.weight"] = None          # [ple_head_dim, rows >= the head ranges]
    for il in range(L_all):
        p = f"blk.{il}."
        for m in ("attn", "ffn"):
            t[p + f"hc_{m}_norm.weight"] = [HD]
            t[p + f"hc_{m}_up.weight"] = [lr, HD]
            t[p + f"hc_{m}_down_inject.weight"] = [HD, lr + hc]
        if rec[il]:
            t[p + "attn_qkv_gate.weight"] = [E, conv + val_dim]
            t[p + "ssm_conv1d.weight"] = [g("ssm.conv_kernel"), conv]
            t[p + "ssm_dt.bias"] = [HV]
            t[p + "ssm_a"] = [HV]
            t[p + "ssm_beta_alpha.weight"] = [E, 2 * HV]
            t[p + "ssm_norm.weight"] = [S]
            t[p + "ssm_out.weight"] = [val_dim, E]
        else:
            t[p + "attn_q.weight"] = [E, 2 * H * D]
            t[p + "attn_k.weight"] = [E, HKV * D]
            t[p + "attn_v.weight"] = [E, HKV * D]
            t[p + "attn_output.weight"] = [H * D, E]
            t[p + "attn_q_norm.weight"] = [D]
            t[p + "attn_k_norm.weight"] = [D]
            t[p + "indexer.q_proj.weight"] = [E, NIH * ID]
            t[p + "indexer.k_proj.weight"] = [E, ID]
            t[p + "indexer.q_norm.weight"] = [ID]
            t[p + "indexer.k_norm.weight"] = [ID]
        if il in ple:
            t[p + "ple_key.weight"] = [E, HD]
            t[p + "ple_value.weight"] = [E, E]
            for n in ("key", "query", "conv"):
                t[p + f"ple_norm_{n}.weight"] = [HD]
            t[p + "ple_conv1d.weight"] = [g("ple.conv_kernel"), HD]
        t[p + "ffn_gate_inp.weight"] = [E, X]
        t[p + "ffn_gate_exps.weight"] = [E, FX, X]
        t[p + "ffn_up_exps.weight"] = [E, FX, X]
        t[p + "ffn_down_exps.weight"] = [FX, E, X]
        t[p + "ffn_gate_inp_shexp.weight"] = [E]
        t[p + "ffn_gate_shexp.weight"] = [E, FS]
        t[p + "ffn_up_shexp.weight"] = [E, FS]
        t[p + "ffn_down_shexp.weight"] = [FS, E]
        if il >= L:
            q = p + "nextn."
            t[q + "eh_proj.weight"] = [2 * E, E]
            t[q + "enorm.weight"] = [E]
            t[q + "hnorm.weight"] = [HD]
            t[q + "hc_head_norm.weight"] = [HD]
            t[q + "hc_head_down.weight"] = [HD, lr]
            t[q + "hc_head_up.weight"] = [lr, HD]
    return t


def role(name: str) -> str:
    return re.sub(r"^blk\.\d+\.", "blk.N.", name)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tiny", required=True)
    ap.add_argument("--variant", choices=("q8_0", "q4km", "mtp"), default="q4km")
    ap.add_argument("--real", nargs="+", required=True, help="the real GGUF; its shards in order (the first holds the metadata)")
    a = ap.parse_args()
    bad = 0

    def fail(msg: str) -> None:
        nonlocal bad
        bad += 1
        print("DIFF " + msg)

    rkv, rt = read(a.real)
    tkv, tt = read([a.tiny])

    # metadata
    for k in sorted(set(rkv) | set(tkv)):
        if k not in tkv:
            fail(f"key {k}: in the real file only")
        elif k not in rkv:
            fail(f"key {k}: in the tiny file only")
        elif rkv[k].types != tkv[k].types:
            fail(f"key {k}: types {[x.name for x in rkv[k].types]} (real) {[x.name for x in tkv[k].types]} (tiny)")
    for name, kv in (("real", rkv), ("tiny", tkv)):
        n = val(kv, "qwen4exp.block_count")
        for k in ("attention.recurrent_layers", "attention.compress_ratios"):
            if len(val(kv, "qwen4exp." + k)) != n:
                fail(f"{name}: {k} has {len(val(kv, 'qwen4exp.' + k))} entries, block_count {n}")
        if val(kv, "qwen4exp.ple.layers"):
            nh = (val(kv, "qwen4exp.ple.ngram_size") - 1) * val(kv, "qwen4exp.ple.heads_per_ngram")
            for k, want in (("head_offsets", nh), ("head_vocab_sizes", nh), ("layer_multipliers", val(kv, "qwen4exp.ple.ngram_size"))):
                if len(val(kv, "qwen4exp.ple." + k)) != want:
                    fail(f"{name}: ple.{k} has {len(val(kv, 'qwen4exp.ple.' + k))} entries, want {want}")
            if nh * val(kv, "qwen4exp.embedding_length_per_layer_input") != val(kv, "qwen4exp.embedding_length"):
                fail(f"{name}: PLE heads x dim is not the embedding width")
    print(f"metadata: {len(rkv)} keys in the real file, {len(tkv)} in the tiny one")

    # tensors: the loader's names and shapes for each file's own hyperparameters
    shapes: dict = {}
    for name, kv, tens in (("real", rkv, rt), ("tiny", tkv, tt)):
        n_vocab = len(val(kv, "tokenizer.ggml.tokens"))
        exp = expected(kv, n_vocab)
        if set(exp) != set(tens):
            fail(f"{name}: tensor names differ from the loader's: missing {sorted(set(exp) - set(tens))[:6]}, "
                 f"unexpected {sorted(set(tens) - set(exp))[:6]}")
        for n, want in exp.items():
            if n not in tens:
                continue
            got = tens[n][0]
            if want is None:                                        # the PLE table: [head dim, rows covering the head ranges]
                offs, voc = val(kv, "qwen4exp.ple.head_offsets"), val(kv, "qwen4exp.ple.head_vocab_sizes")
                need = max(o + v for o, v in zip(offs, voc))
                if got[0] != val(kv, "qwen4exp.embedding_length_per_layer_input") or got[1] < need or got[1] % 512:
                    fail(f"{name}: {n} shape {got}, want [dim, >= {need} rows, a multiple of 512]")
            elif got != want:
                fail(f"{name}: {n} shape {got}, the loader wants {want}")
        shapes[name] = {role(n): v for n, v in tens.items()}
    # the same roles, ranks and types
    rr, tr = shapes["real"], shapes["tiny"]
    print(f"tensors: {len(rt)} in the real file ({len(rr)} roles), {len(tt)} in the tiny one ({len(tr)} roles)")
    if a.variant != "mtp" and set(rr) != set(tr):
        fail(f"roles: real only {sorted(set(rr) - set(tr))}, tiny only {sorted(set(tr) - set(rr))}")
    differ = []
    for r_, (shape, typ) in tr.items():
        if r_ not in rr:
            continue
        if len(rr[r_][0]) != len(shape):
            fail(f"{r_}: rank {len(rr[r_][0])} (real) {len(shape)} (tiny)")
        if rr[r_][1] != typ:
            differ.append(f"{r_}: {rr[r_][1]} (real) {typ} (tiny)")
    if a.variant == "q8_0":
        print(f"types: {len(differ)} roles differ from the real file by design (the pure Q8_0 variant):")
        for d in differ:
            print("  " + d)
    else:
        for d in differ:
            fail("type " + d)
    print("DIFFERENT" if bad else "SAME: tiny and real agree in keys, key types, tensor names and ranks"
          + ("" if a.variant == "q8_0" else " and types") + ", and both match the loader's shapes")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
