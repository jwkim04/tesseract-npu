#!/usr/bin/env python3
"""ctest of tsr-idxdump and idxdump_report.py on the tiny Qwen4 models (tools_idxdump_qwen4_tiny).

Narrow model (indexer budget 16 cells = 4 pools) on a prompt of 254 tokens, in ubatches of 16 and of 512:
  - the run with the observation and the run without it generate the same tokens;
  - the report finds the mask of the graph in agreement with the mapping of the pools to cells (its exit status);
  - every record is there (one per QSA layer, prompt token and fed-back generated token), the selection is active
    (more visible pools than the 4 kept) for most of them, and it touches fewer groups than the tokens can see;
  - the chunked and the one-batch run pick the same pools (up to a tie of scores: 1 % of the records).
Wide model (budget 256 cells = 64 pools) on a prompt of 335 tokens: while at most 64 pools are visible every one is picked, later
tokens pick 64.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import idxdump_report as rep  # noqa: E402

fails: list[str] = []


def check(ok: bool, msg: str) -> None:
    print(("ok   " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        fails.append(msg)


def run_tool(tool: str, model: str, prompt: Path, out: Path, ub: int, n_gen: int, observe: bool = True) -> list[int]:
    cmd = [tool, "-m", model, "--prompt-file", str(prompt), "-n", str(n_gen), "-ub", str(ub), "-t", "4", "-o", str(out)]
    if not observe:
        cmd.append("--no-observe")
    print("test_idxdump: $ " + " ".join(cmd), flush=True)
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    sys.stderr.write(p.stderr)
    if p.returncode != 0:
        print(p.stdout)
        raise SystemExit(f"FAIL: tsr-idxdump exited with {p.returncode}")
    line = [l for l in p.stdout.splitlines() if l.startswith("generated:")]
    return [int(x) for x in line[0].split()[1:]]


def pool_sets(d: dict) -> dict:
    return {(int(l), int(p)): frozenset(x.tolist()) for l, p, x in zip(d["layer"], d["pos"], d["pools"])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", required=True)
    ap.add_argument("--report", required=True, help="idxdump_report.py")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--narrow", required=True, help="qwen4-tiny-q8_0.gguf")
    ap.add_argument("--wide", required=True, help="qwen4-tiny-wide-q8_0.gguf")
    ap.add_argument("--prompts", required=True, help="tiny-prompts.txt")
    ap.add_argument("--out-dir", required=True, type=Path)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    lines = [l.strip() for l in Path(a.prompts).read_text().splitlines() if l.strip() and not l.startswith("#")]
    p_narrow, p_wide = a.out_dir / "prompt-254.txt", a.out_dir / "prompt-335.txt"
    p_narrow.write_text(lines[1])
    p_wide.write_text(lines[3])
    n_gen = 8

    # narrow
    gen16 = run_tool(a.tool, a.narrow, p_narrow, a.out_dir / "narrow-ub16.bin", 16, n_gen)
    gen_plain = run_tool(a.tool, a.narrow, p_narrow, a.out_dir / "narrow-plain.bin", 16, n_gen, observe=False)
    gen512 = run_tool(a.tool, a.narrow, p_narrow, a.out_dir / "narrow-ub512.bin", 512, n_gen)
    check(len(gen16) == n_gen and gen16 == gen_plain, f"the observation does not change the generated tokens ({gen16} / {gen_plain})")
    check(gen16 == gen512, f"ubatches of 16 and of 512 generate the same tokens ({gen16} / {gen512})")
    d16 = rep.read_dump(str(a.out_dir / "narrow-ub16.bin"))
    d512 = rep.read_dump(str(a.out_dir / "narrow-ub512.bin"))
    n_rec = d16["n_qsa"] * (d16["n_prompt"] + n_gen - 1)
    check(d16["kpool"] == 4 and d16["top_k"] == 16 and d16["n_qsa"] == 1 and d16["n_prompt"] == 254,
          f"header: kpool {d16['kpool']}, top_k {d16['top_k']}, {d16['n_qsa']} QSA layer, {d16['n_prompt']} prompt tokens")
    check(len(d16["pos"]) == n_rec and sorted(d16["pos"].tolist()) == list(range(254 + n_gen - 1)),
          f"one record per token: {len(d16['pos'])} of {n_rec}, positions 0 .. {254 + n_gen - 2}")
    rc = subprocess.run([a.python, "-I", a.report, str(a.out_dir / "narrow-ub16.bin"), "--json", str(a.out_dir / "narrow.json")],
                        stdout=subprocess.PIPE, text=True)
    print(rc.stdout)
    check(rc.returncode == 0, "the mask of the graph agrees with the mapping of the pools to cells (report exit status 0)")
    n_top = d16["top_k"] // d16["kpool"]
    t = rep.touched(d16)
    active = d16["n_vis"] > n_top
    check(int(active.sum()) >= 230, f"the selection is active for {int(active.sum())} of {len(active)} tokens")
    n_live = np.array([x.size for x in d16["pools"]])
    check(bool((n_live[active] == n_top).all()), f"an active token picks {n_top} pools")
    fewer = float((t["groups"][active] < t["visible"][active]).mean())
    check(fewer > 0.7 and t["groups"].max() <= n_top + 2,
          f"the selection touches at most {n_top + 2} groups (max {int(t['groups'].max())}) and fewer than are visible for {fewer:.0%} of the active tokens")
    check(bool((d16["n_vis"] == (d16["pos"] + 1) // d16["kpool"]).all()), "a token sees the complete pools before it")
    s16, s512 = pool_sets(d16), pool_sets(d512)
    same = sum(s16[k] == s512.get(k) for k in s16)
    check(s16.keys() == s512.keys() and same >= 0.99 * len(s16), f"ubatches of 16 and of 512 pick the same pools: {same} of {len(s16)} records")

    # wide
    run_tool(a.tool, a.wide, p_wide, a.out_dir / "wide.bin", 512, n_gen)
    dw = rep.read_dump(str(a.out_dir / "wide.bin"))
    n_live = np.array([x.size for x in dw["pools"]])
    check(dw["kpool"] == 4 and dw["top_k"] == 256, f"wide header: kpool {dw['kpool']}, top_k {dw['top_k']}")
    short = dw["n_vis"] <= 64
    check(short.sum() > 200 and bool((n_live[short] == dw["n_vis"][short]).all()),
          f"every visible pool is picked while at most 64 are visible ({int(short.sum())} tokens)")
    longer = dw["n_vis"] > 64
    check(longer.sum() > 50 and bool((n_live[longer] == 64).all()), f"64 pools are picked once more are visible ({int(longer.sum())} tokens)")
    rc = subprocess.run([a.python, "-I", a.report, str(a.out_dir / "wide.bin")], stdout=subprocess.PIPE, text=True)
    check(rc.returncode == 0, "wide: the mask of the graph agrees with the mapping (report exit status 0)")

    print("test_idxdump: " + ("FAIL" if fails else "PASS"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
