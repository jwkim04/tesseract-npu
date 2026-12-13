#!/usr/bin/env python3
"""test_prof_report.py: the plan dump (TSR_DUMP_PLAN) and the report generator on a tiny model on the simulator.

  - llama-completion with TSR_DUMP_PLAN writes the plan, launch, trace and meta files, and its output text is the same as without it
  - prof_report.py makes report.html, trace.perfetto.json and summary.json from them
  - the record cycles add up to the launch span, the join found every record, the HTML follows the page rules (a title of two to four
    words, tokens on :root with a dark set under both selectors, no external script or stylesheet, under 16 MB), the Perfetto file
    has a slice id on every slice and a flow arrow from a record to each of its ops
  - prof_report.py report --sim DIR (no --card) reports a simulator run alone: the page, the Perfetto file and summary.json name it the
    simulator's, there is no card or comparison section, equal inputs give equal bytes, and --card keeps the card labels
  - the ideal MVM cycles follow the weight streams of the core (docs/prof-dbg.md §3.1): runs of the card image's simulator with the dual
    weight stream (TSR_SIM_CARD=k4dual) and with TSR_MVM_DUAL=0, and of the plain simulator, against the rule, the simulated run time of
    every MVM op, meta.json's mvm_dual and the E and F of the utilization split

Standard library only. Exit 0 on success."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FAILS = []


def check(ok, text):
    print(("ok: " if ok else "FAIL: ") + text)
    if not ok:
        FAILS.append(text)


def run_llama(build, model, out, dump, fw, card=None):
    """One decode run on the simulator: the plain one, or `card` (environment variables) for the card image's configuration."""
    env = dict(os.environ)
    for k in ("TSR_DUMP_PLAN", "TSR_SIM_CARD", "TSR_SIM_MVM_DUAL", "TSR_MVM_DUAL", "TSR_SIM_MEM_RATE"):
        env.pop(k, None)
    env.update({"TSR_IMAGE": fw, "LLAMA_ATTN_ROT_DISABLE": "1", "TSR_DEVICE": "sim", "TSR_SIM_RACE": "fatal"})
    env.update(card or {})
    if dump:
        env["TSR_DUMP_PLAN"] = out
    cmd = [os.path.join(build, "bin", "llama-completion"), "-m", model, "-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-c", "512",
           "--temp", "0", "-no-cnv", "-p", "The history of the printing press begins", "-n", "5", "-t", "4"]
    # llama.cpp prints through a log thread that the process does not wait for at exit: on a loaded machine (ctest -j8) a run
    # can end before the last token and the timing report are written (also with the CPU backend alone, TSR_MON=0, no
    # device). Such a run is incomplete, not different, so a run whose stderr has no timing report is repeated.
    for _ in range(6):
        p = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600)
        err = p.stderr.decode(errors="replace")
        if p.returncode != 0 or "total time" in err:
            break
    return p.returncode, p.stdout.decode(errors="replace"), err


CAPS_MVM_DUAL = 1 << 16        # CAPS bit 16: a cluster reads two weight streams for an MVM of T <= T_MAX / 2 (docs/rtl-mvm.md §15)


def fresh_dir(path):
    """An empty directory: the plan files of an earlier dump would be read as this run's."""
    shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path)
    return path


def plan_files(dump):
    return [os.path.join(dump, f) for f in sorted(os.listdir(dump)) if re.match(r"plan_\d+\.json$", f)]


def load_dump(dump):
    """meta.json of a dump and its weight-MVM records from every plan: (meta, [(kind name, argument words by name, record)])."""
    meta = json.load(open(os.path.join(dump, "meta.json")))
    kinds = {int(k): (v["name"], [x.split(":")[0] for x in v["args"]]) for k, v in meta["kinds"].items()}
    recs = []
    for f in plan_files(dump):
        for lst in json.load(open(f))["lists"]:
            for r in lst["recs"]:
                name, spec = kinds[r["kind"]]
                if name.startswith("MUL_MAT") and r["w_bytes"]:
                    recs.append((name, dict(zip(spec, r["a"])), r))
    return meta, recs


def pass_tokens(name, arg, r):
    """The tokens of each MVM of a record in issue order. MUL_MAT: one MVM per T-tile of the firmware's plan (SW §7.4), the last tile with
    the rest of the tokens. MUL_MAT_ID: one MVM of one token per token and used expert (SW §7.5); a grouped record (the plan names tile_rows >= 2)
    counts the lower bound of its passes, full tiles of tile_rows pairs and one with the rest (SW-62, docs/prof-dbg.md §3.1)."""
    if name == "MUL_MAT_ID":
        pairs, g = arg["T"] * arg["N_USED"], max(r["tile_rows"], 1)
        return [g] * (pairs // g) + ([pairs % g] if pairs % g else [])
    return [r["tile_rows"]] * (r["tiles"] - 1) + [arg["T"] - r["tile_rows"] * (r["tiles"] - 1)]


def check_ideal(tag, dump, dual):
    """The ideal cycles of every weight-MVM record of a dump against the rule: an MVM streams the weights once, and the slowest channel
    has ceil(N / num_ch) rows of ROW_BEATS beats, one beat per cycle and stream. With two streams (`dual`, T <= T_MAX / 2) it reads half
    the rows, rounded up. ROW_BEATS comes from the weight bytes, which do not depend on the streams."""
    meta, recs = load_dump(dump)
    half = meta["t_max"] // 2
    bad, n_two = [], 0
    for name, arg, r in recs:
        toks = pass_tokens(name, arg, r)
        rows = -(-arg["N"] // meta["num_ch"])
        one = r["w_bytes"] // (len(toks) * meta["num_ch"] * 64)          # cycles of one MVM on one stream: rows x ROW_BEATS
        want = [-(-rows // 2) * (one // rows) if dual and t <= half else one for t in toks]
        got = [c for n, c in r.get("mvm_passes", []) for _ in range(n)]
        grouped = bool(r.get("grouped"))
        if grouped:                      # no passes: the trace's MVMs are the tiles of the routing
            got = want
        n_two += sum(1 for t in toks if dual and t <= half)
        if r["ideal"] != sum(want) or got != want or ("mvm_passes" in r) == grouped:
            bad.append("%s %s: ideal %s, per MVM %s, want %s" % (name, r["name"], r["ideal"], got[:3], want[:3]))
    rule = "two-stream rule (%d MVMs with T <= %d on two streams)" % (n_two, half) if dual else "one-stream rule: the weight bytes over num_ch x 64 B"
    check(recs and not bad and (n_two > 0 or not dual),
          "%s: the ideal of %d MVM records follows the %s%s" % (tag, len(recs), rule, "; failing: " + "; ".join(bad[:3]) if bad else ""))


def report_of(dump, out, launch=None):
    """prof_report.py report of a dump (its decode token, or `launch`): (summary.json, the MVM op slices of the Perfetto file by id)."""
    cmd = [sys.executable, os.path.join(HERE, "prof_report.py"), "report", "--card", dump, "--out", out, "--model-name", "tiny"]
    if launch is not None:
        cmd += ["--launch", str(launch)]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600)
    check(p.returncode == 0, "prof_report.py report of %s%s exits 0" % (os.path.basename(dump), "" if launch is None else ", launch %d" % launch))
    if p.returncode != 0:
        print(p.stdout.decode(), p.stderr.decode())
        return {"summary": {}}, {}
    summ = json.load(open(os.path.join(out, "summary.json")))
    ev = json.load(open(os.path.join(out, "trace.perfetto.json")))["traceEvents"]
    # the "weights streamed" counter of the card's launch ends at the weight bytes of the plan, grouped MUL_MAT_ID records included
    lq = [json.loads(l) for l in open(os.path.join(dump, "launches.jsonl")) if l.strip()]
    pl = json.load(open(os.path.join(dump, "plan_%d.json" % lq[summ["launch"]]["plan"])))
    want = sum(r.get("w_bytes", 0) for lst in pl["lists"] for r in lst["recs"])
    cnt = [e["args"]["MB"] for e in ev if e["ph"] == "C" and e["name"] == "weights streamed (MB, model)"]
    check(cnt and abs(cnt[-1] * 1e6 - want) <= 1e3 and want > 0,
          "%s: the weights streamed counter ends at the plan's weight bytes (%.3f MB, plan %d B)" % (os.path.basename(out), cnt[-1] if cnt else -1, want))
    return summ, {e["args"]["id"]: e["args"] for e in ev if e["ph"] == "X" and e["args"].get("op") == "MVM"}


def check_ops(what, two, one, every_op_on_two):
    """The MVM op slices of one launch on two streams (`two`) and on one (`one`), by slice id: no op's ideal is above its simulated run
    time, and the run time of an op falls by what its ideal falls (the fill and the broadcast do not depend on the streams)."""
    ids = [k for k in one if one[k].get("ideal_cycles")] if two.keys() == one.keys() else []
    check(ids, "%s: %d MVM ops with an ideal, the same ops on one and on two streams" % (what, len(ids)))
    over = [k for ops in (two, one) for k in ids if ops[k].get("ideal_cycles", 0) > ops[k]["cycles"]]
    check(not over, "%s: no MVM op's ideal exceeds its simulated run time (%d ops on each)" % (what, len(ids)))
    bad = [k for k in ids if abs((one[k]["cycles"] - two[k]["cycles"]) - (one[k]["ideal_cycles"] - two[k].get("ideal_cycles", 0))) > 0.01]
    check(not bad, "%s: the simulated run time of an MVM op falls by the fall of its ideal on two streams (%d ops differ)" % (what, len(bad)))
    n_two = sum(1 for k in ids if two[k].get("ideal_cycles", 0) < one[k]["ideal_cycles"])
    check(n_two == len(ids) if every_op_on_two else 0 < n_two < len(ids),
          "%s: %d of %d MVM ops are on two streams%s" % (what, n_two, len(ids), "" if every_op_on_two else ", the ops of more than T_MAX / 2 tokens stay on one"))
    wb = [sum(x.get("bytes_read", 0) for x in ops.values()) for ops in (two, one)]
    check(wb[0] == wb[1] > 0, "%s: the weight bytes of the MVM ops are the same on one and on two streams (%d B)" % (what, wb[0]))


def dual_checks(a, plain, plain_summ):
    """The ideal follows the weight streams of the core. The plain simulator has one stream. The card image's simulator (TSR_SIM_CARD=k4dual,
    CAPS bit 16, T_MAX 4) has two for an MVM of T <= T_MAX / 2, and one with TSR_MVM_DUAL=0, which changes the cycles and nothing else. The
    checks are those of the streams alone: the memory is not bound (TSR_SIM_MEM_RATE=64; k4dual alone sets the card's rate, SW-141), so the fall
    of an op's cycles on two streams is the fall of its ideal."""
    meta, _ = load_dump(plain)
    check(meta.get("mvm_dual") == 0 and not meta["caps"] & CAPS_MVM_DUAL, "plain simulator: CAPS bit 16 clear, meta.json mvm_dual 0")
    check_ideal("plain simulator", plain, False)
    dumps, texts = {}, {}
    for dual, tag, card in ((True, "two streams", {"TSR_SIM_CARD": "k4dual", "TSR_SIM_MEM_RATE": "64"}),
                            (False, "TSR_MVM_DUAL=0", {"TSR_SIM_CARD": "k4dual", "TSR_SIM_MEM_RATE": "64", "TSR_MVM_DUAL": "0"})):
        dumps[dual] = fresh_dir(os.path.join(a.out_dir, "dual" if dual else "single"))
        rc, texts[dual], _ = run_llama(a.build_dir, a.model, dumps[dual], True, a.fw, card)
        meta, _ = load_dump(dumps[dual])
        check(rc == 0 and meta["caps"] & CAPS_MVM_DUAL and meta["t_max"] >= 2 and meta.get("mvm_dual") == int(dual),
              "%s: llama-completion exits 0 (%d), CAPS bit 16 set, T_MAX %d, meta.json mvm_dual %s" % (tag, rc, meta["t_max"], meta.get("mvm_dual")))
        check_ideal(tag, dumps[dual], dual)
    check(texts[True] == texts[False] and len(texts[True]) > 10, "the generated text is the same on one and on two weight streams")
    # the decode token, and the prompt launch (launch 1: tiles of T_MAX tokens and a shorter last one)
    sums = {}
    for launch, what in ((None, "decode token"), (1, "prompt")):
        (sum2, ops2), (sum1, ops1) = [report_of(dumps[v], os.path.join(a.out_dir, "report_%s_%s" % (what.split()[0], "dual" if v else "single")), launch) for v in (True, False)]
        check_ops(what, ops2, ops1, launch is None)
        sums[what] = (sum2["summary"], sum1["summary"])
    s2, s1 = sums["decode token"]
    check(s2.get("F", -1) >= 0 and s1.get("F", -1) >= 0,
          "decode token: the MVM cycles are above the ideal on two streams and on one (F %.3f, %.3f)" % (s2.get("F", -1), s1.get("F", -1)))
    check(s2.get("mvm_dual") == 1 and s1.get("mvm_dual") == 0 and s2.get("t_max") == s1.get("t_max") == meta["t_max"],
          "decode token: summary.json names the ideal's streams (mvm_dual %s and %s, T_MAX %s)" % (s2.get("mvm_dual"), s1.get("mvm_dual"), s2.get("t_max")))
    e1 = plain_summ["summary"]["E_clock"]
    check(abs(s1.get("E_clock", 0) - e1) < 1e-9 and e1 < s2.get("E_clock", 0) <= 2 * e1 + 1e-9,
          "decode token: the stream rate ceiling is %.3f on one stream, as on the plain simulator (%.3f), and %.3f on two" % (s1.get("E_clock", 0), e1, s2.get("E_clock", 0)))
    # E is the DDR read rate over the ideal MVM time (docs/prof-dbg.md §3.1): the stream rate ceiling times the bytes read per weight byte. On two
    # streams the ceiling is above the tsr_bw bandwidth, so E is above 100 % and the MVM time above the ideal (F) holds what the DDR cannot follow.
    check(all(abs(s.get("E", -1) - s.get("E_clock", 0) * s.get("rd_meas", 0) / max(s.get("w_bytes", 0), 1)) < 1e-6 for s in (s2, s1)) and s2.get("E", 0) > 1,
          "decode token: E is the stream rate ceiling times the bytes read per weight byte, above 100 %% on two streams (E %.3f on two, %.3f on one)" % (s2.get("E", 0), s1.get("E", 0)))
    # an older dump (no mvm_dual in meta.json, no mvm_passes in the plans) loads as one stream
    old = fresh_dir(os.path.join(a.out_dir, "older"))
    shutil.copytree(plain, old, dirs_exist_ok=True)
    m = json.load(open(os.path.join(old, "meta.json")))
    m.pop("mvm_dual", None)
    json.dump(m, open(os.path.join(old, "meta.json"), "w"))
    for f in plan_files(old):
        pl = json.load(open(f))
        for lst in pl["lists"]:
            for r in lst["recs"]:
                r.pop("mvm_passes", None)
        json.dump(pl, open(f, "w"))
    so = report_of(old, os.path.join(a.out_dir, "report_older"))[0]["summary"]
    check(so.get("mvm_dual") == 0 and so.get("ideal_cycles") == plain_summ["summary"]["ideal_cycles"],
          "an older dump gives the same report on one stream (mvm_dual %s, ideal %s cycles)" % (so.get("mvm_dual"), so.get("ideal_cycles")))


def sim_only_checks(a, dump, summ):
    """The report of a run of the simulator alone (report --sim DIR): labels, no comparison with a card, equal inputs give equal bytes."""
    def page(path):
        html = open(os.path.join(path, "report.html")).read()
        return html, json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S).group(1).replace("<\\/", "</"))
    out = os.path.join(a.out_dir, "report_simonly")
    out2 = os.path.join(a.out_dir, "report_simonly2")
    cmd = [sys.executable, os.path.join(HERE, "prof_report.py"), "report", "--sim", dump, "--model-name", "tiny", "--out"]
    ps = [subprocess.run(cmd + [o] + ["--expect-cycles", str(int(summ["summary"]["cycles"]))], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600) for o in (out, out2)]
    check(all(p.returncode == 0 for p in ps), "prof_report.py report --sim DIR (no --card) exits 0")
    if any(p.returncode != 0 for p in ps):
        print(ps[0].stdout.decode(), ps[0].stderr.decode())
        return
    check(all(open(os.path.join(out, f), "rb").read() == open(os.path.join(out2, f), "rb").read() for f in ("report.html", "trace.perfetto.json", "summary.json")),
          "report --sim: the same inputs give byte-identical report.html, trace.perfetto.json and summary.json")
    html, d = page(out)
    runs = d["tl"]["runs"]
    check(d["meta"].get("sim_only") is True and not d["meta"]["has_sim"] and d["sim"] is None and d["meta"]["sim_note"] == "",
          "report --sim: the page data marks a simulator run alone, with no comparison data")
    check(len(runs) == 1 and runs[0]["label"] == "Simulator" and runs[0]["tag"] == "sim" and all(r["id"].startswith("sim.") for r in runs[0]["rows"]),
          "report --sim: one timeline group, labelled Simulator, with rows named sim.*")
    check('Run</span><span class="v">Simulator' in html, "report --sim: the toolbar names the run Simulator")
    check(all("sim" not in r and "sim_ops" not in r for r in d["records"]) and all("cycles" in x and "card" not in x for x in d["per_token"]),
          "report --sim: no record or decode launch carries a card or simulator-against-card column")
    ss = json.load(open(os.path.join(out, "summary.json")))
    check(ss.get("kind") == "sim" and list(ss["run"]) == ["sim"] and ss["run"]["sim"]["tag"] == "simulator" and ss.get("sim") is None,
          "report --sim: summary.json has kind sim, only the simulator's run and no comparison")
    check(not {"H", "E", "U", "U_w"} & set(ss["summary"]) and ss["summary"]["G"] is not None and "t_dev_ms" in ss["summary"],
          "report --sim: summary.json has no utilization of the host time (H, E, U), and the cycle numbers")
    s = summ["summary"]
    check(ss["summary"]["cycles"] == s["cycles"] and ss["summary"]["span"] == s["span"] and [(k["kind"], k["cycles"]) for k in ss["kinds"]] == [(k["kind"], k["cycles"]) for k in summ["kinds"]],
          "report --sim: the same cycles, span and per-kind table as the report of the same dump given as --card")
    ev = json.load(open(os.path.join(out, "trace.perfetto.json")))["traceEvents"]
    procs = [e["args"]["name"] for e in ev if e["ph"] == "M" and e["name"] == "process_name"]
    ids = [e["args"]["id"] for e in ev if e["ph"] == "X" and "id" in e["args"]]
    check(len(procs) == 1 and procs[0].startswith("Tesseract simulator") and "card" not in procs[0].lower() and ids and all(i.startswith("sim:") for i in ids),
          "report --sim: Perfetto has one process, %r, and slice ids sim:*" % (procs[0] if procs else None))
    check(any(c["text"].startswith("Simulator total") for c in ss["checks"]), "report --sim: --expect-cycles gives a check that says \"Simulator total\"")
    # The page's JS is not run here (the host has no JS engine): these only check that the embedded script has the simulator branches.
    check('SIMONLY ? "Simulator" : "Card"' in html and "Simulator speed on the host" in html and "SIMONLY && s.G != null" in html,
          "report --sim: the embedded script has the simulator labels and the simulator utilization branch (the JS rendering itself is not run)")
    bad = [c["text"] for c in ss["checks"] if c["ok"] is False]
    check(not bad and not any("card" in c["text"].lower() for c in ss["checks"]), "report --sim: the report's own checks pass and name no card")
    # --card keeps the card labels; no --card and no --sim is an error
    _, dc = page(os.path.join(a.out_dir, "report"))
    sc = json.load(open(os.path.join(a.out_dir, "report", "summary.json")))
    check("sim_only" not in dc["meta"] and dc["tl"]["runs"][0]["label"] == "Card" and dc["tl"]["runs"][0]["tag"] == "card" and "kind" not in sc and "card" in sc["run"],
          "report --card (with --sim): the card labels and keys as before")
    p = subprocess.run([sys.executable, os.path.join(HERE, "prof_report.py"), "report", "--out", os.path.join(a.out_dir, "report_none")], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    check(p.returncode == 2 and b"--sim" in p.stderr, "report without --card and --sim exits 2 and names the options")


def plan0_checks(a, dump, summ):
    """A launch outside a dumped plan (plan 0 with list -1: a staged chunk of a prefill) is skipped in the table of launch groups: the report
    of a dump whose first launch is such a launch has the same decode summary and one launch group fewer."""
    d2 = os.path.join(a.out_dir, "dump_plan0")
    shutil.rmtree(d2, ignore_errors=True)
    shutil.copytree(dump, d2)
    path = os.path.join(d2, "launches.jsonl")
    rows = [json.loads(l) for l in open(path) if l.strip()]
    plan0 = [p for p in plan_files(d2) if p.endswith("plan_0.json")]
    check(rows[0]["plan"] != 0 and not plan0, "plan0: the first launch has a plan (%d) and no plan_0.json is dumped" % rows[0]["plan"])
    rows[0]["plan"], rows[0]["list"] = 0, -1
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    out = os.path.join(a.out_dir, "report_plan0")
    p = subprocess.run([sys.executable, os.path.join(HERE, "prof_report.py"), "report", "--sim", d2, "--model-name", "tiny", "--out", out],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600)
    check(p.returncode == 0, "prof_report.py report of a dump with a launch of plan 0 exits 0")
    if p.returncode != 0:
        print(p.stdout.decode(), p.stderr.decode())
        return
    def page(path):
        html = open(os.path.join(path, "report.html")).read()
        return json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S).group(1).replace("<\\/", "</"))
    s0 = json.load(open(os.path.join(out, "summary.json")))
    base = json.load(open(os.path.join(a.out_dir, "report_simonly", "summary.json")))
    check(s0["summary"]["cycles"] == base["summary"]["cycles"], "plan0: the decode launch's cycles are those of the whole dump's report")
    g0, g1 = page(out)["launch_groups"], page(os.path.join(a.out_dir, "report_simonly"))["launch_groups"]
    check(len(g0) <= len(g1) and all(0 not in g["launches"] for g in g0) and all(g["plan"] != 0 for g in g0),
          "plan0: no launch group is made of the launch outside a plan (%d groups, %d with the plan)" % (len(g0), len(g1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fw", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    dump = os.path.join(a.out_dir, "dump")
    os.makedirs(dump, exist_ok=True)
    for f in os.listdir(dump):
        os.remove(os.path.join(dump, f))

    rc0, out0, _ = run_llama(a.build_dir, a.model, dump, False, a.fw)
    rc1, out1, err1 = run_llama(a.build_dir, a.model, dump, True, a.fw)
    check(rc0 == 0 and rc1 == 0, "llama-completion exits 0 with and without TSR_DUMP_PLAN (%d, %d)" % (rc0, rc1))
    check(out0 == out1 and len(out0) > 10, "the generated text is the same with the dump on and off (%d bytes)" % len(out0))
    for f in ("launches.jsonl", "meta.json", "trw.raw", "cpu_fallback.json"):
        check(os.path.exists(os.path.join(dump, f)) and os.path.getsize(os.path.join(dump, f)) > 0, "%s written" % f)
    plans = [f for f in os.listdir(dump) if re.match(r"plan_\d+\.json$", f)]
    check(len(plans) >= 2, "plan files: %d" % len(plans))
    launches = [json.loads(l) for l in open(os.path.join(dump, "launches.jsonl")) if l.strip()]
    check(len(launches) >= 4 and all(l.get("perf") for l in launches), "%d launches, each with PERF deltas" % len(launches))
    plan = json.load(open(os.path.join(dump, "plan_%d.json" % launches[-1]["plan"])))
    recs = plan["lists"][0]["recs"]
    check(plan["lists"][0]["n_ops"] == len(recs) and all(r["a"] is not None for r in recs), "the decode plan lists %d records with argument words" % len(recs))
    check(any(n["place"] == "absorbed" for n in plan["nodes"]) and len(plan["groups"]) > 0, "nodes carry a placement; %d fusion groups are listed" % len(plan["groups"]))
    check(plan["lists"][0]["end"], "the list's end reason is recorded: %s" % plan["lists"][0]["end"])

    # the report
    outdir = os.path.join(a.out_dir, "report")
    p = subprocess.run([sys.executable, os.path.join(HERE, "prof_report.py"), "report", "--card", dump, "--sim", dump, "--out", outdir,
                        "--model-name", "tiny"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600)
    print(p.stdout.decode(), p.stderr.decode())
    check(p.returncode == 0, "prof_report.py report exits 0")
    html = open(os.path.join(outdir, "report.html")).read()
    outdir2 = os.path.join(a.out_dir, "report2")
    p2 = subprocess.run([sys.executable, os.path.join(HERE, "prof_report.py"), "report", "--card", dump, "--sim", dump, "--out", outdir2,
                         "--model-name", "tiny"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600)
    check(p2.returncode == 0 and open(os.path.join(outdir2, "report.html"), "rb").read() == open(os.path.join(outdir, "report.html"), "rb").read(),
          "the same inputs give a byte-identical report.html")
    summ = json.load(open(os.path.join(outdir, "summary.json")))
    check(len(html) < 16 * 1024 * 1024, "report.html is %.1f MB (under 16 MB)" % (len(html) / 1e6))
    m = re.search(r"<title>(.*?)</title>", html)
    check(m is not None and 2 <= len(m.group(1).split()) <= 4, "title is two to four words: %r" % (m.group(1) if m else None))
    css = re.search(r"<style>(.*?)</style>", html, re.S).group(1)
    check("@media (prefers-color-scheme: dark)" in css and ':root:not([data-theme="light"])' in css and ':root[data-theme="dark"]' in css,
          "dark colors under the media query guarded by :root:not([data-theme=\"light\"]) and under :root[data-theme=\"dark\"]")
    check(re.search(r"body\s*\{[^}]*background:", css) is not None, "body has an explicit background")
    check(not re.search(r"<script[^>]*\ssrc=|<link[^>]*stylesheet|@import|url\(\s*['\"]?https?:", html), "no external script, stylesheet or import")
    js = re.search(r"<script>(.*?)</script>", html, re.S).group(1)
    ls_ok = True
    lines = js.split("\n")
    for i, l in enumerate(lines):
        if "localStorage" in l and "try" not in l and "try" not in lines[i - 1]:
            ls_ok = False
    check(ls_ok, "every localStorage access is inside try")
    data = json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S).group(1).replace("<\\/", "</"))
    rows0 = data["tl"]["runs"][0]["rows"]
    n_ops = sum(len(r["ops"]) for r in rows0)
    check(len(data["records"]) == len(recs) and n_ops > 100, "page data: %d records, %d timeline slices on the card" % (len(data["records"]), n_ops))
    check(rows0[0]["unit"] == -1 and any(r["label"] == "MVM" for r in rows0) and any(r["label"] == "VU" for r in rows0),
          "timeline rows: the RISC-V issue band and a row for the MVM and the VU")
    check(all(('id="%s"' % i) in html for i in ("toolbar", "tree", "tl", "bottom", "status", "launch", "theme")) and html.count('role="tab"') == 4,
          "page regions: toolbar, tree, timeline, bottom pane with four tabs, status bar")
    rules = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    check(not re.search(r"box-shadow|gradient|@font-face", rules), "no shadows, gradients or web fonts in the style sheet")
    check(all(x <= 13 for x in map(int, re.findall(r"--fs[a-z-]*:\s*(\d+)px", rules))), "no type above 13 px")
    ids = re.findall(r'\sid="([^"]+)"', re.sub(r"<(script|style)[^>]*>.*?</\1>", "", html, flags=re.S))
    check(len(ids) == len(set(ids)), "element ids are unique (%d)" % len(ids))
    check("viewport" in html and "overflow-x: auto" in css, "viewport meta and scrolling boxes for wide content")
    bad = [c["text"] for c in summ["checks"] if c["ok"] is False]
    check(not bad, "the report's own checks pass (%d checks)%s" % (len(summ["checks"]), ("; failing: " + "; ".join(bad)) if bad else ""))
    s = summ["summary"]
    check(s["cycles"] > 0 and abs(s["span"] - s["cycles"]) < 0.01 * s["cycles"], "launch span %d against PERF_CYCLES %d" % (s["span"], s["cycles"]))
    check(sum(k["cycles"] for k in summ["kinds"]) + summ["other_cycles"]["setup"] + summ["other_cycles"]["tail"] == s["span"],
          "per-kind cycles plus setup and tail add up to the launch span")
    tr = json.load(open(os.path.join(outdir, "trace.perfetto.json")))
    ev = tr["traceEvents"]
    xs = [e for e in ev if e["ph"] == "X"]
    check(len(xs) > 100 and all("id" in e["args"] for e in xs if e["tid"] not in (10,)), "Perfetto: %d slices, each with args.id" % len(xs))
    starts = {e["id"] for e in ev if e["ph"] == "s"}
    ends = {e["id"] for e in ev if e["ph"] == "f"}
    check(starts == ends and len(starts) > 50, "Perfetto: %d flow arrows record -> op, each with both ends" % len(starts))
    check(any(e["ph"] == "C" and e["name"].startswith("PERF ") for e in ev) and any(e["ph"] == "M" and e["name"] == "thread_name" and e["args"]["name"] == "MVM" for e in ev),
          "Perfetto: PERF counter tracks and a track per unit")
    bad = 0
    per = {}
    for e in xs:
        per.setdefault((e["pid"], e["tid"]), []).append((e["ts"], e["ts"] + e["dur"]))
    for key, lst in per.items():
        lst.sort(key=lambda x: (x[0], -x[1]))
        stack = []
        for t0, t1 in lst:
            while stack and stack[-1] <= t0 + 1e-9:
                stack.pop()
            if stack and t1 > stack[-1] + 1e-6:
                bad += 1
            stack.append(t1)
    check(bad == 0, "Perfetto: slices of a track never overlap without nesting (%d tracks)" % len(per))
    sl = [e for e in xs if e["args"].get("kind") in ("MUL_MAT", "MUL_MAT_BEGIN") and "ideal_cycles" in e["args"]]
    check(len(sl) > 0 and all("efficiency" in e["args"] for e in sl if e["args"].get("cycles")), "Perfetto: MVM slices carry the ideal cycles and the efficiency")
    sim_only_checks(a, dump, summ)
    plan0_checks(a, dump, summ)
    dual_checks(a, dump, summ)
    if FAILS:
        print("%d check(s) failed" % len(FAILS))
        return 1
    print("test_prof_report: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
