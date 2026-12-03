#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""Alternating A/B timing of several arms of one kernel.

Each arm is a separate process with a fresh JIT cache (run_arm.py --time). In
round r the arms run in an order rotated by r. One arm is repeated as a second,
independent arm (`--aa NAME` adds `NAME#2`): the same binary against itself is
the noise floor. A difference between two arms counts only if every round's
ratio lies outside the range the A/A ratios cover.

Consecutive GPU processes can alternate between two timing states of the same
binary (seen on gfx942: about 0.3-0.6 % apart). So every arm runs --reps
consecutive processes per round (default 2) and the round's value is the mean
of their medians: one process of each state, and the offset cancels.

    ab.py --out DIR --rounds 5 --aa llvm \\
        --arm llvm=example04:hints --arm nohints=example04:nohints
    ab.py --out DIR --rounds 5 --aa llvm \\
        --arm llvm=file:/x/case.py --arm manual=file:/x/case.py,FLYDSL_REGION_MODE=manual
    ab.py --summarize DIR          # re-aggregate an existing run

The first --arm is the base of every ratio. Exit status 1 if an integrity
check fails: the A/A pair is not the same binary, an arm's binary changes
between rounds, or (unless --allow-output-diff) outputs differ between arms.
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def gpu_busy() -> str:
    """Busy percentage of the GPU this process may use, as rocm-smi reports it."""
    dev = os.environ.get("HIP_VISIBLE_DEVICES", "0").split(",")[0]
    try:
        out = subprocess.run(["rocm-smi", "--showuse"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return "?"
    m = re.search(rf"GPU\[{dev}\]\s*:\s*GPU use \(%\):\s*(\d+)", out)
    return m.group(1) if m else "?"


def run(a) -> Path:
    out = Path(a.out).resolve()
    if out.exists():
        raise SystemExit(f"ab: {out} exists; use a new directory")
    arms = []
    for spec in a.arm:
        name, _, rest = spec.partition("=")
        case, *envs = rest.split(",")
        arms.append({"name": name, "case": case, "env": envs})
    if a.aa:
        twin = next((x for x in arms if x["name"] == a.aa), None)
        if twin is None:
            raise SystemExit(f"ab: --aa {a.aa!r} is not an arm")
        arms.append({"name": a.aa + "#2", "case": twin["case"], "env": twin["env"]})
    out.mkdir(parents=True)
    plan = {"arms": arms, "rounds": a.rounds, "reps": a.reps, "aa": a.aa, "base": arms[0]["name"]}
    plan.update({"order": [], "load": []})
    for r in range(a.rounds):
        order = arms[r % len(arms) :] + arms[: r % len(arms)]
        plan["order"].append([x["name"] for x in order])
        for x, k in [(x, k) for x in order for k in range(a.reps)]:
            d = out / f"r{r}" / f"{x['name'].replace('#', '_')}.{k}"
            cmd = [sys.executable, str(HERE / "run_arm.py"), "--case", x["case"], "--out", str(d), "--time"]
            cmd += ["--samples", str(a.samples), "--launches", str(a.launches), "--warmup", str(a.warmup)]
            for e in x["env"]:
                cmd += ["--env", e]
            load = {"round": r, "arm": x["name"], "rep": k, "gpu_busy_before": gpu_busy()}
            load["loadavg"] = os.getloadavg()[0]
            plan["load"].append(load)
            print(f"[ab] round {r} arm {x['name']} rep {k} (gpu busy before: {load['gpu_busy_before']}%)", flush=True)
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=a.timeout)
            (d.parent / f"{d.name}.log").write_text(res.stdout + res.stderr)
            if res.returncode != 0:
                print(res.stdout[-2000:] + res.stderr[-2000:])
                raise SystemExit(f"ab: arm {x['name']} failed in round {r}")
    (out / "plan.json").write_text(json.dumps(plan, indent=1))
    return out


def spread(values) -> dict:
    med = statistics.median(values)
    return {
        "median": med,
        "min": min(values),
        "max": max(values),
        "range_pct": 100.0 * (max(values) - min(values)) / med,
        "n": len(values),
    }


def summarize(out: Path, allow_output_diff: bool) -> int:
    plan = json.loads((out / "plan.json").read_text())
    names = [x["name"] for x in plan["arms"]]
    base = plan["base"]
    reps = plan.get("reps", 1)
    res = {n: [] for n in names}  # every process of an arm, in run order
    val = {n: [] for n in names}  # one value per round: mean of the round's process medians
    for r in range(plan["rounds"]):
        for n in names:
            got = [
                json.loads((out / f"r{r}" / f"{n.replace('#', '_')}.{k}" / "result.json").read_text())
                for k in range(reps)
            ]
            res[n].extend(got)
            val[n].append(statistics.mean(g["timing"]["median"] for g in got))

    def sha(r):
        return sorted(c["sha256"] for c in r["code_objects"].values())

    problems = []
    summary = {"base": base, "rounds": plan["rounds"], "reps": reps, "order": plan["order"], "arms": {}, "ratios": {}}
    for n in names:
        med = val[n]
        inproc = [100.0 * (r["timing"]["p90"] - r["timing"]["p10"]) / r["timing"]["median"] for r in res[n]]
        shas = {tuple(sha(r)) for r in res[n]}
        outs = {r["output_sha256"] for r in res[n]}
        if len(shas) != 1:
            problems.append(f"arm {n}: the code object differs between rounds ({len(shas)} different binaries)")
        if not all(r.get("output_stable_in_process", True) for r in res[n]):
            problems.append(f"arm {n}: the output changed inside one process")
        summary["arms"][n] = {
            "case": next(x["case"] for x in plan["arms"] if x["name"] == n),
            "env": next(x["env"] for x in plan["arms"] if x["name"] == n),
            "ms_per_launch": spread(med),
            "per_round_ms": med,
            "per_process_median_ms": [r["timing"]["median"] for r in res[n]],
            "in_process_p10_p90_pct_median": statistics.median(inproc),
            "code_object_sha256": sorted(shas)[0],
            "code_objects_seen": len(shas),
            "output_sha256": sorted(outs),
            "reference_ok": sorted({r.get("reference_ok") for r in res[n]}, key=str),
            "hotloop": {k: v for k, v in res[n][0].get("hotloop", {}).get("counts", {}).items() if k != "by_mnemonic"},
        }
    all_outputs = {o for n in names for o in summary["arms"][n]["output_sha256"]}
    summary["outputs_bit_identical_across_arms"] = len(all_outputs) == 1
    if len(all_outputs) != 1 and not allow_output_diff:
        problems.append(f"outputs are not bit-identical across arms and rounds ({len(all_outputs)} different)")

    band = None
    if plan.get("aa"):
        a1, a2 = plan["aa"], plan["aa"] + "#2"
        if summary["arms"][a1]["code_object_sha256"] != summary["arms"][a2]["code_object_sha256"]:
            problems.append("the A/A pair is not the same binary")
        aa = [y / x for x, y in zip(val[a1], val[a2])]
        band = (min(aa), max(aa))
        summary["noise_floor"] = {
            "pair": [a1, a2],
            "ratios": aa,
            "band": band,
            "max_abs_pct": 100.0 * max(abs(v - 1.0) for v in aa),
        }
    for n in names:
        if n == base:
            continue
        ratios = [x / b for x, b in zip(val[n], val[base])]
        entry = {"per_round": ratios, **spread(ratios)}
        if band and n != plan["aa"] + "#2":
            if min(ratios) > band[1]:
                entry["verdict"] = "slower than base beyond noise"
            elif max(ratios) < band[0]:
                entry["verdict"] = "faster than base beyond noise"
            else:
                entry["verdict"] = "within noise"
        summary["ratios"][f"{n}/{base}"] = entry
    summary["problems"] = problems
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    print(f"A/B summary of {out}")
    print(f"rounds={plan['rounds']} processes per arm per round={reps} base={base}")
    print(f"order per round: {plan['order']}")
    print(f"{'arm':<14}{'median ms':>10}{'min':>9}{'max':>9}{'range %':>9}{'in-proc %':>10}  binary    output")
    for n in names:
        s = summary["arms"][n]
        m = s["ms_per_launch"]
        print(
            f"{n:<14}{m['median']:>10.4f}{m['min']:>9.4f}{m['max']:>9.4f}{m['range_pct']:>9.2f}"
            f"{s['in_process_p10_p90_pct_median']:>10.2f}  {s['code_object_sha256'][0][:8]}  "
            + ",".join(o[:8] for o in s["output_sha256"])
        )
    if "noise_floor" in summary:
        nf = summary["noise_floor"]
        print(
            f"noise floor ({nf['pair'][1]}/{nf['pair'][0]}, same binary): ratios "
            + " ".join(f"{v:.4f}" for v in nf["ratios"])
            + f"  band [{nf['band'][0]:.4f}, {nf['band'][1]:.4f}]  max |d| {nf['max_abs_pct']:.2f}%"
        )
    for k, e in summary["ratios"].items():
        print(
            f"ratio {k}: median {e['median']:.4f} range [{e['min']:.4f}, {e['max']:.4f}] per round "
            + " ".join(f"{v:.4f}" for v in e["per_round"])
            + (f"  -> {e['verdict']}" if "verdict" in e else "")
        )
    print(f"outputs bit-identical across arms and rounds: {summary['outputs_bit_identical_across_arms']}")
    for p in problems:
        print(f"PROBLEM: {p}")
    return 1 if problems else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out")
    ap.add_argument("--summarize", metavar="DIR")
    ap.add_argument("--arm", action="append", default=[], metavar="NAME=CASE[,K=V...]")
    ap.add_argument("--aa", metavar="NAME", help="repeat this arm as NAME#2 for the noise floor")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--reps", type=int, default=2, help="consecutive processes per arm per round")
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--launches", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--timeout", type=int, default=600, help="seconds per arm process")
    ap.add_argument("--allow-output-diff", action="store_true")
    a = ap.parse_args(argv)
    if a.summarize:
        return summarize(Path(a.summarize).resolve(), a.allow_output_diff)
    if not a.out or len(a.arm) < 1:
        ap.error("--out and at least one --arm are required")
    if a.rounds < 5:
        print("[ab] warning: the protocol asks for at least 5 rounds")
    return summarize(run(a), a.allow_output_diff)


if __name__ == "__main__":
    sys.exit(main())
