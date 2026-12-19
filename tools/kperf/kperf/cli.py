"""kperf: trace a kernel on the real GPU with rocprofv3 and build its timeline report.

    kperf run  [options] -- <command>      discover + thread trace + counter passes + report
    kperf report <run dir>                 rebuild report.html of a run (after changing the viewer / merge)
    kperf summary <run dir>                print the run's timing summary again
    kperf hw                               this machine's GPUs and their hierarchy; writes kperf.toml
    kperf counters [filter]                the performance counters of this architecture
    kperf doctor                           check the paths kperf relies on
    kperf web [start|stop|restart|status]  the read-only web server for this directory

A run directory holds discover/, att/, series*/, pmc*/ (one rocprofv3 pass each), report.html,
model.json, summary.txt and run.json.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import shutil
import subprocess  # nosec B404  # launching rocprofv3 and the workload is kperf's core job
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from . import __version__, attui, config, counters, hardware, merge, pipeline, report, summary, tracecfg

_log_file = None  # kperf run also keeps what it prints in <run dir>/kperf.log


def _log(msg: str) -> None:
    line = f"[kperf {datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if _log_file is not None:
        _log_file.write(line + "\n")
        _log_file.flush()


def _duration(text: str) -> float:
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([smhd]?)", text)
    if not m:
        raise argparse.ArgumentTypeError(f"not a duration: {text!r} (e.g. 900, 90m, 2h)")
    return float(m.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[m.group(2)]


def _git(repo: Path, *args: str) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=20
        ).stdout.strip()  # nosec B603 B607  # fixed git invocation, args are literals from this file
    except (OSError, subprocess.SubprocessError):
        return ""


def _versions(cfg: config.Config) -> dict:
    out = {"rocm": cfg.rocm_version(), "kperf": __version__}
    try:
        text = subprocess.run(
            [str(cfg.rocprofv3), "--version"], capture_output=True, text=True, timeout=60
        ).stdout  # nosec B603  # absolute path from config, literal args
        m = re.search(r"^\s*version:\s*(\S+)", text, re.M)
        out["rocprofv3"] = m.group(1) if m else ""
    except (OSError, subprocess.SubprocessError):
        out["rocprofv3"] = ""
    try:
        out["decoder"] = f"{cfg.decoder} (sha256 {hashlib.sha256(cfg.decoder.read_bytes()).hexdigest()[:12]})"
    except OSError:
        out["decoder"] = ""
    return out


def snapshot_source(run_dir: Path, cmd: list[str]) -> dict:
    """Keep a copy of the kernel script with the run, and where it came from."""
    scripts = [i for i, c in enumerate(cmd) if i and c.endswith(".py") and not c.startswith("-") and Path(c).is_file()]
    if not scripts:
        return {}
    i = scripts[0]
    src = Path(cmd[i]).resolve()
    dst_dir = run_dir / "source"
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst_dir / src.name)
    info = {"original": str(src), "copy": str(dst_dir / src.name), "args": cmd[i + 1 :]}
    top = _git(src.parent, "rev-parse", "--show-toplevel")
    if top:
        try:
            rel = str(src.relative_to(top))
        except ValueError:
            rel = ""
        info["repo"] = top
        info["commit"] = _git(Path(top), "rev-parse", "--short=10", "HEAD")
        info["branch"] = _git(Path(top), "rev-parse", "--abbrev-ref", "HEAD")
        info["modified"] = bool(rel and _git(Path(top), "status", "--porcelain", "--", rel))
    return info


class Gpus:
    """Which GPU the next pass runs on. With gpu = "auto" the idle GPU chosen at the start is
    kept as long as it stays idle; when another job has moved onto it and a different GPU is
    idle, the pass goes there (the GPUs of the machine are the same model). A fixed --gpu is
    never changed."""

    def __init__(self, want, log, wait_idle: float = 0):
        self.fixed = want if isinstance(want, int) else None
        self.log = log
        self.wait_idle = wait_idle
        self.gpu, _load, _remarks = hardware.pick_gpu(self.fixed)
        self.used = [self.gpu["index"]]
        self._told = False

    def for_pass(self) -> dict:
        """The GPU for the next pass; waits up to --wait-idle seconds for an idle one."""
        deadline = time.monotonic() + self.wait_idle
        waited = False
        while True:
            if hardware.is_idle(hardware.load_of(self.gpu)):
                break
            if self.fixed is None:
                other, load, _r = hardware.pick_gpu(None)
                if other["index"] != self.gpu["index"] and hardware.is_idle(load):
                    self.log(
                        f"    GPU {self.gpu['index']} has another job ({hardware.load_text(hardware.load_of(self.gpu))}),"
                        f" this pass moves to idle GPU {other['index']}"
                    )
                    self.gpu = other
                    if other["index"] not in self.used:
                        self.used.append(other["index"])
                    break
            if time.monotonic() >= deadline:
                if not self._told or waited:
                    self.log(
                        f"    GPU {self.gpu['index']} is not idle ({hardware.load_text(hardware.load_of(self.gpu))})"
                        + ("; waited " + str(int(self.wait_idle)) + " s and no GPU became idle" if waited else "")
                        + ": other jobs compete with the measured kernel for CUs and memory bandwidth, and whole-GPU counters count them in"
                        + ("" if self.wait_idle else " (--wait-idle SECONDS lets each pass wait for an idle GPU)")
                    )
                    self._told = True
                break
            if not waited:
                self.log(f"    no idle GPU; waiting up to {int(self.wait_idle)} s …")
                waited = True
            time.sleep(3)
        return self.gpu


def auto_cu(cfg: config.Config, gpu: dict, ses: list[int]) -> tuple[int, str]:
    """The target CU for "auto": the lowest CU id populated on every selected shader engine,
    as far as earlier traces of this GPU showed; 1 (rocprofv3's default) when nothing is known."""
    known = hardware.known_cus(cfg, gpu)
    sets = [set(known[s]) for s in ses if s in known]
    if sets and len(sets) == len(ses):
        common = set.intersection(*sets)
        if common:
            return min(common), "选中的 SE 上都启用的编号最小的 CU"
        return (
            Counter(c for s in sets for c in s).most_common(1)[0][0],
            "选中的 SE 没有共同启用的 CU，取启用它的 SE 最多的那个",
        )
    return 1, "这块 GPU 上还没 trace 过这些 SE，先用 CU 1（rocprofv3 的默认值）"


def build_report(cfg: config.Config, run_dir: Path) -> Path:
    info = json.loads((run_dir / "run.json").read_text())
    att = next((p for p in info["passes"] if p["name"] == "att"), None)
    if att is None or not pipeline.ui_dirs(Path(att["dir"]) / "out"):
        raise SystemExit(f"kperf: {run_dir} has no usable thread trace (att/ has no decoded output); see att/run.log")
    gpu = info.get("gpu") or {}
    cat = None
    try:
        cat = counters.Catalog(cfg, gpu.get("arch") or "gfx942")
    except Exception as exc:  # noqa: BLE001  the report is still worth having without descriptions
        _log(f"    could not read the counter definitions ({exc}); the report has no counter descriptions")
    walls = [f"{p['name']} {p['wall_s']} s" for p in info["passes"]]
    meta = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "command": info["command"],
        "cwd": info.get("cwd"),
        "kernel_filter": info.get("kernel_filter"),
        "kernels": info.get("kernels"),
        "iters": info.get("iters"),
        "repeat": info.get("repeat", 1),
        "trace": info.get("trace"),
        "target_cu": info.get("target_cu"),
        "cu_reason": info.get("cu_reason"),
        "gpu": gpu,
        "gpus_used": info.get("gpus_used"),
        "known_cus": {str(k): v for k, v in hardware.known_cus(cfg, gpu).items()} if gpu else {},
        "run_dir": str(run_dir),
        "passes": [
            {
                "name": p["name"],
                "kind": p["kind"],
                "status": p["status"],
                "wall_s": p["wall_s"],
                "n": len(p.get("counters") or []),
            }
            for p in info["passes"]
        ],
        "walls": "；".join(walls),
        "wall_s": info.get("wall_s"),
        "source": info.get("source"),
        "setup": info.get("setup"),
        "output": info.get("output"),
        "all_dispatches": info.get("all_dispatches"),
        **info.get("versions", {}),
    }
    model, payloads = merge.build(run_dir, info, meta, cat)
    kernels = sorted({r["kernel"] for r in model["runs"]})
    out = report.write(model, payloads, run_dir / "report.html", f"kperf · {', '.join(kernels)} · {run_dir.name}")
    (run_dir / "model.json").write_text(json.dumps(model, separators=(",", ":"), ensure_ascii=False))
    (run_dir / "summary.txt").write_text(summary.render(model, run_dir) + "\n")
    return out


def cmd_run(args) -> int:
    cfg = config.load()
    conf = tracecfg.read(args.config)
    setup = args.setup if args.setup is not None else (conf["run"]["setup"] or cfg.setup)
    cfg = dataclasses.replace(cfg, setup=str(Path(setup).expanduser().resolve()) if setup else "")
    problems = cfg.check()
    if problems:
        print("kperf: the setup is incomplete:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2
    cmd = list(args.cmd)
    if cmd[:1] == ["--"]:
        cmd = cmd[1:]
    if not cmd:
        print(
            "kperf run: give the command to run after --, e.g.  -- python examples/ktrace_demo.py --all-blocks",
            file=sys.stderr,
        )
        return 2
    trace = conf["trace"]
    if args.gpu is not None:
        trace["gpu"] = args.gpu
    if args.se is not None:
        trace["se"] = tracecfg.parse_se(args.se)
    if args.cu is not None:
        trace["cu"] = "auto" if args.cu == "auto" else int(args.cu)
    for key in ("period", "buffer_mb"):
        if getattr(args, key) is not None:
            trace[key] = getattr(args, key)
    pmc_choice = args.pmc if args.pmc is not None else conf["counters"]["pmc"]
    stream_choice = args.stream if args.stream is not None else conf["counters"]["stream"]
    if args.quick:
        pmc_choice, stream_choice = "none", "default"
    all_gpus = hardware.gpus()
    if not all_gpus:
        print("kperf: no GPU found (/sys/class/kfd/kfd/topology)", file=sys.stderr)
        return 2
    problems = tracecfg.validate(trace, all_gpus[0]["levels"], len(all_gpus))
    if problems:
        print(
            "kperf: invalid trace configuration (see ./kperf.sh hw for this machine's hierarchy):\n  "
            + "\n  ".join(problems),
            file=sys.stderr,
        )
        return 2
    name = args.name or (
        Path(next((c for c in cmd if c.endswith(".py")), cmd[0])).stem + "_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    run_dir = (Path(args.out) if args.out else cfg.runs / name).resolve()
    if run_dir.exists() and any(run_dir.iterdir()):
        print(
            f"kperf: {run_dir} already exists and is not empty: use a fresh directory for each run (--name / --out)",
            file=sys.stderr,
        )
        return 2
    run_dir.mkdir(parents=True, exist_ok=True)
    cwd = Path.cwd()
    t_start = time.monotonic()
    global _log_file
    _log_file = open(run_dir / "kperf.log", "a", encoding="utf-8")
    _log(f"run directory {run_dir}")
    picker = Gpus(trace["gpu"], _log, args.wait_idle)
    gpu = picker.for_pass()
    lv = gpu["levels"]
    trace["_se_total"] = lv["se"]
    ses = pipeline.se_list(trace["se"], lv["se"])
    _log(
        f"GPU {gpu['index']}: {gpu['name']} ({gpu['arch']}, PCI {gpu['bdf']})，{hardware.load_text(hardware.load_of(gpu))}"
    )
    cat = counters.Catalog(cfg, gpu["arch"])
    if not cat.basic:
        _log(f"    warning: rocprofiler-sdk's counter_defs.yaml has no counters for {gpu['arch']}")
    source = snapshot_source(run_dir, cmd)
    run_cmd = pipeline.wrap_repeat(cmd, args.repeat)
    info = {
        "command": cmd,
        "run_command": run_cmd,
        "cwd": str(cwd),
        "repeat": args.repeat,
        "setup": cfg.setup,
        "trace": {k: v for k, v in trace.items() if not k.startswith("_")},
        "gpu": gpu,
        "source": source,
        "versions": _versions(cfg),
        "passes": [],
        "pmc_choice": pmc_choice,
        "stream_choice": stream_choice,
    }

    def save():
        info["wall_s"] = round(time.monotonic() - t_start, 1)
        info["gpus_used"] = picker.used
        (run_dir / "run.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))

    def one(name_, kind, rocprof_args, counters_=None):
        g = picker.for_pass()
        env = pipeline.base_env(cfg, run_dir, g, not args.no_debug_info)
        facts = pipeline.run_pass(cfg, run_dir, name_, kind, rocprof_args, run_cmd, env, cwd, g, args.timeout)
        facts["gpu"] = g["index"]
        if counters_:
            facts["counters"] = counters_
        info["passes"].append(facts)
        save()
        if facts["status"] == "gpu_exception":
            _log(
                f"    {name_}: GPU exception in the log (HW Exception / hang). Stopping all remaining passes; see {facts['dir']}/run.log"
            )
            raise SystemExit(1)
        return facts

    # ---- 1. which kernels does the command launch --------------------------------------------
    _log(f"1/4 discovering kernels: {' '.join(run_cmd)}")
    facts = one("discover", "discover", ["--kernel-trace", "-f", "csv", "json"])
    dispatches = counters.kernel_trace(Path(facts["dir"]) / "out" / "out_kernel_trace.csv")
    if facts["status"] != "pass" or not dispatches:
        sys.stderr.write("\n".join(pipeline.script_output(Path(facts["dir"]), 30)) + "\n")
        print(
            f"kperf: the command failed or launched no kernel ({facts['status']}); see {facts['dir']}/run.log",
            file=sys.stderr,
        )
        return 1
    kernels, include = pipeline.select_kernels(dispatches, args.kernel)
    if not kernels:
        names = sorted({d["kernel"] for d in dispatches})
        print(
            f"kperf: --kernel {args.kernel!r} matched no kernel. Kernels launched by this command:\n  "
            + "\n  ".join(names),
            file=sys.stderr,
        )
        return 2
    launches = Counter(d["kernel"] for d in dispatches)
    iters = pipeline.iteration_range(args.iters, trace["max_dispatches"])
    info.update(
        kernels=kernels,
        kernel_filter=include,
        iters=list(iters),
        all_dispatches=[{"kernel": k, "launches": n} for k, n in launches.items()],
    )
    _log(
        f"    {len(dispatches)} dispatches, {len(launches)} kernels; tracing: "
        + ", ".join(f"{k} (launched {launches[k]} times)" for k in kernels)
        + f"; launches {iters[0]}–{iters[1]} of each kernel"
    )
    skipped = [k for k in launches if k not in kernels]
    if skipped and not args.kernel:
        _log(
            f"    not tracing the framework's own {len(skipped)} kernels (torch / rocclr / Tensile etc.; use --kernel REGEX to trace them)"
        )

    # ---- 2. the thread trace ------------------------------------------------------------------
    streams = counters.stream_sets(cat, stream_choice)
    cu, why = (trace["cu"], "user-specified") if trace["cu"] != "auto" else auto_cu(cfg, picker.for_pass(), ses)
    for attempt in (1, 2):
        _log(
            f"2/4 thread trace: {tracecfg.where_text(trace, cu)} ({why})"
            + (f", counter stream of {len(streams[0])} / every {trace['period'] * 80} clocks" if streams else "")
        )
        facts = one(
            "att",
            "att",
            pipeline.with_filter(pipeline.att_args(cfg, trace, cu, streams[0] if streams else []), include, iters),
            streams[0] if streams else None,
        )
        out = Path(facts["dir"]) / "out"
        uis = pipeline.ui_dirs(out)
        seen: dict[int, set[int]] = {}
        traced: Counter = Counter()
        for ui in uis.values():
            for se, cus in pipeline.occupancy_cus(ui).items():
                seen.setdefault(se, set()).update(cus)
            traced.update(pipeline.traced_waves(ui))
        hardware.learn_cus(cfg, picker.gpu, seen)
        info["target_cu"], info["cu_reason"] = cu, why
        info["output"] = pipeline.script_output(Path(facts["dir"]))
        if facts["status"] != "pass" or not uis:
            sys.stderr.write("\n".join(pipeline.script_output(Path(facts["dir"]), 30)) + "\n")
            print(
                f"kperf: thread trace failed ({facts['status']}, {len(uis)} dispatches decoded); see {facts['dir']}/run.log",
                file=sys.stderr,
            )
            save()
            return 1
        if sum(traced.values()) or trace["cu"] != "auto" or attempt == 2:
            break
        # nothing ran on the guessed CU: the occupancy records say which CUs these SEs have
        sets = [seen[s] for s in ses if seen.get(s)]
        if not sets:
            break
        common = set.intersection(*sets)
        cu, why = (
            min(common) if common else min(sets[0])
        ), f"no wave on CU {cu}; using one seen in the occupancy records"
        info["passes"] = [p for p in info["passes"] if p["name"] != "att"]
    n_waves = sum(traced.values())
    pipeline.slim_att(Path(facts["dir"]) / "out")
    _log(
        f"    traced {len(uis)} dispatches, {n_waves} waves ("
        + ", ".join(f"SE{se}: {n}" for se, n in sorted(traced.items()))
        + ")"
    )
    empty = [s for s in ses if not traced.get(s)]
    if empty and n_waves:
        _log(
            f"    no wave on CU {cu} of SE {','.join(map(str, empty))} (that SE has no CU with this ID, or the kernel's workgroups are too few to reach it)"
        )
    save()

    # ---- 2b. more counter streams: one more traced run per eight SQ counters -------------------
    for k, names in enumerate(streams[1:], 1):
        _log(f"    counter stream {k}/{len(streams) - 1}: {', '.join(names)}")
        facts = one(
            f"series{k}",
            "series",
            pipeline.with_filter(pipeline.att_args(cfg, trace, cu, names), include, iters),
            names,
        )
        pipeline.slim_series(Path(facts["dir"]) / "out")
        if facts["status"] != "pass":
            _log(f"    series{k} failed ({facts['status']}); skipping these {len(names)} counters")
        elif not list((Path(facts["dir"]) / "out").glob("ui_output_agent_*_dispatch_*/se*_perfcounter.json")):
            _log(
                f"    series{k}: no data for these counters in the trace (zero throughout, or these events cannot enter the counter stream)"
            )

    # ---- 3. the counter passes ----------------------------------------------------------------
    wanted = cat.select(pmc_choice)
    if wanted:
        _log(
            f"3/4 hardware counters: {len(wanted)} ({pmc_choice}). Scheduling passes with pmc-check (first time takes minutes, then cached)…"
        )
        env_now = dict(os.environ, ROCR_VISIBLE_DEVICES=str(picker.gpu["index"]))
        plan, dropped = counters.checked_plan(cfg, cat, wanted, env_now, _log)
        info["pmc_dropped"] = dropped
        _log(f"    {len(plan)} passes, each runs the command once in full")
        for k, names in enumerate(plan):
            facts = one(f"pmc{k}", "pmc", pipeline.with_filter(pipeline.pmc_args(names), include, iters), names)
            got = len({r["name"] for r in counters.read_csv(Path(facts["dir"]) / "out" / "out_counter_collection.csv")})
            counters.save_instances(Path(facts["dir"]))
            _log(
                f"    pmc{k}: {facts['status']}, {got}/{len(names)} counters have values ({facts['wall_s']} s, GPU {facts['gpu']})"
            )
    else:
        _log("3/4 hardware counters: not collected (--pmc none / --quick)")
    save()

    # ---- 4. report ----------------------------------------------------------------------------
    _log("4/4 generating report")
    out = build_report(cfg, run_dir)
    _log(f"report: {out} ({out.stat().st_size / 2**20:.1f} MB)")
    print((run_dir / "summary.txt").read_text(), flush=True)
    bad = [p for p in info["passes"] if p["status"] != "pass"]
    return 1 if bad else 0


def cmd_report(args) -> int:
    cfg = config.load()
    out = build_report(cfg, Path(args.run_dir).resolve())
    _log(f"report: {out} ({out.stat().st_size / 2**20:.1f} MB)")
    return 0


def cmd_att_ui(args) -> int:
    cfg = config.load()
    run_dir = Path(args.run_dir).resolve()
    uis = pipeline.ui_dirs(run_dir / "att" / "out")
    if not uis:
        raise SystemExit(f"kperf: no decoded dispatch in {run_dir}/att/out")
    did = args.dispatch if args.dispatch is not None else sorted(uis)[0]
    if did not in uis:
        raise SystemExit(f"kperf: this run has no dispatch {did} (has {sorted(uis)})")
    out = attui.build(
        uis[did], run_dir / f"att-ui-dispatch-{did}", viewer_dir=cfg.rocm / "libexec" / "rocprofiler" / "att" / "ui"
    )
    tar = attui.pack(out)
    _log(f"official ATT viewer: {out}")
    _log(f"packed, ready to copy to a local machine: {tar} ({tar.stat().st_size / 2**20:.1f} MB)")
    _log(
        f"view locally: tar xf {tar.name} && cd {out.name} && python3 httpserver.py 8000 → http://127.0.0.1:8000/index.html"
    )
    return 0


def cmd_summary(args) -> int:
    run_dir = Path(args.run_dir).resolve()
    model = json.loads((run_dir / "model.json").read_text())
    print(summary.render(model, run_dir))
    return 0


def cmd_hw(args) -> int:
    cfg = config.load()
    found = hardware.gpus()
    if not found:
        print("kperf: no GPU found (/sys/class/kfd/kfd/topology)", file=sys.stderr)
        return 2
    print(f"this machine has {len(found)} GPUs (index = ROCR_VISIBLE_DEVICES):")
    for g in found:
        load = hardware.load_of(g)
        print(
            f"  {g['index']}: {g['name']} ({g['arch']})  PCI {g['bdf']}  {hardware.load_text(load)}  {'idle' if hardware.is_idle(load) else 'busy'}"
        )
    gpu = found[0]
    known = {g["index"]: hardware.known_cus(cfg, g) for g in found}
    known = {k: v for k, v in known.items() if v}
    print()
    print(hardware.describe(gpu))
    if known:
        print("  CU IDs active on each SE (learned from the occupancy records of traces; differs per GPU):")
        for index in sorted(known):
            by_ids: dict[tuple, list[int]] = {}
            for se in sorted(known[index]):
                by_ids.setdefault(tuple(known[index][se]), []).append(se)
            print(
                f"    GPU {index}: "
                + "；".join(
                    f"SE {','.join(map(str, ses))} → CU {','.join(map(str, ids))}" for ids, ses in by_ids.items()
                )
            )
    else:
        print("  CU IDs active on each SE not known yet (recorded once a trace has run; differs per GPU)")
    conf = tracecfg.read(args.config)
    n_stream = None
    try:
        n_stream = len(counters.stream_sets(counters.Catalog(cfg, gpu["arch"]), "all")) - 1
    except Exception:  # noqa: BLE001  # nosec B110  only a number for a comment in kperf.toml
        pass
    path = tracecfg.write(conf, gpu, known, args.config, n_stream)
    problems = tracecfg.validate(conf["trace"], gpu["levels"], len(found))
    print(
        f"\ncurrent configuration ({path}): {tracecfg.where_text(conf['trace'])}; counters pmc = {conf['counters']['pmc']}, stream = {conf['counters']['stream']}"
    )
    for p in problems:
        print(f"  ✗ {p}")
    return 1 if problems else 0


def cmd_counters(args) -> int:
    cfg = config.load()
    found = hardware.gpus()
    arch = args.arch or (found[0]["arch"] if found else "gfx942")
    cat = counters.Catalog(cfg, arch)
    q = (args.filter or "").lower()
    by_block: dict[str, list[str]] = {}
    for n in cat.basic:
        by_block.setdefault(cat.block(n), []).append(n)
    shown = 0
    for block in sorted(by_block):
        names = [
            n
            for n in sorted(by_block[block], key=lambda n: cat.basic[n]["event"])
            if not q or q in n.lower() or q in cat.basic[n]["desc"].lower()
        ]
        if not names:
            continue
        print(
            f"\n== {counters.BLOCK_TITLES.get(block, block)} ({len(names)}, at most {counters.BLOCK_LIMITS.get(cat.basic[names[0]]['block'], 2)} per pass)"
        )
        for n in names:
            print(f"  {n:38s} {cat.basic[n]['desc'][:150]}")
            shown += 1
    names = [
        n
        for n in sorted(cat.derived)
        if not cat.is_trivial(n) and (not q or q in n.lower() or q in cat.derived[n]["desc"].lower())
    ]
    if names:
        print(
            f"\n== rocprofv3 derived metrics ({len(names)}; {sum(1 for n in cat.derived if cat.is_trivial(n))} more that only sum / max over instances not listed)"
        )
        for n in names:
            print(f"  {n:38s} = {cat.derived[n]['expr']}")
            if cat.derived[n]["desc"]:
                print(f"  {'':38s}   {cat.derived[n]['desc'][:150]}")
            shown += 1
    if not q:
        print(
            f"\n{arch}: {len(cat.basic)} base counters, {len(cat.derived)} derived metrics. "
            f"Collecting all (pmc = \"all\") takes {len(counters.plan(cat, cat.select('all')))} passes, "
            f"\"core\" takes {len(counters.plan(cat, cat.select('core')))}. "
            f"Can enter the trace counter stream (SQ block): {len(cat.stream_capable())}."
        )
    elif not shown:
        print(f"no counters with {args.filter!r} in the name or description")
    return 0


def cmd_doctor(_args) -> int:
    cfg = config.load()
    for field in ("rocm", "decoder_dir", "runs", "setup"):
        print(f"{field:14s} {getattr(cfg, field)}")
    for k, v in _versions(cfg).items():
        print(f"{k:14s} {v}")
    found = hardware.gpus()
    print(f"{'GPU':14s} {len(found)}" + (f", {found[0]['name']} ({found[0]['arch']})" if found else ""))
    problems = cfg.check()
    print("\n".join("PROBLEM: " + p for p in problems) if problems else "ok")
    return 1 if problems else 0


def cmd_web(args) -> int:
    """The web server lives in web/ (serve.py + start.sh)."""
    start = config.HARNESS_ROOT / "web" / "start.sh"
    if not start.is_file():
        print(f"kperf web: {start} is missing", file=sys.stderr)
        return 2
    actions = ["stop", "start"] if args.action == "restart" else [args.action]
    rc = 0
    for action in actions:
        rc = subprocess.run(["bash", str(start), action]).returncode  # nosec B603 B607  # runs the bundled web/start.sh
        if action in ("stop", "start"):
            time.sleep(1)
    if args.action in ("start", "restart"):
        rc = subprocess.run(
            ["bash", str(start), "status"]
        ).returncode  # nosec B603 B607  # runs the bundled web/start.sh
    return rc


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="kperf", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser(
        "run",
        help="trace a command's kernels with rocprofv3, collect counters, write report.html",
        description="the command to run goes after --, exactly as you would run it directly. It runs end to end several times: "
        "once to discover kernels, once for the thread trace (a few more with --stream all), and once per counter pass.",
    )
    r.add_argument("--name", help="run name: directory name under runs/ [<script>_<timestamp>]")
    r.add_argument("--out", help="run directory (instead of runs/<name>)")
    r.add_argument(
        "--kernel",
        metavar="REGEX",
        default=None,
        help="trace only kernels whose name matches this regex [default: all except the framework's own, e.g. torch / rocclr / Tensile]",
    )
    r.add_argument(
        "--iters",
        metavar="A-B",
        default=None,
        help="trace launches A through B of each kernel (counting from 1) [1 to kperf.toml's max_dispatches]",
    )
    r.add_argument(
        "--repeat",
        type=int,
        default=1,
        metavar="N",
        help="launch each @flyc.jit kernel N times in a row with the same arguments (to see the cold first launch versus later ones; only for kernels that can be relaunched) [1]",
    )
    r.add_argument("--config", default=None, help="config file [kperf.toml]")
    r.add_argument("--gpu", type=int, default=None, help="which GPU to use (ROCR index) [default: pick an idle one]")
    r.add_argument("--se", default=None, help="which SE to trace: 3, 0,1,2, 0-3, or all [config file value]")
    r.add_argument("--cu", default=None, help="target CU ID, or auto [config file value]")
    r.add_argument(
        "--period", type=int, default=None, help="counter stream sample period, N×80 clocks [config file value]"
    )
    r.add_argument(
        "--buffer-mb", dest="buffer_mb", type=int, default=None, help="trace buffer per SE, MB [config file value]"
    )
    r.add_argument(
        "--pmc", default=None, help="hardware counters: all / core / none / comma-separated names [config file value]"
    )
    r.add_argument(
        "--stream",
        default=None,
        help="counter stream in the trace: default / all / none / comma-separated names [config file value]",
    )
    r.add_argument(
        "--quick",
        action="store_true",
        help="only discover + one thread trace, no counter passes (equivalent to --pmc none --stream default)",
    )
    r.add_argument(
        "--setup",
        default=None,
        help="script to source before running the command (FlyDSL environment) [config file / KPERF_SETUP]",
    )
    r.add_argument(
        "--wait-idle",
        dest="wait_idle",
        type=_duration,
        default=0.0,
        metavar="SEC",
        help="before each pass, wait at most this long for an idle GPU (this machine is shared) [0: do not wait, only warn]",
    )
    r.add_argument("--timeout", type=_duration, default=_duration("30m"), help="time limit per pass [30m]")
    r.add_argument(
        "--no-debug-info",
        action="store_true",
        help="do not set FLYDSL_DEBUG_ENABLE_DEBUG_INFO=1 (the report then has no source lines)",
    )
    r.add_argument("cmd", nargs=argparse.REMAINDER, metavar="-- CMD ...")
    r.set_defaults(fn=cmd_run)

    g = sub.add_parser("report", help="rebuild report.html from an existing run directory")
    g.add_argument("run_dir")
    g.set_defaults(fn=cmd_report)

    a = sub.add_parser("att-ui", help="package this run's decoded trace for the ATT viewer that ships with ROCm")
    a.add_argument("run_dir")
    a.add_argument("--dispatch", type=int, default=None, help="which dispatch [the smallest one]")
    a.set_defaults(fn=cmd_att_ui)

    s = sub.add_parser("summary", help="print the timing summary of a run (kperf run prints the same when it ends)")
    s.add_argument("run_dir")
    s.set_defaults(fn=cmd_summary)

    h = sub.add_parser("hw", help="show the GPUs and their hierarchy (XCC/SE/CU/SIMD) and (re)write kperf.toml")
    h.add_argument("--config", default=None, help="config file [kperf.toml]")
    h.set_defaults(fn=cmd_hw)

    c = sub.add_parser("counters", help="list the performance counters of this architecture")
    c.add_argument(
        "filter", nargs="?", default=None, help="list only counters whose name or description contains this word"
    )
    c.add_argument("--arch", default=None, help="architecture [this machine's]")
    c.set_defaults(fn=cmd_counters)

    d = sub.add_parser("doctor", help="print and check the paths kperf relies on")
    d.set_defaults(fn=cmd_doctor)

    w = sub.add_parser("web", help="start / stop / show the read-only web server that serves this directory")
    w.add_argument("action", nargs="?", default="status", choices=["start", "stop", "restart", "status"])
    w.set_defaults(fn=cmd_web)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
