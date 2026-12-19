"""The fixed part of a run: the workload is run several times under rocprofv3, on one GPU.

    discover/   rocprofv3 --kernel-trace: every kernel dispatch of the command (names, grid,
                registers, start / end time). Says which kernels to trace, and gives each
                dispatch's duration without a thread trace or counters attached.
    att/        rocprofv3 --att: the thread trace. One target CU per selected shader engine;
                all four SIMDs of that CU are recorded instruction by instruction, every other
                CU of the SE only as wave start / end (occupancy). The trace also carries a
                stream of up to eight SQ counters, sampled per CU every N*80 clocks.
    series<k>/  (optional) the same again with other SQ counters in the stream. Only the
                counter stream of these runs is kept.
    pmc<k>/     rocprofv3 --pmc: hardware counters summed over each dispatch. A pass holds as
                many counters as the IP blocks have registers (counters.plan).

Every pass is one bash script (<pass>/run.sh) that can be run again by hand; its output is
<pass>/run.log and rocprofv3's files are in <pass>/out. All passes use the same GPU
(ROCR_VISIBLE_DEVICES: rocprofv3 works below HIP, HIP_VISIBLE_DEVICES would not keep it off
the other GPUs) and, for FlyDSL kernels, the same JIT cache directory, so that every pass
runs the same binary, compiled with debug info.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import signal
import subprocess  # nosec B404  # launching rocprofv3 passes is the tool's core job
import time
from pathlib import Path

from . import counters as counters_mod
from . import hardware
from .config import HARNESS_ROOT, Config

# Kernels a framework launches around the user's own: not traced unless asked for by name.
LIB_KERNELS = re.compile(
    r"^(void |__amd_rocclr_|__ockl_|Cijk_|.*\bat::native\b|.*\bthrust::|rocblas|hipblas|miopen|MIOpen)"
)
HANG = re.compile(r"HW Exception|GPU Hang|GPU reset|Device lost", re.I)
_GLOG = re.compile(r"^[EWIF]\d{8} \d\d:\d\d:\d\d\.\d+ ")
_REGEX_META = re.compile(r"([.^$*+?()\[\]{}|\\])")


# ---------------------------------------------------------------------------------------------
# Running one pass
# ---------------------------------------------------------------------------------------------
def _kill_group(pgid: int, grace: float = 5) -> None:
    def alive() -> bool:
        try:
            os.killpg(pgid, 0)
            return True
        except OSError:
            return False

    if not alive():
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except OSError:
        return
    deadline = time.monotonic() + grace
    while alive() and time.monotonic() < deadline:
        time.sleep(0.5)
    if alive():
        try:
            os.killpg(pgid, signal.SIGKILL)
        except OSError:
            pass


def base_env(cfg: Config, run_dir: Path, gpu: dict, debug_info: bool) -> dict[str, str]:
    """What every pass exports on top of the caller's environment (and the setup script)."""
    env = {
        "ROCR_VISIBLE_DEVICES": str(gpu["index"]),
        # one JIT cache for the whole run: the first pass compiles, the others load the same binary
        "FLYDSL_RUNTIME_CACHE_DIR": str(run_dir / "jit-cache"),
        "FLYDSL_RUNTIME_ENABLE_CACHE": "1",
        "KPERF_RUN_DIR": str(run_dir),
    }
    if debug_info:
        env["FLYDSL_DEBUG_ENABLE_DEBUG_INFO"] = "1"  # source file:line for every instruction
    return env


def run_pass(
    cfg: Config,
    run_dir: Path,
    name: str,
    kind: str,
    rocprof_args: list[str],
    cmd: list[str],
    env: dict[str, str],
    cwd: Path,
    gpu: dict,
    timeout_s: float,
) -> dict:
    """One run of `cmd` under rocprofv3 with `rocprof_args`. Returns the pass's facts."""
    d = run_dir / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    env = dict(env)
    if kind == "att":
        env["KPERF_KTRACE_DIR"] = str(d / "ktrace")
    script = d / "run.sh"
    lines = [
        "#!/usr/bin/env bash",
        f"# kperf pass {name} ({kind}). Run it again by hand with:  bash {script}",
        "set -o pipefail",
    ]
    if cfg.setup:
        lines.append(f"source {shlex.quote(cfg.setup)} || exit 97")
    lines += [f"export {k}={shlex.quote(v)}" for k, v in env.items()]
    # after the setup script (it may set PYTHONPATH itself): for `python -m kperf.repeat_runner`
    lines.append(f'export PYTHONPATH="${{PYTHONPATH:+$PYTHONPATH:}}{HARNESS_ROOT}"')
    lines.append(f"export ROCPROF_TMPDIR={shlex.quote(str(d))}")
    lines.append(f"cd {shlex.quote(str(cwd))} || exit 98")
    lines.append(
        "exec "
        + " ".join(
            shlex.quote(a) for a in [str(cfg.rocprofv3), *rocprof_args, "-d", str(d / "out"), "-o", "out", "--", *cmd]
        )
    )
    script.write_text("\n".join(lines) + "\n")
    script.chmod(0o755)
    before = hardware.load_of(gpu)
    t0 = time.monotonic()
    timed_out = False
    with open(d / "run.log", "wb") as log:
        proc = subprocess.Popen(
            ["bash", str(script)],
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,  # nosec B603 B607  # runs the run.sh written by kperf itself
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out, rc = True, -1
        except BaseException:
            _kill_group(proc.pid)
            raise
        _kill_group(proc.pid, grace=5 if not timed_out else 20)
        if timed_out:
            proc.wait()
    wall = round(time.monotonic() - t0, 1)
    after = hardware.load_of(gpu)
    text = (d / "run.log").read_text(errors="replace")
    status = "pass"
    if timed_out:
        status = "timeout"
    elif HANG.search(text):
        status = "gpu_exception"
    elif rc != 0:
        status = f"rc{rc}"
    return {
        "name": name,
        "kind": kind,
        "dir": str(d),
        "status": status,
        "rc": rc,
        "wall_s": wall,
        "gpu_before": before,
        "gpu_after": after,
        "args": rocprof_args,
    }


def script_output(pass_dir: Path, limit: int = 40) -> list[str]:
    """What the profiled command itself printed (rocprofv3's own log lines left out)."""
    try:
        lines = (pass_dir / "run.log").read_text(errors="replace").splitlines()
    except OSError:
        return []
    own = [ln for ln in lines if ln.strip() and not _GLOG.match(ln) and not ln.lstrip().startswith("@ ")]
    return own[-limit:]


# ---------------------------------------------------------------------------------------------
# Which kernels, which launches
# ---------------------------------------------------------------------------------------------
def regex_escape(name: str) -> str:
    return _REGEX_META.sub(r"\\\1", name)


def select_kernels(dispatches: list[dict], pattern: str | None) -> tuple[list[str], str]:
    """(kernel names to trace, the --kernel-include-regex for rocprofv3).

    With a pattern: every kernel whose name it matches. Without: every kernel that is not one
    of a framework's own (torch elementwise / fill / copy kernels, Tensile GEMMs, ...); if that
    leaves nothing, all of them."""
    names = list(dict.fromkeys(d["kernel"] for d in dispatches))
    if pattern:
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            raise SystemExit(f"kperf: --kernel {pattern!r} is not a valid regex: {exc}") from exc
        chosen = [n for n in names if rx.search(n)]
        return chosen, pattern
    chosen = [n for n in names if not LIB_KERNELS.search(n)] or names
    return chosen, "^(" + "|".join(regex_escape(n) for n in chosen) + ")$"


def iteration_range(text: str | None, max_dispatches: int) -> tuple[int, int]:
    """'2-4' -> (2, 4), '3' -> (3, 3); None -> (1, max_dispatches). Launches count from 1."""
    if not text:
        return 1, max(1, max_dispatches)
    m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+))?\s*", text)
    if not m or int(m.group(1)) < 1 or (m.group(2) and int(m.group(2)) < int(m.group(1))):
        raise SystemExit(f"kperf: --iters {text!r}: must be N or A-B (which launch, counting from 1)")
    return int(m.group(1)), int(m.group(2) or m.group(1))


def _filter_args(include: str, iters: tuple[int, int]) -> list[str]:
    return ["--kernel-include-regex", include, "--kernel-iteration-range", f"[{iters[0]}-{iters[1]}]"]


def wrap_repeat(cmd: list[str], repeat: int) -> list[str]:
    """python script.py args -> python -m kperf.repeat_runner N script.py args"""
    if repeat <= 1:
        return cmd
    if len(cmd) < 2 or not Path(cmd[0]).name.startswith("python"):
        raise SystemExit("kperf: --repeat needs a command of the form python script.py [args]")
    return [cmd[0], "-m", "kperf.repeat_runner", str(repeat), *cmd[1:]]


# ---------------------------------------------------------------------------------------------
# The passes
# ---------------------------------------------------------------------------------------------
def discover(cfg, run_dir, cmd, env, cwd, gpu, timeout_s) -> dict:
    facts = run_pass(
        cfg, run_dir, "discover", "discover", ["--kernel-trace", "-f", "csv", "json"], cmd, env, cwd, gpu, timeout_s
    )
    facts["dispatches"] = counters_mod.kernel_trace(Path(facts["dir"]) / "out" / "out_kernel_trace.csv")
    if facts["status"] == "pass" and not facts["dispatches"]:
        facts["status"] = "no_dispatch"
    return facts


def att_args(cfg: Config, trace: dict, cu: int, stream: list[str]) -> list[str]:
    args = [
        "--att",
        "--att-library-path",
        str(cfg.decoder_dir),
        "--att-target-cu",
        str(cu),
        "--att-shader-engine-mask",
        hex(se_mask(trace["se"], trace["_se_total"])),
        "--att-simd-select",
        hex(trace["simd_mask"]),
        "--att-buffer-size",
        hex(int(trace["buffer_mb"]) << 20),
    ]
    if stream:
        args += ["--att-perfcounters", " ".join(stream), "--att-perfcounter-ctrl", str(trace["period"])]
    return args + ["--kernel-trace", "-f", "csv", "json"]


def se_list(se, se_total: int) -> list[int]:
    if se == "all":
        return list(range(se_total))
    if isinstance(se, int):
        return [se]
    return sorted(set(se))


def se_mask(se, se_total: int) -> int:
    mask = 0
    for s in se_list(se, se_total):
        mask |= 1 << s
    return mask


def ui_dirs(out: Path) -> dict[int, Path]:
    """{dispatch id: its decoded directory} of an ATT pass."""
    found = {}
    for p in out.glob("ui_output_agent_*_dispatch_*"):
        m = re.search(r"_dispatch_(\d+)$", p.name)
        if m and p.is_dir():
            found[int(m.group(1))] = p
    return dict(sorted(found.items()))


def occupancy_cus(ui: Path) -> dict[int, set[int]]:
    """{se: CU ids that had a wave} from a decoded dispatch's occupancy records."""
    out: dict[int, set[int]] = {}
    try:
        occ = json.loads((ui / "occupancy.json").read_text())
    except (OSError, ValueError):
        return out
    for se, rows in occ.items():
        if se.isdigit():
            for row in rows:
                out.setdefault(int(se), set()).add(row[1])
    return out


def traced_waves(ui: Path) -> dict[int, int]:
    """{se: number of traced waves} of a decoded dispatch."""
    try:
        names = json.loads((ui / "filenames.json").read_text())
    except (OSError, ValueError):
        return {}
    return {
        int(se): sum(len(by_n) for by_slot in by_simd.values() for by_n in by_slot.values())
        for se, by_simd in (names.get("wave_filenames") or {}).items()
    }


def slim_att(out: Path) -> int:
    """rocprofv3 saves every code object the process loaded (torch's alone are tens of MB).
    Keep the ones the decoded kernels are in; returns the bytes freed."""
    used = set()
    for ui in out.glob("ui_output_agent_*_dispatch_*"):
        try:
            rows = json.loads((ui / "code.json").read_text()).get("code") or []
        except (OSError, ValueError):
            return 0  # cannot tell what is needed: keep everything
        used.update(r[4] for r in rows)
    freed = 0
    for p in out.glob("*_code_object_id_*.out"):
        m = re.search(r"_code_object_id_(\d+)\.out$", p.name)
        if m and int(m.group(1)) not in used:
            freed += p.stat().st_size
            p.unlink(missing_ok=True)
    return freed


def slim_series(out: Path) -> None:
    """A series pass is kept only for its counter stream: drop the instruction trace, the raw
    trace and the saved code objects (tens of MB a run)."""
    for p in (
        list(out.glob("*.att")) + list(out.glob("*_code_object_id_*.out")) + list(out.glob("stats_ui_output_*.csv"))
    ):
        p.unlink(missing_ok=True)
    for ui in out.glob("ui_output_agent_*_dispatch_*"):
        for p in ui.iterdir():
            if (
                re.match(r"se\d+_sm\d+_sl\d+_wv\d+\.json$", p.name)
                or p.name.startswith(("wstates", "source_"))
                or p.name in ("code.json", "snapshots.json")
            ):
                p.unlink(missing_ok=True)


def pmc_args(names: list[str]) -> list[str]:
    return ["--pmc", *names, "--kernel-trace", "-f", "csv", "json"]


def with_filter(args: list[str], include: str, iters: tuple[int, int]) -> list[str]:
    return args + _filter_args(include, iters)
