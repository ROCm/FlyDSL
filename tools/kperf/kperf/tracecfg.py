"""kperf.toml: where the thread trace is taken and which counters are collected.

`kperf hw` rewrites the file (the [hardware] table from the machine, the other tables from what
the user had). `kperf run` reads it; command-line options win.
"""

from __future__ import annotations

from pathlib import Path

import tomllib

from .config import HARNESS_ROOT

DEFAULT_PATH = HARNESS_ROOT / "kperf.toml"
DEFAULT_TRACE = {
    "gpu": "auto",
    "se": 0,
    "cu": "auto",
    "simd_mask": 0xF,
    "buffer_mb": 96,
    "period": 2,
    "max_dispatches": 4,
}
DEFAULT_COUNTERS = {"pmc": "all", "stream": "default"}
DEFAULT_RUN = {"setup": ""}


def read(path: Path | None = None) -> dict:
    """{"trace": {...}, "counters": {...}, "run": {...}} with defaults filled in."""
    path = Path(path) if path else DEFAULT_PATH
    out = {"trace": dict(DEFAULT_TRACE), "counters": dict(DEFAULT_COUNTERS), "run": dict(DEFAULT_RUN)}
    if path.is_file():
        try:
            doc = tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            raise SystemExit(f"kperf: {path} is not valid TOML: {exc}") from exc
        for table, defaults in (("trace", DEFAULT_TRACE), ("counters", DEFAULT_COUNTERS), ("run", DEFAULT_RUN)):
            unknown = set(doc.get(table, {})) - set(defaults)
            if unknown:
                raise SystemExit(f"kperf: {path} has unknown keys in [{table}]: {', '.join(sorted(unknown))}")
            out[table].update(doc.get(table, {}))
    return out


def parse_se(text: str):
    """--se 3 / --se 0,1,2 / --se all / --se 0-3"""
    text = text.strip()
    if text == "all":
        return "all"
    out = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        lo, _, hi = part.partition("-")
        try:
            out += list(range(int(lo), int(hi or lo) + 1))
        except ValueError as exc:
            raise SystemExit(f"kperf: --se {text!r}: use 3, 0,1,2, 0-3, or all") from exc
    return out[0] if len(out) == 1 else sorted(set(out))


def validate(trace: dict, levels: dict, n_gpus: int) -> list[str]:
    """Problems with a trace selection on this hardware (empty = fine)."""
    errs = []
    gpu = trace.get("gpu")
    if gpu != "auto" and not (isinstance(gpu, int) and not isinstance(gpu, bool) and 0 <= gpu < n_gpus):
        errs.append(f'gpu = {gpu!r}: use "auto" or 0..{n_gpus - 1}')
    se = trace.get("se")
    n_se = levels.get("se") or 1
    ses = [] if se == "all" else ([se] if isinstance(se, int) and not isinstance(se, bool) else se)
    if se != "all" and (
        not isinstance(ses, list)
        or not ses
        or any(isinstance(s, bool) or not isinstance(s, int) or not 0 <= s < n_se for s in ses)
    ):
        errs.append(f'se = {se!r}: use an integer in 0..{n_se - 1}, a list of integers, or "all"')
    cu = trace.get("cu")
    slots = levels.get("cu_slots_per_se") or 16
    if cu != "auto" and not (isinstance(cu, int) and not isinstance(cu, bool) and 0 <= cu < slots):
        errs.append(
            f'cu = {cu!r}: use "auto" or 0..{slots - 1} (each SE has only {levels.get("cu_per_se")} of them active, with IDs differing across SEs; see ./kperf.sh hw)'
        )
    mask = trace.get("simd_mask")
    full = (1 << (levels.get("simd_per_cu") or 4)) - 1
    if isinstance(mask, bool) or not isinstance(mask, int) or not 1 <= mask <= full:
        errs.append(f"simd_mask = {mask!r}: use a bitmask in 1..{hex(full)} (bit n = SIMD n)")
    for key, lo, hi, what in (
        ("buffer_mb", 8, 2048, "trace buffer per SE, MB"),
        ("period", 1, 32, "counter stream sample period, N×80 clocks"),
        ("max_dispatches", 1, 1000, "trace at most the first N launches of each kernel"),
    ):
        v = trace.get(key)
        if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
            errs.append(f"{key} = {v!r}: use an integer in {lo}..{hi} ({what})")
    return errs


def where_text(trace: dict, cu=None) -> str:
    se = trace["se"]
    se_txt = "所有 SE" if se == "all" else ("SE " + ",".join(map(str, se)) if isinstance(se, list) else f"SE{se}")
    cu = trace["cu"] if cu is None else cu
    return f"{se_txt} · 目标 CU {'自动' if cu == 'auto' else cu} · SIMD 掩码 {hex(trace['simd_mask'])}"


def render(cfg: dict, gpu: dict | None, cus: dict | None, n_stream_runs: int | None = None) -> str:
    """cus: {GPU index: {se: [cu ids]}} - what earlier traces showed, per GPU (it differs between chips)."""
    t, c, r = cfg["trace"], cfg["counters"], cfg["run"]
    q = lambda v: f'"{v}"' if isinstance(v, str) else str(v)  # noqa: E731
    lv = (gpu or {}).get("levels") or {}
    n_se = lv.get("se") or 16
    lines = [
        "# kperf configuration: which GPU and hardware location to thread trace, and which performance counters to collect.",
        "#",
        "# ./kperf.sh hw regenerates this file: [hardware] is replaced with this machine's, the rest keeps your values",
        "# (comments you add yourself are not preserved). Command-line options win over this file.",
        "",
        "# ---- edit below ------------------------------------------------------------------------",
        "# hierarchy: GPU → XCC → SE → CU → SIMD → wave slot. Thread trace records every instruction of one",
        "# target CU per selected SE (all its 4 SIMDs at once); the other CUs of that SE only record wave start/end.",
        "[trace]",
        f'gpu = {q(t["gpu"]):<10}# "auto" picks an idle GPU each run (this machine is shared); or give an index',
        f'se = {q(t["se"]):<11}# which SE (0..{n_se - 1}). Can also be a list [0, 1, 2, 3] or "all": one view per SE,',
        "                  # click to switch in the report's placement map. More SEs = larger trace (~5 MB raw trace and a few MB report data per SE).",
        f'cu = {q(t["cu"]):<11}# target CU. "auto" = the lowest ID active on every selected SE; or give an ID.',
        "                  # active CU IDs differ across SEs (see [hardware] below); picking a CU an SE does not have means no trace for that SE.",
        f"simd_mask = {hex(t['simd_mask']):<4}# which SIMDs of the target CU (bitmask, 0xF = all 4)",
        f"buffer_mb = {t['buffer_mb']:<4}# trace buffer per SE (MB). Increase when a long kernel's trace gets truncated",
        f"period = {t['period']:<7}# sample period of the counter stream in the trace: N × 80 clocks (1..32). 2 = one point every 160 clocks",
        f"max_dispatches = {t['max_dispatches']}# trace only the first N launches of each kernel (--iters A-B picks another range)",
        "",
        "[counters]",
        f'pmc = {q(c["pmc"]):<10}# hardware counters (per-dispatch totals, whole GPU):',
        '                  #   "all"   all base counters of this architecture + rocprofv3 derived metrics (gfx942: ~300, 15 passes)',
        '                  #   "core"  instruction mix, active / wait cycles, LDS, MFMA, cache hits, memory interface (~8 passes)',
        '                  #   "none"  collect nothing; or comma-separated counter names',
        "                  # each pass runs the command once in full.",
        f'stream = {q(c["stream"]):<7}# counter time series embedded in the trace (one value per CU per sample period; SQ block events only, 8 at a time):',
        '                  #   "default" the 8 of rocprofv3 --att-activity, collected with the timeline trace, no extra runs',
        '                  #   "all"     all SQ events: one more trace run per 8'
        + (f" (this architecture: {n_stream_runs} more runs)" if n_stream_runs else "")
        + "; those runs' series are aligned to the timeline by first wave start",
        '                  #   "none"    collect nothing; or comma-separated counter names',
        "",
        "[run]",
        f'setup = {q(r["setup"])}   # script to source before running the command (e.g. the FlyDSL PYTHONPATH / LD_LIBRARY_PATH); empty = use the current terminal environment',
        "",
        "# ---- hardware info: read from the driver topology by ./kperf.sh hw, do not edit by hand --------------------------------",
        "[hardware]",
    ]
    if gpu:
        lines += [
            f'gpu = "{gpu["name"]}"',
            f'arch = "{gpu["arch"]}"',
            f"xcc = {lv['xcc']}                  # number of XCCs (dies)",
            f"se = {lv['se']}                  # number of SEs (total across all XCCs; SE n is on XCC n÷{lv['se_per_xcc']})",
            f"cu = {lv['cu']}                  # number of active CUs ({lv['cu_per_se']} per SE, out of {lv['cu_slots_per_se']} positions)",
            f"simd_per_cu = {lv['simd_per_cu']}",
            f"wave_slots_per_simd = {lv['wave_slots_per_simd']}",
            f"wave_size = {lv['wave_size']}",
            f"lds_kb = {lv['lds_kb']}              # LDS per CU",
        ]
        if cus:
            lines.append(
                "# CU IDs active on each SE (5 active out of 10 positions per SE; differs per GPU; learned from"
            )
            lines.append("# the occupancy records of traces; GPUs / SEs not listed have not been traced yet):")
            for index in sorted(cus):
                by_ids: dict[tuple, list[int]] = {}
                for se in sorted(cus[index]):
                    by_ids.setdefault(tuple(cus[index][se]), []).append(se)
                lines.append(
                    f"#   GPU {index}: "
                    + "；".join(
                        f"SE {','.join(map(str, ses))} → CU {','.join(map(str, ids))}" for ids, ses in by_ids.items()
                    )
                )
    return "\n".join(lines) + "\n"


def write(
    cfg: dict, gpu: dict | None, cus: dict | None, path: Path | None = None, n_stream_runs: int | None = None
) -> Path:
    path = Path(path) if path else DEFAULT_PATH
    text = render(cfg, gpu, cus, n_stream_runs)
    # [hardware] is information for the reader; read() must accept the file it wrote
    tomllib.loads(text)
    path.write_text(text, encoding="utf-8")
    return path
