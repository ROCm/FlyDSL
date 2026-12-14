"""Hardware formula selection and reusable report calculations.

The viewer only reads computed model fields. Architecture modules supply instruction timing;
new hardware can reuse a profile or define one without editing the HTML or viewer script.
"""

from __future__ import annotations

import importlib
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    matrix_cycles: dict[str, int]
    fp8: bool = False
    f8f6f4: bool = False
    matrix_stream_counter: str = "SQ_VALU_MFMA_BUSY_CYCLES"
    view_metrics: tuple[Callable[[dict], dict | None], ...] = ()


@lru_cache(maxsize=None)
def profile_for(arch: str) -> HardwareProfile:
    if not arch:
        return HardwareProfile(name="unknown", matrix_cycles={}, matrix_stream_counter="")
    if not re.fullmatch(r"gfx[0-9a-f]+", arch):
        raise ValueError(f"invalid GPU architecture: {arch!r}")
    try:
        module = importlib.import_module(f".formula_profiles.{arch}", __package__)
    except ModuleNotFoundError as exc:
        if exc.name != f"{__package__}.formula_profiles.{arch}":
            raise
        # Unknown targets still get measured trace values, with no assumed instruction timing.
        return HardwareProfile(name=arch, matrix_cycles={}, matrix_stream_counter="")
    return module.PROFILE


_FP8 = re.compile(r"^v_s?mfmac?_f32_(16x16x(?:32|64)|32x32x(?:16|32))_(?:bf8|fp8)_(?:bf8|fp8)$")


def matrix_cycles(isa_text: str, arch: str) -> tuple[int, str]:
    """Matrix pipeline clocks and source; zero means no matching hardware rule."""
    mnemonic = isa_text.split(None, 1)[0] if isa_text else ""
    if not mnemonic.startswith(("v_mfma", "v_smfma")):
        return 0, ""
    profile = profile_for(arch)
    if mnemonic in profile.matrix_cycles:
        return profile.matrix_cycles[mnemonic], f"{profile.name} instruction table"
    if profile.fp8:
        match = _FP8.match(mnemonic)
        if match:
            return (16 if match.group(1).startswith("16x16") else 32), f"{profile.name} FP8/BF8 instruction table"
    if profile.f8f6f4 and "f8f6f4" in mnemonic:
        if "16x16x128" not in mnemonic and "32x32x64" not in mnemonic:
            return 0, ""
        base = 16 if "16x16x128" in mnemonic else 32
        fields = dict(re.findall(r"\b(cbsz|blgp):(\d+)", isa_text))
        has_f8 = fields.get("cbsz", "0") == "0" or fields.get("blgp", "0") == "0"
        return (base * 2 if has_f8 else base), f"{profile.name} F8F6F4 instruction table"
    return 0, ""


def wave_counts(grid: list[int], wg: list[int], wave_size: int) -> tuple[int, int, int]:
    """(waves/workgroup, workgroups, waves) from launch geometry."""
    threads = max(1, wg[0] * wg[1] * wg[2])
    per_wg = max(1, (threads + wave_size - 1) // wave_size)
    wgs_total = 1
    for g, w in zip(grid, wg):
        wgs_total *= max(1, (g + max(w, 1) - 1) // max(w, 1))
    return per_wg, wgs_total, wgs_total * per_wg


def view_metrics(view: dict, profile: HardwareProfile) -> list[dict]:
    """Data driven metrics consumed by the generic statistics table in the viewer."""
    metrics = []
    rows = [row for row in view.get("mx", []) if row.get("first") is not None and row.get("last") is not None]
    capacity = sum(max(row["last"] - row["first"], 0) for row in rows)
    if capacity:
        metrics.append(
            {
                "key": "matrix_active_utilization",
                "label": {"zh": "Matrix 管线利用率（活跃窗口）", "en": "Matrix pipeline utilization (active window)"},
                "description": {
                    "zh": "各 SIMD 的 matrix 忙碌 cycles 之和 ÷ 各 SIMD 活跃窗口 cycles 之和",
                    "en": "Sum of busy matrix cycles across SIMDs divided by the sum of their active window cycles",
                },
                "value": 100 * sum(row["busy"] for row in rows) / capacity,
                "unit": "%",
            }
        )
    for calculate in profile.view_metrics:
        item = calculate(view)
        if item is not None:
            metrics.append(item)
    return metrics


def matrix_per_simd(payload: dict, lines: list) -> list[dict]:
    """Per SIMD of one traced CU, from the instruction stream: how many clocks its matrix
    pipeline was busy, when the first / last matrix instruction ran, and the SIMD's wave window.

    "busy" is the same segment the timeline draws as the instruction's pass through the matrix
    pipeline: from the clock it issued successfully to that plus the pipeline length of its
    mnemonic (meta["matrix"], checked against the trace). A SIMD has one matrix pipeline and it
    runs one instruction at a time, so busy <= span.
    """
    tick = payload.get("tick") or 1
    per: dict[int, dict] = {}
    for w in payload["waves"]:
        m = per.setdefault(
            w["simd"], {"simd": w["simd"], "busy": 0, "n": 0, "first": None, "last": None, "wb": w["b"], "we": w["e"]}
        )
        m["wb"] = min(m["wb"], w["b"])
        m["we"] = max(m["we"], w["e"])
        ins, t, li = w["i"], w["b"], 0
        for k in range(0, len(ins), 4):
            t += ins[k] * tick
            li += ins[k + 3]
            if li < 0:
                continue
            x = lines[li][5]
            if not x:
                continue
            dur = ins[k + 1] * tick
            stall = min(ins[k + 2] * tick, dur)
            a = t + stall
            z = a + max(dur - stall, x)
            m["busy"] += z - a
            m["n"] += 1
            if m["first"] is None or a < m["first"]:
                m["first"] = a
            if m["last"] is None or z > m["last"]:
                m["last"] = z
    return [per[k] for k in sorted(per)]


def matrix_per_cu(run: dict, simd_per_cu: int, counter: str) -> dict:
    """Per compute unit of every traced shader engine, from the trace's own counter stream:
    SQ_VALU_MFMA_BUSY_CYCLES, which the hardware counts per CU (over its SIMDs) once per
    sampling period. This is the only matrix measurement that covers the CUs the instruction
    trace does not follow. Its time resolution is the sampling period."""
    out = {"counter": counter, "period": 0, "cus": [], "simd_per_cu": simd_per_cu}
    src = None
    for s in run.get("series") or []:
        if counter in s["names"] and s["src"] == "att":
            src = s
            break
    if src is None:
        return out
    j = src["names"].index(counter)
    bank, col = j >> 2, j & 3
    out["period"] = src["period"]
    where = {(p["se"], p["cu"]): p for p in run.get("placement") or []}
    for c in src["cus"]:
        if c["bank"] != bank:
            continue
        vals = c["v"][col]
        busy = sum(v for v in vals if v)
        if not busy:
            continue
        hits = [k for k, v in enumerate(vals) if v]
        first = c["t0"] + (hits[0] - 1) * src["period"]  # this sample covers the interval before it
        last = c["t0"] + hits[-1] * src["period"]
        p = where.get((c["se"], c["cu"])) or {}
        out["cus"].append(
            {
                "se": c["se"],
                "cu": c["cu"],
                "busy": busy,
                "first": first,
                "last": last,
                "wb": p.get("first"),
                "we": p.get("last"),
                "waves": p.get("waves"),
                "traced": bool(p.get("traced")),
            }
        )
    out["cus"].sort(key=lambda c: (c["se"], c["cu"]))
    return out


def cross_check(cat_count: Counter, mfma: int, traced: int, total_waves: int, pmc: dict) -> list[list]:
    """The trace against the hardware counters: instructions of the traced waves, scaled to all
    waves of the dispatch, next to what the SQ counted. Rows [what, counter, trace per wave,
    scaled, counter value]. They agree when every wave runs the same instructions."""
    if not traced:
        return []
    rows = []
    for label, counter, n in (
        ("VALU（含 MFMA）", "SQ_INSTS_VALU", cat_count[6]),
        ("MFMA", "SQ_INSTS_MFMA", mfma),
        ("LDS", "SQ_INSTS_LDS", cat_count[5]),
        ("VMEM", "SQ_INSTS_VMEM", cat_count[3] + cat_count[4]),
        ("SALU", "SQ_INSTS_SALU", cat_count[2]),
        ("SMEM", "SQ_INSTS_SMEM", cat_count[1]),
        ("Branch", "SQ_INSTS_BRANCH", cat_count[7] + cat_count[8]),
    ):
        v = pmc.get(counter, {}).get("v")
        rows.append([label, counter, n / traced, n / traced * total_waves, v])
    waves = pmc.get("SQ_WAVES", {}).get("v")
    rows.insert(0, ["wave 数", "SQ_WAVES", None, total_waves, waves])
    return rows
