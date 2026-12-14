"""The run's summary as text: per traced dispatch its time (as rocprofv3 measured it), the
shader clock, where the waves ran, and the headline counters. Printed at the end of `kperf run`
and kept as runs/<name>/summary.txt."""

from __future__ import annotations

from pathlib import Path


def _us(ns) -> str:
    return "-" if ns is None else f"{ns / 1000:,.1f} µs"


def _n(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float) and v != int(v):
        return f"{v:,.3f}"
    return f"{int(v):,}"


def render(model: dict, run_dir: Path) -> str:
    meta = model["meta"]
    gpu = meta.get("gpu") or {}
    out = [
        f"kperf · {run_dir.name} · {gpu.get('name', '')} ({gpu.get('arch', '')}) · GPU {','.join(map(str, meta.get('gpus_used') or []))}",
        "Timings follow rocprofv3: dispatch time is the End−Start of its kernel trace; cycles are the thread trace's shader clock.",
    ]
    for r in model["runs"]:
        out.append("")
        out.append(f"── {r['kernel']}  launch #{r['iter']} (dispatch {r['dispatch']})" + "─" * 24)
        pmc_ns = r.get("ns_pmc") or []
        out.append(
            f"  dispatch time   nothing attached {_us(r.get('ns_plain'))}   with thread trace {_us(r.get('ns'))}"
            + (f"   in counter passes {_us(pmc_ns[0])} – {_us(pmc_ns[-1])}" if pmc_ns else "")
        )
        if r.get("freq"):
            out.append(
                f"  shader clock    {r['freq'] / 1e6:,.1f} MHz (1 cycle = {1e9 / r['freq']:.4f} ns), derived from the trace's two (shader clock, wall clock) sample points"
            )
        span = (r["last_wave_end"] - r["first_wave"]) if r.get("first_wave") is not None else None
        out.append(
            f"  trace timeline  0 = trace start; first wave starts @ {_n(r.get('first_wave'))}, last wave ends @ {_n(r.get('last_wave_end'))}"
            + (
                f" ({_n(span)} cycles" + (f" = {span * 1e3 / r['freq'] * 1e3:,.1f} µs)" if r.get("freq") else ")")
                if span is not None
                else ""
            )
        )
        g, w = r.get("grid") or [1, 1, 1], r.get("wg") or [1, 1, 1]
        out.append(
            f"  size            grid {g[0]}×{g[1]}×{g[2]} threads, workgroup {w[0]}×{w[1]}×{w[2]} → {_n(r.get('wgs_total'))} workgroups × "
            f"{r.get('per_wg')} waves = {_n(r.get('waves_total'))} waves; VGPR {r.get('vgpr')} + AccVGPR {r.get('accum_vgpr')}, SGPR {r.get('sgpr')}, "
            f"LDS {_n(r.get('lds'))} B"
        )
        for v in r["views"]:
            out.append(f"  traced          {v['where']}: {v['nwaves']} waves ({v['wgs']} workgroups)")
        if not r["views"]:
            out.append("  traced          no waves on the target CU")
        pmc = r.get("pmc") or {}
        head = [
            (n, pmc[n]["v"])
            for n in ("MfmaUtil", "OccupancyPercent", "VALUBusy", "LdsUtil", "LdsBankConflict", "GPU_UTIL")
            if n in pmc
        ]
        if head:
            out.append("  rocprofv3 derived " + "   ".join(f"{n} {v:,.2f}" for n, v in head))
        cross = [row for row in (r.get("cross") or []) if row[4] is not None]
        if cross:
            out.append("  trace ↔ counters  (avg instructions per traced wave × total wave count, vs SQ counters)")
            for label, counter, per_wave, scaled, value in cross:
                diff = "" if not value else f"{(scaled - value) / value * 100:+.2f}%"
                out.append(
                    f"    {label:<14}{'' if per_wave is None else f'{per_wave:>10,.1f} /wave':>18}  → {scaled:>14,.0f}   {counter} = {value:>14,.0f}   {diff}"
                )
    if model.get("notes"):
        out.append("")
        out.append("Notes:")
        out += [f"  · {n}" for n in model["notes"]]
    out.append("")
    out.append(f"Report: {run_dir / 'report.html'}")
    return "\n".join(out)
