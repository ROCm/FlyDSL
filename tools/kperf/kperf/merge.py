"""Turn the rocprofv3 passes of one run into the report's data model.

Inputs (all written by rocprofv3; <d> = att/out/ui_output_agent_<gpu id>_dispatch_<N>, one
directory per traced dispatch):
    <d>/code.json             disassembly of the kernel + per line Hit / Latency / Stall / Idle
    <d>/filenames.json        the traced waves: shader engine, SIMD, wave slot, n-th wave of the slot
    <d>/se*_sm*_sl*_wv*.json  one wave: instructions [time, category, stall, duration, code line],
                              its state timeline [state, duration], its waitcnt dependencies
    <d>/occupancy.json        wave start / end of EVERY compute unit of the traced shader engines
    <d>/realtime.json         two (shader clock, realtime clock) samples per shader engine
    <d>/se*_perfcounter.json  the trace's counter stream: [time, 4 values, CU, bank]
    att/out/out_kernel_trace.csv, out_results.json   the dispatches: kernel, grid, registers, time
    pmc*/out/out_counter_collection.csv, out_results.json   counters per dispatch
    discover/out/out_kernel_trace.csv                dispatch times without trace or counters

Model (times in shader clocks, per run relative to the run's t0 = the trace's first clock sample):
    runs[]     one per traced dispatch: kernel, n-th launch, timing, placement, counters, views
    views[]    one per shader engine that has traced waves: the target CU's waves
    payloads   per view, the heavy part: instruction arrays, state timelines, dependency edges
    code       the disassembly lines of the traced kernels with source line, class, def / use

What is rocprofv3's and what is added here:
    rocprofv3  every time, duration and stall; the wave states; the per-line totals (they are
               re-added from the waves and compared with code.json); which operations a counter
               wait covers; every counter value and derived metric; the dispatch times
    added      the class of an instruction (from its mnemonic); how long a matrix instruction
               occupies the matrix pipeline (instruction table, checked against the trace);
               barrier edges between the waves of a workgroup; register def / use
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from functools import reduce
from pathlib import Path

from . import counters as counters_mod
from . import deps as deps_mod
from . import formulas, isa, ktrace, pipeline

RT_FREQUENCY = 100_000_000  # Hz of the trace's realtime clock when the decoder does not say


def _json(path: Path):
    return json.loads(path.read_text())


def _try_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


# ---------------------------------------------------------------------------------------------
# One decoded dispatch
# ---------------------------------------------------------------------------------------------
class Dispatch:
    """One ui_output_agent_*_dispatch_* directory."""

    def __init__(self, ui: Path):
        self.ui = ui
        doc = _try_json(ui / "code.json", {}) or {}
        self.rows = doc.get("code") or []  # [ISA, _, LineNumber, Source, Codeobj, Vaddr, Hit, Latency, Stall, Idle]
        self.by_line = {r[2]: r for r in self.rows}
        self.names = _try_json(ui / "filenames.json", {}) or {}
        self.occ = {int(se): rows for se, rows in (_try_json(ui / "occupancy.json", {}) or {}).items() if se.isdigit()}
        self.rt = _try_json(ui / "realtime.json", {}) or {}
        self.fn_of_line: dict[int, str] = {}
        fn = ""
        for r in self.rows:
            if r[0].startswith(";"):
                fn = r[0][1:].strip()
            self.fn_of_line[r[2]] = fn

    def text(self, line: int) -> str:
        r = self.by_line.get(line)
        return r[0] if r else ""

    def wave_files(self) -> list[tuple[int, int, int, int, str, int, int]]:
        """(se, simd, slot, n, file, begin, end) of every traced wave."""
        out = []
        for se, by_simd in (self.names.get("wave_filenames") or {}).items():
            for simd, by_slot in by_simd.items():
                for slot, by_n in by_slot.items():
                    for n, (fname, begin, end) in by_n.items():
                        out.append((int(se), int(simd), int(slot), int(n), fname, begin, end))
        out.sort()
        return out

    def clocks(self) -> tuple[dict[int, int], float | None, int | None, list[str]]:
        """({se: clock offset}, shader clock Hz, reference SE, remarks).

        Every shader engine counts its own trace clock. realtime.json has, per SE, the trace's
        first and last (shader clock, realtime clock) sample; the SEs of one XCC are sampled at
        the same realtime instant. With f = d(shader clock) / d(realtime) of the reference SE,
            t_rel(se, t) = (t - clock0[se]) + (realtime0[se] - realtime0[ref]) * f
        puts every SE on one axis that starts at the reference SE's first sample."""
        notes = []
        samples = {}
        for key, val in self.rt.items():
            m = re.fullmatch(r"SE(\d+)", key)
            if m and isinstance(val, list) and len(val) >= 2:
                samples[int(m.group(1))] = val
        rt_freq = (self.rt.get("metadata") or {}).get("frequency") or 0
        if not rt_freq:
            rt_freq = RT_FREQUENCY
        offsets: dict[int, int] = {}
        if not samples:
            for se, rows in self.occ.items():
                offsets[se] = min((r[0] for r in rows), default=0)
            notes.append(
                "This dispatch has no realtime.json (shader clock ↔ realtime clock samples): cycles cannot be converted to ns, "
                "so each SE's timeline starts at its own first wave and the SEs are not aligned."
            )
            return offsets, None, None, notes
        ref = min(samples)
        g0, r0 = samples[ref][0]
        g1, r1 = samples[ref][-1]
        freq = (g1 - g0) / (r1 - r0) * rt_freq if r1 > r0 else None
        if freq is None:
            notes.append("The two samples in realtime.json coincide, so the shader clock frequency cannot be derived.")
        per_se = []
        for se, s in samples.items():
            shift = (s[0][1] - r0) * freq / rt_freq if freq else 0
            offsets[se] = int(round(s[0][0] - shift))
            if s[-1][1] > s[0][1]:
                per_se.append((s[-1][0] - s[0][0]) / (s[-1][1] - s[0][1]) * rt_freq)
        if freq and per_se and (max(per_se) - min(per_se)) / freq > 0.005:
            notes.append(
                f"The per-SE clock frequencies derived from realtime.json differ by more than 0.5% ({min(per_se) / 1e6:.1f}–{max(per_se) / 1e6:.1f} MHz)."
            )
        for se, rows in self.occ.items():
            offsets.setdefault(se, min((r[0] for r in rows), default=0))
        return offsets, freq, ref, notes

    def sources(self) -> dict[str, list[str]]:
        """Source files as they were when the trace was taken (rocprofv3 copies them)."""
        out = {}

        def walk(node, prefix):
            for k, v in node.items():
                path = k if prefix == "" and k == "/" else (prefix.rstrip("/") + "/" + k if prefix else k)
                if isinstance(v, dict):
                    walk(v, path)
                elif isinstance(v, str):
                    try:
                        text = (self.ui / v).read_text(errors="replace")
                    except OSError:
                        continue
                    if len(text) < 2_000_000:
                        out[path] = text.split("\n")

        snap = _try_json(self.ui / "snapshots.json", {}) or {}
        walk(snap, "")
        return out

    def perfcounters(self) -> dict[int, list]:
        out = {}
        for p in self.ui.glob("se*_perfcounter.json"):
            m = re.fullmatch(r"se(\d+)_perfcounter\.json", p.name)
            doc = _try_json(p, {}) or {}
            if m and doc.get("data"):
                out[int(m.group(1))] = doc["data"]
        return out


# ---------------------------------------------------------------------------------------------
# Compact encodings (decoded by the viewer)
# ---------------------------------------------------------------------------------------------
def _tick(values) -> int:
    g = reduce(math.gcd, values, 0)
    return g if g in (2, 4, 8) else 1


def pack_ins(
    ins: list, t0: int, tick: int, gline: dict[int, int], line_cat: dict[int, int]
) -> tuple[list[int], list[int]]:
    """Instructions as [dt, dur, stall, dline] * n (times in ticks, dt from the instruction
    before, the first from t0; dline = change of the code line index) plus the instructions
    whose decoder category is not their line's usual one as [index, category, ...]."""
    out: list[int] = []
    exc: list[int] = []
    pt, pl = t0, 0
    for k, (t, cat, stall, dur, line) in enumerate(ins):
        li = gline.get(line, -1)
        out += [(t - pt) // tick, dur // tick, stall // tick, li - pl]
        pt, pl = t, li
        if li >= 0 and line_cat.setdefault(li, cat) != cat:
            exc += [k, cat]
    return out, exc


def pack_timeline(timeline: list, tick: int) -> list[int]:
    """[state, duration] pairs as state + 8 * duration-in-ticks."""
    out = []
    for state, dur in timeline:
        if out and out[-1] & 7 == state:
            out[-1] += 8 * (dur // tick)
        else:
            out.append(state + 8 * (dur // tick))
    return out


def pack_edges(flat: list[int]) -> list[int]:
    """[wait, awaited, ...] sorted by wait as [d(wait), wait - awaited, ...]."""
    pairs = sorted(zip(flat[0::2], flat[1::2]))
    out = []
    prev = 0
    for w, a in pairs:
        out += [w - prev, w - a]
        prev = w
    return out


# ---------------------------------------------------------------------------------------------
# The counter stream of a trace
# ---------------------------------------------------------------------------------------------
def stream_series(rows: list, names: list[str], offset: int) -> tuple[int, list[dict]]:
    """se*_perfcounter.json rows [time, e0, e1, e2, e3, cu, bank] -> (period, [{cu, bank, t0, v}]).

    A row carries the four counters of one bank (bank 0: counters 0-3, bank 1: 4-7) of one CU,
    counted over the period that ends at `time`. The decoder writes a second, all-zero row for
    the same sample; rows of one (time, CU, bank) are added. v[j] is the series of the bank's
    j-th counter, one value per period from t0 (None where a sample is missing)."""
    acc: dict[tuple[int, int], dict[int, list[int]]] = defaultdict(dict)
    for t, e0, e1, e2, e3, cu, bank in rows:
        cur = acc[(cu, bank)].get(t)
        if cur is None:
            acc[(cu, bank)][t] = [e0, e1, e2, e3]
        else:
            cur[0] += e0
            cur[1] += e1
            cur[2] += e2
            cur[3] += e3
    steps = Counter()
    for by_t in acc.values():
        ts = sorted(by_t)
        steps.update(b - a for a, b in zip(ts, ts[1:]))
    period = steps.most_common(1)[0][0] if steps else 0
    out = []
    if not period:
        return 0, out
    for (cu, bank), by_t in sorted(acc.items()):
        ts = sorted(by_t)
        n_ctr = len(names[bank * 4 : bank * 4 + 4])
        if not n_ctr:
            continue
        first = ts[0]
        n = (ts[-1] - first + period - 1) // period + 1
        cols = [[None] * n for _ in range(n_ctr)]
        for t in ts:
            k = min(n - 1, int(math.ceil((t - first) / period)))
            for j in range(n_ctr):
                cols[j][k] = by_t[t][j] if cols[j][k] is None else cols[j][k] + by_t[t][j]
        out.append({"cu": cu, "bank": bank, "t0": first - offset, "v": cols})
    return period, out


# ---------------------------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------------------------
def _iteration_index(dispatches: list[dict]) -> dict[int, tuple[str, int]]:
    """{dispatch id: (kernel, n-th launch of that kernel, from 1)}."""
    seen: Counter = Counter()
    out = {}
    for d in dispatches:
        seen[d["kernel"]] += 1
        out[d["dispatch"]] = (d["kernel"], seen[d["kernel"]])
    return out


def _group_segment(results: Path) -> dict[int, int]:
    """{dispatch id: group (LDS) segment bytes} from out_results.json; the csv's LDS column is
    0 for a dynamically sized LDS."""
    doc = _try_json(results, {}) or {}
    out = {}
    for tool in doc.get("rocprofiler-sdk-tool", []):
        for rec in tool.get("buffer_records", {}).get("kernel_dispatch", []):
            info = rec.get("dispatch_info", {})
            if "dispatch_id" in info:
                out[int(info["dispatch_id"])] = int(info.get("group_segment_size") or 0)
    return out


def build(run_dir: Path, info: dict, meta: dict, cat: counters_mod.Catalog | None) -> tuple[dict, dict]:
    """(model, payloads) of a run. payloads["r<run>v<view>"] = {"waves": [...], "bd": [...]}."""
    notes: list[str] = []
    passes = {p["name"]: p for p in info["passes"]}
    att_out = Path(passes["att"]["dir"]) / "out"
    ui = pipeline.ui_dirs(att_out)
    att_dispatches = counters_mod.kernel_trace(att_out / "out_kernel_trace.csv")
    att_index = _iteration_index(att_dispatches)
    by_dispatch = {d["dispatch"]: d for d in att_dispatches}
    lds_bytes = _group_segment(att_out / "out_results.json")
    wave_size = (info.get("gpu") or {}).get("levels", {}).get("wave_size") or 64

    plain: dict[tuple[str, int], int] = {}  # (kernel, launch) -> ns without trace / counters
    if "discover" in passes:
        rows = counters_mod.kernel_trace(Path(passes["discover"]["dir"]) / "out" / "out_kernel_trace.csv")
        idx = _iteration_index(rows)
        for d in rows:
            plain[idx[d["dispatch"]]] = d["end_ns"] - d["start_ns"]

    # ---- counters per (kernel, launch), from the pmc passes ------------------------------------
    pmc: dict[tuple[str, int], dict[str, dict]] = defaultdict(dict)
    pmc_time: dict[tuple[str, int], list[int]] = defaultdict(list)
    regs_seen: dict[str, set] = defaultdict(set)
    for name in sorted((n for n in passes if n.startswith("pmc")), key=lambda n: int(n[3:] or 0)):
        p = passes[name]
        out = Path(p["dir"]) / "out"
        rows = counters_mod.kernel_trace(out / "out_kernel_trace.csv")
        idx = _iteration_index(rows)
        for d in rows:
            regs_seen[d["kernel"]].add((d["vgpr"], d["accum_vgpr"], d["sgpr"]))
            pmc_time[idx[d["dispatch"]]].append(d["end_ns"] - d["start_ns"])
        inst = counters_mod.load_instances(Path(p["dir"]))
        for r in counters_mod.read_csv(out / "out_counter_collection.csv"):
            key = idx.get(r["dispatch"])
            if key is None:
                continue
            entry = {"v": r["value"], "p": int(name[3:] or 0)}
            vals = (inst.get(r["dispatch"]) or {}).get(r["name"])
            if vals and len(vals["values"]) > 1:
                v = vals["values"]
                entry["n"] = len(v)
                entry["dims"] = vals["dims"]
                entry["min"], entry["max"] = min(v), max(v)
                if len(v) <= 64:
                    entry["inst"] = v
            pmc[key][r["name"]] = entry
    for d in att_dispatches:
        regs_seen[d["kernel"]].add((d["vgpr"], d["accum_vgpr"], d["sgpr"]))

    # ---- code table over every traced dispatch -------------------------------------------------
    lines: list[list] = []  # see the viewer's header comment for the row layout
    gindex: dict[tuple, int] = {}  # (code object, vaddr, isa) -> index in lines
    fn_names: list[str] = []
    fn_index: dict[tuple[int, str], int] = {}
    reg_ids: dict[str, int] = {}
    sources: dict[str, list[str]] = {}
    line_cat: dict[int, int] = {}

    def code_line_map(dsp: Dispatch) -> dict[int, int]:
        gl = {}
        for r in dsp.rows:
            key = (r[4], r[5], r[0])
            if key not in gindex:
                fn = dsp.fn_of_line.get(r[2], "")
                fkey = (r[4], fn)
                if fkey not in fn_index:
                    fn_index[fkey] = len(fn_names)
                    fn_names.append(fn)
                header = r[0].startswith(";")
                cls = -1 if header else isa.CLASS_ID[isa.classify(r[0])]
                defs, uses = (set(), set()) if header else isa.def_use(r[0])
                gindex[key] = len(lines)
                lines.append(
                    [
                        r[0],
                        r[5],
                        "" if header else (r[3] or ""),
                        cls,
                        fn_index[fkey],
                        0,
                        0,
                        0,
                        0,
                        0,
                        sorted(reg_ids.setdefault(x, len(reg_ids)) for x in defs),
                        sorted(reg_ids.setdefault(x, len(reg_ids)) for x in uses),
                    ]
                )
            gl[r[2]] = gindex[key]
        return gl

    runs: list[dict] = []
    payloads: dict[str, dict] = {}
    seen_kernel: Counter = Counter()
    arch = (info.get("gpu") or {}).get("arch") or ""
    target_cu = info.get("target_cu")
    mfma_gaps: dict[str, Counter] = defaultdict(Counter)  # mnemonic -> issue-to-issue distance histogram
    check = Counter()
    tick_seen = set()

    for disp_id, ui_dir in ui.items():
        dsp = Dispatch(ui_dir)
        krow = by_dispatch.get(disp_id, {})
        kernel, launch = att_index.get(disp_id, (krow.get("kernel", f"dispatch{disp_id}"), 1))
        run_i = len(runs)
        offsets, freq, ref_se, clock_notes = dsp.clocks()
        for n in clock_notes:
            notes.append(f"{kernel} launch {launch}: {n}")
        gl = code_line_map(dsp)
        for path, text in dsp.sources().items():
            sources.setdefault(path, text)
        grid = krow.get("grid") or [1, 1, 1]
        per_wg, wgs_total, waves_total = formulas.wave_counts(grid, krow.get("wg") or [1, 1, 1], wave_size)

        # ---- the traced waves, per shader engine ---------------------------------------------
        files = dsp.wave_files()
        raw_by_se: dict[int, list[dict]] = defaultdict(list)
        sum_line = defaultdict(lambda: [0, 0, 0, 0])  # code.json line -> hit, latency, stall, idle
        cat_count = Counter()
        mfma_count = 0
        for se, simd, slot, n, fname, begin, end in files:
            doc = _try_json(ui_dir / fname)
            if not doc:
                check["unreadable_waves"] += 1
                continue
            w = doc["wave"]
            ins = w["instructions"]
            if any(b[0] < a[0] for a, b in zip(ins, ins[1:])):
                # the viewer searches by time; the dependency replay needs program order, and
                # the two only differ where the decoder reordered equal-time records
                check["unsorted_waves"] += 1
            prev_end = begin
            for t, c, stall, dur, line in ins:
                s = sum_line[line]
                s[0] += 1
                s[1] += dur
                s[2] += stall
                if t > prev_end:
                    s[3] += t - prev_end
                prev_end = t + dur
                cat_count[c] += 1
            raw_by_se[se].append(
                {
                    "se": se,
                    "simd": simd,
                    "slot": slot,
                    "n": n,
                    "cu": w.get("cu"),
                    "begin": begin,
                    "end": end,
                    "ins": ins,
                    "tl": w.get("timeline") or [],
                    "wc": w.get("waitcnt") or [],
                }
            )
        # rocprofv3's per-line totals against the waves it wrote
        for r in dsp.rows:
            if r[0].startswith(";"):
                continue
            s = sum_line.get(r[2], [0, 0, 0, 0])
            for k, what in enumerate(("hit", "latency", "stall", "idle")):
                if s[k] != r[6 + k]:
                    check[f"code_{what}_mismatch"] += 1
            check["code_lines"] += 1

        views = []
        t_end = 0
        first_wave = None
        last_wave_end = 0
        placement = []
        for se in sorted(dsp.occ):
            off = offsets.get(se, 0)
            per_cu: dict[int, list] = {}
            for row in dsp.occ[se]:
                t, cu, _simd, _slot, start = row[0] - off, row[1], row[2], row[3], row[4]
                p = per_cu.setdefault(cu, [0, t, t, 0, 0])  # waves, first start, last end, open now, most at once
                if start:
                    p[0] += 1
                    p[1] = min(p[1], t)
                    p[3] += 1
                    p[4] = max(p[4], p[3])
                else:
                    p[2] = max(p[2], t)
                    p[3] -= 1
                t_end = max(t_end, t)
                if start:
                    first_wave = t if first_wave is None else min(first_wave, t)
                else:
                    last_wave_end = max(last_wave_end, t)
            for cu, (count, first, last, _open, most) in sorted(per_cu.items()):
                placement.append(
                    {
                        "se": se,
                        "cu": cu,
                        "waves": count,
                        "first": first,
                        "last": last,
                        "most": most,
                        "traced": cu == target_cu and se in raw_by_se,
                        "view": None,
                    }
                )

        for se in sorted(raw_by_se):
            raw = raw_by_se[se]
            off = offsets.get(se, 0)
            cu = raw[0]["cu"] if raw[0]["cu"] is not None else target_cu
            tick_values = []
            for w in raw:
                tick_values += [w["begin"] - off, w["end"] - off]
                for x in w["ins"]:
                    tick_values += [x[0] - off, x[2], x[3]]
                tick_values += [d for _s, d in w["tl"]]
            tick = _tick(tick_values)
            tick_seen.add(tick)
            groups, wg_fallback = deps_mod.workgroups(raw, per_wg)
            check["wg_groups"] += len(groups)
            check["wg_order_fallback"] += wg_fallback
            wg_of = {wi: g for g, members in enumerate(groups) for wi in members}
            # the k-th member of a group is software wave index k (verified with a probe, see ITERATION.md)
            wi_of = {wi: k for members in groups for k, wi in enumerate(members)}
            bd, binfo = deps_mod.barrier_edges(raw, groups, dsp.text)
            check["barrier_groups"] += binfo["groups"]
            check["barrier_bad_groups"] += binfo["bad_groups"]
            check["barriers"] += binfo["barriers"]
            # matrix pipeline: distance between successive successful issues on one SIMD
            per_simd: dict[int, list] = defaultdict(list)
            waves_out = []
            for wi, w in enumerate(raw):
                ins = w["ins"]
                cd, cinfo = deps_mod.waitcnt_edges(ins, w["wc"], dsp.text)
                check["waitcnt_entries"] += cinfo["entries"]
                check["waitcnt_confirmed"] += cinfo["confirmed"]
                check["waitcnt_fallback"] += cinfo["fallback"]
                for t, _c, stall, _dur, line in ins:
                    mn = isa.mnemonic(dsp.text(line))
                    if mn.startswith(("v_mfma", "v_smfma")):
                        per_simd[w["simd"]].append((t + stall, mn))
                        mfma_count += 1
                packed, exc = pack_ins(ins, w["begin"], tick, gl, line_cat)
                end = max(w["end"], ins[-1][0] + ins[-1][3]) if ins else w["end"]
                waves_out.append(
                    {
                        "simd": w["simd"],
                        "slot": w["slot"],
                        "n": w["n"],
                        "wg": wg_of.get(wi, 0),
                        "wi": wi_of.get(wi, 0),
                        "b": w["begin"] - off,
                        "e": end - off,
                        "i": packed,
                        "x": exc,
                        "tl": pack_timeline(w["tl"], tick),
                        "cd": pack_edges(cd),
                    }
                )
                t_end = max(t_end, end - off)
            for evs in per_simd.values():
                evs.sort()
                for (ta, ma), (tb, _mb) in zip(evs, evs[1:]):
                    mfma_gaps[ma][tb - ta] += 1
            view_i = len(views)
            for p in placement:
                if p["se"] == se and p["cu"] == cu:
                    p["view"] = view_i
                    p["traced"] = True
            key = f"r{run_i}v{view_i}"
            payloads[key] = {"waves": waves_out, "bd": bd, "tick": tick}
            views.append(
                {
                    "se": se,
                    "cu": cu,
                    "key": key,
                    "nwaves": len(waves_out),
                    "wgs": len(groups),
                    "where": _where_text(se, cu, info),
                }
            )
        if not views:
            notes.append(
                f"{kernel} launch {launch} (dispatch {disp_id}): no traced wave on target CU {target_cu}. "
                "See the placement map on the execution graph for the CUs its waves ran on; rerun with a different --cu or cu in kperf.toml."
            )

        # ---- the trace's counter stream ---------------------------------------------------------
        series = []
        stream_names = dsp.names.get("counter_names") or []
        if stream_names:
            period = 0
            cus = []
            for se, rows in sorted(dsp.perfcounters().items()):
                period_se, per = stream_series(rows, stream_names, offsets.get(se, 0))
                period = period or period_se
                for item in per:
                    item["se"] = se
                    cus.append(item)
            if cus:
                series.append({"names": stream_names, "period": period, "src": "att", "shift": 0, "cus": cus})

        key = (kernel, launch)
        counters = pmc.get(key, {})
        t_trace_end = None
        if ref_se is not None:
            samples = dsp.rt.get(f"SE{ref_se}") or []
            if len(samples) >= 2:
                t_trace_end = samples[-1][0] - offsets.get(ref_se, 0)
        run = {
            "index": run_i,
            "kernel": kernel,
            "iter": launch,
            "dispatch": disp_id,
            "t0": offsets.get(ref_se, 0) if ref_se is not None else 0,
            "ref_se": ref_se,
            "end": max(t_end, last_wave_end),
            "trace_end": t_trace_end,
            "first_wave": first_wave,
            "last_wave_end": last_wave_end,
            "freq": freq,
            "ns": (krow["end_ns"] - krow["start_ns"]) if krow else None,  # with the thread trace on
            "ns_plain": plain.get(key),  # nothing attached
            "ns_pmc": sorted(pmc_time.get(key, [])),
            "grid": grid,
            "wg": krow.get("wg"),
            "wgs_total": wgs_total,
            "per_wg": per_wg,
            "waves_total": waves_total,
            "vgpr": krow.get("vgpr"),
            "accum_vgpr": krow.get("accum_vgpr"),
            "sgpr": krow.get("sgpr"),
            "lds": lds_bytes.get(disp_id) or krow.get("lds"),
            "placement": placement,
            "views": views,
            "pmc": counters,
            "series": series,
            "ls": [x for r in dsp.rows if r[6] for x in (gl[r[2]], r[6], r[7], r[8], r[9])],
            "cross": formulas.cross_check(
                cat_count, mfma_count, sum(v["nwaves"] for v in views), waves_total, counters
            ),
        }
        runs.append(run)
        seen_kernel[kernel] += 1

    # ---- series of the extra traced runs: aligned on the first wave start -----------------------
    for name in sorted((n for n in passes if n.startswith("series")), key=lambda n: int(n[6:] or 0)):
        out = Path(passes[name]["dir"]) / "out"
        idx = _iteration_index(counters_mod.kernel_trace(out / "out_kernel_trace.csv"))
        for disp_id, ui_dir in pipeline.ui_dirs(out).items():
            key = idx.get(disp_id)
            run = next((r for r in runs if (r["kernel"], r["iter"]) == key), None)
            if run is None:
                continue
            dsp = Dispatch(ui_dir)
            stream_names = dsp.names.get("counter_names") or []
            offsets, _f, _ref, _n = dsp.clocks()
            firsts = [row[0] - offsets.get(se, 0) for se, rows in dsp.occ.items() for row in rows if row[4]]
            shift = (run["first_wave"] or 0) - (min(firsts) if firsts else 0)
            cus = []
            period = 0
            for se, rows in sorted(dsp.perfcounters().items()):
                period_se, per = stream_series(rows, stream_names, offsets.get(se, 0))
                period = period or period_se
                for item in per:
                    item["se"] = se
                    item["t0"] += shift
                    cus.append(item)
            if cus:
                run["series"].append({"names": stream_names, "period": period, "src": name, "shift": shift, "cus": cus})

    # FlyDSL annotations from this same ATT pass share the GPU reference clock.
    # Only uniquely matched dispatches are projected onto the report's cycle axis.
    se_per_xcc = ((info.get("gpu") or {}).get("levels") or {}).get("se_per_xcc") or 4
    notes += ktrace.attach(runs, ui, Path(passes["att"]["dir"]), payloads, se_per_xcc)
    for run in runs:
        for path, source_lines in (run.get("ktrace") or {}).pop("sources", {}).items():
            sources.setdefault(path, source_lines)

    # ---- matrix instructions: table cycles against the trace ------------------------------------
    matrix = {}
    for i, row in enumerate(lines):
        if row[3] != isa.CLASS_ID["MATRIX"]:
            continue
        mn = isa.mnemonic(row[0])
        table, origin = formulas.matrix_cycles(row[0], arch)
        gaps = mfma_gaps.get(mn)
        entry = matrix.setdefault(mn, {"table": table, "origin": origin})
        if gaps and "mode" not in entry:
            total = sum(gaps.values())
            mode, n_mode = gaps.most_common(1)[0]
            entry.update(mode=mode, share=round(n_mode / total, 4), min=min(gaps), pairs=total)
        use = table
        if gaps:
            if not table and entry["share"] >= 0.5:
                use = entry["mode"]
                entry["used"] = "trace"
            elif table and entry["min"] < table:
                use = entry["min"]
                entry["used"] = "trace-min"
        entry["cycles"] = use
        row[5] = use
    for mn, e in sorted(matrix.items()):
        if e.get("used") == "trace":
            notes.append(
                f"{mn} is not in the instruction cycle table: its execution window uses the modal spacing of adjacent issues measured from the trace, {e['mode']} cycles ({e['share'] * 100:.0f}% of pairs)."
            )
        elif e.get("used") == "trace-min":
            notes.append(
                f"Warning: {mn} takes {e['table']} cycles in the instruction table, but the minimum spacing of two adjacent issues on the same SIMD in the trace is only {e['min']}: "
                f"the execution window uses {e['min']} cycles instead; the cycle table may be wrong for this machine."
            )
        elif not e["cycles"]:
            notes.append(
                f"{mn} is not in the instruction cycle table and the trace has too few adjacent issues to measure it: the timeline shows only its issue (no execution window)."
            )

    # ---- matrix core utilization: can only be computed once the cycle table is settled ----------------
    simd_per_cu = ((info.get("gpu") or {}).get("levels") or {}).get("simd_per_cu") or 4
    profile = formulas.profile_for(arch)
    for run in runs:
        for view in run["views"]:
            view["mx"] = formulas.matrix_per_simd(payloads[view["key"]], lines)
            view["formula_metrics"] = formulas.view_metrics(view, profile)
        run["mx"] = formulas.matrix_per_cu(run, simd_per_cu, profile.matrix_stream_counter)

    # ---- "which occurrence in the listing": per function, from top to bottom -------------------
    by_mn: dict[tuple[int, str], int] = Counter()
    by_text: dict[tuple[int, str], int] = Counter()
    for row in lines:
        if row[3] < 0:
            continue
        k1, k2 = (row[4], isa.mnemonic(row[0])), (row[4], row[0])
        by_mn[k1] += 1
        by_text[k2] += 1
        row[6], row[8] = by_mn[k1], by_text[k2]
    for row in lines:
        if row[3] >= 0:
            row[7], row[9] = by_mn[(row[4], isa.mnemonic(row[0]))], by_text[(row[4], row[0])]

    notes += _check_notes(check, tick_seen, regs_seen, info)
    catalog = {}
    if cat is not None:
        used = {n for r in runs for n in r["pmc"]} | {n for r in runs for s in r["series"] for n in s["names"]}
        for n in used:
            if n in cat.basic:
                catalog[n] = {"b": cat.block(n), "e": cat.basic[n]["event"], "d": cat.basic[n]["desc"]}
            elif n in cat.derived:
                catalog[n] = {"x": cat.derived[n]["expr"], "d": cat.derived[n]["desc"]}
    meta = dict(meta)
    meta["formula_profile"] = formulas.profile_for(arch).name
    meta["matrix"] = matrix
    meta["checks"] = dict(check)
    model = {
        "meta": meta,
        "notes": notes,
        "sources": sources,
        "classes": [{"key": k, "label": lbl, "color": c} for k, lbl, c in isa.CLASSES],
        "states": isa.WAVE_STATES,
        "categories": isa.DECODER_CATEGORIES,
        "kinds": deps_mod.KINDS,
        "code": {
            "lines": lines,
            "fns": fn_names,
            "regs": [r for r, _i in sorted(reg_ids.items(), key=lambda kv: kv[1])],
            "cat": [line_cat.get(i, 0) for i in range(len(lines))],
        },
        "catalog": catalog,
        "blocks": counters_mod.BLOCK_TITLES,
        "runs": runs,
    }
    return model, payloads


def _where_text(se: int, cu: int, info: dict) -> str:
    lv = (info.get("gpu") or {}).get("levels") or {}
    per = lv.get("se_per_xcc") or 4
    return f"XCC{se // per} · SE{se} · CU{cu}"


def _check_notes(check: Counter, ticks: set, regs_seen: dict, info: dict) -> list[str]:
    notes = []
    bad = {k: v for k, v in check.items() if k.startswith("code_") and k.endswith("_mismatch") and v}
    if bad:
        notes.append(
            "Warning: rocprofv3's code.json (per-line Hit / Latency / Stall / Idle) does not add up to the per-wave instruction streams it wrote: "
            + ", ".join(f"{k[5:-9]} {v} lines" for k, v in bad.items())
            + f" ({check['code_lines']} lines in total)."
        )
    if check["waitcnt_fallback"]:
        notes.append(
            f"s_waitcnt dependencies: of the {check['waitcnt_entries']} entries from the decoder, {check['waitcnt_fallback']} belong to waves "
            "that disagree with counter replay; their dependency edges go to the last execution before the wait and may point into the previous loop iteration."
        )
    if check.get("wg_order_fallback"):
        notes.append(
            f"wave 在 workgroup 内的下标：{check['wg_groups']} 个 workgroup 里有 {check['wg_order_fallback']} 个"
            "最早启动的那个 wave 有并列，下标按“启动时刻 + SIMD 号”排（而不是按实测的 SIMD 轮转规律）。"
        )
    if check["barrier_bad_groups"]:
        notes.append(
            f"barrier dependencies: in {check['barrier_bad_groups']} of {check['barrier_groups']} workgroups the waves did not leave the barrier together "
            "(the launch-order grouping is wrong), so no barrier edges are drawn for those workgroups."
        )
    if check["unreadable_waves"]:
        notes.append(f"Warning: {check['unreadable_waves']} wave files could not be read.")
    if 1 in ticks and len(ticks) > 1:
        notes.append("这次 trace 的时间戳不全是 4 的倍数。")
    for kernel, seen in regs_seen.items():
        if len(seen) > 1:
            notes.append(
                f"Warning: {kernel} has different register counts across passes (VGPR/AccVGPR/SGPR: {sorted(seen)}): "
                "the passes did not run the same binary, so counters and timelines cannot be compared side by side."
            )
    busy = [p for p in info.get("passes", []) if p.get("gpu_before") and not _idle(p["gpu_before"])]
    if busy:
        worst = max(busy, key=lambda p: (p["gpu_before"].get("busy") or 0, p["gpu_before"].get("vram_used") or 0))
        att_busy = any(p["name"] == "att" for p in busy)
        notes.append(
            f"Warning: {len(busy)} of {len(info.get('passes', []))} passes started while other work was on the GPU ({', '.join(p['name'] for p in busy)}; "
            f"busiest was {worst['name']}: utilization {worst['gpu_before'].get('busy')}%, VRAM in use "
            f"{(worst['gpu_before'].get('vram_used') or 0) / 2**30:.1f} GB). Other work occupies CUs and memory bandwidth, and whole-GPU counters include it"
            + (
                "; the timeline (att) pass was among them, so gaps in wave slots and stretched stalls may be caused by it."
                if att_busy
                else "; the timeline (att) pass ran on an idle GPU."
            )
            + " Rerun when the GPU is idle, or add --wait-idle so each pass waits for a free GPU."
        )
    for p in info.get("passes", []):
        if p.get("status") != "pass":
            notes.append(
                f"Warning: {p['name']} ({p.get('kind')}) did not pass: {p.get('status')}, see {p.get('dir')}/run.log."
            )
    used = sorted({p.get("gpu") for p in info.get("passes", []) if p.get("gpu") is not None})
    if len(used) > 1:
        notes.append(
            f"Not all passes ran on the same GPU (GPU {','.join(map(str, used))}, same model): the original one was taken over by other work midway, so later passes moved to an idle one."
        )
    return notes


def _idle(load: dict) -> bool:
    from . import hardware

    return hardware.is_idle(load)
