"""Dependency edges between traced instructions.

  cnt      a counter wait and the memory operations it waited for, inside one wave:
               s_waitcnt vmcnt(N)    <- buffer / global / flat / scratch loads and atomics
               s_waitcnt lgkmcnt(N)  <- ds_* (LDS) and s_load_* (SMEM)
           WHICH operations a wait covers is what rocprofv3's trace decoder reports (the
           "waitcnt" list of every wave: the code line of the wait and the code lines it waited
           for). The decoder names code lines, not executions; the execution is recovered here
           by replaying the counters (an operation is outstanding from its issue until a wait
           that leaves at most N outstanding has passed it), and every decoder entry is compared
           with the replay. On the GEMM traces all of them agree; a wave where they do not is
           reported and falls back to "the latest execution of that line before the wait".
  barrier  s_barrier: every wave of a workgroup stops until the last one has arrived. The edge
           goes from the last arrival to each wave that was already waiting. Inferred: the
           trace has no workgroup id, the waves of a workgroup are the ones the SPI launched
           together on the CU. Checked per barrier: the waves must leave it in the same
           quad-cycle; a workgroup where they do not gets no barrier edges and a remark.
  reg      register write -> read. Not built here: the viewer walks the instruction stream of
           the selected instruction with the per-line def / use sets of isa.def_use.

All edges are between instruction indices of the decoder's instruction arrays.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections import defaultdict

from . import isa

KIND_CNT, KIND_BARRIER, KIND_REG = 0, 1, 2
KINDS = ["cnt", "barrier", "reg"]

_THRESHOLD = re.compile(r"(vmcnt|lgkmcnt|expcnt)\((\d+)\)")
# the order in which the decoder lists the counters of one s_waitcnt
_COUNTER_ORDER = {"lgkmcnt": 0, "expcnt": 1, "vmcnt": 2}
BARRIER_TOLERANCE = 8  # clocks: waves of a workgroup leave a barrier within two quad-cycles


def counter_of(mn: str) -> str | None:
    """The dependency counter a memory operation holds while it is outstanding (GFX9)."""
    if mn.startswith("ds_"):
        return "lgkmcnt"
    if mn.startswith(("s_load", "s_buffer_load", "s_scratch_load")):
        return "lgkmcnt"
    if mn.startswith(
        (
            "buffer_load",
            "global_load",
            "flat_load",
            "scratch_load",
            "buffer_atomic",
            "global_atomic",
            "flat_atomic",
            "scratch_atomic",
        )
    ):
        return "vmcnt"
    return None


def waitcnt_edges(ins: list, entries: list, text_of) -> tuple[list[int], dict]:
    """Counter-wait edges of one wave.

    ins      the decoder's instructions [time, category, stall, duration, code line]
    entries  the decoder's waitcnt list [[wait line, [[awaited line, _], ...]], ...]
    Returns (flat [wait index, awaited index, ...], {"entries", "confirmed", "fallback"}).
    """
    lines = [x[4] for x in ins]
    outstanding: dict[str, list[int]] = defaultdict(list)
    replay: list[tuple[int, list[int]]] = []  # (wait index, awaited indices) per counter
    for i, line in enumerate(lines):
        text = text_of(line)
        mn = isa.mnemonic(text)
        c = counter_of(mn)
        if c:
            outstanding[c].append(i)
        if mn.startswith("s_waitcnt"):
            for name, n in sorted(_THRESHOLD.findall(text), key=lambda p: _COUNTER_ORDER[p[0]]):
                ops = outstanding[name]
                waited = ops[: max(len(ops) - int(n), 0)]
                if waited:
                    outstanding[name] = ops[len(waited) :]
                    replay.append((i, waited))
    info = {"entries": len(entries), "confirmed": 0, "fallback": 0}
    same = len(replay) == len(entries) and all(
        lines[i] == e[0] and sorted(lines[j] for j in deps) == sorted(d[0] for d in e[1])
        for (i, deps), e in zip(replay, entries)
    )
    edges: list[int] = []
    if same:
        info["confirmed"] = len(entries)
        for i, deps in replay:
            for j in deps:
                edges += [i, j]
        return edges, info
    # The replay and the decoder disagree somewhere in this wave: take the decoder's lines and
    # attach each entry to the next execution of its wait line, each awaited line to its latest
    # execution before that which no earlier wait has taken.
    info["fallback"] = len(entries)
    by_line: dict[int, list[int]] = defaultdict(list)
    for i, line in enumerate(lines):
        by_line[line].append(i)
    taken: set[int] = set()
    pos = 0
    prev = None  # (wait index, awaited lines) of the entry before
    for wait_line, deps in entries:
        dep_lines = [d[0] for d in deps]
        execs = by_line.get(wait_line, [])
        if prev is not None and lines[prev[0]] == wait_line and not set(dep_lines) & set(prev[1]):
            i = prev[0]  # the other counter of the same s_waitcnt
        else:
            k = bisect_left(execs, pos)
            if k >= len(execs):
                continue
            i = execs[k]
            pos = i + 1
        prev = (i, dep_lines)
        for dl in dep_lines:
            cand = by_line.get(dl, [])
            k = bisect_left(cand, i) - 1
            while k >= 0 and cand[k] in taken:
                k -= 1
            if k >= 0:
                taken.add(cand[k])
                edges += [i, cand[k]]
    return edges, info


# A workgroup's waves are started one after the other onto this sequence of SIMDs, rotated by
# one for every following workgroup. Measured on a probe kernel whose wave index is readable
# from the trace (ITERATION.md, 2026-12-04): 41 workgroups, every rotation, no counter-example.
SIMD_LAUNCH_SEQ = (0, 2, 1, 3)


def workgroups(waves: list[dict], per_wg: int) -> tuple[list[list[int]], int]:
    """(workgroups, how many of them had to fall back).

    Indices of `waves` (all of one CU) grouped into workgroups: the SPI launches the waves of a
    workgroup one after the other, so in start order every `per_wg` of them are one. Inside a
    group the waves are put in SOFTWARE wave order (wave 0 of the workgroup first), which the
    probe kernel confirmed is the order they are started in. Two waves often start in the same
    clock, so the order is taken from the SIMD rotation above, anchored on the group's earliest
    wave; where that anchor is itself ambiguous the start order (ties by SIMD) is kept, which
    agreed with the probe on every one of its 196 waves."""
    order = sorted(range(len(waves)), key=lambda k: (waves[k]["begin"], waves[k]["simd"], waves[k]["slot"]))
    per_wg = max(per_wg, 1)
    groups, fallback = [], 0
    for k in range(0, len(order), per_wg):
        g = order[k : k + per_wg]
        ordered = _software_wave_order(waves, g)
        if ordered is None:
            ordered, fallback = g, fallback + 1
        groups.append(ordered)
    return groups, fallback


def _software_wave_order(waves: list[dict], g: list[int]) -> list[int] | None:
    """`g` sorted so that position k is the workgroup's wave k, or None when the rotation does
    not apply (a workgroup that is not one wave per SIMD, or no single earliest wave)."""
    n = len(SIMD_LAUNCH_SEQ)
    if len(g) != n:
        return None
    simds = [waves[i]["simd"] for i in g]
    if len(set(simds)) != n or any(s not in SIMD_LAUNCH_SEQ for s in simds):
        return None
    t0 = min(waves[i]["begin"] for i in g)
    first = [i for i in g if waves[i]["begin"] == t0]
    if len(first) != 1:
        return None
    base = SIMD_LAUNCH_SEQ.index(waves[first[0]]["simd"])
    return sorted(g, key=lambda i: (SIMD_LAUNCH_SEQ.index(waves[i]["simd"]) - base) % n)


def barrier_edges(waves: list[dict], groups: list[list[int]], text_of) -> tuple[list[int], dict]:
    """Barrier edges of the workgroups of one CU: flat [from wave, from instruction, to wave,
    to instruction, ...], from the last wave to arrive at a barrier to the ones it released.
    waves[k]["ins"] is the decoder's instruction list. Returns (edges, {"barriers", "groups",
    "bad_groups"})."""
    edges: list[int] = []
    info = {"barriers": 0, "groups": 0, "bad_groups": 0}
    for group in groups:
        per_wave = []
        for wi in group:
            per_wave.append(
                [i for i, x in enumerate(waves[wi]["ins"]) if isa.mnemonic(text_of(x[4])).startswith("s_barrier")]
            )
        if not per_wave or not per_wave[0] or len(group) < 2:
            continue
        info["groups"] += 1
        counts = {len(p) for p in per_wave}
        ok = len(counts) == 1
        if ok:
            for k in range(len(per_wave[0])):
                ends = [waves[wi]["ins"][p[k]][0] + waves[wi]["ins"][p[k]][3] for wi, p in zip(group, per_wave)]
                if max(ends) - min(ends) > BARRIER_TOLERANCE:
                    ok = False
                    break
        if not ok:
            info["bad_groups"] += 1
            continue
        for k in range(len(per_wave[0])):
            arrivals = [(waves[wi]["ins"][p[k]][0], wi, p[k]) for wi, p in zip(group, per_wave)]
            last = max(arrivals)
            info["barriers"] += 1
            for _t, wi, i in arrivals:
                if wi != last[1]:
                    edges += [last[1], last[2], wi, i]
    return edges, info
