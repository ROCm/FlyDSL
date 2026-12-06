#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""Wait and nop counters of a hot-loop listing (hotloop.py's format; ``hotloop.py --json`` holds them too).

    waitnop.py LISTING.lst [--report R.json]

Prints one JSON object, the ``waits_nops`` key of ``hotloop.py --json``:

    nops_by_next      {KEY: {nop_lines, nop_cycles, with_nop_in_front}}: each nop under the next line that is not a nop
                      (an instruction or a wait); KEY is its mnemonic, with " lds" for a load into LDS
                      ("buffer_load_dword lds", "global_load_lds_dwordx4 lds"), or "end" when nothing follows;
                      with_nop_in_front counts the instructions of KEY whose line just before is a nop
    waits_by_counter  {COUNTER: {waits, by_value}}: each wait under every counter it names: vmcnt, lgkmcnt,
                      expcnt of s_waitcnt, X of s_waitcnt_X and s_wait_X; by_value {"0": n, ...}
    per_loop          the same two per loop of the listing: {first, last, ...}, instruction indices from the loop
                      head (the target of a backward branch) to the last branch back to it, ordered by head:
                      several branches back to one head are one loop. The '~' lines in front of the head are left
                      out (a branch to a wait lands on the next instruction in the listing, so whether they run
                      once or every time round is not known)
    per_region        with --report (a *.regions.json of the build the listing is from): the same two per region part,
                      {name, part, first, last, located, ...}, in code order; the '~' lines in front of a part's
                      first instruction belong to it. A part is located only when its instructions occur once in
                      the listing, in one run, apart from every other part; else located is false, first and last
                      null, and nothing is counted for it (a part as short as one s_barrier occurs many times)

A count by neighbour is a count, not a cause: a nop is counted under the instruction behind it because that is where
it stands, not because that instruction needed it (the hazard can lie with an instruction before the nop).
Instruction indices count from 0 without waits and nops, as ``hotloop.py --slice`` does.
"""

import argparse
import json
import re
import sys
from collections import Counter

NOTE = "counted by neighbour: the instruction behind a nop says where it stands, not why the compiler put it there"
_COUNTER = re.compile(r"(\w+)\((\d+)\)")


def _is_nop(text):
    return text.split()[0] == "s_nop"


def _is_wait(text):
    m = text.split()[0]
    return m.startswith("s_waitcnt") or (m.startswith("s_wait_") and m not in ("s_wait_event", "s_wait_idle"))


def _key(text):
    words = text.replace(",", " ").split()
    into_lds = words[0].startswith("global_load_lds") or "lds" in words[1:]  # the lds operand, or lds in the name
    return words[0] + " lds" if words[0].startswith(("buffer_load", "global_load")) and into_lds else words[0]


def _cycles(text):
    words = text.split()
    return int(words[1], 0) + 1 if len(words) > 1 else 1


def _counters(text):
    """``[(counter, value)]`` of one wait line."""
    words = text.replace(",", " ").split()
    if words[0] == "s_waitcnt":
        found = [(c, int(v)) for c, v in _COUNTER.findall(text)]
        return found or [("s_waitcnt " + " ".join(words[1:]), None)]
    counter = words[0][len("s_waitcnt_") :] if words[0].startswith("s_waitcnt_") else words[0][len("s_wait_") :]
    try:
        return [(counter, int(words[-1], 0))]
    except ValueError:
        return [(counter, None)]


def read(lines):
    """``[(text, is ~ line)]`` of listing lines, comments dropped."""
    out = []
    for raw in lines:
        line = " ".join(raw.split())
        if not line or line.startswith("#"):
            continue
        pad = line.startswith("~")
        out.append((line[1:].strip() if pad else line, pad))
    return out


def count(rows):
    """``nops_by_next`` and ``waits_by_counter`` of listing rows."""
    nops, cycles, front = Counter(), Counter(), Counter()
    by_counter = {}
    pending = []
    previous_nop = False
    for text, pad in rows:
        if pad and _is_nop(text):
            pending.append(_cycles(text))
            previous_nop = True
            continue
        key = _key(text)
        nops[key] += len(pending)
        cycles[key] += sum(pending)
        front[key] += previous_nop
        pending, previous_nop = [], False
        if pad and _is_wait(text):
            for counter, value in _counters(text):
                entry = by_counter.setdefault(counter, {"waits": 0, "by_value": Counter()})
                entry["waits"] += 1
                entry["by_value"][str(value)] += 1
    if pending:
        nops["end"] += len(pending)
        cycles["end"] += sum(pending)
    by_next = {
        k: {"nop_lines": nops[k], "nop_cycles": cycles[k], "with_nop_in_front": front[k]}
        for k in sorted(nops)
        if nops[k]
    }
    waits = {
        c: {"waits": e["waits"], "by_value": dict(sorted(e["by_value"].items(), key=lambda kv: _num(kv[0])))}
        for c, e in sorted(by_counter.items())
    }
    return {"nops_by_next": by_next, "waits_by_counter": waits}


def _num(text):
    return int(text) if text.isdigit() else 1 << 30


def _index(rows):
    """Instruction index of each row: a '~' row takes the index of the instruction behind it."""
    out, n = [], 0
    for _, pad in rows:
        out.append(n)
        n += not pad
    return out, n


def _segment(rows, at, first, last, lead=True):
    """Rows of instructions first..last and the '~' rows between them, and in front of first when ``lead``."""
    return [r for r, k in zip(rows, at) if first <= k <= last and (lead or k > first or not r[1])]


def loops(rows):
    """``(head, last back edge)`` instruction indices of every loop, by head.

    One loop can have several backward branches to its head (a conditional one and an unconditional one behind
    it); they make one loop, which ends at the last of them."""
    last, n = {}, 0
    for text, pad in rows:
        if pad:
            continue
        m = re.match(r"^s_c?branch\w* @(\d+)$", text)
        if m and int(m.group(1)) <= n:
            last[int(m.group(1))] = n
        n += 1
    return sorted(last.items())


def _body_key(text):
    # A branch operand is a label in the report and an index in the listing.
    return text.split()[0] if text.startswith(("s_branch", "s_cbranch")) else text


def regions(rows, report):
    """``[(name, part, first, last)]`` of the region parts of a report, in code order; first is None for a part
    that cannot be placed without doubt.

    Neither the order of the parts in the report nor their numbers say where they lie in the code, so a part is
    placed only by its own instructions: one run of them in the listing, overlapping no other placed part."""
    insts = [_body_key(t) for t, pad in rows if not pad]
    found = []
    for entry in report.get("regions") or ():
        body = []
        for line in entry.get("listing") or ():
            asm = " ".join(line.get("asm", "").split("//")[0].split())
            if asm and not _is_nop(asm) and not _is_wait(asm):
                body.append(_body_key(asm))
        if body:
            hits = [k for k in range(len(insts) - len(body) + 1) if insts[k : k + len(body)] == body]
            span = (hits[0], hits[0] + len(body) - 1) if len(hits) == 1 else None
            found.append((entry.get("name"), entry.get("part"), span))
    spans = [s for _, _, s in found if s]
    out = []
    for name, part, span in found:
        alone = span and not any(o is not span and o[0] <= span[1] and span[0] <= o[1] for o in spans)
        out.append((name, part, *(span if alone else (None, None))))
    located = sorted((r for r in out if r[2] is not None), key=lambda r: r[2])
    return located + [r for r in out if r[2] is None]


def waits_nops(lines, report=None):
    """The counter set of a listing: the ``waits_nops`` key of ``hotloop.py --json``."""
    rows = read(lines)
    at, _ = _index(rows)
    result = {"note": NOTE, **count(rows)}
    result["per_loop"] = [
        {"first": a, "last": b, **count(_segment(rows, at, a, b, lead=False))} for a, b in loops(rows)
    ]
    if report is not None:
        result["per_region"] = [
            {
                "name": name,
                "part": part,
                "first": a,
                "last": b,
                "located": a is not None,
                **(count(_segment(rows, at, a, b)) if a is not None else {}),
            }
            for name, part, a, b in regions(rows, report)
        ]
    return result


def load_report(path):
    try:
        with open(path, encoding="utf-8") as f:
            report = json.load(f)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"waitnop: cannot read {path}: {exc}. fix: give the *.regions.json of the build")
    if not isinstance(report, dict) or not isinstance(report.get("regions"), list):
        raise SystemExit(f"waitnop: {path} is not a region report. fix: give the *.regions.json of the build")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("listing", metavar="LISTING.lst", help="a listing written by hotloop.py --out")
    ap.add_argument("--report", metavar="R.json", help="the region report of the build, for per_region")
    a = ap.parse_args(argv)
    try:
        with open(a.listing, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except OSError as exc:
        raise SystemExit(f"waitnop: cannot read {a.listing}: {exc.strerror}. fix: give a listing of hotloop.py --out")
    report = load_report(a.report) if a.report else None
    json.dump(waits_nops(lines, report), sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
