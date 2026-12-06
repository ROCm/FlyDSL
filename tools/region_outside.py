# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""``region_compare.py --outside``: is everything outside one region unchanged between two builds of a kernel?

    region_compare.py --outside ORIG.lst NEW.lst --orig-slice A:B --new-slice C:D [--waits]
    region_compare.py --outside ORIG.lst NEW.lst --orig-slice A:B --report R.json --region NAME [--waits]

ORIG.lst is the whole-function listing of the kernel as it was, NEW.lst the same kernel holding the region (both
from the skill's ``hotloop.py <code object> --whole --out X.lst``). A:B is the stretch of ORIG that became the
region, C:D the region in NEW: instruction indices of the whole function, waits and nops not counted, both ends
included (the numbering of ``hotloop.py --whole --slice A:B``). Instead of C:D, ``--report`` (the
``*.regions.json`` that the build of NEW wrote) and ``--region`` find the region in NEW: the instructions its
report lists must occur exactly once in NEW, in one run (branch operands are not compared).

Outside = ORIG before A and after B against NEW before C and after D. A branch operand ``@k`` is renamed: a target
in the region by its offset there, one outside by the instruction there and which of the outside instructions of that
text it is. So a region of another length, or an instruction that crossed it, does not show as a change of every
branch behind it. A branch from outside into the region is compared by the place of its target in the region, not by
the instruction there: the region's own edits are counted apart (below).

Verdicts, on the instructions (waits and nops, the ``~`` lines, are compared apart):

    EQUAL       the same instructions, the same registers, the same order, the same ones in front of the region
                and behind it
    REORDERED   the same instructions in another order (a region can move the compiler's code around it), or one
                crossed the region: a line ``crossed the region: <instruction> (in front -> behind)`` each
    REGISTERS   the same mnemonics in the same order and the same ones on each side, other registers or operands
    DIFFERENT   instructions added or removed, or order and registers both differ (the code around a lifted region
                can be scheduled and allocated anew), or instructions crossed the region and registers changed

Under DIFFERENT a crossing is named by mnemonic, as registers changed and no instruction text matches: a line
``crossed the region: <k> instructions by mnemonic (<a> in front -> behind, <b> behind -> in front)`` when the
mnemonics in front of the region (or behind it) differ as multisets, then up to five mnemonics with their counts.

Under every verdict but EQUAL a line ``outside: <n> instructions, <a> added, <r> removed`` counts by mnemonic
against ORIG's n outside instructions; 0 added and 0 removed means nothing was added or removed: the code moved.
Where the outside instructions differ, a line ``differences: <m> moved, <c> changed, <a> added, <r> removed``
follows, then one row per instruction that is not in its place (the first 20), tagged by the same four words:
``moved`` the same text at another place, ``changed`` the same mnemonic with other operands, ``added`` only in NEW,
``removed`` only in ORIG. Its added and removed are the ones above.

The ``~`` lines in front of each outside instruction are compared under every verdict: an instruction matched in
order with its own, a stretch that does not match as one. They are reported, and
decide the result only with ``--waits``. The ``~`` lines in front of the region's first instruction
belong to the region. Inside the region the tool counts the instructions edited against the stretch A:B, one
for each instruction moved, changed, added or removed (the same four words), and names the four counts.

Exit status: 0 EQUAL (with ``--waits``: and the same waits and nops); 1 any other verdict, or an input that cannot
be read or does not fit the slices; 2 usage.
"""

import argparse
import difflib
import json
import re
from collections import Counter

_BRANCH_TARGET = re.compile(r"@(\d+)\b")
_SHOW = 20  # differences printed; the first ones locate the change


def _fail(text):
    """Bad input: exit status 1 with one line."""
    raise SystemExit(f"region_compare: {text}")


def read_listing(path):
    """``(instructions, the ~ lines in front of each, the ~ lines behind the last)`` of a listing."""
    insts, waits, pending = [], [], []
    try:
        f = open(path, encoding="utf-8", errors="replace")
    except OSError as exc:
        _fail(f"cannot read {path}: {exc.strerror}. fix: give the path of a listing written by hotloop.py --out")
    with f:
        for raw in f:
            line = " ".join(raw.split())
            if not line or line.startswith("#"):
                continue
            if line.startswith("~"):
                pending.append(line)
                continue
            insts.append(line)
            waits.append(tuple(pending))
            pending = []
    if not insts:
        _fail(f"no instruction in {path}. fix: give a listing written by hotloop.py <code object> --whole --out FILE")
    return insts, waits, tuple(pending)


def slice_arg(text):
    """``A:B`` as two integers; argparse turns a ValueError into a usage error."""
    m = re.match(r"^(\d+):(\d+)$", text)
    if not m or int(m.group(1)) > int(m.group(2)):
        raise argparse.ArgumentTypeError(f"{text!r} is not FIRST:LAST (two instruction indices, FIRST <= LAST)")
    return int(m.group(1)), int(m.group(2))


def _check_slice(span, n, option, path):
    if span[1] >= n:
        _fail(
            f"{option} {span[0]}:{span[1]} does not lie in {path}, which has instructions 0:{n - 1}. fix: count "
            "the instructions of the whole-function listing from 0, waits and nops not counted"
        )
    return span


def _mnemonic(inst):
    return inst.split()[0]


def _entry_ok(entry):
    if not isinstance(entry, dict) or not isinstance(entry.get("listing") or [], list):
        return False
    return all(isinstance(x, dict) and isinstance(x.get("asm", ""), str) for x in entry.get("listing") or ())


def find_region(insts, path, name):
    """``(first, last)`` of the region ``name`` of the report at ``path`` in the instructions of NEW."""
    try:
        with open(path, encoding="utf-8") as f:
            report = json.load(f)
    except (OSError, ValueError) as exc:
        _fail(f"cannot read the region report {path}: {exc}. fix: give the *.regions.json that the build of NEW wrote")
    entries = report.get("regions") if isinstance(report, dict) else None
    if not isinstance(entries, list):
        _fail(f"{path} is not a region report. fix: give the *.regions.json that the build of NEW wrote")
    bad = next((k for k, e in enumerate(entries) if not _entry_ok(e)), None)
    if bad is not None:
        _fail(
            f'entry {bad} under "regions" of {path} is not a region entry (an object whose listing holds objects '
            "with an asm text). fix: give the *.regions.json that the build of NEW wrote, unedited"
        )
    found = [e for e in entries if e.get("name") == name]
    if len(found) != 1:
        names = ", ".join(sorted({str(e.get("name")) for e in entries})) or "none"
        _fail(
            f"{len(found)} region entries named {name!r} in {path} (names: {names}). fix: give one of the names; a "
            "region in several parts has no single stretch: give --new-slice"
        )
    body = []
    for entry in found[0].get("listing") or ():
        asm = " ".join(entry.get("asm", "").split("//")[0].split())
        if asm and not asm.startswith(("s_waitcnt", "s_wait_", "s_nop")):
            body.append(asm)
    if not body:
        _fail(f"region {name!r} of {path} lists no instruction. fix: give --new-slice")

    def key(inst):
        # A branch operand is a label in the report and an index in the listing.
        return _mnemonic(inst) if _mnemonic(inst).startswith(("s_branch", "s_cbranch")) else inst

    want = [key(i) for i in body]
    have = [key(i) for i in insts]
    hits = [k for k in range(len(have) - len(want) + 1) if have[k : k + len(want)] == want]
    if len(hits) != 1:
        _fail(
            f"the {len(want)} instructions of region {name!r} occur {len(hits)} times in a run in NEW. fix: give "
            "--new-slice, or the report of the build that NEW was listed from"
        )
    return hits[0], hits[0] + len(want) - 1


def _targets(insts, first, last):
    """The name of each instruction index as a branch target.

    In the region: its offset there. Outside: its text and which outside instruction of that text it is, so moving
    another instruction across the region, which shifts every index behind it, does not rename the target.
    """
    seen = Counter()
    names = []
    for k, inst in enumerate(insts):
        if first <= k <= last:
            names.append(f"@region{k - first}")
            continue
        text = _BRANCH_TARGET.sub("@", inst)
        names.append(f"@({text} #{seen[text]})")
        seen[text] += 1
    return names


def _rename_branches(inst, names):
    return _BRANCH_TARGET.sub(lambda m: names[int(m.group(1))] if int(m.group(1)) < len(names) else "@end", inst)


def _split(insts, waits, first, last):
    """``(outside instructions, their ~ lines, where each one is, region instructions)``."""
    names = _targets(insts, first, last)
    seq = [_rename_branches(i, names) for i in insts]
    where = [f"before {k}" for k in range(first)] + [f"after {k}" for k in range(len(insts) - last - 1)]
    return seq[:first] + seq[last + 1 :], waits[:first] + waits[last + 1 :], where, seq[first : last + 1]


_CLASSES = ("moved", "changed", "added", "removed")


def classify(x, y):
    """``[(class, index in x or None, index in y or None)]``: each instruction not matched in order, in NEW's order.

    The instructions the order match leaves over are paired on their own: the same text first (``moved``), then the
    same mnemonic (``changed``); what is left is ``removed`` (ORIG) or ``added`` (NEW). A move is one row, not an
    instruction removed at one place and added at another, and the added and removed left over are the ones that
    :func:`added_removed` counts by mnemonic. The pairs that share most operands, then the nearest, are taken first,
    so a changed register pairs with the instruction it was.
    """
    left_x, free = [], []  # (index, the place in NEW it stands at or in front of)
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, x, y, autojunk=False).get_opcodes():
        if tag != "equal":
            left_x += [(i, min(j1 + i - i1, j2)) for i in range(i1, i2)]
            free += range(j1, j2)
    rows = []
    for cls, key in (("moved", lambda inst: inst), ("changed", _mnemonic)):
        # Over all pairs at once: the best pair is taken first, whichever of its two instructions comes first.
        pairs = sorted(
            (-len(set(x[i].split()[1:]) & set(y[j].split()[1:])), abs(j - at), n, j)
            for n, (i, at) in enumerate(left_x)
            for j in free
            if key(y[j]) == key(x[i])
        )
        taken = {}
        for _shared, _far, n, j in pairs:
            if n not in taken and j not in taken.values():
                taken[n] = j
        rows += [(j, cls, left_x[n][0], j) for n, j in taken.items()]
        free = [j for j in free if j not in taken.values()]
        left_x = [entry for n, entry in enumerate(left_x) if n not in taken]
    rows += [(at, "removed", i, None) for i, at in left_x] + [(j, "added", None, j) for j in free]
    return [(cls, i, j) for _at, cls, i, j in sorted(rows, key=lambda r: (r[0], r[2] is None))]


def counts(rows):
    """The four counts of :func:`classify` rows, in the order of their words."""
    have = Counter(cls for cls, _i, _j in rows)
    return [(have[cls], cls) for cls in _CLASSES]


def _differences(x, y, wx, wy):
    rows = classify(x, y)
    if not rows:  # the same sequence: only a crossing of the region, named on its own lines
        return []
    lines = ["differences: " + ", ".join(f"{n} {cls}" for n, cls in counts(rows))]
    for cls, i, j in rows:
        if len(lines) > _SHOW:
            return lines + ["  ..."]
        o = f"{wx[i]:<12} {x[i]}" if i is not None else "-"
        n = f"{wy[j]:<12} {y[j]}" if j is not None else "-"
        lines.append(f"  {cls:<8} orig: {o:<60} new: {n}")
    return lines


def _wait_differences(x, y, wx, wy, where):
    """``[(where, orig waits, new waits)]``: the ``~`` lines in front of the outside instructions, ORIG against NEW.

    The outside instructions are matched in order first (as :func:`_differences` does): a matched instruction is
    compared with its own waits, a stretch that does not match as one, so code added or moved does not shift every
    wait behind it.
    """
    found = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, x, y, autojunk=False).get_opcodes():
        if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1):
            found += [(where[i1 + k], wx[i1 + k], wy[j1 + k]) for k in range(i2 - i1) if wx[i1 + k] != wy[j1 + k]]
            continue
        p, q = [w for k in range(i1, i2) for w in wx[k]], [w for k in range(j1, j2) for w in wy[k]]
        if p != q:
            found.append((where[i1] if i1 < len(where) else "end", p, q))
    return found


def crossings(orig_before, orig_after, new_before, new_after):
    """``[(instruction, "in front -> behind" | "behind -> in front")]``: the instructions that crossed the region.

    One in front of the region in ORIG and behind it in NEW keeps the order of the outside instructions read as one
    sequence, yet the code in front of the region is not the same: that is no EQUAL.
    """
    went = (Counter(orig_before) - Counter(new_before)) & (Counter(new_after) - Counter(orig_after))
    came = (Counter(orig_after) - Counter(new_after)) & (Counter(new_before) - Counter(orig_before))
    found = []
    for moved, seq, way in ((went, orig_before, "in front -> behind"), (came, orig_after, "behind -> in front")):
        for inst in seq:
            if moved[inst] > 0:
                moved[inst] -= 1
                found.append((inst, way))
    return found


def crossings_by_mnemonic(orig_before, orig_after, new_before, new_after):
    """``(went, came)``: Counters of the mnemonics that crossed the region in front -> behind and behind -> in front.

    A lift in place reallocates the registers around the region, so an instruction that crossed it rarely keeps its
    text; its mnemonic shows where it went.
    """
    ob, oa, nb, na = (Counter(_mnemonic(i) for i in seq) for seq in (orig_before, orig_after, new_before, new_after))
    return (ob - nb) & (na - oa), (oa - na) & (nb - ob)


def added_removed(orig, new):
    """``(added, removed)``: the outside instructions of NEW against those of ORIG, counted by mnemonic."""
    o, n = Counter(_mnemonic(i) for i in orig), Counter(_mnemonic(i) for i in new)
    return sum((n - o).values()), sum((o - n).values())


def verdict(orig, new, crossed=(), moved=False):
    """The verdict on two lists of outside instructions; ``crossed`` from :func:`crossings`, ``moved`` whether
    :func:`crossings_by_mnemonic` found any."""
    if orig == new and not crossed:
        return "EQUAL"
    if Counter(orig) == Counter(new):
        return "REORDERED"
    if not moved and [_mnemonic(i) for i in orig] == [_mnemonic(i) for i in new]:
        return "REGISTERS"
    return "DIFFERENT"


def parser():
    ap = argparse.ArgumentParser(
        prog="region_compare.py --outside",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("orig", metavar="ORIG.lst", help="whole-function listing of the kernel without the region")
    ap.add_argument("new", metavar="NEW.lst", help="whole-function listing of the kernel with the region")
    ap.add_argument(
        "--orig-slice", required=True, type=slice_arg, metavar="A:B", help="the stretch of ORIG that became the region"
    )
    ap.add_argument("--new-slice", type=slice_arg, metavar="C:D", help="the region in NEW")
    ap.add_argument(
        "--report", metavar="R.json", help="the region report of the build of NEW, to find the region in it"
    )
    ap.add_argument("--region", metavar="NAME", help="the region's name in --report")
    ap.add_argument("--waits", action="store_true", help="the waits and nops outside decide the result too")
    return ap


def main(argv):
    ap = parser()
    args = ap.parse_args(argv)
    if (args.new_slice is None) == (args.report is None):
        ap.error("give --new-slice, or --report with --region; not both, not neither")
    if (args.report is None) != (args.region is None):
        ap.error("--report and --region go together")

    oi, ow, otail = read_listing(args.orig)
    ni, nw, ntail = read_listing(args.new)
    a, b = _check_slice(args.orig_slice, len(oi), "--orig-slice", args.orig)
    if args.report:
        c, d = find_region(ni, args.report, args.region)
    else:
        c, d = _check_slice(args.new_slice, len(ni), "--new-slice", args.new)
    ox, owx, owhere, oreg = _split(oi, ow, a, b)
    nx, nwx, nwhere, nreg = _split(ni, nw, c, d)

    crossed = crossings(ox[:a], ox[a:], nx[:c], nx[c:])
    went, came = crossings_by_mnemonic(ox[:a], ox[a:], nx[:c], nx[c:])
    found = verdict(ox, nx, crossed, bool(went or came))
    wait_diff = _wait_differences(ox, nx, owx, nwx, owhere)
    if otail != ntail:
        wait_diff.append(("end", otail, ntail))
    edits = counts(classify(oreg, nreg))
    edited = sum(n for n, _cls in edits)
    ok = found == "EQUAL" and not (args.waits and wait_diff)

    print(
        f"outside the region: {len(ox)} instructions in ORIG ({a} before, {len(oi) - b - 1} after), "
        f"{len(nx)} in NEW ({c} before, {len(ni) - d - 1} after)"
    )
    named = f" ({', '.join(f'{n} {cls}' for n, cls in edits)})" if edited else ""
    print(
        f"region: ORIG {a}:{b} ({len(oreg)} instructions), NEW {c}:{d} ({len(nreg)} instructions), {edited} edited"
        f"{named}"
    )
    print(f"verdict outside: {found}")
    if found != "EQUAL":
        added, removed = added_removed(ox, nx)
        print(f"outside: {len(ox)} instructions, {added} added, {removed} removed")
        if found == "REORDERED":
            for inst, way in crossed:
                print(f"crossed the region: {inst} ({way})")
            if ox != nx:
                print(f"the same {len(ox)} instructions in another order; the first places that differ:")
        elif went or came:
            a_n, b_n = sum(went.values()), sum(came.values())
            print(
                f"crossed the region: {a_n + b_n} instructions by mnemonic ({a_n} in front -> behind, "
                f"{b_n} behind -> in front)"
            )
            ways = [(n, m, "in front -> behind") for m, n in went.items()]
            ways += [(n, m, "behind -> in front") for m, n in came.items()]
            for n, m, way in sorted(ways, key=lambda x: (-x[0], x[1], x[2]))[:5]:
                print(f"  {n} {m} ({way})")
        for line in _differences(ox, nx, owhere, nwhere):
            print(line)
    if not wait_diff:
        print("waits and nops outside: equal")
    else:
        gate = "" if args.waits else " (reported, not gated; --waits gates them)"
        print(f"waits and nops outside: differ at {len(wait_diff)} places{gate}")
    for where, p, q in wait_diff[:_SHOW]:
        print(f"  {where:<12} orig: {'; '.join(p) or '-'} | new: {'; '.join(q) or '-'}")
    print(f"result: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1
