#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""Compare instruction order and registers of a code object's hot loop with an expected listing.

    compare_listing.py --expected EXP.lst --got GOT            whole hot loop must equal EXP
    compare_listing.py --expected FRAG.lst --got GOT --fragment
                                                               FRAG must occur exactly once as a
                                                               contiguous run of the hot loop

GOT is a listing file (*.lst, the format of hotloop.py) or a code object, from
which the hot loop is extracted (--whole: the whole kernel function).

What is compared: the instructions and their operands, in order. Waits and
nops ('~' lines) are compared separately: a difference there is printed as a
NOTE and does not fail unless --strict-padding is given.

    --only REGEX        keep only instructions whose mnemonic matches (both sides),
                        e.g. 'v_mfma|ds_read|ds_write|buffer_load|s_barrier' for the anchors
    --mask-registers    compare order and immediates only: v12, v[4:7], s[4:7] become v?, s?
    --mnemonics-only    compare only which instruction comes when: operands are dropped

Exit status: 0 match, 1 difference (each difference names its instruction), 2 usage.
"""

import argparse
import difflib
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hotloop  # noqa: E402

_REG = re.compile(r"\b([vsa])(?:\d+|\[\d+:\d+\])(?!\w)")


def load(path: str, whole: bool):
    if path.endswith(".lst"):
        lines = open(path).read().splitlines()
    else:
        lines = hotloop.extract(path, whole=whole)["lines"]
    return hotloop.split(lines)


def prepare(insts, pad, only, mask, bare=False):
    """Apply --only / --mask-registers; padding indices are remapped to the kept instructions."""
    keep = [i for i, t in enumerate(insts) if not only or re.search(only, t.split()[0])]
    new_index = {old: new for new, old in enumerate(keep)}
    out = []
    for i in keep:
        t = insts[i]
        if bare:
            t = t.split()[0]
        elif mask:
            head, _, ops = t.partition(" ")
            t = head + (" " + _REG.sub(lambda m: m.group(1) + "?", ops) if ops else "")
        out.append(t)
    out_pad = []
    for after, asm in pad:
        prev = max((new_index[k] for k in keep if k <= after), default=-1)
        out_pad.append((prev, asm))
    return out, out_pad


def differences(expected, got):
    """One line per difference, naming the instruction; empty when equal."""
    out, removed, added = [], [], []
    for op, a0, a1, b0, b1 in difflib.SequenceMatcher(a=expected, b=got, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        paired = a1 - a0 if op == "replace" and a1 - a0 == b1 - b0 else 0
        for i in range(paired):
            was, now = expected[a0 + i], got[b0 + i]
            if was.split()[0] == now.split()[0]:
                out.append(f"registers/operands differ at {a0 + i}: expected '{was}', got '{now}'")
            else:
                removed.append((a0 + i, was))
                added.append((b0 + i, now))
        removed += [(i, expected[i]) for i in range(a0 + paired, a1)]
        added += [(j, got[j]) for j in range(b0 + paired, b1)]
    for i, text in removed:
        j = next((j for j, other in added if other == text), None)
        if j is None:
            out.append(f"missing: expected at {i} '{text}'")
            continue
        added.remove((j, text))
        if abs(i - j) == 1 and expected[j] == got[i]:
            lo, hi = sorted((i, j))
            out.append(f"order differs: swapped pair at {lo},{hi}: '{expected[lo]}' and '{expected[hi]}'")
        else:
            out.append(f"order differs: '{text}' expected at {i}, got at {j}")
    out += [f"unexpected: got at {j} '{text}'" for j, text in added]
    return out


def find_fragment(frag, got):
    """Start indices where frag occurs contiguously in got, and the best-aligned start otherwise."""
    n = len(frag)
    hits = [s for s in range(len(got) - n + 1) if got[s : s + n] == frag]
    if hits or len(got) < n:
        return hits, None
    score = lambda s: sum(1 for a, b in zip(frag, got[s : s + n]) if a == b)
    return hits, max(range(len(got) - n + 1), key=score)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--expected", required=True)
    ap.add_argument("--got", required=True)
    ap.add_argument("--fragment", action="store_true")
    ap.add_argument("--whole", action="store_true", help="GOT code object: use the whole function, not the hot loop")
    ap.add_argument("--only")
    ap.add_argument("--mask-registers", action="store_true")
    ap.add_argument("--mnemonics-only", action="store_true")
    ap.add_argument("--strict-padding", action="store_true")
    a = ap.parse_args(argv)

    exp, exp_pad = prepare(*load(a.expected, a.whole), a.only, a.mask_registers, a.mnemonics_only)
    got, got_pad = prepare(*load(a.got, a.whole), a.only, a.mask_registers, a.mnemonics_only)
    if not exp:
        print("FAIL: the expected listing has no instructions")
        return 1
    what = "fragment" if a.fragment else "listing"
    print(f"expected {a.expected}: {len(exp)} instructions, {len(exp_pad)} waits/nops")
    print(f"got      {a.got}: {len(got)} instructions, {len(got_pad)} waits/nops")

    start = 0
    if a.fragment:
        hits, best = find_fragment(exp, got)
        if len(hits) > 1:
            print(f"FAIL: the fragment occurs {len(hits)} times (at {hits}); it must identify one place")
            return 1
        if not hits:
            if best is None:
                print("FAIL: the fragment is longer than the listing")
                return 1
            window = got[best : best + len(exp)]
            print(f"FAIL: the fragment does not occur; closest window starts at instruction {best}:")
            for d in differences(exp, window):
                print("  " + d)
            return 1
        start = hits[0]
        got = got[start : start + len(exp)]
        # waits and nops between the fragment's instructions (not before its first, not after its last)
        got_pad = [(i - start, p) for i, p in got_pad if start <= i < start + len(exp) - 1]
        exp_pad = [(i, p) for i, p in exp_pad if 0 <= i < len(exp) - 1]
        print(f"fragment found once, at instruction {start}")
    else:
        diffs = differences(exp, got)
        if diffs:
            print(f"FAIL: {what} differs in {len(diffs)} place(s):")
            for d in diffs:
                print("  " + d)
            return 1

    rc = 0
    if exp_pad != got_pad:
        level = "FAIL" if a.strict_padding else "NOTE"
        print(f"{level}: waits and nops differ ({len(exp_pad)} expected, {len(got_pad)} got):")
        for i, p in exp_pad:
            if (i, p) not in got_pad:
                print(f"  expected after {i}: {p}")
        for i, p in got_pad:
            if (i, p) not in exp_pad:
                print(f"  got after {i}: {p}")
        rc = 1 if a.strict_padding else 0
    else:
        print(f"waits and nops: equal ({len(exp_pad)})")
    if rc == 0:
        print(f"PASS: {what} matches: {len(exp)} instructions, same order, same operands")
    return rc


if __name__ == "__main__":
    sys.exit(main())
