# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""tools/region_compare.py --outside: the rows of differences and the counts say the same thing.

Plain Python on a small listing written here. A move is one row tagged ``moved``, and the region line counts a move
once, so code that only moved shows no row that reads as an instruction added or removed.
"""

import re

import pytest
from test_region_outside import _outside

pytestmark = pytest.mark.l0_backend_agnostic

ORIG = [
    "s_load_dwordx2 s[0:1], s[4:5], 0x0",  # 0
    "v_mov_b32_e32 v1, 0",  # 1
    "v_mov_b32_e32 v2, 1",  # 2
    "v_add_u32_e32 v3, v1, v2",  # 3: the region 3:7
    "v_mul_lo_u32 v4, v3, v3",  # 4
    "v_add_u32_e32 v5, v4, v1",  # 5
    "v_sub_u32_e32 v6, v5, v2",  # 6
    "v_lshlrev_b32_e32 v7, 2, v6",  # 7
    "v_mov_b32_e32 v8, v7",  # 8
    "v_mov_b32_e32 v9, v8",  # 9
    "global_store_dword v[0:1], v9, off",  # 10
    "s_endpgm",  # 11
]
SLICES = ("--orig-slice", "3:7", "--new-slice", "3:7")
WORDS = ("moved", "changed", "added", "removed")


def _rows(out):
    """The tag of each row of differences, and the counts its header line gives."""
    lines = out.splitlines()
    (header,) = [line for line in lines if line.startswith("differences: ")]
    said = {word: int(n) for n, word in re.findall(r"(\d+) (\w+)", header)}
    tags = [line.split()[0] for line in lines if re.match(r"  \S+ +orig: ", line)]
    return tags, said


def _outside_counts(out):
    (line,) = [line for line in out.splitlines() if line.startswith("outside: ")]
    added, removed = re.match(r"outside: \d+ instructions, (\d+) added, (\d+) removed$", line).groups()
    return int(added), int(removed)


def test_two_moves_outside_are_two_moved_rows_under_0_added(tmp_path):
    new = list(ORIG)
    new[1], new[2] = new[2], new[1]
    new[9], new[10] = new[10], new[9]
    rc, verdict, out, _ = _outside(tmp_path, new, *SLICES, orig_lines=ORIG)
    assert (rc, verdict) == (1, "REORDERED")
    assert _outside_counts(out) == (0, 0)
    tags, said = _rows(out)
    assert tags == ["moved", "moved"]
    assert said == {"moved": 2, "changed": 0, "added": 0, "removed": 0}


def test_two_moves_in_the_region_are_two_edits(tmp_path):
    new = ORIG[:3] + [ORIG[5], ORIG[3], ORIG[4], ORIG[7], ORIG[6]] + ORIG[8:]
    rc, verdict, out, _ = _outside(tmp_path, new, *SLICES, orig_lines=ORIG)
    assert (rc, verdict) == (0, "EQUAL")
    want = (
        "region: ORIG 3:7 (5 instructions), NEW 3:7 (5 instructions), 2 edited (2 moved, 0 changed, 0 added, 0 removed)"
    )
    assert want in out.splitlines()


def test_an_unedited_region_line_names_no_counts(tmp_path):
    rc, _verdict, out, _ = _outside(tmp_path, ORIG, *SLICES, orig_lines=ORIG)
    assert rc == 0
    assert "region: ORIG 3:7 (5 instructions), NEW 3:7 (5 instructions), 0 edited" in out.splitlines()


def test_a_changed_register_pairs_with_the_instruction_it_was(tmp_path):
    new = [line for line in ORIG if line != "v_mov_b32_e32 v2, 1"]
    new[new.index("v_mov_b32_e32 v8, v7")] = "v_mov_b32_e32 v18, v7"
    new.insert(new.index("s_endpgm"), "v_or_b32_e32 v10, v9, v9")
    rc, verdict, out, _ = _outside(tmp_path, new, "--orig-slice", "3:7", "--new-slice", "2:6", orig_lines=ORIG)
    assert (rc, verdict) == (1, "DIFFERENT")
    lines = out.splitlines()
    rows = {line.split()[0]: line for line in lines if re.match(r"  \S+ +orig: ", line)}
    assert sorted(rows) == ["added", "changed", "removed"]
    assert "v_mov_b32_e32 v8, v7" in rows["changed"] and "v_mov_b32_e32 v18, v7" in rows["changed"]
    assert "v_mov_b32_e32 v2, 1" in rows["removed"] and "v_or_b32_e32" in rows["added"]


@pytest.mark.parametrize(
    "edit",
    ["swap", "register", "removed", "added", "crossed with new registers", "moved and changed"],
)
def test_the_rows_count_what_the_outside_line_counts(tmp_path, edit):
    new, new_slice = list(ORIG), "3:7"
    if edit == "swap":
        new[8], new[9] = new[9], new[8]
    elif edit == "register":
        new[9] = "v_mov_b32_e32 v19, v8"
    elif edit == "removed":
        del new[1]
        new_slice = "2:6"
    elif edit == "added":
        new.insert(11, "v_or_b32_e32 v10, v9, v9")
    elif edit == "crossed with new registers":
        new = ORIG[:1] + ORIG[2:8] + ["v_mov_b32_e32 v11, 0"] + ORIG[8:]
        new_slice = "2:6"
    else:
        new[1], new[2] = new[2], "v_mov_b32_e32 v21, 0"
    rc, verdict, out, _ = _outside(tmp_path, new, "--orig-slice", "3:7", "--new-slice", new_slice, orig_lines=ORIG)
    assert rc == 1 and verdict != "EQUAL"
    tags, said = _rows(out)
    assert {word: tags.count(word) for word in WORDS} == said
    assert set(tags) <= set(WORDS)
    assert (said["added"], said["removed"]) == _outside_counts(out)


def test_a_crossing_alone_prints_no_rows(tmp_path):
    # The outside instructions read as one sequence are the same: the crossing line names the change, no row does.
    new = ORIG[:2] + ORIG[3:8] + [ORIG[2]] + ORIG[8:]
    rc, verdict, out, _ = _outside(tmp_path, new, "--orig-slice", "3:7", "--new-slice", "2:6", orig_lines=ORIG)
    assert (rc, verdict) == (1, "REORDERED")
    assert f"crossed the region: {ORIG[2]} (in front -> behind)" in out.splitlines()
    assert not [line for line in out.splitlines() if line.startswith("differences") or " orig: " in line]
