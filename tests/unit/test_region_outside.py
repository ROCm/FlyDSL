# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""tools/region_compare.py --outside: the code outside one region, between two listings of a kernel.

Plain Python on small listings written here: ORIG is a kernel as it was, NEW the same kernel with the stretch 4:9
lifted in place (two of its instructions edited and one added, so every branch behind it moves by one). Each
control changes NEW in one place and must give its verdict and exit status.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.l0_backend_agnostic

TOOL = Path(__file__).resolve().parents[2] / "tools" / "region_compare.py"

# Whole-function listing as hotloop.py --whole writes it: '~' lines are waits and nops, '@k' a branch target
# (index of an instruction, waits and nops not counted).
ORIG = [
    "# hot-loop listing v1",
    "s_load_dwordx4 s[0:3], s[4:5], 0x0",  # 0
    "~ s_waitcnt lgkmcnt(0)",
    "v_mov_b32_e32 v1, s0",  # 1
    "s_cbranch_scc1 @14",  # 2: from before the region to behind it
    "v_add_u32_e32 v2, v1, v1",  # 3
    "ds_read_b128 v[4:7], v2",  # 4: the region 4:9
    "~ s_waitcnt lgkmcnt(0)",
    "v_mfma_f32_16x16x16_f16 a[0:3], v[4:5], v[6:7], a[0:3]",  # 5
    "v_add_u32_e32 v3, 64, v2",  # 6
    "ds_read_b128 v[8:11], v3",  # 7
    "v_mfma_f32_16x16x16_f16 a[0:3], v[8:9], v[10:11], a[0:3]",  # 8
    "s_cbranch_scc0 @5",  # 9: inside the region
    "v_mov_b32_e32 v12, v4",  # 10
    "v_add_u32_e32 v13, v12, v1",  # 11
    "~ s_nop 1",
    "global_store_dword v[0:1], v13, off",  # 12
    "s_cbranch_scc1 @3",  # 13: from behind the region to before it
    "s_endpgm",  # 14
]
SLICE = "4:9"


def lifted():
    """ORIG with 4:9 lifted in place: 5 and 7 edited, one instruction added after 7; NEW's region is 4:10."""
    new = list(ORIG)
    new[new.index("v_mfma_f32_16x16x16_f16 a[0:3], v[4:5], v[6:7], a[0:3]")] = (
        "v_mfma_f32_16x16x16_f16 a[4:7], v[4:5], v[6:7], a[4:7]"
    )
    at = new.index("ds_read_b128 v[8:11], v3")
    new[at] = "ds_read_b128 v[8:11], v3 offset:16"
    new.insert(at + 1, "v_mov_b32_e32 v0, v0")
    new[new.index("s_cbranch_scc1 @14")] = "s_cbranch_scc1 @15"
    return new


def _write(tmp_path, name, lines):
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def _outside(tmp_path, new_lines, *options, orig_lines=ORIG):
    orig = _write(tmp_path, "orig.lst", orig_lines)
    new = _write(tmp_path, "new.lst", new_lines)
    done = subprocess.run(
        [sys.executable, "-B", str(TOOL), "--outside", orig, new, *options],
        capture_output=True,
        text=True,
        timeout=60,
    )
    verdict = [line.split(": ", 1)[1] for line in done.stdout.splitlines() if line.startswith("verdict outside: ")]
    return done.returncode, (verdict[0] if verdict else None), done.stdout, done.stderr


def _swap(lines, a, b):
    out = list(lines)
    i, j = out.index(a), out.index(b)
    out[i], out[j] = out[j], out[i]
    return out


def test_lifted_in_place_the_outside_is_equal_and_the_edits_inside_are_counted(tmp_path):
    rc, verdict, out, _ = _outside(tmp_path, lifted(), "--orig-slice", SLICE, "--new-slice", "4:10")
    assert (rc, verdict) == (0, "EQUAL")
    # The branch from before the region to behind it moved from @14 to @15 and is not a difference.
    assert "region: ORIG 4:9 (6 instructions), NEW 4:10 (7 instructions), 3 edited" in out
    assert "waits and nops outside: equal" in out
    assert out.rstrip().endswith("result: PASS")


def test_two_instructions_swapped_behind_the_region_are_reordered_and_shown(tmp_path):
    new = _swap(lifted(), "v_mov_b32_e32 v12, v4", "v_add_u32_e32 v13, v12, v1")
    rc, verdict, out, _ = _outside(tmp_path, new, "--orig-slice", SLICE, "--new-slice", "4:10")
    assert (rc, verdict) == (1, "REORDERED")
    # The move is shown where it happened: one instruction out of its place and into another.
    shown = out.split("verdict outside:")[1].splitlines()
    moved = [line.split()[0] for line in shown if "v_add_u32_e32 v13, v12, v1" in line]
    assert moved == ["insert", "delete"]
    assert out.rstrip().endswith("result: FAIL")


def test_one_register_changed_behind_the_region_is_registers(tmp_path):
    new = lifted()
    new[new.index("v_mov_b32_e32 v12, v4")] = "v_mov_b32_e32 v14, v4"
    rc, verdict, _, _ = _outside(tmp_path, new, "--orig-slice", SLICE, "--new-slice", "4:10")
    assert (rc, verdict) == (1, "REGISTERS")


def test_one_instruction_removed_before_the_region_is_different(tmp_path):
    new = lifted()
    new.remove("v_mov_b32_e32 v1, s0")
    new = [line.replace("@15", "@14").replace("@5", "@4").replace("@3", "@2") for line in new]
    rc, verdict, _, _ = _outside(tmp_path, new, "--orig-slice", SLICE, "--new-slice", "3:9")
    assert (rc, verdict) == (1, "DIFFERENT")


def test_a_wait_added_behind_the_region_is_reported_and_gates_only_with_waits(tmp_path):
    new = lifted()
    new.insert(new.index("v_add_u32_e32 v13, v12, v1"), "~ s_waitcnt vmcnt(0)")
    rc, verdict, out, _ = _outside(tmp_path, new, "--orig-slice", SLICE, "--new-slice", "4:10")
    assert (rc, verdict) == (0, "EQUAL")
    assert "differ at 1 places (reported, not gated; --waits gates them)" in out
    assert "after 1      orig: - | new: ~ s_waitcnt vmcnt(0)" in out
    rc, verdict, out, _ = _outside(tmp_path, new, "--orig-slice", SLICE, "--new-slice", "4:10", "--waits")
    assert (rc, verdict) == (1, "EQUAL")
    assert out.rstrip().endswith("result: FAIL")


def test_a_region_beyond_the_listing_is_bad_input_with_a_cure(tmp_path):
    rc, verdict, out, err = _outside(tmp_path, lifted(), "--orig-slice", SLICE, "--new-slice", "4:40")
    assert (rc, verdict) == (1, None)
    assert "--new-slice 4:40 does not lie in" in err and "fix:" in err


def test_another_build_of_the_kernel_with_the_same_slice_is_not_equal(tmp_path):
    # The compiler's own build: the same region, the code behind it scheduled in another way.
    other = _swap(ORIG, "v_add_u32_e32 v13, v12, v1", "global_store_dword v[0:1], v13, off")
    other[other.index("v_mov_b32_e32 v12, v4")] = "v_mov_b32_e32 v20, v4"
    rc, verdict, _, _ = _outside(tmp_path, other, "--orig-slice", SLICE, "--new-slice", SLICE)
    assert rc == 1 and verdict not in (None, "EQUAL")


def _report(tmp_path, name, body):
    path = tmp_path / "k.regions.json"
    path.write_text(json.dumps({"regions": [{"name": name, "listing": [{"asm": a} for a in body]}]}))
    return str(path)


def test_the_region_is_found_from_its_report(tmp_path):
    body = [
        "ds_read_b128 v[4:7], v2",
        "s_waitcnt lgkmcnt(0)",  # the report lists waits too; the listing keeps them as '~' lines
        "v_mfma_f32_16x16x16_f16 a[4:7], v[4:5], v[6:7], a[4:7]",
        "v_add_u32_e32 v3, 64, v2",
        "ds_read_b128 v[8:11], v3 offset:16 // 000000001234: D9FE0010 08000003",
        "v_mov_b32_e32 v0, v0",
        "v_mfma_f32_16x16x16_f16 a[0:3], v[8:9], v[10:11], a[0:3]",
        "s_cbranch_scc0 .LBB0_1",  # a label in the report, an index in the listing
    ]
    report = _report(tmp_path, "main", body)
    rc, verdict, out, _ = _outside(tmp_path, lifted(), "--orig-slice", SLICE, "--report", report, "--region", "main")
    assert (rc, verdict) == (0, "EQUAL")
    assert "NEW 4:10 (7 instructions)" in out


def test_a_region_name_the_report_does_not_hold_names_the_ones_it_does(tmp_path):
    report = _report(tmp_path, "main", ["ds_read_b128 v[4:7], v2"])
    rc, verdict, _, err = _outside(tmp_path, lifted(), "--orig-slice", SLICE, "--report", report, "--region", "kpipe")
    assert (rc, verdict) == (1, None)
    assert "0 region entries named 'kpipe'" in err and "(names: main)" in err and "fix:" in err


def test_a_region_whose_instructions_occur_twice_in_new_is_refused(tmp_path):
    report = _report(tmp_path, "main", ["v_add_u32_e32 v2, v1, v1"])
    new = lifted()
    new.insert(new.index("s_endpgm"), "v_add_u32_e32 v2, v1, v1")
    rc, verdict, _, err = _outside(tmp_path, new, "--orig-slice", SLICE, "--report", report, "--region", "main")
    assert (rc, verdict) == (1, None)
    assert "occur 2 times" in err and "fix: give --new-slice" in err


@pytest.mark.parametrize(
    "regions",
    [["main"], [{"name": "main", "listing": "ds_read_b128 v[4:7], v2"}], [{"name": "main", "listing": [7]}]],
)
def test_a_malformed_report_entry_is_bad_input_in_one_line(tmp_path, regions):
    path = tmp_path / "k.regions.json"
    path.write_text(json.dumps({"regions": regions}))
    rc, verdict, _, err = _outside(tmp_path, lifted(), "--orig-slice", SLICE, "--report", str(path), "--region", "main")
    assert (rc, verdict) == (1, None)
    assert "Traceback" not in err and len(err.strip().splitlines()) == 1
    assert 'entry 0 under "regions"' in err and "fix:" in err


def test_a_branch_into_the_region_is_compared_by_its_place_there(tmp_path):
    # The help text says so: the target's place in the region is compared, not the instruction at it.
    orig = list(ORIG)
    orig[orig.index("s_cbranch_scc1 @3")] = "s_cbranch_scc1 @6"
    new = lifted()
    new[new.index("s_cbranch_scc1 @3")] = "s_cbranch_scc1 @6"
    new[new.index("v_add_u32_e32 v3, 64, v2")] = "v_add_u32_e32 v3, 128, v2"
    rc, verdict, out, _ = _outside(tmp_path, new, "--orig-slice", SLICE, "--new-slice", "4:10", orig_lines=orig)
    assert (rc, verdict) == (0, "EQUAL")
    assert "4 edited" in out  # 3 without the edit at the target


@pytest.mark.parametrize(
    "options, said",
    [
        (["--orig-slice", "9:4", "--new-slice", "4:10"], "is not FIRST:LAST"),
        (["--orig-slice", SLICE], "give --new-slice, or --report with --region"),
        (["--orig-slice", SLICE, "--new-slice", "4:10", "--report", "r.json", "--region", "main"], "not both"),
        (["--orig-slice", SLICE, "--report", "r.json"], "--report and --region go together"),
        (["--orig-slice", SLICE, "--new-slice", "4:10", "--switch", "main=auto"], "unrecognized arguments"),
    ],
)
def test_a_wrong_option_set_is_a_usage_error(tmp_path, options, said):
    rc, verdict, _, err = _outside(tmp_path, lifted(), *options)
    assert (rc, verdict) == (2, None)
    assert said in err


def test_the_options_of_outside_are_usage_errors_without_it(tmp_path):
    orig = _write(tmp_path, "orig.lst", ORIG)
    done = subprocess.run(
        [sys.executable, "-B", str(TOOL), orig, orig, "--orig-slice", SLICE, "--waits"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 2 and "unrecognized arguments" in done.stderr


# A kernel lifted in place whose compile moved one instruction from in front of the region (7:8, the two
# v_mad_u64_u32) to behind it: read as one sequence the outside is the same, yet the code in front of the region is not.
CROSS_ORIG = [
    "# hot-loop listing v1",
    "s_load_dwordx4 s[4:7], s[0:1], 0x0",  # 0
    "v_lshl_or_b32 v0, s2, 6, v0",  # 1
    "v_ashrrev_i32_e32 v1, 31, v0",  # 2
    "v_lshlrev_b64 v[0:1], 2, v[0:1]",  # 3
    "~ s_waitcnt lgkmcnt(0)",
    "v_lshl_add_u64 v[2:3], s[4:5], 0, v[0:1]",  # 4
    "global_load_dword v4, v[2:3], off",  # 5
    "v_lshl_add_u64 v[0:1], s[6:7], 0, v[0:1]",  # 6
    "~ s_waitcnt vmcnt(0)",
    "v_mad_u64_u32 v[2:3], s[0:1], v4, 3, 7",  # 7: the region 7:8
    "v_mad_u64_u32 v[2:3], s[0:1], v2, v4, 5",  # 8
    "global_store_dword v[0:1], v2, off",  # 9
    "s_endpgm",  # 10
]
MOVED = "v_lshl_add_u64 v[0:1], s[6:7], 0, v[0:1]"


def _moved_behind(lines):
    new = [line for line in lines if line != MOVED]
    new.insert(new.index("global_store_dword v[0:1], v2, off"), MOVED)
    return new


def test_an_instruction_moved_across_the_region_is_reordered_and_named(tmp_path):
    rc, verdict, out, _ = _outside(
        tmp_path, _moved_behind(CROSS_ORIG), "--orig-slice", "7:8", "--new-slice", "6:7", orig_lines=CROSS_ORIG
    )
    assert (rc, verdict) == (1, "REORDERED")
    assert f"crossed the region: {MOVED} (in front -> behind)" in out.splitlines()
    assert "(7 before, 2 after)" in out and "(6 before, 3 after)" in out


def test_the_same_split_around_the_region_is_equal(tmp_path):
    new = list(CROSS_ORIG)
    new[new.index("v_mad_u64_u32 v[2:3], s[0:1], v2, v4, 5")] = "v_mad_u64_u32 v[2:3], s[0:1], v2, v4, 9"
    rc, verdict, out, _ = _outside(tmp_path, new, "--orig-slice", "7:8", "--new-slice", "7:8", orig_lines=CROSS_ORIG)
    assert (rc, verdict) == (0, "EQUAL") and "crossed the region" not in out and "1 edited" in out


def test_an_instruction_moved_from_behind_the_region_to_in_front_of_it_is_named(tmp_path):
    # NEW is the kernel as it was and ORIG the one whose instruction went behind the region: the other way.
    rc, verdict, out, _ = _outside(
        tmp_path, CROSS_ORIG, "--orig-slice", "6:7", "--new-slice", "7:8", orig_lines=_moved_behind(CROSS_ORIG)
    )
    assert (rc, verdict) == (1, "REORDERED")
    assert [line for line in out.splitlines() if line.startswith("crossed")] == [
        f"crossed the region: {MOVED} (behind -> in front)"
    ]


def test_code_scheduled_and_allocated_anew_is_different_with_nothing_added_or_removed(tmp_path):
    new = _swap(CROSS_ORIG, "v_lshl_or_b32 v0, s2, 6, v0", "v_ashrrev_i32_e32 v1, 31, v0")
    new[new.index("global_store_dword v[0:1], v2, off")] = "global_store_dword v[0:1], v3, off"
    rc, verdict, out, _ = _outside(tmp_path, new, "--orig-slice", "7:8", "--new-slice", "7:8", orig_lines=CROSS_ORIG)
    assert (rc, verdict) == (1, "DIFFERENT")
    assert "outside: 9 instructions, 0 added, 0 removed" in out.splitlines()


def test_an_added_instruction_is_counted(tmp_path):
    new = list(CROSS_ORIG)
    new.insert(new.index("s_endpgm"), "v_mov_b32_e32 v5, v4")
    rc, verdict, out, _ = _outside(tmp_path, new, "--orig-slice", "7:8", "--new-slice", "7:8", orig_lines=CROSS_ORIG)
    assert (rc, verdict) == (1, "DIFFERENT")
    assert "outside: 9 instructions, 1 added, 0 removed" in out.splitlines()


def test_a_crossing_is_named_when_a_branch_targets_code_behind_the_region(tmp_path):
    # The branch to s_endpgm keeps its target: a crossing shifts the indices behind it, not the instruction there.
    orig = list(CROSS_ORIG)
    orig.insert(orig.index("v_ashrrev_i32_e32 v1, 31, v0"), "s_cbranch_execz @11")
    new = _moved_behind(orig)
    rc, verdict, out, _ = _outside(tmp_path, new, "--orig-slice", "8:9", "--new-slice", "7:8", orig_lines=orig)
    assert (rc, verdict) == (1, "REORDERED")
    assert f"crossed the region: {MOVED} (in front -> behind)" in out.splitlines()


@pytest.mark.parametrize("way", ["in front -> behind", "behind -> in front"])
def test_a_crossing_with_new_registers_is_different_and_named_by_mnemonic(tmp_path, way):
    # A lift in place reallocates the registers around the region: the instruction that crossed has another text.
    moved = [line.replace(MOVED, "v_lshl_add_u64 v[0:1], s[6:7], 0, v[2:3]") for line in _moved_behind(CROSS_ORIG)]
    pair = (CROSS_ORIG, moved, "7:8", "6:7") if way == "in front -> behind" else (moved, CROSS_ORIG, "6:7", "7:8")
    rc, verdict, out, _ = _outside(
        tmp_path, pair[1], "--orig-slice", pair[2], "--new-slice", pair[3], orig_lines=pair[0]
    )
    assert (rc, verdict) == (1, "DIFFERENT")
    counts = (
        "1 in front -> behind, 0 behind -> in front"
        if way == "in front -> behind"
        else "0 in front -> behind, 1 behind -> in front"
    )
    assert f"crossed the region: 1 instructions by mnemonic ({counts})" in out.splitlines()
    assert f"  1 v_lshl_add_u64 ({way})" in out.splitlines()
    assert "outside: 9 instructions, 0 added, 0 removed" in out.splitlines()


def test_new_registers_without_a_crossing_name_no_crossing(tmp_path):
    new = list(CROSS_ORIG)
    new[new.index("global_store_dword v[0:1], v2, off")] = "global_store_dword v[0:1], v3, off"
    rc, verdict, out, _ = _outside(tmp_path, new, "--orig-slice", "7:8", "--new-slice", "7:8", orig_lines=CROSS_ORIG)
    assert (rc, verdict) == (1, "REGISTERS") and "crossed" not in out


def test_waits_and_nops_outside_are_reported_under_different(tmp_path):
    # An added instruction makes the verdict DIFFERENT; the waits in front of the matched instructions still pair up.
    new = list(CROSS_ORIG)
    new.insert(2, "s_mov_b32 s9, 0")
    rc, verdict, out, _ = _outside(tmp_path, new, "--orig-slice", "7:8", "--new-slice", "8:9", orig_lines=CROSS_ORIG)
    assert (rc, verdict) == (1, "DIFFERENT") and "waits and nops outside: equal" in out.splitlines()
    new[new.index("~ s_waitcnt lgkmcnt(0)")] = "~ s_waitcnt lgkmcnt(1)"
    rc, verdict, out, _ = _outside(tmp_path, new, "--orig-slice", "7:8", "--new-slice", "8:9", orig_lines=CROSS_ORIG)
    lines = out.splitlines()
    assert (rc, verdict) == (1, "DIFFERENT")
    assert "waits and nops outside: differ at 1 places (reported, not gated; --waits gates them)" in lines
    assert "  before 4     orig: ~ s_waitcnt lgkmcnt(0) | new: ~ s_waitcnt lgkmcnt(1)" in lines
