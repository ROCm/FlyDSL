# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""waitnop.py of the region-modes skill: the wait and nop counters of a listing (``hotloop.py --json`` key
``waits_nops``), on small listings written here."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.l0_backend_agnostic

SCRIPTS = Path(__file__).resolve().parents[2] / ".claude" / "skills" / "region-modes" / "scripts"


def _load():
    spec = importlib.util.spec_from_file_location("waitnop_under_test", SCRIPTS / "waitnop.py")
    module = importlib.util.module_from_spec(spec)
    before, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = before
    return module


wn = _load()

LISTING = [
    "# hot-loop listing v1",
    "s_mov_b32 m0, s4",  # 0
    "~ s_nop 0",
    "buffer_load_dword v1, s[0:3], 0 offen lds",  # 1: one nop in front
    "~ s_nop 1",
    "~ s_nop 4",
    "buffer_load_dwordx4 v2, s[0:3], 0 offen lds",  # 2: two nops in front, 2 + 5 cycles
    "s_barrier",  # 3: the region part "b"
    "ds_read_b128 v[4:7], v3",  # 4: loop head
    "~ s_waitcnt vmcnt(0) lgkmcnt(0)",
    "v_mfma_f32_16x16x16_f16 a[0:3], v[4:5], v[6:7], a[0:3]",  # 5
    "~ s_nop 2",
    "~ s_waitcnt vmcnt(2)",
    "s_cbranch_scc1 @4",  # 6: back edge
    "s_barrier",  # 7
    "~ s_waitcnt lgkmcnt(0)",
    "s_endpgm",  # 8
    "~ s_nop 0",
]


def test_nops_go_under_the_line_behind_them_and_a_load_into_lds_is_its_own_key():
    got = wn.waits_nops(LISTING)
    assert got["nops_by_next"] == {
        "buffer_load_dword lds": {"nop_lines": 1, "nop_cycles": 1, "with_nop_in_front": 1},
        "buffer_load_dwordx4 lds": {"nop_lines": 2, "nop_cycles": 7, "with_nop_in_front": 1},
        "s_waitcnt": {"nop_lines": 1, "nop_cycles": 3, "with_nop_in_front": 1},
        "end": {"nop_lines": 1, "nop_cycles": 1, "with_nop_in_front": 0},
    }
    assert "not why" in got["note"]


def test_a_wait_counts_under_every_counter_it_names():
    assert wn.waits_nops(LISTING)["waits_by_counter"] == {
        "lgkmcnt": {"waits": 2, "by_value": {"0": 2}},
        "vmcnt": {"waits": 2, "by_value": {"0": 1, "2": 1}},
    }


@pytest.mark.parametrize(
    "wait, counted",
    [
        ("s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)", {"vmcnt": 0, "expcnt": 0, "lgkmcnt": 0}),
        ("s_waitcnt_vscnt null, 0x1", {"vscnt": 1}),
        ("s_wait_loadcnt 0x0", {"loadcnt": 0}),
    ],
)
def test_the_wait_forms(wait, counted):
    got = wn.waits_nops(["s_mov_b32 s0, 0", "~ " + wait, "s_endpgm"])["waits_by_counter"]
    assert {c: int(next(iter(e["by_value"]))) for c, e in got.items()} == counted


def test_a_backward_branch_is_a_loop_with_its_own_counts():
    (loop,) = wn.waits_nops(LISTING)["per_loop"]
    assert (loop["first"], loop["last"]) == (4, 6)
    assert loop["nops_by_next"] == {"s_waitcnt": {"nop_lines": 1, "nop_cycles": 3, "with_nop_in_front": 1}}
    assert loop["waits_by_counter"]["vmcnt"]["by_value"] == {"0": 1, "2": 1}


def test_two_branches_back_to_one_head_are_one_loop_up_to_the_last():
    # A loop's conditional branch back and the unconditional one behind it: the loop a reader sees runs to the last.
    listing = [
        "s_mov_b32 s0, 0",  # 0
        "ds_read_b32 v1, v0",  # 1: head
        "~ s_waitcnt lgkmcnt(0)",
        "s_cbranch_execz @1",  # 2
        "v_add_u32_e32 v0, 4, v0",  # 3
        "s_branch @1",  # 4
        "s_endpgm",  # 5
    ]
    (loop,) = wn.waits_nops(listing)["per_loop"]
    assert (loop["first"], loop["last"], loop["waits_by_counter"]["lgkmcnt"]["waits"]) == (1, 4, 1)


def test_the_lines_in_front_of_the_loop_head_are_not_counted_for_the_loop():
    # The branch lands on the head or on the wait in front of it; the listing cannot tell which.
    listing = ["s_mov_b32 s0, 0", "~ s_waitcnt vmcnt(0)", "~ s_nop 1", "ds_read_b32 v1, v0", "s_cbranch_scc1 @1"]
    got = wn.waits_nops(listing)
    (loop,) = got["per_loop"]
    assert (loop["first"], loop["last"], loop["nops_by_next"], loop["waits_by_counter"]) == (1, 2, {}, {})
    assert got["waits_by_counter"]["vmcnt"]["waits"] == 1 and got["nops_by_next"]["ds_read_b32"]["nop_lines"] == 1


def test_a_global_load_into_lds_is_keyed_lds_by_its_name():
    listing = [
        "~ s_nop 0",
        "global_load_lds_dwordx4 v[2:3], off",
        "~ s_nop 0",
        "global_load_dwordx4 v[4:7], v[2:3], off",
    ]
    assert set(wn.waits_nops(listing)["nops_by_next"]) == {"global_load_lds_dwordx4 lds", "global_load_dwordx4"}


def test_region_parts_are_placed_by_their_own_instructions_in_code_order():
    report = {
        "regions": [
            # One s_barrier occurs twice in the listing: which one is the part's cannot be told.
            {"name": "a", "part": "1", "listing": [{"asm": "s_barrier"}]},
            {"name": "b", "part": "0", "listing": [{"asm": "v_mov_b32_e32 v9, v9"}]},
            {"name": "a", "part": "2", "listing": [{"asm": "s_endpgm"}]},
            {
                "name": "a",
                "part": "0",
                "listing": [{"asm": "ds_read_b128 v[4:7], v3"}, {"asm": "s_waitcnt lgkmcnt(0)"}],
            },
        ]
    }
    first, second, twice, missing = wn.waits_nops(LISTING, report)["per_region"]
    # The wait behind the part's last instruction stands in front of the next one: outside the part.
    assert (first["part"], first["first"], first["last"], first["waits_by_counter"]) == ("0", 4, 4, {})
    assert (second["part"], second["first"], second["last"], second["located"]) == ("2", 8, 8, True)
    assert twice == {"name": "a", "part": "1", "first": None, "last": None, "located": False}
    assert missing == {"name": "b", "part": "0", "first": None, "last": None, "located": False}


def test_parts_that_overlap_are_not_placed():
    load = {"asm": "buffer_load_dword v1, s[0:3], 0 offen lds"}
    report = {
        "regions": [
            {"name": "a", "part": "0", "listing": [{"asm": "s_mov_b32 m0, s4"}, load]},
            {"name": "a", "part": "1", "listing": [load]},
        ]
    }
    assert [p["located"] for p in wn.waits_nops(LISTING, report)["per_region"]] == [False, False]


def test_the_nops_in_front_of_a_part_belong_to_it():
    report = {
        "regions": [{"name": "r", "part": "0", "listing": [{"asm": "buffer_load_dwordx4 v2, s[0:3], 0 offen lds"}]}]
    }
    (part,) = wn.waits_nops(LISTING, report)["per_region"]
    assert part["nops_by_next"] == {
        "buffer_load_dwordx4 lds": {"nop_lines": 2, "nop_cycles": 7, "with_nop_in_front": 1}
    }


def _run(tmp_path, script, *args):
    return subprocess.run(
        [sys.executable, "-B", str(SCRIPTS / script), *args], cwd=tmp_path, capture_output=True, text=True, timeout=60
    )


def test_the_command_line_reads_a_listing_file(tmp_path):
    (tmp_path / "k.lst").write_text("\n".join(LISTING) + "\n")
    done = _run(tmp_path, "waitnop.py", "k.lst")
    assert done.returncode == 0 and json.loads(done.stdout) == wn.waits_nops(LISTING)


def test_a_report_that_is_not_one_names_the_cure(tmp_path):
    (tmp_path / "k.lst").write_text("\n".join(LISTING) + "\n")
    (tmp_path / "r.json").write_text("[]")
    done = _run(tmp_path, "waitnop.py", "k.lst", "--report", "r.json")
    assert done.returncode == 1 and "is not a region report. fix:" in done.stderr


def test_hotloop_report_without_json_is_a_usage_error(tmp_path):
    done = _run(tmp_path, "hotloop.py", "k.hsaco", "--report", "r.json")
    assert done.returncode == 2 and "fix: add --json F.json" in done.stderr and list(tmp_path.iterdir()) == []
