# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""hotloop.py of the region-modes skill: a loop is a head, not a branch. Several backward branches to one head
are one loop, which ends at the last of them; ``--loop N`` and ``loops_in_function`` count loops. Small
instruction lists written here."""

import importlib.util
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.l0_backend_agnostic

SCRIPTS = Path(__file__).resolve().parents[2] / ".claude" / "skills" / "region-modes" / "scripts"


def _load():
    spec = importlib.util.spec_from_file_location("hotloop_under_test", SCRIPTS / "hotloop.py")
    module = importlib.util.module_from_spec(spec)
    before, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = before
    return module


hot = _load()


def _insns(body):
    """Instructions at 4 bytes each; ``("s_cbranch_scc1", n)`` branches to the instruction with index n."""
    out = []
    for n, item in enumerate(body):
        if isinstance(item, tuple):
            out.append(hot.Insn(4 * n, f"{item[0]} L{item[1]}", 4 * item[1]))
        else:
            out.append(hot.Insn(4 * n, item))
    return out


MFMA = "v_mfma_f32_16x16x16_f16 v[0:3], v[4:5], v[6:7], v[0:3]"
ADD = "v_add_u32 v1, v2, v3"

# index: 0 add (head), 1 mfma, 2 conditional branch back to 0, 3 add, 4 unconditional branch back to 0, 5 end
TWO_BRANCHES_ONE_HEAD = _insns([ADD, MFMA, ("s_cbranch_scc1", 0), ADD, ("s_branch", 0), "s_endpgm"])


def test_two_backward_branches_to_one_head_are_one_loop_that_ends_at_the_last_branch():
    assert hot.loops(TWO_BRANCHES_ONE_HEAD) == [(0, 4)]


def test_the_hot_loop_of_such_a_function_is_the_whole_span_and_loop_zero_is_it(monkeypatch, tmp_path):
    assert hot.pick_hot_loop(TWO_BRANCHES_ONE_HEAD) == (0, 4)
    assert hot.pick_hot_loop(TWO_BRANCHES_ONE_HEAD, 0) == (0, 4)
    with pytest.raises(IndexError):  # there is no second loop to ask for
        hot.pick_hot_loop(TWO_BRANCHES_ONE_HEAD, 1)
    monkeypatch.setattr(hot, "disassemble", lambda path: ("gfx950", {"k": TWO_BRANCHES_ONE_HEAD}))
    monkeypatch.setattr(hot, "kernel_meta", lambda path, func: {})
    (tmp_path / "k.co").write_bytes(b"")
    info = hot.extract(str(tmp_path / "k.co"))
    assert info["loops_in_function"] == 1
    assert info["span"] == ["0x0", "0x10"]


def test_nested_loops_are_listed_innermost_first_and_each_counts_once():
    # 0 head of the outer loop, 1 head of the inner loop, 3 and 4 two branches back to 1, 6 branch back to 0
    insns = _insns([ADD, ADD, MFMA, ("s_cbranch_scc1", 1), ("s_branch", 1), ADD, ("s_cbranch_scc1", 0), "s_endpgm"])
    assert hot.loops(insns) == [(1, 4), (0, 6)]
    assert hot.pick_hot_loop(insns, 0) == (1, 4)
    assert hot.pick_hot_loop(insns, 1) == (0, 6)


def test_a_branch_to_itself_is_a_loop_of_one_instruction():
    assert hot.loops(_insns([ADD, ("s_cbranch_scc1", 1), "s_endpgm"])) == [(1, 1)]


def test_a_forward_branch_is_no_loop():
    assert hot.loops(_insns([("s_cbranch_scc1", 2), ADD, "s_endpgm"])) == []
