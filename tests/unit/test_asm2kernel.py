# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""tools/asm2kernel.py without a compile: blocks, control lines, liveness, the kernarg check, the code object reader.

The whole-kernel lift itself (regions compiled into a kernel, compared with the original) needs a code object and
the instruction list of an LLVM build.
"""

import argparse
import importlib.util
import io
import json
import struct
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.l0_backend_agnostic]

REPO_ROOT = Path(__file__).resolve().parents[2]

# A whole function in the hotloop.py format: a per-lane `if` without a branch (lane 0 of each wave writes), a loop
# whose counter half s9 only the loop test reads, a store behind the loop.
WHOLE = """\
s_load_dwordx2 s[4:5], s[0:1], 0x0
v_and_b32_e32 v1, 63, v0
v_cmp_eq_u32_e32 vcc, 0, v1
v_mov_b32_e32 v2, 0
s_mov_b32 s9, -1
s_and_saveexec_b64 s[6:7], vcc
ds_write_b32 v2, v0
s_or_b64 exec, exec, s[6:7]
v_add_u32_e32 v2, s4, v2
s_add_i32 s9, s9, 1
s_cmp_lg_u32 s9, 0
s_cbranch_scc1 @8
ds_write_b32 v0, v2
s_endpgm
"""


def _tool():
    sys.path.insert(0, str(REPO_ROOT / "tools"))
    try:
        spec = importlib.util.spec_from_file_location("asm2kernel_tool", REPO_ROOT / "tools" / "asm2kernel.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


def _function(tool, text):
    """The function read and analysed the way `lift` does, with no instruction mapped (every line is text)."""
    name, ins = tool.read_function(text)
    for x in ins:
        x.inst = tool.A.Inst(x.asm, x.pad)
        tool.def_use(x)
    blocks = tool.cut_blocks(ins)
    tool.find_control(ins, blocks)
    return ins, blocks


def test_blocks_control_lines_and_liveness():
    tool = _tool()
    ins, blocks = _function(tool, WHOLE)
    # cut behind the EXEC write, at the EXEC restore, at the loop head, behind the branch
    assert [(b.lo, b.hi - 1) for b in blocks] == [(0, 5), (6, 6), (7, 7), (8, 11), (12, 13)]
    assert [b.succ for b in blocks] == [[1], [2], [3], [4, 3], []]
    control = {x.asm for x in ins if x.control}
    # The per-lane compare feeds only the EXEC write: FlyDSL writes it again. The loop keeps its own counter and
    # compare (a branch on SCC reads the flag of the region in front of it).
    assert control == {
        "v_cmp_eq_u32_e32 vcc, 0, v1",
        "s_and_saveexec_b64 s[6:7], vcc",
        "s_or_b64 exec, exec, s[6:7]",
        "s_cbranch_scc1",
        "s_endpgm",
    }
    loop = blocks[3]
    assert {("v", 0), ("v", 2), ("s", 4), ("s", 9)} <= loop.live_in
    assert ("v", 1) not in blocks[1].live_in  # read only by the compare, in B00


def _emit(tool, text, relayout=False):
    """The structure tree, the blocks run under a computed EXEC, and the kernel body the driver writes (relayout:
    with the blocks laid out again as `lift` does)."""
    _ins, _st, tree, masked, em = _emitter(tool, text, relayout)
    return tree, masked, "\n".join(em.L)


def _emitter(tool, text, relayout=False, items=None):
    """As _emit: (ins, the analysis, the tree, the masked blocks, the emitter after writing the body). items(ins,
    blocks): the items of each block (default: one region for a block with a line FlyDSL does not write)."""
    name, ins = tool.read_function(text)
    for x in ins:
        x.inst = tool.A.Inst(x.asm, x.pad)
        tool.def_use(x)
    blocks = tool.cut_blocks(ins)
    if relayout:
        ins, blocks, _moved = tool.relayout(ins, blocks, lambda asm: _line(tool, asm))
    st, tree, masked = tool.prepare(ins, blocks)
    if items is None:
        items = [[("region", b.name)] if any(not x.control for x in ins[b.lo : b.hi]) else [] for b in blocks]
    else:
        items = items(ins, blocks)
    em = tool.C.Emitter(ins, blocks, st, items, tool.layouts(blocks, [[] for _ in blocks]), masked, {})
    em.write(tree)
    return ins, st, tree, masked, em


def test_lane_if_and_loop_forms():
    tree, masked, text = _emit(_tool(), WHOLE)
    assert tree == [
        ("lif", 0, [("block", 1)], "vcc", "s[6:7]", 2),
        ("block", 2),
        ("loop", 3, 3, [([("block", 3)], 3, "back")]),
        ("block", 4),
    ]
    assert masked == set()
    # the saveexec mask is the condition of a FlyDSL `if`; the restore is the end of the `if`
    assert '    c_B00 = G.mask(env, "vcc")' in text
    assert "    if c_B00:\n        env = G.merge(full_B00, env)\n        env = G.run(env, B01_region)" in text
    # the loop on the branch's SCC: a do-while, its trip a function of its own
    assert '    while (env := trip_B03(env))["_go"]:\n        pass' in text
    assert text.rstrip().endswith("env = G.run(env, B04_region)")


def test_a_loop_with_two_exit_tests():
    whole = """\
s_mov_b32 s9, 0
v_mov_b32_e32 v1, 0
s_add_i32 s9, s9, 1
s_cmp_eq_u32 s9, s3
s_cbranch_scc1 @8
v_add_u32_e32 v1, 1, v1
s_cmp_lg_u32 s9, 10
s_cbranch_scc1 @2
ds_write_b32 v0, v1
s_endpgm
"""
    tree, _masked, text = _emit(_tool(), whole)
    assert tree[1] == ("loop", 1, 2, [([("block", 1)], 1, "exit"), ([("block", 2)], 2, "back")])
    # the first test leaves the trip early: the rest of the trip is an `if` on "go round again"
    assert '        env["_go"] = ~G.taken(env, "scc1")  # s_cbranch_scc1' in text
    assert '        if env["_go"]:' in text


def test_a_loop_that_leaves_to_two_places():
    whole = """\
s_mov_b32 s9, 0
v_mov_b32_e32 v1, 0
v_mov_b32_e32 v2, 0
s_add_i32 s9, s9, 1
v_add_u32_e32 v1, v2, v1
s_cmp_eq_u32 s9, s3
s_cbranch_scc1 @12
v_mov_b32_e32 v2, s9
s_cmp_lg_u32 s9, 10
s_cbranch_scc1 @3
v_mov_b32_e32 v1, 7
s_branch @13
v_add_u32_e32 v1, 2, v1
ds_write_b32 v0, v1
s_endpgm
"""
    tree, _masked, text = _emit(_tool(), whole)
    # B01's test leaves to B04, the latch falls into B03; B03 jumps over B04 to the join B05
    segments = [([("block", 1)], 1, "exit"), ([("block", 2)], 2, "back")]
    assert tree[1] == ("xloop", 1, 2, segments, [([("block", 3)], 3), ([("block", 4)], 4)], 5)
    # the exit taken is carried out of the loop, then picks the code that runs after it
    assert '        env["_state"] = fx.Int32(4)' in text
    assert '    exit_B01 = env["_state"]' in text
    assert "    if exit_B01 == 3:" in text
    # v2 is dead on both ways on from B01 (B02 writes it first, B04 never reads it): it ends its live range there
    assert "        env = G.conform(env, LOOP[\"B01\"], kill=['v2'])" in text


def test_a_loop_whose_first_exit_jumps_over_the_second():
    # a synthetic `twoexits`: B01 leaves to B04, B02 to B05; B04 jumps over B05 to the join B06. B04 is
    # reached by one conditional branch only and ends in s_branch, but it stands between B01 and B06, where the
    # loop's exits are laid out: an exit of the loop, not an arm laid out elsewhere
    whole = """\
s_mov_b32 s9, 0
v_mov_b32_e32 v1, 0
v_add_u32_e32 v1, 3, v1
s_add_i32 s9, s9, 1
s_cmp_ge_i32 s9, s3
s_cbranch_scc1 @10
v_lshlrev_b32_e32 v1, 1, v1
s_cmp_eq_u32 s9, 6
s_cbranch_scc1 @12
s_branch @2
v_add_u32_e32 v1, 0x64, v1
s_branch @13
v_add_u32_e32 v1, 7, v1
ds_write_b32 v0, v1
s_endpgm
"""
    tree, _masked, text = _emit(_tool(), whole)
    segments = [([("block", 1)], 1, "exit"), ([("block", 2)], 2, "exit"), ([("block", 3)], 3, None)]
    assert tree[1] == ("xloop", 1, 3, segments, [([("block", 4)], 4), ([("block", 5)], 5)], 6)
    assert "dispatch" not in text
    assert "    if exit_B01 == 4:" in text


# A loop unrolled three times, each copy with its exit test: B01 reads v2, B02 writes it again and
# reads it, B03 writes it again for B01. v2 is dead behind B01's test and, written in between, behind B02's.
UNROLLED = """\
s_mov_b32 s9, 0
v_mov_b32_e32 v1, 0
v_mov_b32_e32 v2, 0
v_add_u32_e32 v1, v2, v1
s_add_i32 s9, s9, 1
s_cmp_eq_u32 s9, s3
s_cbranch_scc1 @15
v_mov_b32_e32 v2, s9
v_add_u32_e32 v1, v2, v1
s_cmp_eq_u32 s9, s4
s_cbranch_scc1 @15
v_mov_b32_e32 v2, 7
s_add_i32 s9, s9, 1
s_cmp_lg_u32 s9, 10
s_cbranch_scc1 @3
ds_write_b32 v0, v1
s_endpgm
"""


def test_a_word_dead_at_two_exit_tests_with_a_write_between_is_made_dead_once():
    """A loop unrolled several times: a dead word is a pinned undef, one pure call, so two
    of one word are one value to LLVM when the first is made where it dominates the second. Made at both exit
    tests, it lived from the first to the second, through the write between, beside the value placed in the
    register ("overlap"). The dead value is made behind the last write only."""
    tree, _masked, text = _emit(_tool(), UNROLLED)
    segments = [([("block", 1)], 1, "exit"), ([("block", 2)], 2, "exit"), ([("block", 3)], 3, "back")]
    assert tree[1] == ("loop", 1, 3, segments)
    kill = """env = G.conform(env, LOOP["B01"], kill=['v2'])"""
    assert text.count(kill) == 1
    # behind B01's test v2 is carried as it is; behind B02's (B03 writes it first) it is dead
    b1, b2, b3 = (text.index(f"env = G.run(env, B0{n}_region)") for n in (1, 2, 3))
    assert 'env = G.conform(env, LOOP["B01"])\n        if env["_go"]:' in text[b1:b2]
    assert b2 < text.index(kill) < b3
    # with no write between (B02 neither reads nor writes v2), both are the same dead value: nothing to leave out
    plain = UNROLLED.replace("v_mov_b32_e32 v2, s9\nv_add_u32_e32 v1, v2, v1\n", "v_add_u32_e32 v1, 1, v1\n" * 2)
    _tree, _masked, text = _emit(_tool(), plain)
    assert text.count(kill) == 2


TWO_LOOPS = """\
s_mov_b32 s9, 0
v_mov_b32_e32 v1, 0
v_mov_b32_e32 v2, 0
v_add_u32_e32 v1, v2, v1
s_add_i32 s9, s9, 1
s_cmp_eq_u32 s9, s3
s_cbranch_scc1 @10
v_mov_b32_e32 v2, s9
s_cmp_lg_u32 s9, 10
s_cbranch_scc1 @3
v_mov_b32_e32 v2, 3
v_add_u32_e32 v1, v2, v1
s_add_i32 s9, s9, 1
s_cmp_eq_u32 s9, s4
s_cbranch_scc1 @18
v_mov_b32_e32 v2, 9
s_cmp_lg_u32 s9, 20
s_cbranch_scc1 @11
ds_write_b32 v0, v1
s_endpgm
"""


def test_a_word_dead_at_the_exit_tests_of_two_loops_with_a_write_between_is_made_dead_once():
    """Loops B02 and B06 one behind the other: the dead value made at the first loop's exit
    test dominates the one made at the second loop's, so the two are one value to LLVM, live from the first test
    through the writes between them ("overlap"). The first test carries the word as it is: it is live at that
    loop's head, so what the rest of the trip writes is what goes round."""
    tool = _tool()
    tree, _masked, text = _emit(tool, TWO_LOOPS)
    assert [nd[:3] for nd in tree if nd[0] == "loop"] == [("loop", 1, 2), ("loop", 4, 5)]
    assert text.count("""env = G.conform(env, LOOP["B04"], kill=['v2'])""") == 1
    assert 'env = G.conform(env, LOOP["B01"])\n        if env["_go"]:' in text
    assert """LOOP["B01"], kill=""" not in text
    # the second loop in the other arm of an if (no test dominates the other): both make the word dead, as before
    dom = tool.C._dominators({0: [1, 2], 1: [3], 2: [3], 3: []}, 4)
    assert dom == {0: {0}, 1: {0, 1}, 2: {0, 2}, 3: {0, 3}}


def test_two_exit_tests_neither_of_which_dominates_the_other_both_make_the_word_dead():
    """TWO_LOOPS with an if round the first loop: the way past it reaches the second loop's exit test without the
    first loop's, so the first test's dead value does not dominate the second's and LLVM keeps the two apart (one
    pure call takes the place of another only where it dominates it). Both tests make v2 dead, as before the rule,
    although v2 is written on the way from the first test to the second."""
    tool = _tool()
    guard = "s_cmp_eq_u32 s2, 0\ns_cbranch_scc1 @12\n"  # past the first loop, to the write of v2 behind it
    guarded = TWO_LOOPS.replace("v_mov_b32_e32 v2, 0\n", "v_mov_b32_e32 v2, 0\n" + guard)
    guarded = guarded.replace("@10", "@12").replace("@3\n", "@5\n").replace("@18", "@20").replace("@11", "@13")
    _ins, st, tree, _masked, em = _emitter(tool, guarded)
    assert tree[0][0] == "uif" and tree[0][2][0][:3] == ("loop", 1, 2) and tree[2][:3] == ("loop", 4, 5)
    assert 4 in st.succ[3] and 3 in st.succ[1]  # B01's test leaves to B03, which writes v2, in front of B04's
    assert 1 not in tool.C._dominators(st.succ, em.n)[4]
    assert em.drop == {}
    assert {x for kind, x, _key, words in em.kills if kind == "exit" and "v2" in words} == {1, 4}
    # the control: without the if, B01's test dominates B04's, and carries the word
    assert _emitter(tool, TWO_LOOPS)[4].drop == {1: {"v2"}}


def test_a_write_laid_out_between_two_exit_tests_but_on_no_way_between_them_is_no_write_between():
    """ "A write between" two exit tests is a property of the ways from the first to the second, not of the
    listing. B01 and B04 test and leave, v2 is dead behind both, and the only write of v2 in B02..B04 is B03, the
    arm of B05 (behind the second test) that is laid out in front of it. On no way from B01's test to B04's is v2
    written: both tests make the same dead value, live through no write, and B01's keeps the word from going on
    as it is."""
    no_way = """\
s_mov_b32 s9, 0
v_mov_b32_e32 v1, 0
v_mov_b32_e32 v2, 0
v_add_u32_e32 v1, v2, v1
s_add_i32 s9, s9, 1
s_cmp_eq_u32 s9, s3
s_cbranch_scc1 @24
v_add_u32_e32 v1, 1, v1
s_branch @12
v_mov_b32_e32 v2, s9
v_add_u32_e32 v1, v2, v1
s_branch @18
v_add_u32_e32 v1, 2, v1
s_cmp_eq_u32 s9, s4
s_cbranch_scc1 @24
v_add_u32_e32 v1, 3, v1
s_cmp_eq_u32 s9, s5
s_cbranch_scc1 @9
v_mov_b32_e32 v2, 7
v_add_u32_e32 v1, v2, v1
v_mov_b32_e32 v2, 8
s_add_i32 s9, s9, 1
s_cmp_lg_u32 s9, 10
s_cbranch_scc1 @3
ds_write_b32 v0, v1
s_endpgm
"""
    _ins, st, tree, _masked, em = _emitter(_tool(), no_way)
    assert tree[1][:3] == ("loop", 1, 6) and [x for _nodes, x, how in tree[1][3] if how == "exit"] == [1, 4]
    assert st.succ[5] == [6, 3] and st.succ[3] == [6]  # B03 runs behind B05, which runs behind B04's test
    assert em.drop == {}
    assert [(kind, x, words) for kind, x, _key, words in em.kills] == [("exit", 1, ["v2"]), ("exit", 4, ["v2"])]


def test_a_write_in_an_arm_laid_out_behind_the_loop_is_a_write_between_two_exit_tests():
    """UNROLLED with the write of v2 between its two exit tests in an arm laid out behind the s_endpgm (B06, which
    B02 branches to and which branches back to B03): on a way from B01's test to B03's v2 is written, in a block
    whose place in the listing is behind both. One dead value at both tests would be live through that write
    ("overlap"): B01's test carries the word."""
    elsewhere = """\
s_mov_b32 s9, 0
v_mov_b32_e32 v1, 0
v_mov_b32_e32 v2, 0
v_add_u32_e32 v1, v2, v1
s_add_i32 s9, s9, 1
s_cmp_eq_u32 s9, s3
s_cbranch_scc1 @16
s_cmp_eq_u32 s9, s5
s_cbranch_scc1 @18
v_add_u32_e32 v1, 1, v1
s_cmp_eq_u32 s9, s4
s_cbranch_scc1 @16
v_mov_b32_e32 v2, 7
s_add_i32 s9, s9, 1
s_cmp_lg_u32 s9, 10
s_cbranch_scc1 @3
ds_write_b32 v0, v1
s_endpgm
v_mov_b32_e32 v2, s9
v_add_u32_e32 v1, v2, v1
s_branch @9
"""
    _ins, st, tree, _masked, em = _emitter(_tool(), elsewhere)
    assert tree[1][:3] == ("loop", 1, 4) and [x for _nodes, x, how in tree[1][3] if how == "exit"] == [1, 3]
    assert st.succ[2] == [3, 6] and st.succ[6] == [3]  # B06, behind the end, runs between the two tests
    assert em.drop == {1: {"v2"}}
    assert [(kind, x, words) for kind, x, _key, words in em.kills] == [("exit", 1, []), ("exit", 3, ["v2"])]


def test_a_word_of_a_wider_register_dead_at_two_exit_tests_is_made_dead_once_with_no_write_between():
    """Two exit tests of one trip, v4 and v5 dead behind both, no write of them between (B02 neither reads nor
    writes them). Carried as words, the two dead values of a word are one, live through no write: nothing to leave
    out. Carried as the pair v[4:5] (a region reads it so), the dead words are copied into the pair's register for
    the way out at B01's test and go on to B02's beside that copy ("overlap", seen with no write between): B01's
    test carries the pair as it is."""
    whole = """\
s_mov_b32 s9, 0
v_mov_b32_e32 v1, 0
v_mov_b32_e32 v4, 0
v_mov_b32_e32 v5, 0
v_add_u32_e32 v1, v4, v1
v_add_u32_e32 v1, v5, v1
s_add_i32 s9, s9, 1
s_cmp_eq_u32 s9, s3
s_cbranch_scc1 @16
v_add_u32_e32 v1, 1, v1
s_cmp_eq_u32 s9, s4
s_cbranch_scc1 @16
v_mov_b32_e32 v4, 7
v_mov_b32_e32 v5, 8
s_cmp_lg_u32 s9, 10
s_cbranch_scc1 @4
ds_write_b32 v0, v1
s_endpgm
"""
    tool = _tool()
    ins, st, tree, masked, em = _emitter(tool, whole)
    assert tree[1][:3] == ("loop", 1, 3) and "v4" in em.extra['LOOP["B01"]']
    assert em.drop == {}
    assert [(x, words) for _kind, x, _key, words in em.kills] == [(1, ["v4", "v5"]), (2, ["v4", "v5"])]
    reads = [["v[4:5]"] for _ in em.blocks]  # what the regions read, as the lift takes it from their reports
    pair = tool.C.Emitter(ins, em.blocks, st, em.items, tool.layouts(em.blocks, reads), masked, {})
    pair.write(tree)
    assert "v[4:5]" in pair.extra['LOOP["B01"]'] and "v4" not in pair.extra['LOOP["B01"]']
    assert pair.drop == {1: {"v4", "v5"}}
    assert [(x, words) for _kind, x, _key, words in pair.kills] == [(1, []), (2, ["v4", "v5"])]


def test_a_block_no_path_reaches_is_on_no_way_to_the_blocks_behind_it():
    """The first loop's test is on every way to the second loop's, also with a block between the loops that no
    path from the entry reaches (a line behind an s_branch; a join LLVM duplicated into its arms, which is written
    once elsewhere and keeps its successors). Such a block is no way in: counted as one, it left the second
    loop's test with no block on every way to it, and both tests made the word dead."""
    tool = _tool()
    behind_a_branch = (
        TWO_LOOPS.replace("s_cbranch_scc1 @3\n", "s_cbranch_scc1 @3\ns_branch @12\nv_mov_b32_e32 v5, 1\n")
        .replace("s_cbranch_scc1 @18", "s_cbranch_scc1 @20")
        .replace("s_cbranch_scc1 @11", "s_cbranch_scc1 @13")
    )
    _ins, st, _tree, _masked, em = _emitter(tool, behind_a_branch)
    assert [b.id for b in em.blocks if not st.preds[b.id]] == [0, 4]  # B04, the line behind the s_branch
    dom = tool.C._dominators(st.succ, em.n)
    assert dom[4] == {4} and dom[6] == {0, 1, 3, 5, 6} and dom[7] == dom[6] | {7}
    assert em.drop == {1: {"v2"}}
    assert [(x, words) for kind, x, _key, words in em.kills if kind == "exit"] == [(1, []), (6, ["v2"])]
    # a per-lane if between the loops whose join (s_or_b64 exec) is in both arms: B06, the second copy, is dropped
    duplicated_join = (
        TWO_LOOPS.replace(
            "s_cbranch_scc1 @3\n",
            "s_cbranch_scc1 @3\nv_cmp_eq_u32_e32 vcc, 0, v1\ns_and_saveexec_b64 s[6:7], vcc\ns_cbranch_execz @16\n"
            "v_add_u32_e32 v3, 1, v3\ns_or_b64 exec, exec, s[6:7]\ns_branch @17\ns_or_b64 exec, exec, s[6:7]\n",
        )
        .replace("s_cbranch_scc1 @18", "s_cbranch_scc1 @25")
        .replace("s_cbranch_scc1 @11", "s_cbranch_scc1 @18")
    )
    _ins, st, _tree, _masked, em = _emitter(tool, duplicated_join)
    assert sorted(st.dead) == [6] and st.succ[6] == [8] and not st.preds[6]
    assert 1 in tool.C._dominators(st.succ, em.n)[9]
    assert em.drop == {1: {"v2"}}
    assert [(x, words) for kind, x, _key, words in em.kills if kind == "exit"] == [(1, []), (9, ["v2"])]


def test_a_word_undef_at_the_entry_that_a_dispatch_arm_overwrites_is_live_to_the_end():
    """The old operands of DPP lines: read before any line writes it, the word is a pinned undef at
    the entry; dead behind the arm that overwrites it, it would be the same pinned undef again, one value to LLVM
    with the entry's, live from the entry through the arm's write ("overlap"). lift then lifts again with the
    word live to the end of the kernel: no dead value is made."""
    whole = """\
s_load_dwordx2 s[4:5], s[0:1], 0x0
s_cmp_eq_u32 s2, 0
s_cbranch_scc1 @7
v_mov_b32_e32 v2, 0
s_add_i32 s9, s9, 1
s_cbranch_scc0 @10
v_add_u32_e32 v4, v2, v0
v_add_u32_e32 v2, v2, v0
s_cmp_lg_u32 s9, 0
s_cbranch_scc1 @3
s_endpgm
"""
    tool = _tool()
    _ins, _st, _tree, _masked, em = _emitter(tool, whole)
    unknown = tool.word_keys(em.blocks[0].live_in)
    assert "v2" in unknown and "kill=['v2']" in "\n".join(em.L)
    assert tool.undef_again(unknown, em.kills) == {"v2"}
    tool._LIVE_END.update({("v", 2)})
    try:
        _ins, _st, _tree, _masked, em = _emitter(tool, whole)
    finally:
        tool._LIVE_END.clear()
    assert "kill=['v2']" not in "\n".join(em.L)
    assert tool.undef_again(tool.word_keys(em.blocks[0].live_in), em.kills) == set()
    # an arm that overwrites the word and ends the kernel (B02: ..., s_endpgm): live to the end, the word is live
    # behind that arm too. Its way on is the end of the function, whose layout is EXEC alone
    end_arm = """\
s_load_dwordx2 s[4:5], s[0:1], 0x0
s_cmp_eq_u32 s2, 0
s_cbranch_scc1 @9
v_mov_b32_e32 v2, 0
s_add_i32 s9, s9, 1
s_cbranch_scc0 @9
v_add_u32_e32 v2, v2, v0
ds_write_b32 v0, v2
s_endpgm
v_add_u32_e32 v4, v2, v0
ds_write_b32 v0, v4
s_cmp_lg_u32 s9, 0
s_cbranch_scc1 @3
s_endpgm
"""
    _ins, _st, tree, _masked, em = _emitter(tool, end_arm)
    assert tree == [("dispatch", 0, 5)]
    assert """env = G.goto(env, 5, DISPATCH["B00"], kill=['v2'])  # s_endpgm""" in "\n".join(em.L)
    assert tool.undef_again(tool.word_keys(em.blocks[0].live_in), em.kills) == {"v2"}
    tool._LIVE_END.update({("v", 2)})
    try:
        _ins, _st, _tree, _masked, em = _emitter(tool, end_arm)
    finally:
        tool._LIVE_END.clear()
    assert [words for kind, _x, _key, words in em.kills if kind == "goto"] == [[], [], ["v4"], []]
    assert tool.undef_again(tool.word_keys(em.blocks[0].live_in), em.kills) == set()


def test_an_sgpr_word_undef_at_the_entry_and_dead_later_is_not_made_live_to_the_end():
    """`undef_again` takes the VGPR / AGPR words: only they are placed undef at the entry (`G.unwritten`); an SGPR
    word read before any line writes it is left to the author (a TODO of the entry), whatever a kill names."""
    tool = _tool()
    kills = [("goto", 0, 'DISPATCH["B00"]', ["s9", "v2"]), ("exit", 1, 'LOOP["B01"]', ["a3", "s10"])]
    assert tool.undef_again({"s9", "s10", "v2", "a3", "v7"}, kills) == {"v2", "a3"}
    assert tool.undef_again({"s9", "s10"}, kills) == set()


def test_a_lift_done_again_leaves_the_log_and_the_files_of_its_last_pass(tmp_path, monkeypatch, capsys):
    """The pass that asks for more registers live to the end is dropped: what it printed, and what it wrote that
    was not there before (a region of other cuts would stay beside the last pass's)."""
    tool = _tool()
    out = tmp_path / "out"
    (out / "regions").mkdir(parents=True)
    (out / "regions" / "kept.py").write_text("there before the lift\n")
    seen = []

    def one_pass(a, live_end):
        seen.append(set(live_end))
        print(f"pass with {sorted(live_end)}")
        which = "first" if not live_end else "last"
        (out / "regions" / f"{which}_region.py").write_text(which)
        (out / which).mkdir()
        (out / which / "k_lifted.py").write_text(which)
        return set() if live_end else {("v", 61), ("v", 60)}

    monkeypatch.setattr(tool, "lift_pass", one_pass)
    assert tool.lift(argparse.Namespace(out=str(out))) == 0
    assert seen == [set(), {("v", 60), ("v", 61)}]
    assert capsys.readouterr().out == (
        "asm2kernel: v60, v61 live to the end of the kernel (undef at the entry, and dead behind a later write: the "
        "two would be one value)\npass with [('v', 60), ('v', 61)]\n"
    )
    assert sorted(str(p.relative_to(out)) for p in out.rglob("*")) == [
        "last", "last/k_lifted.py", "regions", "regions/kept.py", "regions/last_region.py",
    ]  # fmt: skip
    # one pass that stands: its log as it is
    monkeypatch.setattr(tool, "lift_pass", lambda a, live_end: print("one pass") or set())
    assert tool.lift(argparse.Namespace(out=str(tmp_path / "none"))) == 0
    assert capsys.readouterr().out == "one pass\n"


def test_a_lift_that_fails_in_a_later_pass_prints_the_log_of_that_pass(tmp_path, monkeypatch, capsys):
    """The log of a pass is held back until the pass stands; a pass that raises has its log printed (what it said
    up to the error), and the dropped pass in front of it still has none."""
    tool = _tool()

    def one_pass(a, live_end):
        print(f"pass with {sorted(live_end)}")
        if live_end:
            raise RuntimeError("in the second pass")
        return {("v", 60)}

    monkeypatch.setattr(tool, "lift_pass", one_pass)
    with pytest.raises(RuntimeError, match="in the second pass"):
        tool.lift(argparse.Namespace(out=str(tmp_path / "out")))
    out = capsys.readouterr().out
    assert "pass with [('v', 60)]\n" in out and "pass with []" not in out


def test_the_registers_live_to_the_end_only_grow_from_pass_to_pass(tmp_path, monkeypatch):
    """A pass asks for the registers to add (a word the lift with more registers live to the end makes dead
    anew can be another one): the next pass has those of every pass in front of it, so that the passes come to
    an end."""
    tool = _tool()
    seen, words = [], [("v", 60), ("v", 61)]

    def one_pass(a, live_end):
        assert not seen or set(live_end) >= seen[-1], f"{set(live_end)} after {seen}"
        seen.append(set(live_end))
        return {next(w for w in words if w not in live_end)} if not live_end >= set(words) else set()

    monkeypatch.setattr(tool, "lift_pass", one_pass)
    assert tool.lift(argparse.Namespace(out=str(tmp_path / "out"))) == 0
    assert seen == [set(), {("v", 60)}, {("v", 60), ("v", 61)}]


def test_a_per_lane_loop():
    whole = """\
v_mov_b32_e32 v4, 0
s_mov_b64 s[16:17], 0
v_lshrrev_b32_e32 v3, 1, v3
v_add_u32_e32 v4, 1, v4
v_cmp_gt_u32_e32 vcc, 2, v3
s_or_b64 s[16:17], vcc, s[16:17]
s_andn2_b64 exec, exec, s[16:17]
s_cbranch_execnz @2
s_or_b64 exec, exec, s[16:17]
ds_write_b32 v3, v4
s_endpgm
"""
    tree, masked, text = _emit(_tool(), whole)
    assert tree[1] == ("lloop", 1, 2, [("block", 1), ("block", 2)], "s[16:17]")
    assert masked == set()
    assert '        env["_go"] = ~G.mask(env, "s[16:17]")' in text


def test_a_branch_into_a_loop_is_a_dispatch():
    # B00's branch goes past the loop's head B01 into B03; the head part B01..B02 has an exit test in it, so the
    # loop's first segment ends inside the head part and no first-trip skip fits (without that exit it is an
    # "eloop": test_a_loop_entered_past_its_head_skips_the_head_on_the_first_trip)
    whole = """\
s_load_dwordx2 s[4:5], s[0:1], 0x0
s_cmp_eq_u32 s2, 0
s_cbranch_scc1 @7
v_add_u32_e32 v1, 1, v0
s_add_i32 s9, s9, 1
s_cbranch_scc0 @10
v_add_u32_e32 v4, 3, v0
v_add_u32_e32 v2, 2, v0
s_cmp_lg_u32 s9, 0
s_cbranch_scc1 @3
s_endpgm
"""
    tree, _masked, text = _emit(_tool(), whole)
    assert tree == [("dispatch", 0, 4), ("block", 4)]
    # B00 has no predecessor in the loop: it runs in front of it and sets the first state
    assert '    env = G.conform(env, DISPATCH["B00"], state=G.pick(G.taken(env, "scc1"), 3, 1))' in text
    assert '    while env["_state"] != 4:' in text
    assert "# B00\n" not in text.split("while")[1]
    # B03 writes v2, which no block behind it reads: carried on as a dead value, not as the one B03 overwrote
    assert 'G.goto(env, G.pick(G.taken(env, "scc1"), 1, 4), DISPATCH["B00"], kill=[\'v2\'])' in text


def test_a_mask_carried_from_an_earlier_block_is_a_select():
    C = _tool().C
    assert C.carry_code("v_cndmask_b32_e32 v8, v18, v19, vcc") == (
        'env = G.cndmask(env, "v8", "v18", "v19", "vcc")  # v_cndmask_b32_e32 v8, v18, v19, vcc'
    )
    assert C.carry_code("v_cndmask_b32_e32 v4, -4, v12, vcc").startswith('env = G.cndmask(env, "v4", -4, "v12", "vcc")')
    assert C.carry_code("v_cndmask_b32_e64 v1, 0, 1.0, s[4:5]").startswith(
        'env = G.cndmask(env, "v1", 0, 1.0, "s[4:5]")'
    )
    assert C.carry_code("v_addc_co_u32_e32 v1, vcc, 0, v2, vcc") is None
    # s_cselect_b32 on the SCC of a control line in front of it
    assert C.carry_code("s_cselect_b32 s35, s18, 4").startswith('env = G.cselect(env, "s35", "s18", 4)  # s_cselect')
    assert C.carry_code("s_cselect_b32 s5, 0, -1").startswith('env = G.cselect(env, "s5", 0, -1)')


def test_the_reserved_sgpr_is_renamed():
    tool = _tool()
    whole = """\
s_mov_b32 s32, 0
s_mov_b64 s[34:35], s[4:5]
s_add_i32 s32, s32, 1
s_and_saveexec_b64 s[32:33], vcc
global_store_dword v1, v3, s[34:35]
s_endpgm
"""
    name, ins = tool.read_function(whole)
    # s32 and the pair on it move together, kept even: the first free even pair is s[0:1]; s[34:35] stays
    assert tool.rename_reserved(ins) == [(32, 33, 0)]
    assert [x.asm for x in ins][:5] == [
        "s_mov_b32 s0, 0",
        "s_mov_b64 s[34:35], s[4:5]",
        "s_add_i32 s0, s0, 1",
        "s_and_saveexec_b64 s[0:1], vcc",
        "global_store_dword v1, v3, s[34:35]",
    ]
    name, ins = tool.read_function("s_mov_b32 s31, 0\ns_endpgm\n")
    assert tool.rename_reserved(ins) is None


def test_a_reserved_sgpr_with_no_free_range_and_s100():
    tool = _tool()
    whole = """\
s_load_dwordx4 s[32:35], s[0:1], 0x0
s_mov_b32 s2, 1
s_mov_b32 s4, 1
s_mov_b32 s5, 2
s_add_u32 s6, s4, s5
s_mov_b32 s9, 0
s_mov_b32 s100, s9
s_endpgm
"""
    name, ins = tool.read_function(whole)
    # below s12 no 4-aligned range is free: s[0:3] holds the entry registers, s[4:7] three values, s[8:11] one
    # (s9, moved to s3 first); s100 then takes the first free SGPR
    assert tool.rename_reserved(ins, top=12, keep={0, 1, 2}) == [(9, 9, 3), (32, 35, 8), (100, 100, 7)]
    assert [x.asm for x in ins][:7] == [
        "s_load_dwordx4 s[8:11], s[0:1], 0x0",
        "s_mov_b32 s2, 1",
        "s_mov_b32 s4, 1",
        "s_mov_b32 s5, 2",
        "s_add_u32 s6, s4, s5",
        "s_mov_b32 s3, 0",
        "s_mov_b32 s7, s3",
    ]
    name, ins = tool.read_function("s_mov_b32 s32, 0\ns_mov_b32 s0, s32\ns_endpgm\n")
    with pytest.raises(SystemExit, match="no SGPR range can take it"):
        tool.rename_reserved(ins, top=1, keep={0})


def _naming(tool, sgprs, more=""):
    """The lines of a function that names each of sgprs alone, and what `more` names."""
    return tool.read_function("".join(f"s_mov_b32 s{n}, 0\n" for n in sgprs) + more + "s_endpgm\n")[1]


def test_a_reserved_sgpr_moves_up_to_the_sgpr_budget():
    tool = _tool()
    # s0..s95 are named: the free 4-aligned range is s[96:99], below the budget of 102
    ins = _naming(tool, [n for n in range(96) if not 32 <= n <= 35], "s_load_dwordx4 s[32:35], s[0:1], 0x0\n")
    assert tool.rename_reserved(ins, keep={0, 1, 2}) == [(32, 35, 96)]
    assert ins[-2].asm == "s_load_dwordx4 s[96:99], s[0:1], 0x0"
    # s100 and s101 are below the budget and reserved: nothing goes there
    ins = _naming(tool, [n for n in range(100) if n != 99])
    assert tool.rename_reserved(ins, keep={0, 1, 2}) == [(32, 32, 99)]
    ins = _naming(tool, [n for n in range(100) if n != 32], "s_mov_b32 s100, 0\n")
    with pytest.raises(SystemExit, match="no SGPR range can take it"):
        tool.rename_reserved(ins, keep={0, 1, 2})


def test_a_reserved_sgpr_takes_a_range_whose_registers_move_to_the_ones_it_leaves():
    tool = _tool()
    # 99 SGPRs named, 99 the build places: only s3 is free. s[32:35] takes s[8:11], the
    # range with the fewest groups to move (s[8:9], s10, s11), and they go to s3 and to s[33:35], which s[32:35]
    # leaves: the moves are one permutation, made in every line at once
    more = "s_mov_b64 s[8:9], s[0:1]\ns_load_dwordx4 s[32:35], s[0:1], 0x0\n"
    more += "s_add_u32 s33, s34, s35\ns_add_u32 s9, s10, s11\n"
    ins = _naming(tool, [n for n in range(100) if n != 3 and not 32 <= n <= 35], more)
    before = {s for x in ins for lo, hi in tool._sgpr_ranges(x.asm) for s in range(lo, hi + 1)}
    assert tool.rename_reserved(ins, keep={0, 1, 2}) == [(8, 9, 34), (10, 10, 3), (11, 11, 33), (32, 35, 8)]
    assert [x.asm for x in ins][-5:-1] == [
        "s_mov_b64 s[34:35], s[0:1]",
        "s_load_dwordx4 s[8:11], s[0:1], 0x0",
        "s_add_u32 s9, s10, s11",
        "s_add_u32 s35, s3, s33",
    ]
    after = {s for x in ins for lo, hi in tool._sgpr_ranges(x.asm) for s in range(lo, hi + 1)}
    assert len(after) == len(before) == 99 and not after & set(tool.RESERVED_SGPRS)
    assert [x.asm for x in ins][:13] == [f"s_mov_b32 s{n}, 0" for n in (0, 1, 2, 4, 5, 6, 7, 34, 35, 3, 33, 12, 13)]


def test_a_register_moved_out_of_the_way_takes_a_free_one_before_one_the_reserved_range_leaves():
    tool = _tool()
    # s[60:63] holds s60 alone, and s97 is free: s60 goes there. s33..s35, which s[32:35] leaves, come lower, but
    # they are taken only when the free registers do not take every move (the rename of a kernel that could be
    # renamed before stays as it was)
    names = [n for n in range(100) if n not in (32, 33, 34, 35, 61, 62, 63, 97)]
    ins = _naming(tool, names, "s_load_dwordx4 s[32:35], s[0:1], 0x0\n")
    assert tool.rename_reserved(ins, keep={0, 1, 2}) == [(60, 60, 97), (32, 35, 60)]


def test_more_sgprs_than_the_build_places_is_said_with_the_count():
    tool = _tool()
    # s0..s101 all named: 102 values, and s32, s100 and s101 take none; no rename fits
    ins = _naming(tool, range(102))
    with pytest.raises(SystemExit, match="can take it: the kernel names 102 SGPRs and the build places 99"):
        tool.rename_reserved(ins, keep={0, 1, 2})
    # one register too many, met at s100 after s32 went to the free s3
    ins = _naming(tool, [n for n in range(101) if n != 3])
    with pytest.raises(SystemExit, match=r"s\[100:100\] holds the reserved s100 and no SGPR .* names 100 SGPRs"):
        tool.rename_reserved(ins, keep={0, 1, 2})
    # no more names than places (s0, s1, s2 and s32 below s4 or reserved: 4, and s0..s3 to place them), but the one
    # 4-aligned range holds the entry registers: no rename, and no count, which would say the wrong reason (s33..s35
    # are above the budget here and not counted)
    ins = _naming(tool, [2], "s_load_dwordx4 s[32:35], s[0:1], 0x0\n")
    with pytest.raises(SystemExit) as err:
        tool.rename_reserved(ins, top=4, keep={0, 1, 2})
    assert str(err.value) == "asm2kernel: s[32:35] holds the reserved s32 and no SGPR range can take it"


def test_label_symbols_stay_in_the_function():
    tool = _tool()
    # a hand-written code object: objdump starts a "function" at the label and writes it as the branch operand
    text = """\
0000000000001c00 <kern>:
\ts_cmp_eq_u32 s2, 0                                         // 000000001C00: BF068002
\ts_cbranch_scc1 L_end                                       // 000000001C04: BF850001
\tv_mov_b32_e32 v1, 0                                        // 000000001C08: 7E020280

0000000000001c0c <L_end>:
\ts_endpgm                                                   // 000000001C0C: BF810000
"""
    name, ins = tool.read_function(text)
    assert name == "kern" and [x.asm for x in ins] == [
        "s_cmp_eq_u32 s2, 0",
        "s_cbranch_scc1 1",  # the target from the SOPP encoding: 0x1c04 + 4 + 4 * 1
        "v_mov_b32_e32 v1, 0",
        "s_endpgm",
    ]
    assert ins[1].target == 3


def test_a_label_no_branch_names_stays_in_the_function():
    tool = _tool()
    # Two symbols at one address (here `L_skip` / `code_exit`): objdump heads the block with one and writes the
    # branch with the other. A label no branch goes to, which the code falls into (`L_tail`). Neither starts a
    # function.
    text = """\
0000000000001c00 <kern>:
\ts_cmp_eq_u32 s2, 0                                         // 000000001C00: BF068002
\ts_cbranch_scc1 code_exit                                   // 000000001C04: BF850002

0000000000001c08 <L_tail>:
\tv_mov_b32_e32 v1, 0                                        // 000000001C08: 7E020280
\tv_mov_b32_e32 v2, 0                                        // 000000001C0C: 7E040280

0000000000001c10 <L_skip>:
\ts_endpgm                                                   // 000000001C10: BF810000
"""
    name, ins = tool.read_function(text)
    assert name == "kern" and [x.asm for x in ins] == [
        "s_cmp_eq_u32 s2, 0",
        "s_cbranch_scc1 2",
        "v_mov_b32_e32 v1, 0",
        "v_mov_b32_e32 v2, 0",
        "s_endpgm",
    ]
    assert ins[1].target == 4
    # a symbol behind an instruction that ends the control flow, which no branch goes to, is the next function
    text = text.replace("code_exit ", "L_tail    ").replace("BF850002", "BF850000")
    text = text.replace("v_mov_b32_e32 v2, 0     ", "s_branch L_tail         ").replace("7E040280", "BF82FFFE")
    name, ins = tool.read_function(text, "kern")
    assert [x.asm for x in ins] == ["s_cmp_eq_u32 s2, 0", "s_cbranch_scc1 0", "v_mov_b32_e32 v1, 0", "s_branch 65534"]
    assert [x.target for x in ins] == [None, 2, None, 2]


def _code_object(path, symbols, flags=0):
    """A minimal ELF64 file with the symbols [(name, value, type[, section])] in its .symtab: of section 1 (.text),
    or of the section given (0: undefined); ``flags``: its ELF flags."""
    strtab = b"\0" + b"".join(n.encode() + b"\0" for n, *_rest in symbols)
    shstr = b"\0.text\0.symtab\0.strtab\0"
    sym, at = b"\0" * 24, 1
    for n, value, typ, *section in symbols:
        sym += struct.pack("<IBBHQQ", at, typ, 0, section[0] if section else 1, value, 0)
        at += len(n) + 1
    o_str, o_shstr, o_sym = 64, 64 + len(strtab), 64 + len(strtab) + len(shstr)
    secs = [
        (0, 0, 0, 0, 0, 0),
        (1, 1, 0x1C00, 0, 0, 0),  # .text
        (7, 2, 0, o_sym, len(sym), 3),  # .symtab, its names in section 3
        (15, 3, 0, o_str, len(strtab), 0),  # .strtab
        (15, 3, 0, o_shstr, len(shstr), 0),  # the section names
    ]
    head = bytearray(64)
    head[:4] = b"\x7fELF"
    head[4:6] = b"\x02\x01"  # 64-bit, little-endian
    struct.pack_into("<H", head, 0x12, 224)  # EM_AMDGPU
    struct.pack_into("<Q", head, 0x28, o_sym + len(sym))
    struct.pack_into("<I", head, 0x30, flags)
    struct.pack_into("<HHH", head, 0x3A, 64, len(secs), 4)
    heads = b"".join(
        struct.pack("<IIQQQQIIQQ", n, t, 0, addr, off, size, link, 0, 0, 0) for n, t, addr, off, size, link in secs
    )
    path.write_bytes(bytes(head) + strtab + shstr + sym + heads)
    return str(path)


# kern branches over a labelled piece that nothing reaches (L_dead) to L_end; a second function behind it
TWO_FUNCTIONS = """\
0000000000001c00 <kern>:
\ts_cmp_eq_u32 s2, 0                                         // 000000001C00: BF068002
\ts_cbranch_scc1 L_end                                       // 000000001C04: BF850003
\ts_branch L_end                                             // 000000001C08: BF820002

0000000000001c0c <L_dead>:
\tv_mov_b32_e32 v1, 0                                        // 000000001C0C: 7E020280
\tv_mov_b32_e32 v2, 0                                        // 000000001C10: 7E040280

0000000000001c14 <L_end>:
\ts_endpgm                                                   // 000000001C14: BF810000

0000000000001c18 <helper>:
\tv_add_co_u32_e64 v1, s[4:5], v1, v2                        // 000000001C18: D1190401 00020501
\ts_endpgm                                                   // 000000001C20: BF810000
"""


def test_the_function_symbols_of_the_code_object_say_where_a_function_starts(tmp_path):
    tool = _tool()
    symbols = [("L_dead", 0x1C0C, 0), ("L_end", 0x1C14, 0), ("kern", 0x1C00, 2), ("helper", 0x1C18, 2)]
    elf = tool.read_elf(_code_object(tmp_path / "two.co", symbols))
    assert elf["functions"] == {"kern": 0x1C00, "helper": 0x1C18}
    # every symbol that is no function is a label of the function in front of it, reached or not
    name, ins = tool.read_function(TWO_FUNCTIONS, None, elf["functions"])
    assert name == "kern" and len(ins) == 6 and [x.target for x in ins] == [None, 5, 5, None, None, None]
    name, ins = tool.read_function(TWO_FUNCTIONS, "helper", elf["functions"])
    assert [x.asm for x in ins] == ["v_add_co_u32_e64 v1, s[4:5], v1, v2", "s_endpgm"]
    # a label at the first instruction of a function: objdump heads the function with it (the name that sorts last)
    name, ins = tool.read_function(TWO_FUNCTIONS.replace("<kern>", "<zz_entry>"), None, elf["functions"])
    assert name == "kern" and len(ins) == 6
    # the symbols of another code object (no symbol of the listing at a function's address) say nothing about it:
    # the listing is read alone, where helper, behind an s_endpgm, starts a function
    name, ins = tool.read_function(TWO_FUNCTIONS, "helper", {"kern": 0x2000})
    assert name == "helper" and len(ins) == 2


def test_an_undefined_function_symbol_is_no_function_of_the_code_object(tmp_path):
    tool = _tool()
    # a function the code object calls and does not define (section 0): it has no code here
    symbols = [("kern", 0x1C00, 2), ("ext", 0x1C08, 2, 0), ("helper", 0x1C18, 2)]
    assert tool.read_elf(_code_object(tmp_path / "ext.co", symbols))["functions"] == {"kern": 0x1C00, "helper": 0x1C18}


def test_lift_takes_the_arch_of_a_code_object_from_its_elf_flags(tmp_path, monkeypatch, capsys):
    """A code object is lifted for the processor its ELF flags name, an --arch they contradict is refused, and a
    listing is lifted for --arch, else for gfx942."""
    tool = _tool()
    seen = []
    monkeypatch.setattr(tool, "lift", lambda a: seen.append(a.arch) or 0)
    code = _code_object(tmp_path / "k.co", [("kern", 0x1C00, 2)], flags=0x54F)
    listing = tmp_path / "k.lst"
    listing.write_text(_listing(KERN))
    rest = ["--out", str(tmp_path / "out"), "--oplist", str(tmp_path / "ops.tsv")]
    assert tool.main(["lift", code, *rest]) == 0
    assert tool.main(["lift", str(listing), *rest]) == 0
    assert tool.main(["lift", str(listing), "--arch", "gfx950", *rest]) == 0
    assert seen == ["gfx950", "gfx942", "gfx950"]
    with pytest.raises(SystemExit) as refused:
        tool.main(["lift", code, "--arch", "gfx942", *rest])
    assert refused.value.code == 2 and len(seen) == 3
    message = "--arch gfx942 was given and the code object's ELF flags name gfx950 (EF_AMDGPU_MACH 0x4f)"
    assert message in capsys.readouterr().err


def test_lift_and_compare_read_the_function_as_the_symbol_table_of_the_code_object_says(tmp_path):
    """`lift --meta` and `compare` (`_load`) hand the code object's function symbols to `read_function`. Here objdump
    heads the function with a label at its first instruction (zz_entry, which the listing alone takes for the
    function): by the symbol table the function is kern."""
    tool = _tool()
    text = _listing(("zz_entry", [MOV1, MOV2, END]))
    assert tool.read_function(text)[0] == "zz_entry"
    code = _code_object(tmp_path / "k.co", [("zz_entry", 0x1C00, 0), ("kern", 0x1C00, 2)])
    listing = tmp_path / "k.lst"
    listing.write_text(text)
    names = tmp_path / "ops.tsv"
    names.write_text(M0_RULE_OPS)
    out = tmp_path / "out"
    argv = ["lift", str(listing), "--meta", code, "--out", str(out), "--oplist", str(names), "--grid", "(1, 1, 1)"]
    assert tool.main(argv) == 0
    assert json.loads((out / "regions" / "blocks.json").read_text())["function"] == "kern"
    objdump = tmp_path / "objdump"  # the disassembler `_load` runs on the code object: here, the listing
    objdump.write_text(f"#!/bin/sh\ncat {listing}\n")
    objdump.chmod(0o755)
    name, ins, _elf = tool._load(code, None, str(objdump))
    assert name == "kern" and len(ins) == 3


def test_a_branch_out_of_the_function_is_said_with_where_it_goes():
    tool = _tool()
    functions = {"kern": 0x1C00, "helper": 0x1C18}
    # into another function of the code object
    text = TWO_FUNCTIONS.replace("s_branch L_end   ", "s_branch helper  ").replace("BF820002", "BF820003")
    with pytest.raises(
        SystemExit, match=r"0x1c08 of kern \(`s_branch helper`\) goes to 0x1c18, an instruction of helper"
    ):
        tool.read_function(text, None, functions)
    # into the middle of an instruction
    text = TWO_FUNCTIONS.replace("s_branch L_end   ", "s_branch helper+4").replace("BF820002", "BF820004")
    with pytest.raises(
        SystemExit, match=r"goes to 0x1c1c, the middle of the instruction at 0x1c18 \(`v_add_co_u32_e64 .*`\) of helper"
    ):
        tool.read_function(text, None, functions)
    # to where the listing has no instruction
    text = TWO_FUNCTIONS.replace("BF820002", "BF820100")
    with pytest.raises(SystemExit, match=r"goes to 0x200c, where the listing has no instruction \(0x1c00 to 0x1c20\)"):
        tool.read_function(text, None, functions)
    # to the padding behind the last instruction
    text = TWO_FUNCTIONS.replace("v_add_co_u32_e64 v1, s[4:5], v1, v2", "s_nop 0").replace(
        "D1190401 00020501", "BF800000"
    )
    text = (
        text.replace("<helper>", "<L_pad>")
        .replace("s_branch L_end   ", "s_branch L_pad   ")
        .replace("BF820002", "BF820003")
    )
    text = text[: text.rindex("\ts_endpgm")]
    with pytest.raises(SystemExit, match=r"0x1c08 of kern \(`s_branch L_pad`\) goes to 0x1c18, the padding behind"):
        tool.read_function(text, None, {"kern": 0x1C00})
    # a hotloop.py listing: to the padding behind its last instruction
    with pytest.raises(SystemExit, match=r"the branch at line 1 \(`s_cbranch_scc1`\) goes to the padding behind"):
        tool.read_function("v_mov_b32_e32 v1, 0\ns_cbranch_scc1 @3\ns_endpgm\ns_nop 0\n")


def _listing(*symbols):
    """The objdump text of [(symbol, [(instruction, its encoding words)])], the addresses running on from 0x1c00."""
    out, addr = [], 0x1C00
    for name, rows in symbols:
        out.append(f"\n{addr:016x} <{name}>:")
        for asm, words in rows:
            out.append(f"\t{asm:<58} // {addr:012X}: {words}")
            addr += 4 * len(words.split())
    return "\n".join(out) + "\n"


END, NOP = ("s_endpgm", "BF810000"), ("s_nop 0", "BF800000")
MOV1, MOV2 = ("v_mov_b32_e32 v1, 0", "7E020280"), ("v_mov_b32_e32 v2, 0", "7E040280")
KERN = ("kern", [MOV1, MOV2, MOV1, MOV2, END])


def test_a_symbol_of_padding_alone_is_no_function_the_code_behind_it_belongs_to():
    """llvm-objdump of an LLVM-built code object: `.text` heads the `s_nop 0` padding in front of
    the kernel. Padding is no code that runs into the kernel's symbol: the kernel starts there, under its name."""
    tool = _tool()
    text = _listing((".text", [NOP] * 4), KERN)
    for func in (None, "kern"):
        name, ins = tool.read_function(text, func)
        assert name == "kern" and [x.asm for x in ins] == [asm for asm, _words in KERN[1]]
    # between two functions too
    name, ins = tool.read_function(_listing(("f", [MOV1, END]), ("pad", [NOP, NOP]), KERN))
    assert name == "kern" and len(ins) == 5


def test_a_listing_alone_does_not_guess_what_a_symbol_the_code_runs_into_is():
    tool = _tool()
    # The code in front can run into kern, and no branch goes to kern or across it: a label entered from above
    # alone, or the next function behind code that does not return (a trap, a call, a branch always taken, data).
    # Neither is taken silently: with no name given the two readings differ in where the kernel starts.
    for last in (("s_trap 2", "BF920002"), ("s_cbranch_scc1 small", "BF85FFFE"), MOV2,
                 ("s_swappc_b64 s[30:31], s[4:5]", "BE9E1E04")):  # fmt: skip
        text = _listing(("small", [MOV1, last]), KERN)
        with pytest.raises(SystemExit) as err:
            tool.read_function(text)
        said = str(err.value)
        assert "does not say whether kern is a label of small or the next function" in said
        assert f"(behind 0x1c04 `{last[0]}`)" in said and "--meta" in said
        assert "--func small reads kern as a label of small, --func kern as a function of its own" in said
        name, ins = tool.read_function(text, "kern")
        assert name == "kern" and len(ins) == 5
        name, ins = tool.read_function(text, "small")
        assert name == "small" and len(ins) == 7
        # the symbol table says which
        assert [len(tool.read_function(text, None, fs)[1]) for fs in ({"small": 0x1C00, "kern": 0x1C08},
                                                                      {"small": 0x1C00})] == [5, 7]  # fmt: skip
    # code that cannot run into the symbol behind it ends its function: an s_endpgm, also with data behind it
    data = [(".long 0x3f800000", "3F800000"), ("v_cndmask_b32_e32 v0, s0, v0", "00000000")]
    name, ins = tool.read_function(_listing(("small", [MOV1, END] + data), KERN))
    assert name == "kern" and len(ins) == 5
    # a branch stays in its function: a symbol a branch goes across (L_dead), or to from in front (L_end), is a label
    name, ins = tool.read_function(TWO_FUNCTIONS)
    assert name == "kern" and len(ins) == 6 and [x.target for x in ins] == [None, 5, 5, None, None, None]
    # a loop head entered from above: the code in front runs into it and a branch (its own) goes to it, a label
    loop = [MOV2, ("s_cbranch_scc1 L_loop", "BF85FFFE"), END]
    name, ins = tool.read_function(_listing(("kern", [MOV1]), ("L_loop", loop)))
    assert name == "kern" and len(ins) == 4 and ins[2].target == 1
    # ... and behind code that ends its function, a symbol only its own branch goes to starts the next function
    own = [MOV1, MOV2, ("s_cbranch_scc1 f", "BF85FFFD"), END]
    name, ins = tool.read_function(_listing(("h", [MOV1, END]), ("f", own)))
    assert name == "f" and len(ins) == 4 and ins[2].target == 0


def test_a_name_that_starts_no_function_is_said_with_the_functions_there_are():
    tool = _tool()
    functions = {"kern": 0x1C00, "helper": 0x1C18}
    with pytest.raises(
        SystemExit,
        match=r"nope is no function of the listing: the listing has no symbol nope. Its functions: kern "
        r"\(6 instructions\), helper \(2 instructions\)",
    ):
        tool.read_function(TWO_FUNCTIONS, "nope", functions)
    # a label of a function: by the symbol table, and in a listing alone
    with pytest.raises(SystemExit, match=r"L_end is a label of kern \(the code object has no function symbol"):
        tool.read_function(TWO_FUNCTIONS, "L_end", functions)
    with pytest.raises(SystemExit, match=r"L_end is a label of kern \(a branch of kern goes to it or across it\)"):
        tool.read_function(TWO_FUNCTIONS, "L_end")
    # two function symbols at one address: each names the function, whichever symbol objdump heads it with
    functions["alias"] = 0x1C00
    for head in ("kern", "alias", "zz_entry"):
        for func in ("kern", "alias"):
            name, ins = tool.read_function(TWO_FUNCTIONS.replace("<kern>", f"<{head}>"), func, functions)
            assert name == func and len(ins) == 6


def test_the_signature_follows_the_kernarg_layout():
    tool = _tool()

    def arg(off, size, kind, name=None):
        return {".offset": off, ".size": size, ".value_kind": kind, **({".name": name} if name else {})}

    # FlyDSL's own code object names no argument: a pointer with its layout behind it is an fx.Tensor
    params, _ = tool._signature({".args": [arg(0, 8, "global_buffer"), arg(8, 16, "by_value")]})
    assert params == [("a0", "fx.Tensor")]
    # a hand-written one names them: the 8 bytes behind a pointer are padding, a 12-byte value at offset 4 mod 8 is
    # an Int32 and an 8-aligned Int64
    meta = {".args": [arg(0, 8, "global_buffer", "ptr"), arg(8, 8, "by_value", "_ptr_pad"), arg(16, 4, "by_value", "n"),
                      arg(20, 12, "by_value", "_n_pad"), arg(32, 8, "hidden_block_count_x")]}  # fmt: skip
    params, notes = tool._signature(meta)
    assert params == [("a0", "fx.Pointer"), ("a8", "fx.Int64"), ("a16", "fx.Int32"), ("a20", "fx.Int32"),
                      ("a24", "fx.Int64")]  # fmt: skip
    assert notes == []


def _lifted_like(tool, text, gaps=()):
    """Blocks with liveness as `lift` has them; the lines `gaps` count as lines the lifter refused."""
    name, ins = tool.read_function(text)
    for x in ins:
        x.inst = tool.A.Inst(x.asm, x.pad)
        x.inst.gap = "lifter" if x.k in gaps else ""
        tool.def_use(x)
    blocks = tool.cut_blocks(ins)
    st, tree, masked = tool.prepare(ins, blocks)
    return ins, blocks, st, tree, masked


def test_constant_exec_writes_are_followed():
    tool = _tool()
    whole = """\
v_mov_b32_e32 v1, 0
s_mov_b32 exec_lo, -1
s_mov_b32 exec_hi, 0
v_add_u32_e32 v1, 1, v1
s_mov_b32 exec_hi, -1
v_add_u32_e32 v1, 2, v1
ds_write_b32 v0, v1
s_endpgm
"""
    ins, blocks, st, tree, masked = _lifted_like(tool, whole)
    # the pair is one 64-bit write (lanes 0..31); the lone exec_hi = -1 behind it gives all lanes back
    assert st.exec_const == {
        1: (None, ""),
        2: (0x00000000FFFFFFFF, "s_mov_b32 exec_lo, -1; s_mov_b32 exec_hi, 0"),
        4: ((1 << 64) - 1, "s_mov_b32 exec_hi, -1"),
    }
    assert masked == {2}  # only the block under lanes 0..31 runs under `if env["exec"]:`
    items = [[("ctl", x) if x.control else ("region", b.name) for x in ins[b.lo : b.hi] if not x.pad] for b in blocks]
    em = tool.C.Emitter(ins, blocks, st, items, tool.layouts(blocks, [[] for _ in blocks]), masked, {"B02": []})
    em.nodes(tree, 1)
    text = "\n".join(em.L)
    assert 'env = G.mop(env, "mov", "exec", 0x00000000FFFFFFFF)  # s_mov_b32 exec_lo, -1; s_mov_b32 exec_hi, 0' in text
    assert 'env = G.mop(env, "mov", "exec", -1)  # s_mov_b32 exec_hi, -1' in text
    assert "G.hand" not in text


def test_dead_loads_and_what_only_they_feed_are_kept_with_a_use_behind_the_region():
    tool = _tool()
    whole = """\
s_load_dword s4, s[0:1], 0x0
s_load_dwordx2 s[6:7], s[0:1], 0x8
s_load_dword s5, s[0:1], 0x4
s_waitcnt lgkmcnt(0)
s_and_b32 s7, s7, 0xffff
s_cmp_eq_u32 s5, 0
s_cbranch_scc1 @7
s_or_b32 s7, s7, 0x40000
v_mov_b32_e32 v1, s5
v_mov_b32_e32 v9, 0
ds_write_b32 v0, v1
s_endpgm
"""
    ins, blocks, st, _tree, _masked = _lifted_like(tool, whole)
    for x in ins:  # the ALU lines as the lifter writes them (no side effect)
        if x.asm.startswith(("s_and_b32", "s_or_b32", "v_mov_b32")):
            x.inst.kind = "mi"
    # s4 is never read; s[6:7] only by s_and / s_or, whose s7 nothing reads (s_or sits in the next block); nothing
    # reads v9. Each is kept with the registers that reach the end of its block as a live-out (s7 of the load is
    # written again by s_and); the lifter would leave the ALU lines to FlyDSL, which drops them
    kept, gone = tool.dead_lines(ins, blocks, st.partial)
    assert {ins[k].asm: regs for k, regs in kept.items()} == {
        "s_load_dword s4, s[0:1], 0x0": {("s", 4)},
        "s_load_dwordx2 s[6:7], s[0:1], 0x8": {("s", 6)},
        "s_and_b32 s7, s7, 0xffff": {("s", 7)},
        "s_or_b32 s7, s7, 0x40000": {("s", 7)},
        "v_mov_b32_e32 v9, 0": {("v", 9)},
    }
    assert gone == []
    assert ("s", 7) in blocks[0].live_out  # s_or reads it in the next block
    assert ins[9].asm == "v_mov_b32_e32 v9, 0" and ins[9].defs == {("v", 9)}
    # a dead load whose register the block writes again before anything could read it (a readfirstlane,
    # an s_load and s_mov lines): kept, and its part cut in front of the write, so that s4 is
    # a live-out of the part in front; one cut serves the two lines in front of it. The compare a kept s_cselect
    # reads stays with it
    text = """\
s_load_dword s4, s[0:1], 0x0
s_mov_b32 s5, -16
s_waitcnt lgkmcnt(0)
v_mov_b32_e32 v1, 2
s_mov_b32 s5, s6
s_mov_b32 s4, 0
s_cmp_eq_u32 s3, 0
s_cselect_b32 s7, 1, 0
ds_write_b32 v0, v1
s_endpgm
"""
    ins, blocks, st, _tree, _masked = _lifted_like(tool, text)
    for x in ins:
        if x.asm.startswith(("s_mov_b32", "v_mov_b32", "s_cmp", "s_cselect")):
            x.inst.kind = "mi"
    kept, gone = tool.dead_lines(ins, blocks, st.partial)
    assert {ins[k].asm: regs for k, regs in kept.items()} == {
        "s_load_dword s4, s[0:1], 0x0": {("s", 4)},
        "s_mov_b32 s5, -16": {("s", 5)},
        "s_mov_b32 s5, s6": {("s", 5)},
        "s_mov_b32 s4, 0": {("s", 4)},
        "s_cmp_eq_u32 s3, 0": set(),
        "s_cselect_b32 s7, 1, 0": {("s", 7)},
    }
    assert gone == []
    cuts = tool.dead_cuts(ins, blocks, kept)
    assert [ins[k].asm for k in cuts] == ["s_mov_b32 s5, s6"]
    named = tool._parts(ins, blocks[0], {}, None, cuts)
    assert [[x.asm for x in w[1] if not x.pad] for kind, w in named if kind == "lines"] == [
        ["s_load_dword s4, s[0:1], 0x0", "s_mov_b32 s5, -16", "s_waitcnt lgkmcnt(0)", "v_mov_b32_e32 v1, 2"],
        ["s_mov_b32 s5, s6", "s_mov_b32 s4, 0", "s_cmp_eq_u32 s3, 0", "s_cselect_b32 s7, 1, 0", "ds_write_b32 v0, v1"],
    ]


def test_m0_is_carried_across_a_region_between_its_write_and_its_reader():
    tool = _tool()
    # M0 written and read by lines the driver cannot write (hand lines), a region between
    # them. The layout behind the region (and at a block entry) has to carry M0, or the reader gets undef
    units = {("s", 6), ("v", 8), ("m0", 0), ("scc", 0)}
    assert tool._layout_of(units) == ["s6", "v8", "scc", "m0", "exec"]
    whole = """\
s_mov_b32 m0, s7
s_cmp_eq_u32 s2, 0
s_cbranch_scc1 @3
v_writelane_b32 v8, s6, m0
global_store_dword v2, v8, s[4:5]
s_endpgm
"""
    ins, blocks, *_ = _lifted_like(tool, whole)
    assert ("m0", 0) in blocks[1].live_in
    lay = tool.layouts(blocks, [[] for _ in blocks])
    assert "m0" in lay[1] and "m0" not in lay[0]
    pytest.importorskip("flydsl.experimental.register_allocation")
    spec = importlib.util.spec_from_file_location("asm2kernel_glue_m0", REPO_ROOT / "tools" / "asm2kernel_glue.py")
    glue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(glue)
    m0 = object()  # the value the hand line wrote (no IR needed to carry it)
    assert glue.conform({"m0": m0}, ["m0"])["m0"] is m0
    # a special register read with no value is an error, not undef (that gave wrong code with no message)
    with pytest.raises(ValueError, match="m0 is read here, but no code on this path wrote it"):
        glue.get({}, "m0")


def test_every_operand_of_a_line_the_lifter_refused_is_read():
    tool = _tool()
    # v_swap_b32 reads both registers; the first operand is no plain result. Its producer v4 sits in the block
    # in front: v4 has to be live into B01, or the lifter leaves the v_add out as unread
    whole = """\
v_add_u32_e32 v4, 7, v1
v_add_u32_e32 v6, 7, v1
s_cmp_eq_u32 s2, 0
s_cbranch_scc1 @4
v_swap_b32 v4, v6
global_store_dword v2, v4, s[4:5]
s_endpgm
"""
    ins, blocks, *_ = _lifted_like(tool, whole, gaps={4})
    assert ("v", 4) in blocks[1].live_in and ("v", 4) in blocks[0].live_out
    ins, blocks, *_ = _lifted_like(tool, whole)  # not refused (a line read without lifting): as the text says
    assert ("v", 4) not in blocks[1].live_in


def test_a_rotated_loop_whose_lane_if_closes_at_the_latch():
    # An if whose then arm is the loop (entered behind the latch B02, which LLVM put on top)
    # and a tail B06 laid out behind the else arm B05; the per-lane if of B03 restores EXEC at the top of B02
    whole = """\
s_cmp_ge_i32 s10, s3
s_cbranch_scc1 @12
v_cmp_eq_u32_e64 s[6:7], 0, v1
s_branch @7
s_or_b64 exec, exec, s[26:27]
s_cmp_ge_i32 s10, s3
s_cbranch_scc1 @14
v_add_u32_e32 v2, 1, v2
s_add_i32 s10, s10, 1
s_and_saveexec_b64 s[26:27], s[6:7]
v_add_u32_e32 v3, 2, v3
s_branch @4
v_mov_b32_e32 v2, 0
s_branch @15
v_add_u32_e32 v2, v3, v2
ds_write_b32 v0, v2
s_endpgm
"""
    tree, masked, text = _emit(_tool(), whole)
    lif = ("lif", 3, [("block", 4)], "s[6:7]", "s[26:27]", 2)
    assert tree == [
        ("uif", 0, [("block", 1), ("rloop", 2, 4, [lif], 6), ("block", 6)], [("block", 5)], 7),
        ("block", 7),
    ]
    assert masked == set()
    # one trip: B03, the if around B04, then the latch B02 (its restore is the end of the if)
    trip = text.split("def trip_B02(env):")[1].split("return G.conform")[0]
    assert trip.index("B03_region") < trip.index("if c_B03:") < trip.index("B04_region") < trip.index("B02_region")
    assert 'env["_go"] = ~G.taken(env, "scc1")' in trip
    assert text.index("while (env := trip_B02(env))") < text.index("B06_region") < text.index("else:")


def test_both_arms_of_an_if_close_their_lane_if_at_the_join():
    whole = """\
s_cmp_lg_u32 s5, 0
s_cbranch_scc0 @8
v_cmp_eq_u32_e32 vcc, 0, v1
s_and_saveexec_b64 s[6:7], vcc
s_cbranch_execz @12
v_add_u32_e32 v2, 1, v2
v_add_u32_e32 v2, 1, v2
s_branch @12
v_cmp_eq_u32_e32 vcc, 1, v1
s_and_saveexec_b64 s[6:7], vcc
v_add_u32_e32 v2, 2, v2
v_add_u32_e32 v2, 2, v2
s_or_b64 exec, exec, s[6:7]
ds_write_b32 v0, v2
s_endpgm
"""
    tree, masked, text = _emit(_tool(), whole)
    assert tree == [
        (
            "uif",
            0,
            [("lif", 1, [("block", 3)], "vcc", "s[6:7]", 6)],
            [("lif", 4, [("block", 5)], "vcc", "s[6:7]", 6)],
            6,
        ),
        ("block", 6),
    ]
    assert masked == set()
    # the else arm does not open an if: the restore is reached with an EXEC no if set, so it is not taken
    tool = _tool()
    name, ins = tool.read_function(
        whole.replace("s_and_saveexec_b64 s[6:7], vcc\nv_add_u32_e32 v2, 2", "s_nop 0\nv_add_u32_e32 v2, 2")
    )
    for x in ins:
        x.inst = tool.A.Inst(x.asm, x.pad)
        tool.def_use(x)
    st, tree, masked = tool.prepare(ins, tool.cut_blocks(ins))
    restore = next(x.k for x in ins if x.asm == "s_or_b64 exec, exec, s[6:7]")
    assert restore not in st.absorbed and masked


def test_two_ways_decide_whether_one_tail_runs():
    # An unrolled loop and its remainder: B00 goes straight to the remainder B04 when the count is small,
    # the unrolled loop's way ends in B03, which skips the remainder when nothing is left
    whole = """\
s_cmp_lt_u32 s2, 4
s_cbranch_scc1 @9
s_mov_b32 s9, 0
v_add_u32_e32 v1, 4, v1
s_add_i32 s9, s9, 4
s_cmp_lt_u32 s9, s2
s_cbranch_scc1 @3
s_cmp_eq_u32 s3, 0
s_cbranch_scc1 @10
v_add_u32_e32 v1, 1, v1
ds_write_b32 v0, v1
s_endpgm
"""
    tree, masked, text = _emit(_tool(), whole)
    loop = ("loop", 2, 2, [([("block", 2)], 2, "back")])
    assert tree == [("tif", 0, [("block", 1), loop, ("block", 3)], None, 4, [("block", 4)], 5), ("block", 5)]
    assert masked == set()
    # the decision is carried in _go to one if around the tail, as "skip it" (the way that always runs it gives
    # False, a constant LLVM folds where it duplicates the branch); B00's flag is only the condition of the first if
    assert '        env["_go"] = G.taken(env, "scc1")  # s_cbranch_scc1: not taken runs the tail' in text
    assert '        env["_go"] = fx.Boolean(False)  # taken: straight to the tail' in text
    assert '    skip_B04 = env["_go"]' in text
    assert "    if ~skip_B04:\n        env = G.merge(full_tail_B04, env)" in text
    tool = _tool()
    name, ins = tool.read_function(whole)
    for x in ins:
        x.inst = tool.A.Inst(x.asm, x.pad)
        tool.def_use(x)
    tool.prepare(ins, tool.cut_blocks(ins))
    # the decider's compare is a value carried to the tail: FlyDSL computes it; B00's stays in its region
    assert ins[7].control == "read only by control" and not ins[0].control
    # An if/else whose arms both decide; the then arm goes on behind the else arm, whose decision
    # is s_cbranch_execnz into the tail and an s_branch past it
    tree, masked, text = _emit(
        _tool(),
        """\
s_cmp_eq_u32 s2, 0
s_cbranch_scc1 @4
v_add_u32_e32 v1, 1, v1
s_branch @7
s_mov_b32 s10, 0
s_cbranch_execnz @9
s_branch @10
s_cmp_lg_u32 s9, 0
s_cbranch_scc1 @10
v_add_u32_e32 v1, s10, v1
ds_write_b32 v0, v1
s_endpgm
""",
    )
    assert tree == [("tif", 0, [("block", 1), ("block", 4)], [("block", 2), ("block", 3)], 5, [("block", 5)], 6),
                    ("block", 6)]  # fmt: skip
    assert 'env["_go"] = ~G.taken(env, "execnz")  # s_cbranch_execnz: taken runs the tail' in text
    assert "fx.Boolean(False)" not in text


# B00's else arm B03 is laid out between the two parts of its then arm, B01..B02 and
# B04..B07; in the then arm, B02 always runs the tail B07 (s_branch), the loop's way ends in B06, which decides
K3_SHAPE = """\
s_cmp_gt_i32 s19, 1
s_cbranch_scc0 @6
s_cmp_eq_u32 s19, 2
s_cbranch_scc0 @8
v_mov_b32_e32 v2, 0
s_branch @15
v_mov_b32_e32 v2, 1
s_branch @16
s_mov_b32 s3, 0
v_add_u32_e32 v2, 1, v2
s_add_i32 s19, s19, -1
s_cmp_lg_u32 s19, 0
s_cbranch_scc1 @9
s_bitcmp0_b32 s2, 0
s_cbranch_scc1 @16
v_add_u32_e32 v2, 4, v2
ds_write_b32 v0, v2
s_endpgm
"""


def test_an_else_arm_inside_its_then_arm_is_laid_out_behind_it():
    tool = _tool()
    ins, blocks = _function(tool, K3_SHAPE)
    assert tool._dispatched(ins, blocks) > 0  # as laid out: B07 is entered from both parts of the then arm
    new, nblocks, moved = tool.relayout(ins, blocks, lambda asm: _line(tool, asm))
    assert moved == ["the else arm B03 of B00 (names of the listing) moved behind B07, the end of the then arm, "
                     "in front of B08"]  # fmt: skip
    # the then arm B01, B02, B04..B07 in one piece, an s_branch to the join B08 where B07 fell through into it, then
    # the else arm; the same edges between the same blocks
    asm = [x.asm for x in ins]
    assert [x.asm for x in new] == asm[:6] + asm[8:16] + ["s_branch 0"] + asm[6:8] + asm[16:]

    def edges(ins, blocks):
        return {(ins[b.lo].asm, ins[blocks[s].lo].asm) for b in blocks for s in b.succ}

    assert edges(new, nblocks) == edges(ins, blocks) and tool._dispatched(new, nblocks) == 0
    tree, masked, text = _emit(tool, K3_SHAPE, relayout=True)
    tif = ("tif", 1, [("block", 2)], [("block", 3), ("loop", 4, 4, [([("block", 4)], 4, "back")]), ("block", 5)], 6,
           [("block", 6)], 8)  # fmt: skip
    assert tree == [("uif", 0, [tif], [("block", 7)], 8), ("block", 8)]
    # B02 always runs the tail: "skip it" is False there, a constant LLVM folds where it duplicates the branch
    assert '            env["_go"] = fx.Boolean(False)  # s_branch: always runs the tail' in text
    assert '            env["_go"] = G.taken(env, "scc1")  # s_cbranch_scc1: not taken runs the tail' in text
    assert "        if ~skip_B06:" in text
    # nothing to lay out again: the listing as it was
    assert tool.relayout(new, nblocks, None) == (new, nblocks, [])


def test_a_loop_tested_at_the_top_is_a_guard_and_a_do_while():
    # The head B01 only tests and leaves, the body B02 goes back by s_branch
    whole = """\
s_mov_b32 s44, 4
s_cmp_le_i32 s44, 0
s_cbranch_scc1 @6
v_add_u32_e32 v1, 1, v1
s_add_i32 s44, s44, -1
s_branch @1
ds_write_b32 v0, v1
s_endpgm
"""
    tree, masked, text = _emit(_tool(), whole)
    loop = ("loop", 1, 2, [([("block", 1)], 1, "exit"), ([("block", 2)], 2, None)])
    assert tree == [("block", 0), loop, ("block", 3)]
    # the test as the guard, then a trip of body and test: the next trip's test is computed behind the body's
    # write of s44, not from the s44 in front of it
    guard = text.index('env["_go"] = ~G.taken(env, "scc1")  # s_cbranch_scc1: the guard')
    trip = text.split("def trip_B01(env):")[1].split("return G.conform")[0]
    assert guard < text.index('    if env["_go"]:') < text.index("def trip_B01(env):")
    assert trip.index("B02_region") < trip.index('env["_go"] = ~G.taken(env, "scc1")')
    assert '        while (env := trip_B01(env))["_go"]:' in text


def test_two_constant_vcc_halves_are_one_vcc_write():
    tool = _tool()
    lo, hi = "s_mov_b32 vcc_lo, -1   [register-half]", "s_mov_b32 vcc_hi, 0   [register-half]"
    glue = ("glue", 'env = G.mop(env, "mov", "vcc", 0x00000000FFFFFFFF)  # s_mov_b32 vcc_lo, -1; s_mov_b32 vcc_hi, 0')
    assert tool._vcc_halves([("region", "B00"), ("hand", lo), ("hand", hi), ("region", "B00b")]) == [
        ("region", "B00"),
        glue,
        ("region", "B00b"),
    ]
    # one half alone, or the same half twice, stays a hand line
    assert tool._vcc_halves([("hand", lo), ("region", "B00")]) == [("hand", lo), ("region", "B00")]
    assert tool._vcc_halves([("hand", lo), ("hand", lo)]) == [("hand", lo), ("hand", lo)]


def test_a_mask_exec_is_set_from_stays_in_its_region():
    # s_mov_b64 exec reads the compare's pair at several masked blocks
    tool = _tool()
    text = """\
v_cmp_gt_u32_e64 s[30:31], 64, v0
v_cmp_gt_u32_e64 s[28:29], 32, v0
s_mov_b64 exec, s[30:31]
v_add_u32_e32 v1, 1, v1
s_mov_b64 exec, s[28:29]
v_add_u32_e32 v1, 2, v1
s_mov_b64 exec, -1
s_endpgm
"""

    def controls(text):
        name, ins = tool.read_function(text)
        for x in ins:
            x.inst = tool.A.Inst(x.asm, x.pad)
            tool.def_use(x)  # (as text: what the line writes and reads)
            x.inst.kind = "mi" if x.asm.startswith("v_") else x.inst.kind  # the lifter took the vector lines
        tool.find_control(ins, tool.cut_blocks(ins))
        return [x.control for x in ins]

    assert controls(text)[:5] == ["", "", "exec", "", "exec"]
    # a mask only a save-exec of a later block reads stays in its region as well (a compare into a pair: see
    # test_a_compare_into_a_pair_that_a_later_block_reads_stays_in_its_region)
    saveexec = text.replace("s_mov_b64 exec, s[28:29]", "s_and_saveexec_b64 s[2:3], s[28:29]")
    assert controls(saveexec)[:2] == ["", ""]


def _line(tool, asm):
    """A line the driver adds (`lift`'s make_line for relayout), as text."""
    x = tool.Ins(-1, asm, False, inst=tool.A.Inst(asm, False))
    tool.def_use(x)
    return x


def test_a_control_line_moves_only_past_the_reader_of_a_flag():
    tool = _tool()
    # LLVM put the loop compare between `s_and_b64 vcc` and the `v_addc_co_u32` that reads VCC
    ins, _blocks = _function(
        tool,
        """\
s_and_b64 vcc, s[6:7], s[22:23]
s_add_u32 s30, s30, 4
s_addc_u32 s31, s31, 0
s_cmp_lg_u64 s[34:35], s[30:31]
v_addc_co_u32_e32 v2, vcc, v2, v11, vcc
v_mov_b32_e32 v3, 0
s_cbranch_scc1 @0
s_endpgm
""",
    )
    ins[3].control = "read only by control"
    assert [x.k for x in tool._sink_control(ins[0:7])] == [0, 1, 2, 4, 3, 5, 6]
    # No flag crosses the cut, the compare stays where it stood
    ins, _blocks = _function(tool, "s_mov_b64 s[30:31], 0\ns_cmp_lt_u32 s19, 4\nv_mov_b32_e32 v1, 0\ns_endpgm\n")
    ins[1].control = "read only by control"
    assert [x.k for x in tool._sink_control(ins)] == [0, 1, 2, 3]


def _m0(tool, text):
    """The function with every line taken as liftable and global_load_lds reading M0 (the instruction list's
    implicit operand); the driver's M0 fix-ups."""
    ins, blocks = _function(tool, text)
    for x in ins:
        x.inst.kind = "mi"
        if x.asm.startswith("global_load_lds"):
            x.uses.add(("m0", 0))
    return tool.m0_fixups(ins, blocks)


def test_m0_is_written_again_in_the_region_that_reads_it():
    tool = _tool()
    pre, repl, _notes = _m0(
        tool,
        """\
s_mov_b32 m0, 0x100
s_cmp_eq_u32 s8, 0
s_cbranch_scc1 @4
v_add_u32_e32 v2, 1, v2
global_load_lds_dword v1, s[6:7]
s_endpgm
""",
    )
    assert pre == {4: "s_mov_b32 m0, 0x100"}
    assert repl == {0: None}  # nothing in its own region reads it
    # counted up in a loop: the writes write a free SGPR, the reader gets M0 from it
    pre, repl, _notes = _m0(
        tool,
        """\
s_mov_b32 m0, 0
s_mov_b32 s10, 0
global_load_lds_dword v1, s[6:7]
s_add_u32 m0, m0, 0x100
s_add_i32 s10, s10, 1
s_cmp_lt_i32 s10, 3
s_cbranch_scc1 @2
s_endpgm
""",
    )
    assert pre == {2: "s_mov_b32 m0, s0"}
    assert repl == {0: "s_mov_b32 s0, 0", 3: "s_add_u32 s0, s0, 0x100"}


def test_an_invariant_m0_write_moves_in_front_of_its_reader():
    tool = _tool()
    # `s_add_u32 m0, 0, s51` at the end of one block, read by the first LDS-DMA load of the next;
    # s51 is the same there, the write's SCC is dead behind it and in front of the reader: the line itself moves
    whole = """\
s_add_u32 m0, 0, s5
s_add_u32 s20, s7, s20
s_addc_u32 s21, 0, s21
s_cmp_eq_u32 s8, 0
s_cbranch_scc1 @6
v_add_u32_e32 v2, 1, v2
global_load_lds_dword v1, s[6:7]
s_endpgm
"""
    pre, repl, _notes = _m0(tool, whole)
    assert pre == {6: "s_add_u32 m0, 0, s5"}
    assert repl == {0: None}
    # SCC live in front of the reader (the s_addc_u32 behind it reads it): the write writes a copy instead
    live = whole.replace("v_add_u32_e32 v2, 1, v2", "s_add_u32 s22, s7, s22")
    pre, repl, _notes = _m0(tool, live.replace("s_endpgm", "s_addc_u32 s23, 0, s23\ns_endpgm"))
    assert pre == {6: "s_mov_b32 m0, s0"}
    assert repl == {0: "s_add_u32 s0, 0, s5"}


def test_m0_written_again_in_its_region_is_not_carried_into_a_dispatch():
    tool = _tool()
    # An LDS-DMA load in a loop with M0 counted up, the loop entered in its middle (an "eloop", not a
    # dispatch). The reader gets M0 from the copy in its own region: M0 is no live-in of any block,
    # so no layout (and no union of them) holds it
    whole = """\
s_mov_b32 m0, 0
s_mov_b32 s10, 0
s_cmp_eq_u32 s2, 0
s_cbranch_scc1 @6
global_load_lds_dword v1, s[6:7]
s_add_u32 m0, m0, 0x100
s_add_i32 s10, s10, 1
s_cmp_lt_i32 s10, 3
s_cbranch_scc1 @4
s_endpgm
"""
    ins, blocks = _function(tool, whole)
    for x in ins:
        x.inst.kind = "mi"
        if x.asm.startswith("global_load_lds"):
            x.uses.add(("m0", 0))
    pre, _repl, _notes = tool.m0_fixups(ins, blocks)
    assert pre == {4: "s_mov_b32 m0, s0"}
    assert all(("m0", 0) not in b.live_in for b in blocks)
    assert all("m0" not in lay for lay in tool.layouts(blocks, [[] for _ in blocks]).values())
    assert [nd[0] for nd in tool.prepare(ins, blocks)[1]] == ["eloop", "block"]
    # a union of layouts that does hold M0 (a reader the driver cannot write) keeps it by name
    assert tool.C._disjoint(["s[4:5]", "s4", "v1", "m0", "exec"]) == ["s[4:5]", "v1", "m0", "exec"]
    assert tool.C._words("m0") == ["m0"]


def test_a_vector_write_in_a_lane_if_keeps_the_value_in_front():
    # the arm overwrites v3 for its lanes only: the other lanes store the v3 of B00, so it is live behind B00
    tool = _tool()
    name, ins = tool.read_function("""\
v_mov_b32_e32 v3, v2
v_cmp_lt_u32_e32 vcc, 5, v2
s_and_saveexec_b64 s[12:13], vcc
v_mov_b32_e32 v3, 7
s_or_b64 exec, exec, s[12:13]
global_store_dword v1, v3, s[4:5]
s_endpgm
""")
    for x in ins:
        x.inst = tool.A.Inst(x.asm, x.pad)
        tool.def_use(x)
    blocks = tool.cut_blocks(ins)
    st, tree, _masked = tool.prepare(ins, blocks)
    assert st.partial == {1} and ("v", 3) in blocks[0].live_out


# The per-lane and uniform forms of the compiler's own control flow, one listing each.


def test_a_lane_if_else():
    # SILowerControlFlow's SI_IF + SI_ELSE: the then arm's lanes in s[6:7], the else arm's by andn2_saveexec
    whole = """\
v_cmp_eq_u32_e32 vcc, 0, v1
s_and_saveexec_b64 s[6:7], vcc
s_xor_b64 s[6:7], exec, s[6:7]
s_cbranch_execz @5
v_add_u32_e32 v2, 1, v2
s_andn2_saveexec_b64 s[6:7], s[6:7]
v_add_u32_e32 v2, 2, v2
s_or_b64 exec, exec, s[6:7]
ds_write_b32 v0, v2
s_endpgm
"""
    tree, masked, text = _emit(_tool(), whole)
    assert tree == [("lie", 0, [("block", 1), ("block", 2), ("block", 3)], [("block", 4)], "vcc", "s[6:7]", 5),
                    ("block", 5)]  # fmt: skip
    assert masked == set()
    assert '    c_B00 = G.mask(env, "vcc")  # s_and_saveexec_b64 s[6:7], vcc: the lanes of the then arm' in text
    at = [text.index(s) for s in ("if c_B00:", "B02_region", "    else:", "B04_region", "B05_region")]
    assert at == sorted(at)


def test_a_lane_mask_set_in_the_arms_of_a_lane_if_is_one_value_at_the_join():
    # an if / else per lane: the else arm's lanes saved in another pair (s[12:13]), a flow copy in the then arm
    # (s30 -> v6), and s[14:15] written by both arms as a lane mask, read behind the join by v_cndmask
    whole = """\
v_cmp_lt_i32_e32 vcc, v2, v5
s_and_saveexec_b64 s[24:25], vcc
s_xor_b64 s[12:13], exec, s[24:25]
s_cbranch_execz @8
s_mov_b32 s30, 7
v_lshlrev_b32_e32 v6, 2, v5
v_cmp_gt_u32_e64 s[2:3], 5, v6
s_and_b64 s[14:15], s[2:3], exec
s_or_saveexec_b64 s[12:13], s[12:13]
v_mov_b32_e32 v6, s30
s_xor_b64 exec, exec, s[12:13]
s_andn2_b64 s[14:15], s[14:15], exec
v_sub_u32_e32 v6, v5, v2
v_cmp_lt_u32_e64 s[2:3], 3, v6
s_and_b64 s[2:3], s[2:3], exec
s_or_b64 s[14:15], s[14:15], s[2:3]
s_or_b64 exec, exec, s[12:13]
v_cndmask_b32_e64 v9, v10, v11, s[14:15]
ds_write_b32 v1, v9
ds_write_b32 v1, v6
s_endpgm
"""
    ins, st, tree, masked, em = _emitter(_tool(), whole)
    assert tree[0][:2] == ("lie", 0) and tree[0][4:] == ("vcc", "s[24:25]", 6) and masked == set()
    # per lane, s[14:15] is each arm's mask: one fx.Boolean through the join (as words, a ballot after a divergent
    # join is a value FlyDSL takes as per lane); every line that writes it is FlyDSL's
    assert st.join_masks == {6: {"s[14:15]"}}
    assert em.live_sets[6][0] == "s[14:15]:mask"
    control = {x.asm for x in ins if x.control}
    assert {"v_cmp_gt_u32_e64 s[2:3], 5, v6", "s_and_b64 s[14:15], s[2:3], exec",
            "s_or_b64 s[14:15], s[14:15], s[2:3]", "s_andn2_b64 s[14:15], s[14:15], exec"} <= control  # fmt: skip
    # the flow copy is the then arm's code
    assert not next(x for x in ins if x.asm == "v_mov_b32_e32 v6, s30").control


def test_an_and_of_exec_in_a_lane_if_is_a_nested_lane_if():
    whole = """\
v_cmp_eq_u32_e32 vcc, 0, v1
s_and_saveexec_b64 s[6:7], vcc
s_cbranch_execz @7
v_cmp_lt_i32_e32 vcc, 0, v2
s_and_b64 exec, exec, vcc
s_cbranch_execz @7
v_add_u32_e32 v2, 1, v2
s_or_b64 exec, exec, s[6:7]
ds_write_b32 v0, v2
s_endpgm
"""
    tree, masked, text = _emit(_tool(), whole)
    assert tree == [("lif", 0, [("nif", 2, "vcc", [("block", 3), ("block", 4)])], "vcc", "s[6:7]", 5), ("block", 5)]
    assert '        c_B02 = G.mask(env, "vcc")  # s_and_b64 exec, exec, vcc: the lanes of the arm' in text


def test_a_lane_if_to_the_end_of_the_kernel_shares_its_s_endpgm():
    # no restore: the arm runs to the s_endpgm, which an earlier uniform exit (B00) goes to as well
    whole = """\
s_cmp_eq_u32 s2, 0
s_cbranch_scc1 @6
v_cmp_eq_u32_e32 vcc, 0, v1
s_and_saveexec_b64 s[6:7], vcc
s_cbranch_execz @6
ds_write_b32 v0, v2
s_endpgm
"""
    tree, masked, _text = _emit(_tool(), whole)
    assert tree == [("uif", 0, [("lif", 1, [("block", 3)], "vcc", "s[6:7]", 4)], None, 4), ("block", 4)]
    assert masked == set()


def test_a_uniform_branch_on_vcc_set_from_exec_is_folded():
    # SIPreEmitPeephole: `s_cbranch_vccnz` on `vcc = exec` became an EXEC test; EXEC is the kernel's: always taken
    whole = """\
s_cmp_lg_u32 s2, 0
s_cbranch_scc0 @5
v_mov_b32_e32 v1, 1
s_mov_b64 vcc, exec
s_cbranch_execnz @6
v_mov_b32_e32 v1, 2
ds_write_b32 v0, v1
s_endpgm
"""
    tree, masked, _text = _emit(_tool(), whole)
    assert tree == [("uif", 0, [("block", 1)], [("block", 2)], 3), ("block", 3)] and masked == set()
    # in a per-lane arm EXEC may be zero: the fold would be wrong, and lift stops
    in_lane_if = """\
v_cmp_eq_u32_e32 vcc, 0, v1
s_and_saveexec_b64 s[6:7], vcc
s_mov_b64 vcc, exec
s_cbranch_execnz @5
v_mov_b32_e32 v1, 2
s_or_b64 exec, exec, s[6:7]
ds_write_b32 v0, v1
s_endpgm
"""
    with pytest.raises(ValueError, match="folded in a per-lane block"):
        _emit(_tool(), in_lane_if)


def test_a_flow_flag_set_on_every_way_is_folded():
    # StructurizeCFG's flow flag: -1 on every way into `s_andn2_b64 vcc, exec, s[4:5]`, so VCC is 0 there
    whole = """\
s_cmp_lg_u32 s2, 0
s_mov_b64 s[4:5], -1
s_cbranch_scc0 @4
v_mov_b32_e32 v1, 1
s_andn2_b64 vcc, exec, s[4:5]
s_cbranch_vccnz @7
v_mov_b32_e32 v1, 2
ds_write_b32 v0, v1
s_endpgm
"""
    tree, _masked, text = _emit(_tool(), whole)
    assert tree == [("uif", 0, [("block", 1)], None, 2), ("block", 2), ("block", 3), ("block", 4)]
    assert "\n    env = G.run(env, B03_region)" in text  # not under an if


def test_a_tail_duplicated_join_is_written_once():
    # MachineBlockPlacement's tail duplication: B03 is a copy of the restore of B04, entered from the arm
    whole = """\
v_cmp_eq_u32_e32 vcc, 0, v1
s_and_saveexec_b64 s[6:7], vcc
s_cbranch_execz @6
v_add_u32_e32 v2, 1, v2
s_or_b64 exec, exec, s[6:7]
s_branch @7
s_or_b64 exec, exec, s[6:7]
ds_write_b32 v0, v2
s_endpgm
"""
    tree, masked, text = _emit(_tool(), whole)
    assert tree == [("lif", 0, [("block", 2)], "vcc", "s[6:7]", 4), ("block", 4), ("block", 5)] and masked == set()
    assert "B03" not in text


def test_an_arm_laid_out_out_of_line_is_an_if():
    # The taken arm B02 stands behind the s_endpgm and branches back
    whole = """\
s_cmp_lg_u32 s2, 0
s_cbranch_scc1 @5
v_add_u32_e32 v1, 1, v1
ds_write_b32 v0, v1
s_endpgm
v_mov_b32_e32 v1, 7
s_branch @2
"""
    tree, _masked, text = _emit(_tool(), whole)
    assert tree == [("oif", 0, [("block", 2)], 1), ("block", 1)]
    assert '    c_B00 = G.taken(env, "scc1")  # s_cbranch_scc1: taken runs B02 (laid out elsewhere' in text
    assert text.index("if c_B00:") < text.index("B02_region") < text.index("B01_region")


def test_a_per_lane_loop_with_its_latch_on_top():
    whole = """\
v_mov_b32_e32 v6, v0
s_mov_b64 s[2:3], 0
s_branch @8
v_add_u32_e32 v6, 64, v6
v_cmp_le_i32_e32 vcc, s4, v6
s_or_b64 s[2:3], vcc, s[2:3]
s_andn2_b64 exec, exec, s[2:3]
s_cbranch_execz @10
ds_write_b32 v6, v0
s_branch @3
s_or_b64 exec, exec, s[2:3]
s_endpgm
"""
    tree, masked, text = _emit(_tool(), whole)
    assert tree == [("block", 0), ("rlloop", 1, 3, [("block", 3), ("block", 1)], "s[2:3]", 4, [], 3), ("block", 4)]
    trip = text.split("def trip_B01(env):")[1].split("return G.conform")[0]
    assert trip.index("B03_region") < trip.index("B01_region")
    assert 'env["_go"] = ~G.mask(env, "s[2:3]")  # s_andn2_b64 exec, exec, s[2:3]; s_cbranch_execz' in trip


def test_a_uniform_loop_that_leaves_at_its_bottom():
    # entered at its test B02 (s_branch over B01); B01 runs between the trips: the body of the while
    whole = """\
s_mov_b32 s34, 0
s_branch @3
s_add_i32 s34, s34, 8
ds_write_b32 v0, v1
s_cmp_gt_u32 s34, 23
s_cbranch_scc0 @2
s_endpgm
"""
    tree, _masked, text = _emit(_tool(), whole)
    assert tree == [("block", 0), ("bloop", 1, 2, [("block", 2)], 3), ("block", 3)]
    assert '    while (env := trip_B01(env))["_go"]:\n        env = G.run(env, B01_region)' in text


def test_a_compare_into_a_pair_that_a_later_block_reads_stays_in_its_region():
    # As FlyDSL's compare, its lane mask has no place in the register plan and LLVM
    # puts it on a placed register; in the region it is placed, the save-exec takes the pair as a mask
    whole = """\
v_cmp_eq_u32_e64 s[6:7], 0, v1
v_add_u32_e32 v1, 1, v1
s_cmp_eq_u32 s2, 0
s_cbranch_scc1 @5
v_add_u32_e32 v2, 1, v2
s_and_saveexec_b64 s[8:9], s[6:7]
ds_write_b32 v0, v2
s_or_b64 exec, exec, s[8:9]
s_endpgm
"""
    ins, _st, tree, _masked, em = _emitter(_tool(), whole)
    assert not ins[0].control
    assert '    c_B02 = G.mask(env, "s[6:7]")' in "\n".join(em.L)
    # read in its own block, it is FlyDSL's compare
    ins, _blocks = _function(_tool(), "v_cmp_eq_u32_e64 s[6:7], 0, v1\n" + "\n".join(whole.splitlines()[5:]) + "\n")
    assert ins[0].control == "read only by control"


def test_a_compare_into_a_pair_its_block_and_a_later_block_read_stays_in_its_region():
    # The eq compare is read by the xor in front of the save-exec and again by the save-exec of a
    # later if; as FlyDSL's compare its unplaced mask lives across the regions behind it, in a pair LLVM picks
    whole = """\
v_cmp_eq_u32_e64 s[6:7], 0, v1
v_cmp_ne_u32_e64 s[2:3], 0, v2
s_xor_b64 s[10:11], s[6:7], s[2:3]
s_and_saveexec_b64 s[8:9], s[10:11]
ds_write_b32 v0, v2
s_or_b64 exec, exec, s[8:9]
s_and_saveexec_b64 s[12:13], s[6:7]
ds_write_b32 v0, v1
s_or_b64 exec, exec, s[12:13]
s_endpgm
"""
    ins, _st, tree, _masked, em = _emitter(_tool(), whole)
    assert [nd[0] for nd in tree] == ["lif", "lif", "block"]
    assert not ins[0].control and ins[1].control == ins[2].control == "read only by control"
    assert '    c_B02 = G.mask(env, "s[6:7]")' in "\n".join(em.L)


def test_a_mask_flydsl_computes_in_front_of_a_lane_if_is_one_value_at_its_join():
    # The xor FlyDSL computes in front of the first if is the mask of the second: carried through
    # the join as a mask (as words, a ballot placed in its pair while LLVM keeps the mask in a pair of its own)
    whole = """\
v_cmp_eq_u32_e64 s[6:7], 0, v1
v_cmp_ne_u32_e64 s[2:3], 0, v2
s_xor_b64 s[10:11], s[6:7], s[2:3]
s_and_saveexec_b64 s[8:9], s[10:11]
ds_write_b32 v0, v2
s_or_b64 exec, exec, s[8:9]
s_and_saveexec_b64 s[12:13], s[10:11]
ds_write_b32 v0, v1
s_or_b64 exec, exec, s[12:13]
s_endpgm
"""
    _ins, st, tree, _masked, em = _emitter(_tool(), whole)
    assert [nd[0] for nd in tree] == ["lif", "lif", "block"] and "s[10:11]" in st.join_masks[2]
    assert em.live_sets[2][0] == "s[10:11]:mask"
    # not through a uniform if (its arms can hold a loop: a mask carried as one through a loop is a lane-mask phi
    # LLVM merges with EXEC there)
    uniform = """\
s_cmp_gt_i32 s4, 0
s_cselect_b64 s[10:11], -1, 0
s_cbranch_scc0 @4
v_add_u32_e32 v1, 1, v1
s_and_saveexec_b64 s[12:13], s[10:11]
ds_write_b32 v0, v1
s_or_b64 exec, exec, s[12:13]
s_endpgm
"""
    _ins, st, tree, _masked, em = _emitter(_tool(), uniform)
    assert tree[0][0] == "uif" and "s[10:11]" not in st.join_masks.get(2, set())
    assert em.live_sets[2][:2] == ["s10", "s11"]


def test_a_compare_whose_operand_a_region_behind_overwrites_is_used_where_it_stands():
    # FlyDSL's compare reads v1, which the region behind it writes again; with no use in front
    # of that region LLVM may compute it behind it, from a v1 kept alive elsewhere (an overlap of placed values)
    whole = """\
v_add_u32_e32 v1, 1, v0
v_cmp_eq_u32_e32 vcc, 0, v1
v_add_u32_e32 v1, 2, v1
s_and_saveexec_b64 s[4:5], vcc
ds_write_b32 v0, v1
s_or_b64 exec, exec, s[4:5]
s_endpgm
"""

    def items(ins, blocks):
        return [[("region", "B00a"), ("ctl", ins[1]), ("region", "B00b"), ("ctl", ins[3])], [("region", "B01")], []]

    keep = '    G.keep(G.get(env, "vcc"))  # a region behind writes what it reads'
    text = "\n".join(_emitter(_tool(), whole, items=items)[4].L)
    assert text.index("v_cmp_eq_u32_e32 vcc, 0, v1") < text.index(keep) < text.index("B00b_region")
    text = "\n".join(_emitter(_tool(), whole.replace("v1, 2, v1", "v3, 2, v1"), items=items)[4].L)
    assert "G.keep" not in text
    # The SCC of a scalar compare and the VCC of a mask operation are held the same way
    for compare, behind, flag in (
        ("s_cmp_eq_u32 s1, 0", "s_add_u32 s1, s1, 2", "scc"),
        ("s_and_b64 vcc, s[2:3], exec", "s_mov_b32 s3, 0", "vcc"),
    ):
        lines = whole.replace("v_cmp_eq_u32_e32 vcc, 0, v1", compare).replace("v_add_u32_e32 v1, 2, v1", behind)
        text = "\n".join(_emitter(_tool(), lines, items=items)[4].L)
        assert text.index(compare) < text.index(f'    G.keep(G.get(env, "{flag}"))') < text.index("B00b_region")
    # A compare's or a mask operation's SGPR pair is placed where it stands (its words in the pair;
    # LLVM's own pair for the mask could be one the region behind writes)
    for compare, behind in (
        ("v_cmp_eq_u32_e64 s[6:7], 0, v1", "v_add_u32_e32 v1, 2, v1"),
        ("s_and_b64 s[6:7], s[2:3], exec", "s_mov_b32 s3, 0"),
    ):
        lines = whole.replace("v_cmp_eq_u32_e32 vcc, 0, v1", compare).replace("v_add_u32_e32 v1, 2, v1", behind)
        lines = lines.replace("s_and_saveexec_b64 s[4:5], vcc", "s_and_saveexec_b64 s[4:5], s[6:7]")
        text = "\n".join(_emitter(_tool(), lines, items=items)[4].L)
        pin = '    env = G.pin(env, "s[6:7]")  # a region behind writes what it reads'
        assert text.index(compare) < text.index(pin) < text.index("B00b_region") and "G.keep" not in text


def test_an_eq_or_ne_compare_of_two_registers_its_block_uses_up_is_the_instruction():
    # On an icmp of two values, GVN took a == b on the way where the ne compare fails and gave a
    # phi there the word of a ds_read2 for b, which the listing keeps in another register ("two-places")
    whole = """\
v_add_u32_e32 v1, 1, v0
v_cmp_ne_u32_e32 vcc, v1, v2
v_add_u32_e32 v3, 2, v1
s_and_saveexec_b64 s[4:5], vcc
ds_write_b32 v0, v1
s_or_b64 exec, exec, s[4:5]
s_endpgm
"""

    def items(ins, blocks):
        return [[("region", "B00a"), ("ctl", ins[1]), ("region", "B00b"), ("ctl", ins[3])], [("region", "B01")], []]

    text = "\n".join(_emitter(_tool(), whole, items=items)[4].L)
    assert 'env = G.vcmp(env, "vcc", "ne", "u32", "v1", "v2", opaque=True)  # v_cmp_ne_u32_e32' in text
    # a constant operand, another condition, a v_cmpx, or a mask read behind its block: the FlyDSL compare
    for compare, also in (
        ("v_cmp_ne_u32_e32 vcc, 0, v2", ""),
        ("v_cmp_lt_u32_e32 vcc, v1, v2", ""),
        ("v_cmp_eq_u32_e64 s[6:7], v1, v2", "v_cndmask_b32_e64 v3, 0, 1, s[6:7]\n"),
    ):
        lines = whole.replace("v_cmp_ne_u32_e32 vcc, v1, v2", compare).replace("ds_write", also + "ds_write")
        lines = lines.replace("s_and_saveexec_b64 s[4:5], vcc", "s_and_saveexec_b64 s[4:5], " + compare.split()[1][:-1])
        text = "\n".join(_emitter(_tool(), lines, items=items)[4].L)
        assert compare in text and "opaque" not in text
    lines = whole.replace("v_cmp_ne_u32_e32 vcc, v1, v2", "v_cmp_eq_u32_e64 s[6:7], v1, v2")
    lines = lines.replace("s_and_saveexec_b64 s[4:5], vcc", "s_and_saveexec_b64 s[4:5], s[6:7]")
    assert "opaque=True" in "\n".join(_emitter(_tool(), lines, items=items)[4].L)
    assert _tool().C.ctl_code(_tool().Ins(0, "v_cmpx_ne_u32_e32 vcc, v1, v2", False), opaque=True).endswith("x=True)")


def test_a_compare_that_repeats_an_earlier_one_is_the_instruction():
    tool = _tool()
    # The loop latch compares s96 with 0 as B00 did, s96 unchanged. As an icmp GVN takes B00's
    # result, a lane mask then live through the loop (spilled); the latch's compare is the instruction
    whole = """\
s_cmp_eq_u32 s9, 0
s_cbranch_scc1 @5
v_add_u32_e32 v1, 1, v1
s_cmp_eq_u32 s9, 0
s_cbranch_scc0 @2
s_endpgm
"""

    def repeats(text):
        ins, blocks = _function(tool, text)
        for x in ins:
            if x.asm.startswith("s_cmp"):
                x.control = "read only by control"
        return tool.repeated_compares(ins, blocks), ins

    found, ins = repeats(whole)
    assert found == {3}
    # s9 written in the loop: another value
    assert repeats(whole.replace("v_add_u32_e32 v1, 1, v1", "s_add_u32 s9, s9, 1"))[0] == set()
    # the same compare in the two arms of an if: neither is on every way to the other
    arms = """\
s_cmp_eq_u32 s8, 0
s_cbranch_scc1 @5
s_cmp_eq_u32 s9, 0
s_cbranch_scc1 @7
s_branch @7
s_cmp_eq_u32 s9, 0
s_cbranch_scc1 @7
s_endpgm
"""
    assert repeats(arms)[0] == set()
    assert tool.C.ctl_code(ins[3], again=True) == 'env = G.scmp(env, "eq", "u32", "s9", 0, opaque=True)'
    assert tool.C.ctl_code(ins[3]) == 'env = G.scmp(env, "eq", "u32", "s9", 0)'
    assert "opaque" not in tool.C.ctl_code(tool.Ins(0, "s_cmp_eq_u64 s[2:3], 0", False), again=True)


def test_a_scalar_compare_of_exec_does_not_write_it():
    C = _tool().C
    assert not C.writes_exec("s_bitcmp1_b32 exec_hi, 0") and not C.writes_exec("s_cmp_eq_u64 exec, 0")
    assert C.writes_exec("s_mov_b64 exec, s[2:3]") and C.writes_exec("s_and_saveexec_b64 s[2:3], vcc")


def test_piece_mode_after_a_compile_error(tmp_path):
    tool = _tool()
    assert tool.piece_modes("B00=assist,B09a=assist") == {"B00": "assist", "B09a": "assist"}
    for refused in ("B00=manual", "B00=check"):
        with pytest.raises(SystemExit, match=f"--piece-mode {refused}: the mode is one of assist$"):
            tool.piece_modes(refused)
    # The old value has the line to write instead, as every spelling that is gone has.
    with pytest.raises(SystemExit) as gone:
        tool.piece_modes("B09a=assist,B00=manual-keep")
    assert str(gone.value) == "asm2kernel: --piece-mode B00=manual-keep is gone. Write:\n    --piece-mode B00=assist"
    # a piece of asm2region names its part
    assert tool._piece_mode("B03a", {"B03a_p1": "assist", "B03": "assist"}) == {"B03a_p1"}
    # the line a failed compile gets (asm2kernel_glue.piece_mode_hint, the glue needs FlyDSL)
    pytest.importorskip("flydsl.experimental.register_allocation")
    spec = importlib.util.spec_from_file_location("asm2kernel_glue_tool", REPO_ROOT / "tools" / "asm2kernel_glue.py")
    glue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(glue)
    message = """\
region check failed: kernel k_lifted_2
kernel:
  plan: pin of %218 wants s9, got s3: pin-not-met: s9 was asked for, s3 was given, at 'y'; s9 is written by 'renamable $sgpr8_sgpr9 = COPY $exec, implicit-def $exec' while the placed value is in use
region "B05" (manual, bb.3):
  exact: 's_mov_b32 s7, s1' (added by the compiler) is not an instruction-level op
region "B03b" (check, bb.2):
  exact: 'v_mov_b32_e32 v6, s3' (added by the compiler) is not an instruction-level op
  order: created: pos 17 (k 2): v_mov_b32_e32 v6, s3 [by compiler]
region "B08" (exact, bb.6):
  exact: 's_mov_b32 s2, s8' (added by the compiler) is not an instruction-level op
region "B01" (check, bb.0):
  exact: 's_mov_b32 s1, s7' (added by the compiler) is not an instruction-level op
"""
    hint = glue.piece_mode_hint(message, {"B10": "assist"})
    # the check regions with copies the compiler added, not the manual one, and not the old heading word
    assert "--piece-mode B10=assist,B03b=assist,B01=assist " in hint
    assert "pin-not-met on a register a compiler COPY wrote" in hint
    assert glue.piece_mode_hint('region check failed\nregion "B00" (check, bb.0):\n  order: moved: x\n', {}) == ""


# Two stores to LDS with the scalar lines that compute what they store: one block, seven lifted lines.
LEVELS = """\
s_mov_b32 s5, s6
s_add_u32 s7, s5, s8
v_mov_b32_e32 v1, s7
ds_write_b32 v0, v1
s_mov_b32 s9, s7
v_mov_b32_e32 v2, s9
ds_write_b32 v0, v2
s_endpgm
"""


def test_the_level_each_piece_is_lifted_at(tmp_path, monkeypatch):
    """`lift` asks asm2region for a check region that lets the compiler add the waits and nops it needs
    (--compiler check --hazards fix); a piece named by --piece-mode REGION=assist is a manual region with every
    instruction kept as written, a --manual piece a plain manual region; manual-keep is not a --piece-mode value."""
    tool = _tool()
    names = tmp_path / "ops.tsv"
    names.write_text(M0_RULE_OPS)
    listing = tmp_path / "k.lst"
    listing.write_text(LEVELS)
    asked = []
    real = tool.A.main

    def main(argv):
        asked.append(argv)
        return real(argv)

    monkeypatch.setattr(tool.A, "main", main)

    def lift(out, *options):
        asked.clear()
        argv = ["lift", str(listing), "--out", str(tmp_path / out), "--oplist", str(names), "--grid", "(1, 1, 1)"]
        assert tool.main(argv + list(options)) == 0
        regions = {
            p.name[: -len("_region.py")]: p.read_text() for p in (tmp_path / out / "regions").glob("*_region.py")
        }
        lines = {
            k: [line.strip() for line in text.splitlines() if "fx.region(name" in line] for k, text in regions.items()
        }
        return {k: line for k, (line,) in lines.items()}, regions

    check = 'with fx.region(name, mode="manual", compiler="check", hazards="fix", lock=lock):'
    plain = 'with fx.region(name, mode="manual", lock=lock):'
    kept = 'with fx.region(name, mode="manual", lock=lock), kept_as_written():'

    lines, _regions = lift("default")
    assert lines == {"B00": check}
    assert {tuple(argv[argv.index("--compiler") :]) for argv in asked} == {("--compiler", "check", "--hazards", "fix")}

    lines, regions = lift("keep", "--piece-mode", "B00=assist")
    assert lines == {"B00": kept}
    assert "\nfrom flydsl.expr.rocdl.mir import kept_as_written\n" in regions["B00"]
    assert all("--hazards" not in argv and "--plain-manual" not in argv for argv in asked)
    (kernel,) = (tmp_path / "keep").glob("*_lifted.py")
    assert "PIECE_MODE = {'B00': 'assist'}" in kernel.read_text()

    lines, regions = lift("manual", "--manual", "B00:2:3")
    assert lines == {"B00a": check, "B00m": plain, "B00z": check}
    assert "kept_as_written" not in regions["B00m"]

    with pytest.raises(SystemExit, match=r"B00=manual-keep is gone\. Write:\n    --piece-mode B00=assist$"):
        lift("old", "--piece-mode", "B00=manual-keep")


def _metadata(args, size):
    return {".args": args, ".kernarg_segment_size": size}


def test_kernarg_loads_against_the_metadata():
    tool = _tool()
    listing = "s_load_dwordx2 s[4:5], s[0:1], 0x0\ns_load_dword s6, s[0:1], 0x8\ns_load_dwordx2 s[8:9], s[0:1], 0x10\n"
    _name, ins = tool.read_function(listing)
    for x in ins:
        x.inst = tool.A.Inst(x.asm, x.pad)
        tool.def_use(x)
    orig = _metadata(
        [
            {".offset": 0, ".size": 8, ".value_kind": "global_buffer"},
            {".offset": 8, ".size": 4, ".value_kind": "by_value"},
            {".offset": 16, ".size": 8, ".value_kind": "hidden_block_count_x"},
        ],
        24,
    )
    errors, rows = tool.check_kernarg(ins, orig)
    assert not errors and "hidden_block_count_x@16+8" in rows[2]
    # the rebuilt kernel did not keep the hidden arguments: its segment ends at byte 12
    errors, _ = tool.check_kernarg(ins, orig, got=_metadata(orig[".args"][:2], 12))
    assert len(errors) == 1 and "kernarg segment has 12 bytes" in errors[0]
    # a pointer where the original has a 4-byte value
    swapped = [orig[".args"][0], {".offset": 8, ".size": 8, ".value_kind": "global_buffer"}, orig[".args"][2]]
    errors, _ = tool.check_kernarg(ins, orig, got=_metadata(swapped, 24))
    assert len(errors) == 1 and "s_load_dword s6" in errors[0]
    # past the segment of the original itself
    errors, _ = tool.check_kernarg(ins, _metadata(orig[".args"][:2], 12))
    assert any("past the kernarg segment" in e for e in errors)


def test_code_object_pieces():
    tool = _tool()
    # MessagePack: {"a": [1, -1, "x"], "b": true, "c": 300}
    blob = b"\x83\xa1a\x93\x01\xff\xa1x\xa1b\xc3\xa1c\xcd" + struct.pack(">H", 300)
    assert tool._msgpack(blob)[0] == {"a": [1, -1, "x"], "b": True, "c": 300}
    # kernarg pointer and work-group ids x, y enabled, 2 user SGPRs
    kd = {"properties": 1 << 3, "rsrc2": 2 << 1 | 1 << 7 | 1 << 8}
    regs = tool.entry_registers(kd)
    assert (regs["kernarg_segment_ptr"], regs["workgroup_id_x"], regs["workgroup_id_y"]) == ("s[0:1]", "s2", "s3")


WINDOW = """\
s_lshl_b32 s6, s9, 1
s_set_gpr_idx_on s6, gpr_idx(DST)
v_fmac_f32_e32 v20, s13, v24
s_set_gpr_idx_off
v_mul_f32_e32 v25, v20, v23
s_endpgm
"""


def test_a_vgpr_index_window_reads_and_writes_the_registers_its_index_reaches():
    """The lines of s_set_gpr_idx_on .. off, for the driver's liveness, as the lifter's rewrite runs them: a
    relative destination vN is read and written up to the highest VGPR of the block (or N + reach - 1)."""
    tool = _tool()
    ins, blocks, _st, _tree, _masked = _lifted_like(tool, WINDOW)
    assert tool.gpr_idx_windows(ins, blocks) == [(1, 3, 25)]
    span = {("v", n) for n in range(20, 26)}
    assert ins[1].defs == {("m0", 0)} and ins[1].uses == {("s", 6)}
    assert {w for w in ins[2].defs if w[0] == "v"} == span and ins[2].uses >= span | {("s", 6), ("s", 13)}
    assert ins[3].defs == set() and ins[3].uses == set()
    ins, blocks, _st, _tree, _masked = _lifted_like(tool, WINDOW)
    tool.gpr_idx_windows(ins, blocks, reach=3)
    assert {w for w in ins[2].defs if w[0] == "v"} == {("v", 20), ("v", 21), ("v", 22)}


def test_the_lifters_vgpr_index_rewrite_runs_in_the_glue_with_a_select_per_register(tmp_path):
    """The lifter's rewrite of a window (an fx.Vector with a dynamic index: LLVM holds it in one register tuple, at
    an even VGPR on gfx942, and the regions around pin its elements one by one, which failed in a lifted kernel) as
    glue: the registers as a G.rel, one local function per window, M0 written only where a line behind reads it."""
    tool = _tool()
    names = tmp_path / "ops.tsv"
    names.write_text("S_LSHL_B32\tok\tSReg_32 = (SReg_32, SReg_32)\t\tresults+=SCC\n"
                     "V_FMAC_F32_e32\tok\tVGPR_32 = (VS_32, VGPR_32, VGPR_32)\t\n"
                     "V_MUL_F32_e32\tok\tVGPR_32 = (VS_32, VGPR_32)\t\n")  # fmt: skip
    listing = tmp_path / "win.lst"
    listing.write_text("".join(x + "\n" for x in WINDOW.splitlines()[:5]))
    out = tmp_path / "out"
    tool.A.main([str(listing), "--out", str(out), "--name", "win", "--oplist", str(names), "--live-out", "v25"])
    gaps = [g for g in json.loads((out / "win_report.json").read_text())["gaps"] if g["reason"] == "vgpr-index"]
    assert [g["asm"] for g in gaps] == WINDOW.splitlines()[1:4]
    assert any("fx.Vector.from_elements([G.get(R" in g["rewrite"] for g in gaps)  # the lifter's form
    items = [("region", "B00a")] + [("vgpr", (g, False)) for g in gaps] + [("region", "B00b")]
    got = tool._vgpr_index(items, "B00")
    assert got[0] == ("region", "B00a") and got[-1] == ("region", "B00b")
    assert got[1] == ("glue", "def vgpr_index_B00_0(R):") and got[-2] == ("glue", "env = vgpr_index_B00_0(dict(env))")
    source = "\n".join(line for _kind, line in got[1:-1])
    compile(source, "window", "exec")
    assert "vector.insert(" not in source and "fx.Vector.from_elements([G.get(R" not in source
    assert 'rel_v20 = G.rel([G.get(R, f"v{20 + k}") for k in range(6)], fx.Int32)' in source
    assert "rel_v20 = rel_v20.insert(new, i)" in source and "rel_v20[i]" in source
    assert "# (no line behind reads M0: not written)" in source and 'G.put(R, "m0"' not in source
    got = tool._vgpr_index([("vgpr", (g, True)) for g in gaps], "B00", reach=3)
    source = "\n".join(line for _kind, line in got)
    assert "fx.Int32, reach=3)" in source and 'G.put(R, "m0"' in source


def test_glue_rel_and_bfm():
    """G.rel with a constant index (a select per register needs IR), and s_bfm_b64 as a control line."""
    tool = _tool()
    pytest.importorskip("flydsl.expr")
    spec = importlib.util.spec_from_file_location("asm2kernel_glue_rel", REPO_ROOT / "tools" / "asm2kernel_glue.py")
    glue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(glue)
    r = glue.rel(["a", "b", "c", "d"], None, reach=2)
    assert r[2] == "c" and r.insert("x", 1).words == ["a", "x", "c", "d"] and r.insert("x", 1).reach == 2
    x = tool.Ins(0, "s_bfm_b64 exec, s18, 0", False)
    assert tool.C.ctl_code(x) == 'env = G.mop(env, "bfm", "exec", "s18", 0)'


def test_a_pair_set_to_all_or_no_lanes_is_carried_through_a_join_as_the_instruction(monkeypatch):
    """`s_mov_b64 X, 0 / -1` carried to a join (flow flags, loop-exit masks) is carried as the instruction, one
    64-bit value (`s_mov_b64`). As the words of the constant, two i32 phis take one s_mov_b32 and a copy
    (RegisterCoalescer leaves `sub1 = COPY sub0`), and -1 takes EXEC's two halves. Other masks stay their ballot."""
    pytest.importorskip("flydsl.expr")
    spec = importlib.util.spec_from_file_location("asm2kernel_glue_pair", REPO_ROOT / "tools" / "asm2kernel_glue.py")
    glue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(glue)
    made = []

    def mi(opcode, *operands, type=None):
        made.append((opcode, [o.value for o in operands], type))
        return f"mi{len(made)}"

    monkeypatch.setattr(glue.fx.rocdl, "mir", mi)
    monkeypatch.setattr(glue, "ballot", lambda c: ("ballot", c))
    monkeypatch.setattr(glue, "_words2", lambda x: ("words", x))
    lane = glue.fx.Boolean(False)
    lane.is_static = lambda: False  # a mask the code computed
    env = {"s[0:1]": glue.fx.Boolean(False), "s[2:3]": glue.fx.Boolean(True), "s[4:5]": lane}
    out = glue.conform(env, ["s[0:1]", "s[2:3]", "s[4:5]"])
    assert made == [("S_MOV_B64", [0], glue.fx.Int64), ("S_MOV_B64", [-1], glue.fx.Int64)]
    assert out["s[0:1]"] == ("words", "mi1") and out["s[2:3]"] == ("words", "mi2")
    assert out["s[4:5]"] == ("words", ("ballot", lane))


ENTERED = """\
s_cmp_eq_u32 s2, 0
s_cbranch_scc1 @4
v_mov_b32_e32 v1, 1
v_add_u32_e32 v1, v1, v2
v_add_u32_e32 v3, v1, v3
s_cmp_lt_i32 s4, s5
s_cbranch_scc0 @10
s_add_u32 s4, s4, 1
s_cmp_eq_u32 s4, 0
s_cbranch_scc0 @3
s_endpgm
"""


def test_a_loop_entered_past_its_head_skips_the_head_on_the_first_trip():
    """B00 falls through B01 into the loop head B02, its branch goes past B02 into B03 (two ways into the
    loop B02..B04, irreducible, not a dispatch). The loop is built without B00's edge, and its first trip skips
    the head part B02 when B00's branch was taken (`_skip`, from B00's condition; False on the trips behind)."""
    tool = _tool()
    _ins, _blocks, st, tree, _masked = _lifted_like(tool, ENTERED)
    assert st.spans == []
    first = ("first", 2, 3, [("block", 2)])
    assert tree[0] == ("eloop", 0, [("block", 1)], [("loop", 2, 4, [([first, ("block", 3)], 3, "exit"),
                                                                     ([("block", 4)], 4, "back")])], 2, 3)  # fmt: skip
    # the latch's flag behind an exit test runs under that test's if (a phi): no region result; B00's is carried
    assert 4 not in st.cond_blocks and 0 not in st.cond_blocks
    _tree, _masked, text = _emit(tool, ENTERED)
    for line in (
        'c_B00 = G.taken(env, "scc1")',
        "    if ~c_B00:",
        'env["_skip"] = c_B00  # the first trip skips B02..B02 when taken',
        'skip_B02 = env["_skip"]',
        "if ~skip_B02:",
        'env["_skip"] = fx.Boolean(False)',
        'while (env := trip_B02(env))["_go"]:',
    ):
        assert line in text, line
    assert text.index("if ~skip_B02:") < text.index("env = G.run(env, B02_region)") < text.index("B03_region")


def test_what_only_the_way_past_the_head_reads_is_carried_in_and_dead_at_the_latch():
    # as ENTERED, but the head part B02 writes v1 without reading it and B03 reads it: on B00's taken way the first
    # trip reads v1 from in front of the loop, so both ways in carry it; on the way back B02 writes it first. s3:
    # carried back as it stood (undef where the trip dropped it), LLVM folded it into the value the trip came in
    # with, live through the trip beside the value the trip placed in s3 (pin overlap)
    _ins, _st, _tree, _masked, em = _emitter(
        _tool(), ENTERED.replace("v_add_u32_e32 v1, v1, v2", "v_add_u32_e32 v1, 1, v2")
    )
    text = "\n".join(em.L)
    assert "v1" in em.extra['LOOP["B02_in"]'] and "v1" in em.extra['LOOP["B02"]']
    assert text.count('env = G.conform(env, LOOP["B02_in"])') == 2
    assert text.index("env = G.run(env, B04_region)") < text.index(
        """LOOP["B02"], kill=['v1'])""", text.index("B04_region")
    )


def test_a_word_the_latch_makes_dead_is_carried_at_the_exit_test_with_a_later_loop_behind():
    # as above (B02 writes v1 first, B03 reads it, v1 is dead behind B03's exit test and at the latch B04), with a
    # second loop behind that reads v1 at its head B06 (written in between by B05) and makes it dead at its own
    # exit test, which B03's dominates: one dead value from B03's test through B05's write ("overlap", seen with a
    # register pair in v1's place). B03's test carries the word as it is, although it is not live at the loop's
    # head (it is in the layout for the way in past the head only): the latch makes it dead, so the value B03's
    # test leaves does not go round
    whole = ENTERED.replace("v_add_u32_e32 v1, v1, v2", "v_add_u32_e32 v1, 1, v2").replace(
        "s_endpgm\n",
        "v_mov_b32_e32 v1, 7\nv_add_u32_e32 v3, v1, v3\ns_add_u32 s4, s4, 1\ns_cmp_eq_u32 s4, 5\ns_cbranch_scc1 @18\n"
        "v_mov_b32_e32 v1, 9\ns_cmp_lt_i32 s4, s6\ns_cbranch_scc1 @11\nds_write_b32 v0, v3\ns_endpgm\n",
    )
    _ins, _st, tree, _masked, em = _emitter(_tool(), whole)
    assert [nd[:3] for nd in tree if nd[0] == "loop"] == [("loop", 6, 7)] and tree[0][0] == "eloop"
    assert ("v", 1) not in em.blocks[2].live_in and ("v", 1) in em.blocks[6].live_in
    assert em.drop == {3: {"v1"}}
    assert [(kind, x, words) for kind, x, _key, words in em.kills] == [
        ("exit", 3, []),
        ("latch", 4, ["v1"]),
        ("exit", 6, ["v1"]),
    ]


def test_a_word_neither_live_at_the_loops_head_nor_dead_at_its_latch_stays_dead_at_its_exit_test():
    # the negative of the test above and of the two-loops test. v2 is in the first loop's layout for the way out
    # at the latch only (B03 reads it): dead behind B01's test (B02 writes it first, B04 never reads it), not live
    # at the head B01, and the latch makes nothing dead. Behind the loop B05 writes it, and the second loop's test
    # B06, which B01's dominates, makes it dead again. Nothing says that what B01's test would leave does not go
    # round the latch, so both tests make the word dead, as before (the pair stays one dead value)
    whole = """\
s_mov_b32 s9, 0
v_mov_b32_e32 v1, 0
v_mov_b32_e32 v2, 0
s_add_i32 s9, s9, 1
v_add_u32_e32 v1, 1, v1
s_cmp_eq_u32 s9, s3
s_cbranch_scc1 @12
v_mov_b32_e32 v2, s9
s_cmp_lg_u32 s9, 10
s_cbranch_scc1 @3
v_add_u32_e32 v1, v2, v1
s_branch @13
v_add_u32_e32 v1, 2, v1
v_mov_b32_e32 v2, 3
v_add_u32_e32 v1, v2, v1
s_add_i32 s9, s9, 1
s_cmp_eq_u32 s9, s4
s_cbranch_scc1 @21
v_mov_b32_e32 v2, 9
s_cmp_lg_u32 s9, 20
s_cbranch_scc1 @14
ds_write_b32 v0, v1
s_endpgm
"""
    tool = _tool()
    _ins, st, tree, _masked, em = _emitter(tool, whole)
    assert [nd[:3] for nd in tree if "loop" in nd[0]] == [("xloop", 1, 2), ("loop", 6, 7)]
    assert ("v", 2) not in em.blocks[1].live_in and ("v", 2) in em.blocks[3].live_in
    assert 1 in tool.C._dominators(st.succ, em.n)[6]
    assert em.drop == {}
    assert [(kind, x, words) for kind, x, _key, words in em.kills] == [("exit", 1, ["v2"]), ("exit", 6, ["v2"])]


JOINED = """\
s_mov_b32 s9, 0
v_mov_b32_e32 v1, 0
s_cmp_eq_u32 s3, 0
s_cbranch_scc1 @7
v_add_u32_e32 v1, 3, v1
v_lshlrev_b32_e32 v1, 1, v1
s_branch @12
v_add_u32_e32 v1, 7, v1
s_add_i32 s9, s9, 1
s_cmp_ge_i32 s9, s4
s_cbranch_scc1 @5
s_branch @7
ds_write_b32 v0, v1
s_endpgm
"""


def test_a_join_laid_out_between_its_arms():
    """B00's then arm B01 falls into the join B02, which branches over the else arm B03..B04 to B05; the
    else arm is a loop whose exit goes back up to B02. An if / else, the join's code behind it (not a dispatch)."""
    tree, _masked, text = _emit(_tool(), JOINED)
    segments = [([("block", 3)], 3, "exit"), ([("block", 4)], 4, None)]
    assert tree == [("jif", 0, [("block", 1)], [("loop", 3, 4, segments, 2)], 2, 5), ("block", 5)]
    assert "dispatch" not in text
    order = [
        'c_B00 = G.taken(env, "scc1")  # s_cbranch_scc1: taken runs the else arm; both arms go on at B02',
        "    if ~c_B00:",
        "        env = G.run(env, B01_region)",
        "    else:",
        "        def trip_B03(env):",
        '        while (env := trip_B03(env))["_go"]:',
        "    # B02: the join, laid out between the arms (its branch goes over the else arm)",
        "    env = G.run(env, B02_region)",
        "    env = G.run(env, B05_region)",
    ]
    at = [text.index(line) for line in order]
    assert at == sorted(at), order


def test_a_written_nop_in_front_of_a_line_run_in_front_of_its_region_goes():
    """`s_nop 1`, then `v_cndmask_b32_e32 v2, 0, v1, vcc` on the VCC of a compare in another block (the
    lifter leaves it out, the driver runs it in front of the region: G.cndmask), then the region. In the region the
    nop stood behind the cndmask, and LLVM's hazard recognizer put its own in front of it: one nop more.
    The written nop goes; a nop behind the first written line and a wait in front stay."""
    tool = _tool()
    ins, _blocks = _function(
        tool,
        "~ s_waitcnt vmcnt(0)\n~ s_nop 1\nv_cndmask_b32_e32 v2, 0, v1, vcc\nv_lshlrev_b32_e32 v3, 2, v2\n"
        "~ s_nop 0\nbuffer_load_dword v3, v3, s[4:7], 0 offen\ns_endpgm\n",
    )
    lines = ins[:6]
    assert [x.pad for x in lines] == [True, True, False, False, True, False]
    rep = {"loop_control": [], "gaps": [{"k": 2, "asm": lines[2].asm, "reason": "register-carry"}]}
    assert tool._nops_in_front_of_glue(lines, rep) == {1}
    assert tool._nops_in_front_of_glue(lines, {"loop_control": [], "gaps": []}) == set()  # the cndmask written
    assert tool._nops_in_front_of_glue(lines, dict(rep, pieces=[{"name": "B11a", "first_line": 0}])) == set()


def test_the_preloaded_kernel_arguments_and_the_dispatch_pointer_at_the_entry():
    """The descriptor enables the dispatch pointer (s[0:1]) and the kernarg segment pointer
    (s[2:3]) and preloads 9 words of kernel arguments into s[4:12]. The entry gives each argument whose words fit
    (G.kernarg_words), and LLVM is asked to preload as many (G.entry_hints preload=6)."""
    tool = _tool()
    kd = {"properties": 1 << 1 | 1 << 3, "rsrc2": 13 << 1 | 7 << 7, "kernarg_preload": 9}
    entry = tool.entry_registers(kd)
    assert (entry["dispatch_ptr"], entry["kernarg_segment_ptr"]) == ("s[0:1]", "s[2:3]")
    assert (entry["preloaded_kernargs"], entry["workgroup_id_x"]) == ("s[4:12]", "s13")
    args = [{".value_kind": "global_buffer", ".offset": o, ".size": 8} for o in (0, 8, 16)]
    args += [{".value_kind": "by_value", ".offset": o, ".size": 4} for o in (24, 28, 32)]
    params, _notes = tool._signature({".args": args})
    words, n = tool._preloaded(entry, params)
    assert n == 6
    assert words == {
        "s[4:5]": 'G.kernarg_words(a0, "fx.Pointer")',
        "s[6:7]": 'G.kernarg_words(a8, "fx.Pointer")',
        "s[8:9]": 'G.kernarg_words(a16, "fx.Pointer")',
        "s10": 'G.kernarg_words(a24, "fx.Int32")',
        "s11": 'G.kernarg_words(a28, "fx.Int32")',
        "s12": 'G.kernarg_words(a32, "fx.Int32")',
    }
    # 8 words: the argument at offset 32 does not fit
    words, n = tool._preloaded(tool.entry_registers(dict(kd, rsrc2=12 << 1 | 7 << 7)), params)
    assert n == 5 and "s12" not in words
    assert tool._preloaded({"kernarg_segment_ptr": "s[0:1]"}, params) == ({}, 0)


def test_lines_the_lifter_left_out_run_as_its_rewrite():
    """A line the lifter leaves out with a rewrite that has nothing left to write
    runs as that rewrite where it stands, a run of them in one local function (the names a rewrite binds stay in
    it). A rewrite that reads EXEC is not taken in a block whose EXEC no FlyDSL form computes."""
    tool = _tool()
    mbcnt = (
        'G.put(R, "v0", fx.rocdl.mir("V_MBCNT_LO_U32_B32_e64", fx.rocdl.exec_mask().to(fx.Int32), 0, type=fx.Int32))'
    )
    assert tool.C.usable_rewrite(mbcnt, False) == mbcnt
    assert tool.C.usable_rewrite(mbcnt, True) is None
    assert tool.C.usable_rewrite("# TODO: the author's code", False) is None
    assert tool.C.usable_rewrite(None, False) is None
    scmp = 'G.put(R, "scc", fx.rocdl.mir("S_CMP_EQ_U64", G.ballot(G.mask(R, "s[6:7]")), fx.Int64(0), type=fx.Boolean))'
    subb = (
        '# outside a compiler="check" region\nw0, w1 = fx.rocdl.mir("S_SUBB_U32", G.get(R, "s5"), G.get(R, "s3"), '
        'scc=G.get(R, "scc"), type=(fx.Int32, fx.Boolean))\nG.put(R, "s2", w0)\nG.put(R, "scc", w1)'
    )
    items = [
        ("region", "B04_p0"),
        ("rewrite", ("v_mbcnt_lo_u32_b32 v0, exec_lo, 0", mbcnt)),
        ("region", "B04_p1"),
        ("rewrite", ("s_cmp_eq_u64 s[6:7], 0", scmp)),
        ("rewrite", ("s_subb_u32 s2, s5, s3", subb)),
    ]
    got = tool._rewrites(items, "B04")
    assert got[0] == ("region", "B04_p0") and ("region", "B04_p1") in got
    assert all(kind == "glue" for kind, _w in got if _w not in ("B04_p0", "B04_p1"))
    lines = [w for kind, w in got if kind == "glue"]
    assert lines[0] == "def rewrite_B04_0(R):"
    run = lines.index("def rewrite_B04_1(R):")
    assert lines[run + 1] == '    """s_cmp_eq_u64 s[6:7], 0; s_subb_u32 s2, s5, s3: the lifter\'s rewrite."""'
    assert "    " + scmp in lines and '    G.put(R, "s2", w0)' in lines
    assert "env = rewrite_B04_0(dict(env))" in lines and "env = rewrite_B04_1(dict(env))" == lines[-1]
    compile("\n".join(lines), "rewrites", "exec")


def test_a_control_line_no_glue_form_takes_runs_as_the_lifters_rewrite():
    """v_mbcnt_lo_u32_b32 with exec_lo, a control line (it reads EXEC) for which the
    glue has no call, runs as the lifter's rewrite (EXEC as the mask of the FlyDSL form around it); with no rewrite
    it stays a hand line."""
    tool = _tool()
    text = (
        "v_cmp_eq_u32_e32 vcc, 0, v1\ns_and_saveexec_b64 s[6:7], vcc\nv_mbcnt_lo_u32_b32 v2, exec_lo, 0\n"
        "ds_write_b32 v2, v0\ns_or_b64 exec, exec, s[6:7]\ns_endpgm\n"
    )
    rw = 'G.put(R, "v2", fx.rocdl.mir("V_MBCNT_LO_U32_B32_e64", fx.rocdl.exec_mask().to(fx.Int32), 0, type=fx.Int32))'

    def items(ins, blocks, rewrite=rw):
        (x,) = [x for x in ins if x.asm.startswith("v_mbcnt")]
        assert x.control  # (it reads EXEC)
        x.inst.kind, x.inst.rewrite = "gap", rewrite
        return [[("ctl", y) if y.control else ("region", b.name) for y in ins[b.lo : b.hi]] for b in blocks]

    _ins, _st, _tree, masked, em = _emitter(tool, text, items=items)
    body = "\n".join(em.L)
    assert not masked and "G.hand(" not in body
    assert '"""v_mbcnt_lo_u32_b32 v2, exec_lo, 0: the lifter\'s rewrite."""' in body
    assert rw in body and "rewrite_B" in body
    _ins, _st, _tree, _masked, em = _emitter(tool, text, items=lambda i, b: items(i, b, None))
    assert 'G.hand(env, "v_mbcnt_lo_u32_b32 v2, exec_lo, 0")' in "\n".join(em.L)


def test_tail_out_runs_the_last_lines_of_a_part_behind_its_region(tmp_path):
    """--tail-out B03:2: LLVM moved the kept `s_add_u32` / `s_addc_u32` at the end of a region to the vector unit
    ('needs a copy between register files'). They leave the region and run behind it as the lifter's rewrite (a pad
    between them is not counted and not carried), and SCC, which no line behind reads, is not carried on (moved,
    S_ADDC_U32 has no register for it)."""
    tool = _tool()
    names = tmp_path / "ops.tsv"
    names.write_text(
        "S_LSHL_B64\tok\tSReg_64 = (SReg_64, SReg_32)\t\tresults+=SCC\n"
        "S_MIN_U32\tok\tSReg_32 = (SReg_32, SReg_32)\t\tresults+=SCC\n"
        "S_ADD_U32\tok\tSReg_32 = (SReg_32, SReg_32)\t\tresults+=SCC\n"
        "S_ADDC_U32\tok\tSReg_32 = (SReg_32, SReg_32)\t\toperands+=SCC results+=SCC\n"
    )
    oplist = tool.A.OpList(str(names))
    _name, ins = tool.read_function(
        "s_lshl_b64 s[38:39], s[38:39], 5\ns_min_u32 s27, s26, 0x3f\ns_add_u32 s38, s28, s38\n~ s_nop 1\n"
        "s_addc_u32 s39, s29, s39\ns_endpgm\n"
    )
    for x in ins:
        x.inst = tool.A.lift_one(tool.A.Line(x.asm, x.pad), oplist)
        tool.def_use(x)

    class Args:
        tail_outs, tail_outs_used = {"B03": 2}, set()

    named = tool._tail_out([("lines", ("B03", ins[:5], "check")), ("ctl", ins[5])], Args)
    assert [k for k, _w in named] == ["lines", "tail", "ctl"]
    assert [x.asm for x in named[0][1][1]] == ["s_lshl_b64 s[38:39], s[38:39], 5", "s_min_u32 s27, s26, 0x3f"]
    assert [x.asm for x in named[1][1]] == ["s_add_u32 s38, s28, s38", "s_addc_u32 s39, s29, s39"]
    assert Args.tail_outs_used == {"B03"}
    got = tool._tail_rewrites(named[1][1], set(), oplist)
    assert [kind for kind, _w in got] == ["rewrite", "rewrite"]
    assert 'fx.rocdl.mir("S_ADD_U32", G.get(R, "s28"), G.get(R, "s38"), type=(fx.Int32, fx.Boolean))' in got[0][1][1]
    assert 'scc=G.get(R, "scc")' in got[1][1][1]
    assert got[1][1][1].endswith('R.pop("scc", None)  # SCC: no line behind reads it')
    got = tool._tail_rewrites(named[1][1], {("scc", 0)}, oplist)  # a line behind reads SCC
    assert "R.pop" not in got[1][1][1]


M0_OPS = (
    "BUFFER_LOAD_DWORD_LDS_OFFEN\tok\t(VGPR_32, SReg_128_XNULL, SReg_32, imm, imm, imm, imm)\tside-effects\t"
    "operands+=M0\n"
    "S_ADD_U32\tok\tSReg_32 = (SReg_32, SReg_32)\t\tresults+=SCC\n"
    "S_ADDC_U32\tok\tSReg_32 = (SReg_32, SReg_32)\t\toperands+=SCC results+=SCC\n"
    "S_MOV_B32\tok\tSReg_32 = (SReg_32)\t\n"
)


def _lift_block0(tool, tmp_path, text, ops=M0_OPS):
    """The first block of `text` as `lift` lifts it (`lift` with the instruction list `ops`, the output in
    tmp_path): the dead lines left out, the M0 notes, the block's items, and the listing of each region part. The
    first three are what `lift` got from its own calls of `dead_lines`, `m0_fixups` and `lift_block` (of its last
    pass), so that what is asserted is how `lift` wires them."""
    names = tmp_path / "ops.tsv"
    names.write_text(ops)
    tool.A._OPLISTS.pop(str(names), None)  # (a test may write another list into the file)
    listing = tmp_path / "m0.lst"
    listing.write_text(text)
    out = tmp_path / "regions"
    out.mkdir(exist_ok=True)
    for stale in out.iterdir():  # (of an earlier call of the test)
        stale.unlink()
    real = {f: getattr(tool, f) for f in ("dead_lines", "m0_fixups", "lift_block")}
    got = {}

    def dead_lines(*args):
        kept, got["dead"] = real["dead_lines"](*args)
        return kept, got["dead"]

    def m0_fixups(*args):
        got["fixups"] = real["m0_fixups"](*args)
        return got["fixups"]

    def lift_block(a, ins, b, *args):
        items = real["lift_block"](a, ins, b, *args)
        if b.id == 0:
            got["items"] = items
        return items

    vars(tool).update(dead_lines=dead_lines, m0_fixups=m0_fixups, lift_block=lift_block)
    try:
        argv = ["lift", str(listing), "--out", str(tmp_path), "--oplist", str(names), "--grid", "(1, 1, 1)"]
        assert tool.main(argv) == 0
    finally:
        vars(tool).update(real)
    parts = {p.name[:-4]: [line for line in p.read_text().splitlines()[1:]] for p in sorted(out.glob("B00*.lst"))}
    dead = [x.asm for x in got["dead"]]
    return dead, got["fixups"][2], got["items"], {k: v for k, v in parts.items() if not k.endswith(".expected")}


def test_a_write_of_m0_that_reads_m0_and_no_line_reads_is_left_out(tmp_path):
    """Hand-written loads into LDS in groups, M0 stepped in place behind each load, behind the last one of a group
    too. Nothing reads that step: the next group writes M0 anew, or no line reads M0 again. A region cannot write it
    (`fly.mir`: kept as written, but no result of it is used; M0 is no placement, so no use behind the region can
    hold it), and outside the region the lifter's rewrite of it reads an M0 that only the region in front holds:
    "m0 is read here, but no code on this path wrote it". It is a dead line with no register to hand out, left out
    and said so; its region is not cut."""
    tool = _tool()
    whole = """\
s_mov_b32 s33, 0x140
s_mov_b32 s34, 0x1040
s_add_u32 m0, s33, s47
buffer_load_dword v12, s[20:23], s45 offen lds
s_add_u32 m0, 0x410, m0
buffer_load_dword v13, s[20:23], s45 offen lds
s_add_u32 m0, 0x410, m0
buffer_load_dword v14, s[20:23], s45 offen lds
s_add_u32 m0, 0x410, m0
s_add_u32 m0, s34, s47
buffer_load_dword v15, s[20:23], s45 offen lds
s_add_u32 m0, 0x410, m0
buffer_load_dword v16, s[20:23], s45 offen lds
s_add_u32 m0, m0, s52
s_add_u32 m0, m0, s52
s_endpgm
"""
    dead, notes, items, parts = _lift_block0(tool, tmp_path, whole)
    glue = [w for kind, w in items if kind == "glue"]
    assert not any('G.get(R, "m0")' in line for line in glue), glue  # no code outside a region reads M0
    # the step behind the last load of the first group, and the two behind the last load of the kernel (the second
    # is read by no line, the first only by the second)
    assert dead == ["s_add_u32 m0, 0x410, m0", "s_add_u32 m0, m0, s52", "s_add_u32 m0, m0, s52"]
    assert notes == []  # (no M0 fix-up: every reader has its write in its own region)
    assert [kind for kind, _w in items] == ["region", "ctl"] and glue == []  # one region, not cut
    step = "s_add_u32 m0, 0x410, m0"  # (between two loads: read by the load behind it, stays)
    assert parts == {
        "B00": [
            "s_mov_b32 s33, 0x140",
            "s_mov_b32 s34, 0x1040",
            "s_add_u32 m0, s33, s47",
            "buffer_load_dword v12, s[20:23], s45 offen lds",
            step,
            "buffer_load_dword v13, s[20:23], s45 offen lds",
            step,
            "buffer_load_dword v14, s[20:23], s45 offen lds",
            "s_add_u32 m0, s34, s47",
            "buffer_load_dword v15, s[20:23], s45 offen lds",
            step,
            "buffer_load_dword v16, s[20:23], s45 offen lds",
        ]
    }
    rep = json.loads((tmp_path / "regions" / "B00_report.json").read_text())
    assert rep["gaps"] == [] and "pieces" not in rep
    # a step whose carry a line behind reads is not dead (the s_addc_u32 is kept for its s53): it stays in the listing
    carry = whole.replace("m0, m0, s52\ns_add_u32 m0, m0, s52\n", "m0, m0, s52\ns_addc_u32 s53, s53, 0\n")
    dead, _notes, _items, parts = _lift_block0(tool, tmp_path, carry)
    assert dead == ["s_add_u32 m0, 0x410, m0"]
    assert "s_add_u32 m0, m0, s52" in [line for lines in parts.values() for line in lines]
    # a dead write of M0 that does not read M0 keeps its way (the lifter's rewrite of it reads registers only)
    alone = "s_mov_b32 s17, 9\ns_mov_b32 m0, s17\nds_write_b32 v3, v8\n"
    dead, _notes, items, _parts = _lift_block0(tool, tmp_path, alone)
    assert dead == [] and any("S_MOV_B32" in w for kind, w in items if kind == "glue")


def test_m0_read_behind_a_dead_cut_is_written_again_in_its_region(tmp_path):
    """M0 is written, then the block part is cut for a
    kept dead line (dead_cuts), and a line behind the cut reads M0. The M0 fix-ups took the two parts for one region
    (they cut at control lines only), so the reader got no M0 in its region: the lifter left the write or the reader
    out, and the rewrite read an M0 no code had put into the register file ("m0 is read here, but no code on this
    path wrote it"). The fix-ups and `_parts` cut a block at the same places (`_split`)."""
    tool = _tool()
    # s17 is written twice with no read between: the first write is a kept dead line, the part is cut in front of the
    # second. The step of M0 in front of the cut is read behind it: it writes a copy, the reader gets M0 from it (s0
    # is named, so the copy is s1)
    whole = """\
s_mov_b32 m0, s23
buffer_load_dword v9, s[12:15], s0 offen lds
s_mov_b32 s17, 0x64
s_add_u32 m0, 0x2c0, m0
s_add_u32 s17, s29, 0x18
buffer_load_dword v10, s[12:15], s17 offen lds
s_endpgm
"""
    dead, notes, items, parts = _lift_block0(tool, tmp_path, whole)
    glue = [w for kind, w in items if kind == "glue"]
    assert not any('G.get(R, "m0")' in line for line in glue), glue  # no code outside a region reads M0
    assert dead == [] and [kind for kind, _w in items] == ["region", "region", "ctl"]
    assert notes == [
        "'s_add_u32 m0, 0x2c0, m0' writes the copy of M0 instead: 's_add_u32 s1, 0x2c0, m0'",
        "'s_mov_b32 m0, s1' in front of 'buffer_load_dword v10, s[12:15], s17 offen lds' (the copy of M0)",
    ]
    assert parts == {
        "B00a": [
            "s_mov_b32 m0, s23",
            "buffer_load_dword v9, s[12:15], s0 offen lds",
            "s_mov_b32 s17, 0x64",
            "s_add_u32 s1, 0x2c0, m0",
        ],
        "B00b": ["s_add_u32 s17, s29, 0x18", "s_mov_b32 m0, s1", "buffer_load_dword v10, s[12:15], s17 offen lds"],
    }
    for name in parts:
        rep = json.loads((tmp_path / "regions" / f"{name}_report.json").read_text())
        assert rep["gaps"] == [] and "pieces" not in rep
    # a write of M0 from an SGPR that is still the same behind the cut moves in front of its reader;
    # with no cut between them nothing is done
    lines = whole.splitlines(True)
    moved = "s_mov_b32 m0, s5\n" + lines[2] + "".join(lines[4:])
    dead, notes, items, parts = _lift_block0(tool, tmp_path, moved)
    assert dead == []  # (the write of M0 the fix-ups leave out is no dead line)
    assert notes == [
        "'s_mov_b32 m0, s5' in front of 'buffer_load_dword v10, s[12:15], s17 offen lds'",
        "'s_mov_b32 m0, s5' left out: no line of its region reads M0 behind it",
    ]
    assert parts["B00b"] == [
        "s_add_u32 s17, s29, 0x18",
        "s_mov_b32 m0, s5",
        "buffer_load_dword v10, s[12:15], s17 offen lds",
    ]
    assert [kind for kind, _w in items] == ["region", "region", "ctl"]
    _dead, notes, _items, parts = _lift_block0(tool, tmp_path, moved.replace("s17, 0x64", "s16, 0x64"))
    assert notes == [] and list(parts) == ["B00"]
    # the reader is the line the part is cut in front of (code that saves M0 round a VGPR-index window,
    # `s_mov_b32 s11, m0`): the line written in front of it for M0 stays with it, behind the cut
    saved = "s_mov_b32 s11, 0x30\ns_mov_b32 m0, s2\ns_mov_b32 s11, m0\ns_add_u32 s6, s11, s3\ns_endpgm\n"
    _dead, notes, items, parts = _lift_block0(tool, tmp_path, saved)
    assert parts == {
        "B00a": ["s_mov_b32 s11, 0x30"],
        "B00b": ["s_mov_b32 m0, s2", "s_mov_b32 s11, m0", "s_add_u32 s6, s11, s3"],
    }
    assert [kind for kind, _w in items] == ["region", "region", "ctl"]


M0_RULE_OPS = M0_OPS + (
    "S_MUL_I32\tok\tSReg_32 = (SReg_32, SReg_32)\t\n"
    "S_CMP_EQ_U32\tok\t(SReg_32, SReg_32)\t\tresults+=SCC\n"
    "S_CMOV_B32\tok\tSReg_32 = (SReg_32)\t\toperands+=SCC\n"
    "S_CMOV_B64\tok\tSReg_64 = (SReg_64_Encodable)\t\toperands+=SCC\n"
    "S_CMOVK_I32\tok\tSReg_32 = (imm)\t\toperands+=SCC\n"
    "S_CSELECT_B32\tok\tSReg_32 = (SReg_32, SReg_32)\t\toperands+=SCC\n"
    "S_CSELECT_B64\tok\tSReg_64 = (SReg_64_Encodable, SReg_64_Encodable)\t\toperands+=SCC\n"
    "S_MOVRELD_B32\tok\t(SReg_32, SReg_32)\t\toperands+=M0\n"
    "S_MOVRELS_B32\tok\tSReg_32 = (SReg_32)\t\toperands+=M0\n"
    "V_MOV_B32_e32\tok\tVGPR_32 = (VS_32)\t\n"
    "DS_WRITE_B32_gfx9\tok\t(VGPR_32, AV_32, imm, imm)\tside-effects\n"
)


def _analysed(tool, tmp_path, text):
    """`text` read and analysed the way `lift` does it up to the dead lines (the instruction list M0_RULE_OPS)."""
    names = tmp_path / "ops.tsv"
    names.write_text(M0_RULE_OPS)
    oplist = tool.A.OpList(str(names))
    _name, ins = tool.read_function(text)
    for x in ins:
        x.inst = tool.A.lift_one(tool.A.Line(x.asm, x.pad), oplist)
        tool.def_use(x)
    blocks = tool.cut_blocks(ins)
    tool.gpr_idx_windows(ins, blocks)
    st, _tree, _masked = tool.prepare(ins, blocks)
    return ins, blocks, st


def _left_out(tool, tmp_path, text):
    """The dead lines of `text` that `lift` leaves out."""
    ins, blocks, st = _analysed(tool, tmp_path, text)
    _kept, dead = tool.dead_lines(ins, blocks, st.partial)
    return [x.asm for x in dead]


M0_GROUP = "s_mov_b32 m0, s13\nbuffer_load_dword v22, s[36:39], s19 offen lds\n"  # M0 written and read: a load into LDS


def test_a_conditional_move_reads_its_destination(tmp_path):
    """`s_cmov_b32 D, S` (and `s_cmov_b64`, `s_cmovk_i32`) writes D only where SCC is 1: where SCC is 0, D keeps its
    value, so the line reads D. LLVM's instruction has no operand for that value, and the instruction list has none
    either: taken as an mir, the move is a full write of D, the line that wrote D in front of it is dead, and D is no
    live-in of its region (`s_add_u32 m0, m0, 0x100` in front of `s_cmov_b32 m0, s6` would be left out). The
    lifter refuses it (never an mir) with the select it is as the rewrite, and the driver counts D and SCC as read."""
    tool = _tool()
    names = tmp_path / "ops.tsv"
    names.write_text(M0_RULE_OPS)
    oplist = tool.A.OpList(str(names))

    def line(asm):
        x = tool.Ins(0, asm, False, inst=tool.A.lift_one(tool.A.Line(asm, False), oplist))
        tool.def_use(x)
        return x

    scc = ("scc", 0)
    for asm, dst, select in (
        ("s_cmov_b32 m0, s6", {("m0", 0)}, "S_CSELECT_B32"),
        ("s_cmov_b32 s7, s6", {("s", 7)}, "S_CSELECT_B32"),
        ("s_cmovk_i32 s7, 0x12", {("s", 7)}, "S_CSELECT_B32"),
        ("s_cmov_b64 s[6:7], s[8:9]", {("s", 6), ("s", 7)}, "S_CSELECT_B64"),
    ):
        x = line(asm)
        assert x.inst.kind == "gap" and x.inst.gap == "tied-preserve", asm  # never an mir: it could not pass D
        assert x.defs == dst and dst | {scc} <= x.uses, (asm, x.defs, x.uses)  # D is read, SCC is read and not written
        text = asm.split()[1].rstrip(",")
        assert select in x.inst.rewrite and f'G.get(R, "{text}")' in x.inst.rewrite, x.inst.rewrite  # D ? S : D
    # the constant of s_cmovk_i32 is 16 bits, sign-extended; the select takes it as 32 bits
    assert '"S_CSELECT_B32", -16, G.get(R, "s7")' in line("s_cmovk_i32 s7, 0xfff0").inst.rewrite
    # a select names what it keeps: an mir, and its destination is written only
    x = line("s_cselect_b32 s7, s6, s5")
    assert x.inst.kind == "mi" and x.defs == {("s", 7)} and x.uses == {("s", 6), ("s", 5), scc}


def test_a_step_of_m0_in_front_of_a_conditional_move_of_m0_is_not_left_out(tmp_path):
    """M0 is stepped, then moved conditionally: where SCC is 0 the load behind reads the stepped value.
    The step is not a dead line. The lift does not carry it soundly either (no region hands M0 out): it stays as
    the lifter's rewrite, which reads an M0 that only the region in front holds, the refusal at trace time ("m0 is
    read here, but no code on this path wrote it") a step of M0 across regions has always had."""
    tool = _tool()
    whole = M0_GROUP + (
        "s_mul_i32 m0, m0, s15\n"
        "s_cmp_eq_u32 s8, 3\n"
        "s_cmov_b32 m0, s4\n"
        "buffer_load_dword v3, s[44:47], s21 offen lds\n"
        "s_endpgm\n"
    )
    dead, _notes, items, _parts = _lift_block0(tool, tmp_path, whole, M0_RULE_OPS)
    assert dead == []
    glue = [w for kind, w in items if kind == "glue"]
    assert any('"S_MUL_I32", G.get(R, "m0")' in line for line in glue), glue  # the step: a rewrite that reads M0
    # the same with an unconditional move: the step is dead, and left out
    dead, _notes, _items, _parts = _lift_block0(tool, tmp_path, whole.replace("s_cmov_b32", "s_mov_b32"), M0_RULE_OPS)
    assert dead == ["s_mul_i32 m0, m0, s15"]


def test_a_write_in_front_of_a_conditional_move_of_an_sgpr_is_read_by_it(tmp_path):
    """The same for an SGPR: `s_mov_b32 s7, 5` in front of `s_cmov_b32 s7, s6` looks like a
    dead line (kept, with a region cut in front of the move), and the move would run as an mir with no operand for
    the 5. The write is read: no dead line, no cut for it; the move runs as the select of S and what s7 held."""
    tool = _tool()
    whole = (
        "s_mov_b32 s7, 5\ns_cmp_eq_u32 s2, 0\ns_cmov_b32 s7, s6\nv_mov_b32_e32 v1, s7\nds_write_b32 v0, v1\ns_endpgm\n"
    )
    ins, blocks, st = _analysed(tool, tmp_path, whole)
    kept, dead = tool.dead_lines(ins, blocks, st.partial)
    assert kept == {} and dead == [] and tool.dead_cuts(ins, blocks, kept) == set()
    _dead, _notes, items, _parts = _lift_block0(tool, tmp_path, whole, M0_RULE_OPS)
    regions = "".join(p.read_text() for p in sorted((tmp_path / "regions").glob("*_region.py")))
    assert '"S_MOV_B32", 5' in regions and "S_CMOV_B32" not in regions  # the write is in a region, the move in none
    select = [w for kind, w in items if kind == "glue" and "S_CSELECT_B32" in w]
    assert len(select) == 1 and 'G.get(R, "s6"), G.get(R, "s7")' in select[0], items  # s6 where SCC is 1, else s7
    assert not any("S_CMOV_B32" in w for kind, w in items if kind == "glue")


@pytest.mark.parametrize(
    "behind",
    [
        # a load into LDS in a form the lifter does not take: a line left to the author, and it reads M0
        "buffer_load_dword v7, s[40:43], s27 idxen lds\ns_endpgm\n",
        # control leaves the function: the code it goes to may read M0
        "s_setpc_b64 s[30:31]\n",
        "s_swappc_b64 s[30:31], s[4:5]\nds_write_b32 v0, v1\ns_endpgm\n",
        # M0 is its implicit operand, and the line is left to the author
        "s_movreld_b32 s5, s6\ns_endpgm\n",
        # ... and the line is the lifter's rewrite, which reads it (`m0=G.get(R, "m0")`): no operand names M0
        "s_movrels_b32 s5, vcc_lo\ns_endpgm\n",
        # the listing ends where the function does not
        "",
        # `s_set_gpr_idx_on` writes the index and the mode into M0 and keeps its other bits
        "s_set_gpr_idx_on s5, gpr_idx(SRC0)\ns_set_gpr_idx_off\ns_endpgm\n",
    ],
)
def test_a_write_of_m0_a_line_the_tool_cannot_model_may_read_is_not_left_out(tmp_path, behind):
    """A dead write of M0 is left out, with no register to show for it, so M0 has to be dead beyond what
    the liveness of the registers says: a line whose use of M0 the tool does not know counts as a reader. The step
    stays (the lifter's rewrite; the lift fails at trace time), and `lift` says so."""
    tool = _tool()
    whole = M0_GROUP + "s_mul_i32 m0, m0, s6\n" + behind
    assert _left_out(tool, tmp_path, whole) == []
    ins, blocks, st = _analysed(tool, tmp_path, whole)
    unproven = []  # what `lift` says: dead by the liveness of the registers, not provably dead
    tool.dead_lines(ins, blocks, st.partial, unproven)
    assert [x.asm for x in unproven] == ["s_mul_i32 m0, m0, s6"]
    assert ("m0", 0) in ins[2].defs and ("m0", 0) in ins[2].uses  # (the line is as it was: not cleared)


def test_a_step_of_m0_inside_a_vgpr_index_window_is_not_left_out(tmp_path):
    """One more shape: inside `s_set_gpr_idx_on` .. `_off` the VGPR operands are relative to M0, which
    no operand names. A step of M0 between two such lines is read by the second."""
    tool = _tool()
    window = (
        "s_set_gpr_idx_on s5, gpr_idx(SRC0)\n"
        "v_mov_b32_e32 v1, v10\n"
        "s_mul_i32 m0, m0, s6\n"
        "v_mov_b32_e32 v2, v10\n"
        "{}s_set_gpr_idx_off\n"
        "ds_write_b32 v0, v2\n"
        "s_endpgm\n"
    )
    assert _left_out(tool, tmp_path, window.format("")) == []
    # also where M0 is written anew behind the line that read it, in front of `_off`
    assert _left_out(tool, tmp_path, window.format("s_mov_b32 m0, s9\n")) == []
    # and where no line reads what the line behind the step wrote: a dead line with a register is kept, so it runs
    assert _left_out(tool, tmp_path, window.format("").replace("v0, v2", "v0, v1")) == []


def test_a_dead_step_of_m0_is_left_out_across_lines_whose_use_of_m0_the_tool_knows(tmp_path):
    """The controls of the two tests above: a dead step is still left out, where every path from
    it writes M0 anew, or ends in `s_endpgm`, through lines the tool writes itself."""
    tool = _tool()
    step = "s_mul_i32 m0, m0, s6"
    for behind in (
        "s_endpgm\n",
        # M0 is written anew in front of the line the tool cannot model
        "s_mov_b32 m0, s9\nbuffer_load_dword off, s[16:19], s4 lds\ns_endpgm\n",
        "s_mov_b32 m0, s9\ns_set_gpr_idx_on s5, gpr_idx(SRC0)\nv_mov_b32_e32 v1, v10\ns_set_gpr_idx_off\ns_endpgm\n",
        # a branch inside the function, a compare FlyDSL runs, a wait: none reads M0. Both paths write M0 anew or end
        "s_cmp_eq_u32 s2, 0\ns_cbranch_scc1 @8\ns_waitcnt lgkmcnt(0)\ns_mov_b32 m0, s9\n"
        "buffer_load_dword v14, s[24:27], s18 offen lds\ns_endpgm\n",
        # a line the lifter refused with a rewrite that reads no M0 (a conditional move of an SGPR)
        "s_cmp_eq_u32 s2, 0\ns_cmov_b32 s7, s6\nv_mov_b32_e32 v1, s7\nds_write_b32 v0, v1\ns_endpgm\n",
    ):
        assert _left_out(tool, tmp_path, M0_GROUP + step + "\n" + behind) == [step], behind
    # one path of two reaches a line the tool cannot model: not left out
    one = "s_cmp_eq_u32 s2, 0\ns_cbranch_scc1 @6\ns_movreld_b32 s5, s6\ns_mov_b32 m0, s9\ns_endpgm\n"
    assert _left_out(tool, tmp_path, M0_GROUP + step + "\n" + one) == []


def test_only_a_line_that_steps_m0_and_writes_nothing_else_is_a_dead_write_of_m0():
    """`_droppable`, the M0 part: a lifted line with no side effect that reads M0 and whose results are M0 and SCC
    alone. Not one that writes M0 from registers only (its rewrite reads no M0: it keeps its way), not one that
    writes a register beside M0 (leaving it out would lose the register's value), not one with a side effect."""
    tool = _tool()
    m0, scc, s5 = ("m0", 0), ("scc", 0), ("s", 5)

    def droppable(defs, uses, side_effects=False):
        inst = tool.A.Inst("s_op", False, kind="mi", side_effects=side_effects)
        return tool._droppable(tool.Ins(0, "s_op", False, inst=inst, defs=set(defs), uses=set(uses)))

    assert droppable({m0}, {m0}) and droppable({m0, scc}, {m0, s5})
    assert not droppable({m0, scc}, {s5})  # does not read M0
    assert not droppable({m0, s5}, {m0}) and not droppable({m0, scc, s5}, {m0})  # writes a register beside M0
    assert not droppable({m0, ("vcc", 0)}, {m0})  # ... or VCC
    assert not droppable({m0, scc}, {m0}, side_effects=True)


def test_lift_says_which_write_of_m0_it_leaves_out_and_which_it_could_not(tmp_path, capsys):
    """The log of `lift`: a dead step of M0 left out; a write of M0 that a line the tool cannot model may read, not
    left out and said so (`lift` hands `dead_lines` the list for them)."""
    tool = _tool()
    names = tmp_path / "ops.tsv"
    names.write_text(M0_RULE_OPS)

    def log(text):
        listing = tmp_path / "k.lst"
        listing.write_text(text)
        argv = ["lift", str(listing), "--out", str(tmp_path / "out"), "--oplist", str(names), "--grid", "(1, 1, 1)"]
        assert tool.main(argv) == 0
        return [line for line in capsys.readouterr().out.splitlines() if line.endswith("s_mul_i32 m0, m0, s6")]

    (line,) = log(M0_GROUP + "s_mul_i32 m0, m0, s6\ns_endpgm\n")
    assert "dead line left out" in line
    (line,) = log(M0_GROUP + "s_mul_i32 m0, m0, s6\ns_movreld_b32 s5, s6\ns_endpgm\n")
    assert "write of M0 not left out" in line and "dead line" not in line


# v2 is read before any line writes it (undef at the entry) and dead behind the arm that overwrites it, so
# `lift` lifts a second time with v2 live to the end of the kernel
LIFTED_TWICE = """\
s_load_dwordx2 s[4:5], s[0:1], 0x0
s_cmp_eq_u32 s2, 0
s_cbranch_scc1 @7
v_mov_b32_e32 v2, 0
s_add_i32 s9, s9, 1
s_cbranch_scc0 @10
v_add_u32_e32 v4, v2, v0
v_add_u32_e32 v2, v2, v0
s_cmp_lg_u32 s9, 0
s_cbranch_scc1 @3
s_endpgm
"""


def test_a_lift_from_standard_input_reads_the_listing_once(tmp_path, monkeypatch, capsys):
    """`lift - --meta <code object>`: the second pass cannot read standard input again. It lifted an empty listing,
    with exit status 0, and the first pass's files were removed."""
    tool = _tool()
    names = tmp_path / "ops.tsv"
    names.write_text(M0_RULE_OPS)
    listing = tmp_path / "k.lst"
    listing.write_text(LIFTED_TWICE)
    meta = _code_object(tmp_path / "k.co", [])
    got = {}
    for how in ("file", "stdin"):
        monkeypatch.setattr(sys, "stdin", io.StringIO(LIFTED_TWICE))
        out = tmp_path / how
        argv = ["lift", "-" if how == "stdin" else str(listing), "--meta", meta, "--out", str(out)]
        assert tool.main(argv + ["--oplist", str(names), "--grid", "(1, 1, 1)"]) == 0
        assert "asm2kernel: v2 live to the end of the kernel" in capsys.readouterr().out  # lifted twice
        blocks = json.loads((out / "regions" / "blocks.json").read_text())
        got[how] = (sorted(p.name for p in out.rglob("*")), blocks)
    assert got["stdin"] == got["file"]
    assert len(got["file"][1]["blocks"]) == 5 and "B01_region.py" in got["file"][0]


def test_the_generated_files_name_the_listing_without_its_directory(tmp_path, monkeypatch):
    """The lifted kernel and the listings of its parts say which listing they came from by its file name: the
    directory, given on the command line or as the absolute path, is the machine's and stays out of the files
    asm2kernel.py writes. Standard input is named as such."""
    tool = _tool()
    names = tmp_path / "ops.tsv"
    names.write_text(M0_RULE_OPS)
    (tmp_path / "in" / "deep").mkdir(parents=True)
    listing = tmp_path / "in" / "deep" / "k.lst"
    listing.write_text(LIFTED_TWICE)
    monkeypatch.chdir(tmp_path)
    for how, given in (("abs", str(listing)), ("rel", "in/deep/k.lst"), ("stdin", "-")):
        monkeypatch.setattr(sys, "stdin", io.StringIO(LIFTED_TWICE))
        out = tmp_path / how
        argv = ["lift", given, "--out", str(out), "--oplist", str(names), "--grid", "(1, 1, 1)"]
        if how == "stdin":
            argv += ["--meta", _code_object(tmp_path / "k.co", [])]
        assert tool.main(argv) == 0
        source = "k.lst" if how != "stdin" else "standard input"
        kernel = [p for p in out.glob("*_lifted.py")]
        assert len(kernel) == 1
        assert kernel[0].read_text().splitlines()[0].endswith(f" rebuilt from {source} by asm2kernel.py.")
        # (the listings asm2kernel.py writes for its parts; B*.expected.lst and the region modules are asm2region.py's)
        parts = sorted(p for p in (out / "regions").glob("B*.lst") if not p.name.endswith(".expected.lst"))
        heads = [p.read_text().splitlines()[0] for p in parts]
        assert parts and all(h.endswith(f" of {source}: control lines left out") for h in heads), heads
        for p in kernel + parts:
            assert "deep" not in p.read_text() and str(tmp_path) not in p.read_text(), p


def test_the_registers_live_to_the_end_are_those_of_one_lift(tmp_path, monkeypatch, capsys):
    """What a second pass keeps live to the end of the kernel is that kernel's: the analysis of another listing in
    the same process does not see it, after a lift that stood and after one that failed."""
    tool = _tool()
    names = tmp_path / "ops.tsv"
    names.write_text(M0_RULE_OPS)
    listing = tmp_path / "k.lst"
    listing.write_text(LIFTED_TWICE)
    argv = ["lift", str(listing), "--out", str(tmp_path / "out"), "--oplist", str(names), "--grid", "(1, 1, 1)"]

    def kills_v2():  # as a module that lifted nothing says: the arm that overwrites v2 makes it dead
        return "kill=['v2']" in "\n".join(_emitter(tool, LIFTED_TWICE)[4].L)

    assert kills_v2()
    assert tool.main(argv) == 0
    assert "asm2kernel: v2 live to the end of the kernel" in capsys.readouterr().out
    assert kills_v2()
    one_pass = tool.lift_pass

    def failing(a, live_end):
        more = one_pass(a, live_end)
        if live_end:
            raise RuntimeError("in the second pass")
        return more

    monkeypatch.setattr(tool, "lift_pass", failing)
    with pytest.raises(RuntimeError, match="in the second pass"):
        tool.main(argv)
    assert kills_v2()


def test_the_second_pass_has_the_word_live_to_the_end_and_asks_for_nothing_more(tmp_path, monkeypatch):
    """LIFTED_TWICE through `lift`: the first pass finds v2 undef at the entry and dead behind the arm that
    overwrites it, and asks for it; the second pass analyses the kernel with v2 live to its end (`_LIVE_END`), so
    nothing makes v2 dead, and the lift stands."""
    tool = _tool()
    names = tmp_path / "ops.tsv"
    names.write_text(M0_RULE_OPS)
    listing = tmp_path / "k.lst"
    listing.write_text(LIFTED_TWICE)
    passes, one_pass = [], tool.lift_pass

    def counted(a, live_end):
        assert len(passes) < 2, f"a third pass, after {passes}"
        more = one_pass(a, live_end)
        passes.append((set(live_end), set(more)))
        return more

    monkeypatch.setattr(tool, "lift_pass", counted)
    argv = ["lift", str(listing), "--out", str(tmp_path / "out"), "--oplist", str(names), "--grid", "(1, 1, 1)"]
    assert tool.main(argv) == 0
    assert passes == [(set(), {("v", 2)}), ({("v", 2)}, set())]
