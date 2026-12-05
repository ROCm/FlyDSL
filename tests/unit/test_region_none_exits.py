# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""A ``compiler="none"`` region that branches out of itself: ``fx.place``, ``place.read`` and ``r.exit``.

A kernel with a place is made of blocks; a none region that ends one is
``rocdl.fly.mir.raw.region.br``. The tests of the first parts trace only: the
module text and the region table, no code generation. The last part compiles
to a code object; nothing here needs a device.
"""

import re
import struct
from pathlib import Path

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import rocdl as mlir_rocdl
from flydsl.compiler import jit_function, region_report
from flydsl.compiler.diagnostics import DiagRecord, DSLCompileError
from flydsl.compiler.region_report import RegionError

pytestmark = [
    pytest.mark.l1b_target_dialect,
    pytest.mark.rocm_lower,
    pytest.mark.skipif(
        not hasattr(mlir_rocdl, "fly_mir_raw_region_br"),
        reason="LLVM without rocdl.fly.mir.raw.region.br (the fly-mir-raw-region-exits patch)",
    ),
]

NONE = {"mode": "manual", "compiler": "none"}
_BR = "rocdl.fly.mir.raw.region.br"
_READ = "rocdl.fly.mir.raw.region.read"


def _line(mark: str) -> int:
    """The number of the one line of this file that ends in the comment ``# line: <mark>``."""
    lines = Path(__file__).read_text().splitlines()
    (number,) = [n for n, text in enumerate(lines, 1) if f"  # line: {mark}" in text]
    return number


class _Stop(Exception):
    """Raised in place of code generation by :func:`_prepare`."""


def _launcher(body=None, kernel=None):
    """The launch of ``kernel``, or of a kernel whose body is ``body(a, n)``."""
    if kernel is None:

        @flyc.kernel
        def kernel(a: fx.Int64, n: fx.Int32):
            body(a, n)

    @flyc.jit
    def launch(a: fx.Int64, n: fx.Int32, stream: fx.Stream = fx.Stream(None)):
        kernel(a, n).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return launch


def _environment(monkeypatch, arch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    for name in ("FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT", "FLYDSL_REGION_MODE", "FLYDSL_DUMP_IR"):
        monkeypatch.delenv(name, raising=False)


def _prepare(monkeypatch, body=None, kernel=None, arch="gfx942"):
    """Trace the kernel and lower its hints, without generating code: ``(module text, region kernels)``."""
    _environment(monkeypatch, arch)
    real = jit_function.MlirCompiler.prepare.__func__
    seen = {}

    def prepare(cls, module, **kwargs):
        asm, config = real(cls, module, **kwargs)
        seen.update(asm=asm, kernels=config.region_kernels)
        raise _Stop

    with monkeypatch.context() as patch:
        patch.setattr(jit_function.MlirCompiler, "prepare", classmethod(prepare))
        with pytest.raises(_Stop):
            flyc.compile(_launcher(body, kernel), 0, 5, compile_only=True)
    return seen["asm"], seen["kernels"]


def _refused(error, mark: str) -> str:
    """The message of a compile error whose first finding is about the line of this file that holds ``mark``."""
    frame = error.value.diagnostics[0].chain[0]
    assert (frame.filename, frame.line) == (__file__, _line(mark))
    return str(error.value)


def _raised_at(error) -> int:
    """The line of this file an exception of the trace was raised from: its innermost frame in this file."""
    return [entry.lineno + 1 for entry in error.traceback if str(entry.path) == __file__][-1]


def _blocks(asm: str) -> list:
    """The ops of the one kernel, block by block, as stripped lines; nested regions are part of their op."""
    lines = [line.strip() for line in asm.splitlines()]
    start = next(n for n, line in enumerate(lines) if line.startswith("gpu.func @"))
    blocks, labels, depth = [[]], ["^bb0"], 0
    for line in lines[start + 1 :]:
        if depth == 0 and line == "}":
            break
        if depth == 0 and line.startswith("^"):
            labels.append(line.split(":", 1)[0])
            blocks.append([])
        elif depth == 0:
            blocks[-1].append(line)
        depth += line.count("{") - line.count("}")
    # A successor as the number of its block.
    number = {label: n for n, label in enumerate(labels)}
    return [[re.sub(r"\^bb\d+", lambda m: f"^{number[m.group(0)]}", line) for line in block] for block in blocks]


def _br(line: str) -> tuple:
    """``(id, next block, [exit blocks])`` of a ``rocdl.fly.mir.raw.region.br`` line of :func:`_blocks`."""
    m = re.fullmatch(rf"{re.escape(_BR)} (\d+) .* to \^(\d+) exits \[(.*)\]", line)
    assert m, line
    exits = [int(block.strip()[1:]) for block in m.group(3).split(",") if block.strip()]
    return int(m.group(1)), int(m.group(2)), exits


def _reads(block: list) -> list:
    """``[(id, register)]`` of the reads a block begins with."""
    found = []
    for line in block:
        m = re.fullmatch(rf'%\S+ = {re.escape(_READ)} (\d+) "([^"]+)" : \S+', line)
        if not m:
            break
        found.append((int(m.group(1)), m.group(2)))
    return found


def _kernel_entry(kernels) -> dict:
    (kernel,) = kernels.values()
    return kernel


# ──────────────────────────────────────────────────────────────
# The loop of the design: a test at the top, a body, a way out
# ──────────────────────────────────────────────────────────────


def _loop(a, n):
    with fx.region("front", **NONE) as r:
        r.bind("s60", n)
        fx.rocdl.mir("S_MOV_B32", "s61", 0)
    head = fx.place("head")  # line: place head
    n1, a1 = head.read("s60", fx.Int32), head.read("s61", fx.Int32)  # line: head reads
    with fx.region("test", **NONE) as r:
        r.bind("s60", n1)
        r.bind("s61", a1)
        fx.rocdl.mir("S_CMP_EQ_U32", "s60", 0)
        fx.rocdl.mir("S_CBRANCH_SCC1", r.exit("done"))  # line: test exit
    body = fx.place("body")
    n2, a2 = body.read("s60", fx.Int32), body.read("s61", fx.Int32)
    with fx.region("body", **NONE) as r:
        r.bind("s60", n2)
        r.bind("s61", a2)
        fx.rocdl.mir("S_ADD_U32", "s61", "s61", "s60")
        fx.rocdl.mir("S_SUB_U32", "s60", "s60", 1)
        fx.rocdl.mir("S_BRANCH", r.exit("head"))  # line: body exit
    done = fx.place("done")
    a3 = done.read("s61", fx.Int32)
    fx.rocdl.s_waitcnt(vmcnt=0)
    return a3 + n  # compiled code follows


def test_the_loop_is_four_blocks_and_three_region_terminators(monkeypatch):
    asm, _kernels = _prepare(monkeypatch, _loop)
    blocks = _blocks(asm)
    assert len(blocks) == 4
    front, head, body, done = blocks
    assert _br(front[-1]) == (1, 1, [])
    assert _br(head[-1]) == (2, 2, [3])
    assert _br(body[-1]) == (3, 1, [1])
    assert '["S_CBRANCH_SCC1", "@exit0"]' in head[-1] and '["S_BRANCH", "@exit0"]' in body[-1]
    assert head[-1].startswith(
        f'{_BR} 2 [["S_CMP_EQ_U32", "s60", 0], ["S_CBRANCH_SCC1", "@exit0"]] bind ["s60", "s61"]('
    )
    assert asm.count(_BR) == 3 and "rocdl.fly.mir.raw.region " not in asm and "rocdl.fly.mir.raw " not in asm
    # The reads stand first in their blocks, with the number of the first region that reaches the place.
    assert _reads(head) == [(1, "s60"), (1, "s61")] and len(head) == 3
    assert _reads(body) == [(2, "s60"), (2, "s61")] and len(body) == 3
    assert _reads(done) == [(2, "s61")]
    assert done[-1] == "gpu.return" and not any("cf.br" in line for block in blocks for line in block)


def test_the_table_says_where_the_exits_and_the_places_are_written(monkeypatch):
    _asm, kernels = _prepare(monkeypatch, _loop)
    kernel = _kernel_entry(kernels)
    front, test, body = (entry["raw"] for entry in kernel["regions"])
    assert "exits" not in front
    assert test["exits"] == [{"place": "done", "branches": [[0, _line("test exit")]]}]
    assert body["exits"] == [{"place": "head", "branches": [[0, _line("body exit")]]}]
    places = kernel["places"]
    assert places["files"] == [__file__]
    assert [(place["name"], place["reached"]) for place in places["places"]] == [
        ("head", [1, 3]),
        ("body", [2]),
        ("done", [2]),
    ]
    head = places["places"][0]
    assert head["line"] == [0, _line("place head")]
    assert head["reads"] == [
        {"reg": "s60", "line": [0, _line("head reads")]},
        {"reg": "s61", "line": [0, _line("head reads")]},
    ]


def test_a_new_table_key_stays_out_of_the_region_entries_of_a_kernel_without_a_place(monkeypatch):
    def body(a, n):
        with fx.region("k", **NONE) as r:
            r.bind("s80", n)
            fx.rocdl.mir("S_ADD_U32", "s81", "s80", 1)

    _asm, kernels = _prepare(monkeypatch, body)
    kernel = _kernel_entry(kernels)
    assert "places" not in kernel
    assert sorted(kernel["regions"][0]["raw"]) == ["bound", "files", "items", "labels", "region"]


# ──────────────────────────────────────────────────────────────
# The terminator form without an exit, and a kernel without a place
# ──────────────────────────────────────────────────────────────


def test_a_region_directly_in_front_of_a_place_ends_its_block_without_an_exit(monkeypatch):
    def body(a, n):
        with fx.region("k", **NONE) as r:
            r.bind("s60", n)
            fx.rocdl.mir("S_ADD_U32", "s60", "s60", 1)
        after = fx.place("after")
        after.read("s60", fx.Int32)

    blocks = _blocks(_prepare(monkeypatch, body)[0])
    assert len(blocks) == 2
    assert blocks[0][-1].startswith(f'{_BR} 1 [["S_ADD_U32", "s60", "s60", 1]] bind ["s60"](')
    assert _br(blocks[0][-1]) == (1, 1, [])
    assert _reads(blocks[1]) == [(1, "s60")] and blocks[1][-1] == "gpu.return"


def test_a_region_without_a_value_in_front_of_a_place_is_the_terminator_form(monkeypatch):
    def body(a, n):
        with fx.region("k", **NONE):
            fx.rocdl.mir("S_MOV_B32", "s60", 1)
        fx.place("after")

    blocks = _blocks(_prepare(monkeypatch, body)[0])
    assert blocks[0] == [f'{_BR} 1 [["S_MOV_B32", "s60", 1]] to ^1 exits []']
    assert blocks[1] == ["gpu.return"]


def test_a_kernel_without_a_place_is_one_block_without_a_terminator_region(monkeypatch):
    def body(a, n):
        fx.rocdl.s_waitcnt(vmcnt=0)
        with fx.region("k", **NONE) as r:
            r.bind("s60", n)
            fx.rocdl.mir("S_ADD_U32", "s61", "s60", 1)
            r.read("s61", fx.Int32)
        with fx.region("j", **NONE):
            fx.rocdl.mir("S_MOV_B32", "s62", 1)

    asm, _kernels = _prepare(monkeypatch, body)
    (block,) = _blocks(asm)
    assert _BR not in asm and "cf.br" not in asm and block[-1] == "gpu.return"


# ──────────────────────────────────────────────────────────────
# Exits: forward, backward, named twice, numbered by first use
# ──────────────────────────────────────────────────────────────


def test_two_exits_are_numbered_in_the_order_of_first_use_and_a_name_again_is_the_same_exit(monkeypatch):
    def body(a, n):
        with fx.region("k", **NONE) as r:
            r.bind("s60", n)
            fx.rocdl.mir("S_CMP_EQ_U32", "s60", 0)
            fx.rocdl.mir("S_CBRANCH_SCC1", r.exit("b"))  # line: first b
            fx.rocdl.mir("S_CMP_EQ_U32", "s60", 1)
            fx.rocdl.mir("S_CBRANCH_SCC1", r.exit("a"))  # line: first a
            fx.rocdl.mir("S_CMP_EQ_U32", "s60", 2)
            fx.rocdl.mir("S_CBRANCH_SCC1", r.exit("b"))  # line: second b
        fx.place("a")
        fx.place("b")

    asm, kernels = _prepare(monkeypatch, body)
    blocks = _blocks(asm)
    assert len(blocks) == 3
    region = blocks[0][-1]
    assert _br(region) == (1, 1, [2, 1])
    assert re.findall(r'"S_CBRANCH_SCC1", "(@exit\d+)"', region) == ["@exit0", "@exit1", "@exit0"]
    # Compiled code falls from "a" into "b": a branch the front end writes.
    assert blocks[1] == ["cf.br ^2"] and blocks[2] == ["gpu.return"]
    (entry,) = _kernel_entry(kernels)["regions"]
    assert entry["raw"]["exits"] == [
        {"place": "b", "branches": [[0, _line("first b")], [0, _line("second b")]]},
        {"place": "a", "branches": [[0, _line("first a")]]},
    ]


def test_a_region_that_loops_in_itself_ends_at_the_place_of_its_first_exit(monkeypatch):
    def body(a, n):
        with fx.region("k", **NONE) as r:
            r.bind("s60", n)
            r.label("again")
            fx.rocdl.mir("S_SUB_U32", "s60", "s60", 1)
            fx.rocdl.mir("S_CMP_EQ_U32", "s60", 0)
            fx.rocdl.mir("S_CBRANCH_SCC1", r.exit("out"))
            fx.rocdl.mir("S_BRANCH", "again")
        out = fx.place("out")
        out.read("s60", fx.Int32)

    blocks = _blocks(_prepare(monkeypatch, body)[0])
    assert len(blocks) == 2
    # The last instruction branches to a label of the body: the region never reaches its end.
    assert '["S_CBRANCH_SCC1", "@exit0"], ["S_BRANCH", "again"]' in blocks[0][-1]
    assert _br(blocks[0][-1]) == (1, 1, [1])
    assert _reads(blocks[1]) == [(1, "s60")] and blocks[1][-1] == "gpu.return"

    def behind(a, n):
        with fx.region("k", **NONE) as r:
            r.bind("s60", n)
            r.label("again")
            fx.rocdl.mir("S_CMP_EQ_U32", "s60", 0)
            fx.rocdl.mir("S_CBRANCH_SCC1", r.exit("out"))
            fx.rocdl.mir("S_BRANCH", "again")
        m = n + 1  # line: behind a region that loops
        fx.place("out")
        return m

    with pytest.raises(DSLCompileError, match="this statement is never reached") as no:
        _prepare(monkeypatch, behind)
    _refused(no, "behind a region that loops")


def test_an_exit_names_a_place_in_front_of_it_or_behind_it(monkeypatch):
    def body(a, n):
        back = fx.place("back")
        with fx.region("k", **NONE) as r:
            r.bind("s60", n)
            fx.rocdl.mir("S_CMP_EQ_U32", "s60", 0)
            fx.rocdl.mir("S_CBRANCH_SCC1", r.exit("ahead"))
            fx.rocdl.mir("S_BRANCH", r.exit("back"))
        ahead = fx.place("ahead")
        return back, ahead

    blocks = _blocks(_prepare(monkeypatch, body)[0])
    assert len(blocks) == 3
    assert blocks[0] == ["cf.br ^1"]
    # The last instruction branches to the exit "back": its end is that place, in front of it.
    assert _br(blocks[1][-1]) == (1, 1, [2, 1])
    assert blocks[2] == ["gpu.return"]


# ──────────────────────────────────────────────────────────────
# Refusals while the kernel is traced
# ──────────────────────────────────────────────────────────────


def test_a_place_under_an_if_is_refused(monkeypatch):
    @flyc.kernel
    def kernel(a: fx.Int64, n: fx.Int32):
        if n > 3:
            fx.place("p")  # line: place under if

    with pytest.raises(ValueError, match=r'fx\.place\("p"\) is a statement at the top level of the kernel') as no:
        _prepare(monkeypatch, kernel=kernel)
    assert "under an if or in a loop" in str(no.value)
    assert _raised_at(no) == _line("place under if")


def test_a_place_in_a_loop_is_refused(monkeypatch):
    @flyc.kernel
    def kernel(a: fx.Int64, n: fx.Int32):
        for _ in range(n):
            fx.place("p")  # line: place in loop

    with pytest.raises(ValueError, match=r'fx\.place\("p"\) is a statement at the top level of the kernel') as no:
        _prepare(monkeypatch, kernel=kernel)
    assert _raised_at(no) == _line("place in loop")


def test_a_place_inside_a_region_is_refused(monkeypatch):
    def body(a, n):
        with fx.region("hot", mode="manual"):
            fx.place("p")  # line: place in region

    with pytest.raises(ValueError, match=r'fx\.place\("p"\) is a statement at the top level of the kernel') as no:
        _prepare(monkeypatch, body)
    assert 'inside the region "hot"' in str(no.value)
    assert _raised_at(no) == _line("place in region")


@pytest.mark.parametrize("name", ["", "1st", "a b", "@exit0", 5, None], ids=repr)
def test_a_place_name_is_a_label_name(monkeypatch, name):
    error = ValueError if isinstance(name, str) else TypeError
    with pytest.raises(error, match="fx.place: a place is named as a label, a name that matches "):
        _prepare(monkeypatch, lambda a, n: fx.place(name))


def test_a_place_name_twice_is_refused(monkeypatch):
    def body(a, n):
        fx.place("p")
        fx.place("p")  # line: second p

    with pytest.raises(ValueError, match=r'fx\.place\("p"\): the kernel has a place "p" already') as no:
        _prepare(monkeypatch, body)
    assert "a place name is used once in a kernel" in str(no.value)
    assert _raised_at(no) == _line("second p")


def test_a_region_that_ends_in_a_label_behind_its_last_branch_reaches_its_end(monkeypatch):
    def body(a, n):
        fx.place("top")
        with fx.region("k", **NONE) as r:
            r.bind("s60", n)
            fx.rocdl.mir("S_CMP_EQ_U32", "s60", 0)
            fx.rocdl.mir("S_CBRANCH_SCC1", "out")
            fx.rocdl.mir("S_BRANCH", r.exit("top"))
            r.label("out")
        fx.place("after")
        fx.rocdl.s_waitcnt(vmcnt=0)

    blocks = _blocks(_prepare(monkeypatch, body)[0])
    assert len(blocks) == 3
    # The branch to the label reaches the end of the region: the code goes on at the place behind it.
    assert _br(blocks[1][-1]) == (1, 2, [1])
    assert 0xBF8C0F70 in _text_words(_compile(monkeypatch, body))  # the s_waitcnt behind the region


def test_an_exit_of_one_region_written_in_another_is_refused(monkeypatch):
    def body(a, n):
        with fx.region("k", **NONE) as r:
            leave = r.exit("out")
            fx.rocdl.mir("S_CBRANCH_SCC1", leave)
        with fx.region("j", **NONE):
            fx.rocdl.mir("S_BRANCH", leave)  # line: exit of another region
        fx.place("out")

    with pytest.raises(ValueError, match=r'mir: S_BRANCH: this exit to "out" is an exit of region "k"') as no:
        _prepare(monkeypatch, body)
    assert 'write the exit with the region it leaves, region "j"' in str(no.value)
    assert _raised_at(no) == _line("exit of another region")


def test_a_region_with_an_exit_under_an_if_is_refused(monkeypatch):
    @flyc.kernel
    def kernel(a: fx.Int64, n: fx.Int32):
        if n > 3:
            with fx.region("k", **NONE) as r:
                fx.rocdl.mir("S_BRANCH", r.exit("out"))  # line: exit under if
        fx.place("out")

    with pytest.raises(ValueError, match=r'r\.exit\("out"\): region "k" stands under an if or in a loop') as no:
        _prepare(monkeypatch, kernel=kernel)
    assert "a region with an exit is a statement at the top level of the kernel" in str(no.value)
    assert _raised_at(no) == _line("exit under if")


def test_a_read_behind_another_statement_of_the_place_is_refused(monkeypatch):
    def body(a, n):
        p = fx.place("p")
        fx.rocdl.s_waitcnt(vmcnt=0)
        p.read("s60", fx.Int32)  # line: late read

    with pytest.raises(ValueError, match=r'read\("s60", \.\.\.\) of place "p" stands behind another statement') as no:
        _prepare(monkeypatch, body)
    assert "the reads are the first statements at the place" in str(no.value)
    assert _raised_at(no) == _line("late read")


def test_a_read_behind_the_next_place_is_refused(monkeypatch):
    def body(a, n):
        p = fx.place("p")
        fx.place("q")
        p.read("s60", fx.Int32)  # line: read at q

    with pytest.raises(ValueError, match=r'read\("s60", \.\.\.\) of place "p" stands behind another statement') as no:
        _prepare(monkeypatch, body)
    assert _raised_at(no) == _line("read at q")


def test_a_register_is_read_once_at_a_place(monkeypatch):
    def body(a, n):
        with fx.region("k", **NONE):
            fx.rocdl.mir("S_MOV_B32", "s60", 1)
        p = fx.place("p")
        p.read("s60", fx.Int32)
        p.read("s60", fx.Int32)  # line: read twice

    with pytest.raises(ValueError, match=r'read\("s60", \.\.\.\): s60 is read twice at place "p"') as no:
        _prepare(monkeypatch, body)
    assert "use the value of the first read" in str(no.value)
    assert _raised_at(no) == _line("read twice")


def test_a_read_at_a_place_takes_what_a_read_of_a_region_takes_and_names_the_place(monkeypatch):
    def register(a, n):
        p = fx.place("p")
        p.read("exec", fx.Int32)  # line: read of exec

    with pytest.raises(ValueError, match="'exec' is not a register a value passes through, in place \"p\"") as no:
        _prepare(monkeypatch, register)
    assert _raised_at(no) == _line("read of exec")

    def type_(a, n):
        p = fx.place("p")
        p.read("s60", 32)  # line: read as 32

    with pytest.raises(TypeError, match=r'read\("s60", \.\.\.\) of place "p": the second argument is the type') as no:
        _prepare(monkeypatch, type_)
    assert _raised_at(no) == _line("read as 32")


def test_an_exit_is_for_a_none_region_and_written_inside_it(monkeypatch):
    def other_level(a, n):
        with fx.region("hot", mode="manual") as r:
            r.exit("out")  # line: exit of a manual region

    with pytest.raises(ValueError, match="exit is for a region written on registers") as no:
        _prepare(monkeypatch, other_level)
    assert 'Region "hot" is compiler="assist"' in str(no.value)
    assert _raised_at(no) == _line("exit of a manual region")

    def behind(a, n):
        with fx.region("k", **NONE) as r:
            fx.rocdl.mir("S_MOV_B32", "s60", 1)
        fx.rocdl.mir("S_BRANCH", r.exit("out"))  # line: exit behind the region

    with pytest.raises(ValueError, match='exit is written inside the with block of region "k"') as no:
        _prepare(monkeypatch, behind)
    assert _raised_at(no) == _line("exit behind the region")


@pytest.mark.parametrize("name", ["", "1st", "a b", "@exit0", 5], ids=repr)
def test_an_exit_names_a_place_by_a_label_name(monkeypatch, name):
    def body(a, n):
        with fx.region("k", **NONE) as r:
            fx.rocdl.mir("S_BRANCH", r.exit(name))  # line: bad exit name

    error = ValueError if isinstance(name, str) else TypeError
    with pytest.raises(error, match="exit: an exit names a place, a name that matches ") as no:
        _prepare(monkeypatch, body)
    assert _raised_at(no) == _line("bad exit name")


def test_a_read_in_a_region_with_an_exit_is_refused(monkeypatch):
    def body(a, n):
        with fx.region("k", **NONE) as r:
            r.bind("s60", n)
            fx.rocdl.mir("S_CMP_EQ_U32", "s60", 0)
            fx.rocdl.mir("S_CBRANCH_SCC1", r.exit("out"))
            r.read("s60", fx.Int32)  # line: read with an exit
        fx.place("out")

    with pytest.raises(ValueError, match=r'r\.read\("s60", \.\.\.\): region "k" has an exit') as no:
        _prepare(monkeypatch, body)
    assert 'read the register at the place: p.read("s60", ...)' in str(no.value)
    assert _raised_at(no) == _line("read with an exit")


def test_an_exit_behind_a_read_is_an_instruction_behind_the_read(monkeypatch):
    def body(a, n):
        with fx.region("k", **NONE) as r:
            fx.rocdl.mir("S_MOV_B32", "s60", 1)
            r.read("s60", fx.Int32)
            fx.rocdl.mir("S_BRANCH", r.exit("out"))  # line: exit behind a read
        fx.place("out")

    with pytest.raises(ValueError, match=r'mir: S_BRANCH stands behind r\.read\("s60", \.\.\.\) of region "k"') as no:
        _prepare(monkeypatch, body)
    assert _raised_at(no) == _line("exit behind a read")


# ──────────────────────────────────────────────────────────────
# Refusals where the kernel is complete
# ──────────────────────────────────────────────────────────────


def test_an_exit_that_names_no_place_is_refused_with_the_line_of_the_branch(monkeypatch):
    def body(a, n):
        fx.place("there")
        with fx.region("k", **NONE) as r:
            r.bind("s60", n)
            fx.rocdl.mir("S_CMP_EQ_U32", "s60", 0)
            fx.rocdl.mir("S_CBRANCH_SCC1", r.exit("nowhere"))  # line: exit to nowhere
        fx.place("here")

    with pytest.raises(DSLCompileError, match='region "k" branches to the place "nowhere"') as no:
        _prepare(monkeypatch, body)
    text = _refused(no, "exit to nowhere")
    assert "the kernel has no such place (its places: here, there)" in text


def test_a_statement_behind_a_region_that_never_reaches_its_end_is_refused(monkeypatch):
    def body(a, n):
        top = fx.place("top")
        with fx.region("k", **NONE) as r:
            fx.rocdl.mir("S_BRANCH", r.exit("top"))
        m = n + 1  # line: never reached
        return top, m

    with pytest.raises(DSLCompileError, match="this statement is never reached") as no:
        _prepare(monkeypatch, body)
    text = _refused(no, "never reached")
    assert 'region "k" ends in S_BRANCH and never reaches its end' in text


def test_a_place_with_reads_that_compiled_code_falls_into_is_refused(monkeypatch):
    def body(a, n):
        m = n + 1  # line: in front of the place
        p = fx.place("p")
        x = p.read("s60", fx.Int32)  # line: read fallen into
        return m, x

    with pytest.raises(RegionError, match=r'read\("s60", \.\.\.\) of place "p"') as no:
        _prepare(monkeypatch, body)
    text = _refused(no, "read fallen into")
    assert "compiled code falls into the place" in text
    frames = no.value.diagnostics[1].chain
    assert (frames[0].filename, frames[0].line) == (__file__, _line("in front of the place"))


def test_a_place_with_reads_that_no_region_reaches_is_refused(monkeypatch):
    def body(a, n):
        with fx.region("k", **NONE) as r:
            fx.rocdl.mir("S_BRANCH", r.exit("end"))
        p = fx.place("p")
        p.read("s60", fx.Int32)  # line: read nothing reaches
        fx.place("end")

    with pytest.raises(RegionError, match=r'read\("s60", \.\.\.\) of place "p"') as no:
        _prepare(monkeypatch, body)
    assert "no region reaches the place" in _refused(no, "read nothing reaches")


# ──────────────────────────────────────────────────────────────
# Reviewer's points
# ──────────────────────────────────────────────────────────────


def test_a_value_used_where_its_place_does_not_dominate_is_an_error_with_the_line_of_the_use(monkeypatch):
    def body(a, n):
        with fx.region("front", **NONE) as r:
            r.bind("s60", n)
            fx.rocdl.mir("S_MOV_B32", "s61", 0)
        head = fx.place("head")
        n1 = head.read("s60", fx.Int32)
        with fx.region("test", **NONE) as r:
            r.bind("s60", n1)
            fx.rocdl.mir("S_CMP_EQ_U32", "s60", 0)
            fx.rocdl.mir("S_CBRANCH_SCC1", r.exit("done"))
        body = fx.place("body")
        n2 = body.read("s60", fx.Int32)
        made = n2 + 7  # made at "body"
        with fx.region("body", **NONE) as r:
            r.bind("s60", n2)
            fx.rocdl.mir("S_SUB_U32", "s60", "s60", 1)
            fx.rocdl.mir("S_BRANCH", r.exit("head"))
        fx.place("done")
        return made * 3  # line: used behind done

    with pytest.raises(DSLCompileError) as no:
        _prepare(monkeypatch, body)
    assert "does not dominate" in str(no.value)
    assert any(
        (frame.filename, frame.line) == (__file__, _line("used behind done"))
        for record in no.value.diagnostics
        for frame in record.chain
    )


def test_a_region_that_ends_the_kernel_without_reaching_its_end_gives_a_valid_module(monkeypatch):
    def body(a, n):
        fx.place("top")
        with fx.region("k", **NONE) as r:
            fx.rocdl.mir("S_BRANCH", r.exit("top"))

    blocks = _blocks(_prepare(monkeypatch, body)[0])
    assert blocks[0] == ["cf.br ^1"]
    assert blocks[1] == [f'{_BR} 1 [["S_BRANCH", "@exit0"]] to ^1 exits [^1]']
    # The kernel's return stands in a block nothing reaches.
    assert blocks[2] == ["gpu.return"]


def test_a_region_with_a_read_in_front_of_a_place_stays_the_plain_op(monkeypatch):
    def body(a, n):
        with fx.region("k", **NONE) as r:
            fx.rocdl.mir("S_MOV_B32", "s60", 1)
            r.read("s60", fx.Int32)
        fx.place("p")

    asm, _kernels = _prepare(monkeypatch, body)
    blocks = _blocks(asm)
    assert blocks[0][0] == 'rocdl.fly.mir.raw.region 1 [["S_MOV_B32", "s60", 1]]'
    assert _reads(blocks[0][1:]) == [(1, "s60")] and blocks[0][-1] == "cf.br ^1"
    assert _BR not in asm

    def read_there(a, n):
        with fx.region("k", **NONE) as r:
            fx.rocdl.mir("S_MOV_B32", "s60", 1)
            r.read("s60", fx.Int32)
        p = fx.place("p")
        p.read("s60", fx.Int32)  # line: read behind a read

    with pytest.raises(RegionError, match="compiled code falls into the place") as no:
        _prepare(monkeypatch, read_there)
    _refused(no, "read behind a read")


@pytest.mark.parametrize("read", [False, True], ids=["without a read", "with a read"])
def test_a_place_as_the_last_statement_holds_the_return(monkeypatch, read):
    def body(a, n):
        with fx.region("k", **NONE) as r:
            r.bind("s60", n)
            fx.rocdl.mir("S_ADD_U32", "s60", "s60", 1)
        end = fx.place("end")
        if read:
            end.read("s60", fx.Int32)

    blocks = _blocks(_prepare(monkeypatch, body)[0])
    assert len(blocks) == 2 and _br(blocks[0][-1]) == (1, 1, [])
    assert _reads(blocks[1]) == ([(1, "s60")] if read else []) and blocks[1][-1] == "gpu.return"
    assert len(blocks[1]) == 1 + read


# ──────────────────────────────────────────────────────────────
# Compiled to a code object
# ──────────────────────────────────────────────────────────────

_NOP = 0xBF800000
#: The instruction words of the loop below, as written.
_SUB_S61_S60_S60, _CMP_S60_0, _ADD_S61_S61_S60 = 0x80BD3C3C, 0xBF06803C, 0x803D3C3D
_SUB_S60_S60_1, _ADD_S62_S61_1 = 0x80BC813C, 0x803E813D


def _compile(monkeypatch, body, arch="gfx942", dump=None):
    """Compile, without launching, a kernel whose body is ``body(a, n)``; ``dump`` is where the IR is written."""
    _environment(monkeypatch, arch)
    if dump is not None:
        monkeypatch.setenv("FLYDSL_DUMP_IR", "1")
        monkeypatch.setenv("FLYDSL_DUMP_DIR", str(dump))
    return flyc.compile(_launcher(body), 0, 5, compile_only=True)


def _text_words(compiled) -> list:
    """The instruction words of the one kernel of ``compiled``, without the nops LLVM pads the section with."""
    (blob,) = compiled.binaries().values()
    (shoff,) = struct.unpack_from("<Q", blob, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", blob, 0x3A)
    headers = [struct.unpack_from("<IIQQQQ", blob, shoff + i * shentsize) for i in range(shnum)]
    names = headers[shstrndx][4]
    (text,) = [
        blob[offset : offset + size]
        for name, _type, _flags, _address, offset, size in headers
        if blob[names + name :].split(b"\0", 1)[0] == b".text"
    ]
    words = list(struct.unpack(f"<{len(text) // 4}I", text))
    while words and words[-1] == _NOP:
        words.pop()
    return words


def _counted(a, n, left="s61", kept=()):
    """The loop as places: a test at the top, a body that branches back, and code behind the way out.

    ``left`` is the register read behind the loop; ``kept`` are registers that "front" writes and "head" reads
    beside the two of the loop.
    """
    with fx.region("front", **NONE) as r:
        r.bind("s60", n)
        fx.rocdl.mir("S_SUB_U32", "s61", "s60", "s60")
        for register in kept:
            fx.rocdl.mir("S_SUB_U32", register, "s60", "s60")
    head = fx.place("head")
    n1, a1 = head.read("s60", fx.Int32), head.read("s61", fx.Int32)
    more = [head.read(register, fx.Int32) for register in kept]  # line: read at head
    with fx.region("test", **NONE) as r:
        r.bind("s60", n1)
        r.bind("s61", a1)
        for register, value in zip(kept, more):
            r.bind(register, value)
        fx.rocdl.mir("S_CMP_EQ_U32", "s60", 0)
        fx.rocdl.mir("S_CBRANCH_SCC1", r.exit("done"))
    body = fx.place("body")
    n2, a2 = body.read("s60", fx.Int32), body.read("s61", fx.Int32)
    with fx.region("body", **NONE) as r:
        r.bind("s60", n2)
        r.bind("s61", a2)
        fx.rocdl.mir("S_ADD_U32", "s61", "s61", "s60")
        fx.rocdl.mir("S_SUB_U32", "s60", "s60", 1)
        fx.rocdl.mir("S_BRANCH", r.exit("head"))
    done = fx.place("done")
    a3 = done.read(left, fx.Int32)  # line: read at done
    with fx.region("tail", **NONE) as r:
        r.bind("s61", a3)
        fx.rocdl.mir("S_ADD_U32", "s62", "s61", 1)


def _counted_as_one_region(a, n):
    """The same instructions as one region whose branches name labels."""
    with fx.region("one", **NONE) as r:
        r.bind("s60", n)
        fx.rocdl.mir("S_SUB_U32", "s61", "s60", "s60")
        r.label("head")
        fx.rocdl.mir("S_CMP_EQ_U32", "s60", 0)
        fx.rocdl.mir("S_CBRANCH_SCC1", "done")
        fx.rocdl.mir("S_ADD_U32", "s61", "s61", "s60")
        fx.rocdl.mir("S_SUB_U32", "s60", "s60", 1)
        fx.rocdl.mir("S_BRANCH", "head")
        r.label("done")
        fx.rocdl.mir("S_ADD_U32", "s62", "s61", 1)


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_the_loop_compiles_to_the_instructions_written_as_one_region_gives_them(monkeypatch, arch):
    compiled = _compile(monkeypatch, _counted, arch)
    words = _text_words(compiled)
    written = [_SUB_S61_S60_S60, _CMP_S60_0, _ADD_S61_S61_S60, _SUB_S60_S60_1, _ADD_S62_S61_1]
    assert [word for word in words if word in written] == written
    # The branches go where the labels of one region go, and the compiler puts nothing between the regions.
    assert words == _text_words(_compile(monkeypatch, _counted_as_one_region, arch))
    (report,) = compiled.region_reports().values()
    assert report["status"] == "ok" and report["violations"] == []
    regions = {region["name"]: region for region in report["raw_regions"]}
    assert [regions[name]["instructions"] for name in ("front", "test", "body", "tail")] == [1, 2, 3, 1]
    # The wait for the argument stands in front of the first region; the compiler adds nothing at a place.
    assert [record["kind"] for record in regions["front"]["edge"]] == ["wait"]
    assert all(regions[name]["edge"] == [] for name in ("test", "body", "tail"))


def test_a_register_that_a_region_does_not_leave_at_a_place_is_refused_with_the_line_of_the_read(monkeypatch):
    def body(a, n):
        _counted(a, n, left="s63")

    # Which registers a region leaves is LLVM's to say; the line is the read's, at its place.
    with pytest.raises(RegionError, match="s63") as no:
        _compile(monkeypatch, body)
    _refused(no, "read at done")
    assert 'is the region "test"' in str(no.value)


def test_a_register_that_the_way_back_does_not_leave_is_refused_with_the_line_of_the_read(monkeypatch):
    def body(a, n):
        _counted(a, n, kept=("s62",))

    # "front" leaves s62 at "head"; "body", which branches back to it, does not. The read carries the number of
    # "front", the first region that reaches its place.
    with pytest.raises(RegionError, match="s62") as no:
        _compile(monkeypatch, body)
    _refused(no, "read at head")
    assert 'is the region "front"' in str(no.value)


def _two_ways_out(a, n):
    """The loop with a second way out of its body: "body", the end of "test", and "done", its exit, both read s61."""
    with fx.region("front", **NONE) as r:
        r.bind("s60", n)
        fx.rocdl.mir("S_SUB_U32", "s61", "s60", "s60")
    head = fx.place("head")
    n1, a1 = head.read("s60", fx.Int32), head.read("s61", fx.Int32)
    with fx.region("test", **NONE) as r:  # line: region with two reads behind it
        r.bind("s60", n1)
        r.bind("s61", a1)
        fx.rocdl.mir("S_CMP_EQ_U32", "s60", 0)
        fx.rocdl.mir("S_CBRANCH_SCC1", r.exit("done"))
    body = fx.place("body")
    n2 = body.read("s60", fx.Int32)
    a2 = body.read("s61", fx.Int32)  # line: two ways out, read at body
    with fx.region("body", **NONE) as r:
        r.bind("s60", n2)
        r.bind("s61", a2)
        fx.rocdl.mir("S_ADD_U32", "s61", "s61", "s60")
        fx.rocdl.mir("S_CMP_EQ_U32", "s61", 9)
        fx.rocdl.mir("S_CBRANCH_SCC1", r.exit("away"))
        fx.rocdl.mir("S_SUB_U32", "s60", "s60", 1)
        fx.rocdl.mir("S_BRANCH", r.exit("head"))
    done = fx.place("done")
    a3 = done.read("s61", fx.Int32)  # line: two ways out, read at done
    with fx.region("tail", **NONE) as r:
        r.bind("s61", a3)
        fx.rocdl.mir("S_ADD_U32", "s62", "s61", 1)
        fx.rocdl.mir("S_BRANCH", r.exit("end"))
    away = fx.place("away")
    a4 = away.read("s61", fx.Int32)
    with fx.region("other", **NONE) as r:
        r.bind("s61", a4)
        fx.rocdl.mir("S_ADD_U32", "s62", "s61", 2)
    fx.place("end")


def test_a_refusal_that_may_be_about_one_of_two_reads_names_both_and_takes_the_line_of_none(monkeypatch):
    # LLVM refuses a loop with two ways out at a read; the text has the number the read carries and its register,
    # and two reads have both: the line is the region's that leads to the two, and the text names each read.
    with pytest.raises(RegionError, match="s61") as no:
        _compile(monkeypatch, _two_ways_out)
    message = _refused(no, "region with two reads behind it")
    assert f'place "body" ({__file__}:{_line("two ways out, read at body")})' in message
    assert f'place "done" ({__file__}:{_line("two ways out, read at done")})' in message


def _two_ways_in(a, n):
    """A loop of "first" and "second" that "front" enters at both: it falls into "first" and has an exit to "second"."""
    with fx.region("front", **NONE) as r:
        r.bind("s60", n)
        fx.rocdl.mir("S_SUB_U32", "s61", "s60", "s60")
        fx.rocdl.mir("S_CMP_EQ_U32", "s60", 0)
        fx.rocdl.mir("S_CBRANCH_SCC1", r.exit("second"))
    first = fx.place("first")
    a1 = first.read("s61", fx.Int32)
    with fx.region("first", **NONE) as r:
        r.bind("s61", a1)
        fx.rocdl.mir("S_ADD_U32", "s61", "s61", 1)
    second = fx.place("second")
    n2 = second.read("s60", fx.Int32)  # line: two ways in, read of s60 at second
    a2 = second.read("s61", fx.Int32)
    with fx.region("second", **NONE) as r:
        r.bind("s60", n2)
        r.bind("s61", a2)
        fx.rocdl.mir("S_SUB_U32", "s60", "s60", 1)
        fx.rocdl.mir("S_CMP_EQ_U32", "s60", 0)
        fx.rocdl.mir("S_CBRANCH_SCC0", r.exit("first"))
    done = fx.place("done")
    a3 = done.read("s61", fx.Int32)
    with fx.region("tail", **NONE) as r:
        r.bind("s61", a3)
        fx.rocdl.mir("S_ADD_U32", "s62", "s61", 1)


_TWO_EXIT_BLOCKS_NOTE = (
    "two exit blocks: a loop of regions leaves for two places; the compiler leaves such a loop through a block of "
    "its own (%loop.exit.guard), and a read cannot stand behind it"
)
_TWO_ENTRIES_NOTE = (
    "two entries: a loop of regions is entered at two of them; the compiler enters such a loop through a block of "
    "its own (%irr.guard), and a read cannot stand behind it"
)


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
@pytest.mark.parametrize(
    "body, block, note, texts",
    [(_two_ways_out, "%loop.exit.guard", _TWO_EXIT_BLOCKS_NOTE, 2), (_two_ways_in, "%irr.guard", _TWO_ENTRIES_NOTE, 3)],
    ids=["two exit blocks", "two entries"],
)
def test_a_read_behind_a_block_the_compiler_makes_for_a_loop_gets_the_shape_of_the_loop(
    monkeypatch, arch, body, block, note, texts
):
    with pytest.raises(RegionError) as no:
        _compile(monkeypatch, body, arch)
    # LLVM's text ends in the block of the compiler, by the name its pass gives it; the note says which shape of
    # the loop of regions the block stands for.
    found = no.value.diagnostics
    assert len(found) == texts and all(record.message.endswith(f", the block {block}") for record in found)
    assert all(record.notes.count(note) == 1 for record in found)
    assert str(no.value).count(f"  note: {note}") == texts


def test_a_read_behind_the_block_of_two_entries_keeps_its_line(monkeypatch):
    with pytest.raises(RegionError) as no:
        _compile(monkeypatch, _two_ways_in)
    # The read of s60 at "second" is the only read of s60 with the number of "front": the line is its own.
    (record,) = [record for record in no.value.diagnostics if "the read of s60 " in record.message]
    (frame,) = record.chain
    assert (frame.filename, frame.line) == (__file__, _line("two ways in, read of s60 at second"))
    assert record.notes == ['raw region 1 is the region "front"', _TWO_ENTRIES_NOTE]


def test_the_same_read_at_two_places_stays_two_reads(monkeypatch, tmp_path, capsys):
    _compile(monkeypatch, _counted, dump=tmp_path)
    capsys.readouterr()  # the dump names its files on stdout
    (llvm_ir,) = tmp_path.glob("*/*_llvm_ir.ll")
    reads = [line.split("(")[-1] for line in llvm_ir.read_text().splitlines() if "raw.region.read.i32(" in line]
    reads = [read for read in reads if read.startswith("metadata !")]
    # "body" and "done" both read s61 as region 2 leaves it: one read each, in its own block.
    assert len(reads) == 5 and len(set(reads)) == 4


def _place_kernels() -> dict:
    """The region table of a kernel with three places that read s61; two of them carry the number of region 2."""
    files = ["kernel.py"]
    raw = {"files": files, "region": [0, 20], "items": [], "labels": []}
    places = [
        {"name": "near", "line": [0, 30], "reads": [{"reg": "s61", "line": [0, 31]}], "reached": [2, 5]},
        {"name": "far", "line": [0, 40], "reads": [{"reg": "s61", "line": [0, 41]}], "reached": [2]},
        {"name": "other", "line": [0, 50], "reads": [{"reg": "s61", "line": [0, 51]}], "reached": [3, 5]},
    ]
    exits = [{"place": "far", "branches": [[0, 22]]}, {"place": "near", "branches": [[0, 23]]}]
    again = [{"place": "near", "branches": [[0, 62]]}, {"place": "other", "branches": [[0, 63]]}]
    regions = [
        {"id": 2, "name": "k", "raw": {**raw, "exits": exits}},
        {"id": 3, "name": "j", "raw": {**raw, "region": [0, 45]}},
        {"id": 4, "name": "own", "raw": {**raw, "region": [0, 46], "read": [{"reg": "s70", "line": [0, 47]}]}},
        {"id": 5, "name": "m", "raw": {**raw, "region": [0, 60], "exits": again}},
    ]
    return {"kernel_0": {"regions": regions, "places": {"files": files, "places": places}}}


_NOT_LEFT = "reaches the read of s61 in the block %b over its exit {} and does not leave s61 there"


@pytest.mark.parametrize(
    "text, line, both",
    [
        # The number in front is the one the read carries: the first region that reaches its place. Two reads
        # with the number and the register: the line of the region, and both reads named.
        ("raw region 2: the read of s61 stands in the block %b that is also reached from other code", 20, True),
        ("raw region 3: the read of s61 stands in the block %b that is also reached from other code", 51, False),
        ("raw region 5: the read of s61 does not stand behind the raw region", 60, False),
        # An exit is one of the region named last in front of it; one that leads to neither read says nothing.
        ("raw region 2: the raw region " + _NOT_LEFT.format(0), 41, False),
        ("raw region 2: raw region 5 " + _NOT_LEFT.format(0), 31, False),
        ("raw region 3: raw region 5 " + _NOT_LEFT.format(1), 51, False),
        ("raw region 2: raw region 5 " + _NOT_LEFT.format(1), 20, True),
        # The read of a region itself, and a register no place reads: as without a place.
        ("raw region 4: the value read from s70 is neither written by the raw region nor bound", 47, False),
        ("raw region 2: the read of s99 does not stand behind the raw region", 20, False),
    ],
    ids=[
        "two reads with the number",
        "another number",
        "a region that only reaches the place",
        "its own exit",
        "the exit of another region",
        "the exit of another region, another number",
        "an exit that leads elsewhere",
        "a read of the region",
        "no such read",
    ],
)
def test_a_refusal_of_a_read_at_a_place_gets_the_line_of_that_read(text, line, both):
    record = DiagRecord(f"in function kernel_0 void (i64, i32): fly.mir.raw: {text}")
    region_report.name_refusals([record], _place_kernels())
    assert [(frame.filename, frame.line) for frame in record.chain] == [("kernel.py", line)]
    named = [note for note in record.notes if "which read of s61" in note]
    assert len(named) == both
    assert not both or 'place "near" (kernel.py:31) or the one at place "far" (kernel.py:41)' in named[0]


_ALSO_REACHED = (
    "raw region 3: the read of s61 stands in the block %b that is also reached from code that is no raw region"
)


@pytest.mark.parametrize(
    "block, note",
    [
        ("%loop.exit.guard", _TWO_EXIT_BLOCKS_NOTE),
        ("%irr.guard", _TWO_ENTRIES_NOTE),
        # A second block of a shape has something behind the name: the note names the block as the text does.
        ("%loop.exit.guard1", _TWO_EXIT_BLOCKS_NOTE.replace("(%loop.exit.guard)", "(%loop.exit.guard1)")),
        ("%irr.guard2", _TWO_ENTRIES_NOTE.replace("(%irr.guard)", "(%irr.guard2)")),
        # Any other block is code of the kernel: no note.
        ("%next", None),
        ("%8", None),
        ("%my.loop.exit.guard", None),
    ],
    ids=["two exit blocks", "two entries", "the second of two exit blocks", "the third of two entries"]
    + ["a block of the kernel", "a block without a name", "a name that only ends so"],
)
def test_the_note_of_a_shape_goes_by_the_start_of_the_name_of_the_block(block, note):
    record = DiagRecord(f"in function kernel_0 void (i64, i32): fly.mir.raw: {_ALSO_REACHED}, the block {block}")
    region_report.name_refusals([record], _place_kernels())
    assert [(frame.filename, frame.line) for frame in record.chain] == [("kernel.py", 51)]
    assert record.notes == ['raw region 3 is the region "j"'] + ([note] if note else [])
    # Named once, also when the text is named again.
    region_report.name_refusals([record], _place_kernels())
    assert record.notes == ['raw region 3 is the region "j"'] + ([note] if note else [])


def test_a_text_about_other_code_gets_no_note_of_a_shape():
    record = DiagRecord("in function kernel_0 void (i64): fly.mir: raw region 3 is in the way, the block %irr.guard")
    region_report.name_refusals([record], _place_kernels())
    assert record.notes == ['raw region 3 is the region "j"']


def test_the_two_shapes_have_one_definition_and_the_notes_begin_with_it():
    # The words of tools/asm2raw_split.py for the same two shapes of a kernel it refuses to cut.
    assert (region_report.RAW_TWO_ENTRIES, region_report.RAW_TWO_EXIT_BLOCKS) == ("two entries", "two exit blocks")
    assert _TWO_ENTRIES_NOTE.startswith(region_report.RAW_TWO_ENTRIES + ": ")
    assert _TWO_EXIT_BLOCKS_NOTE.startswith(region_report.RAW_TWO_EXIT_BLOCKS + ": ")
