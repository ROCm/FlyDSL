# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""``fx.region(name, mode="manual", compiler="none")``: a kernel written on registers and emitted as written.

Compile-only, so no device is needed. Requires an LLVM build with the
fly-mir-raw patch (``rocdl.fly.mir.raw``); the tests skip when the ODS binding
is unavailable.
"""

import importlib
import inspect
import json
import os
import re
import struct
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import rocdl as mlir_rocdl
from flydsl._mlir.passmanager import PassManager
from flydsl.compiler import external_llvm, jit_function, region_report
from flydsl.compiler.backends import rocm
from flydsl.compiler.diagnostics import DSLCompileError
from flydsl.experimental import register_allocation as reg

# ``flydsl.expr.region`` the attribute is the context manager; this is its module.
region_mod = importlib.import_module("flydsl.expr.region")

pytestmark = [
    pytest.mark.l1b_target_dialect,
    pytest.mark.rocm_lower,
    pytest.mark.skipif(
        not hasattr(mlir_rocdl, "fly_mir_raw"),
        reason="rocdl.fly.mir.raw op not available (needs the fly-mir-raw LLVM patch)",
    ),
]

NONE = {"mode": "manual", "compiler": "none"}
#: The hardware loads the three work-group ids (s2, s3, s4 behind the two user registers) and the first work-item id.
IDS = {"launch_ids": {"workgroup": "xyz", "workitem": "x"}}
_NOP = 0xBF800000


def _line(mark: str) -> int:
    """The number of the one line of this file that ends in the comment ``# line: <mark>``."""
    lines = Path(__file__).read_text().splitlines()
    (number,) = [n for n, text in enumerate(lines, 1) if f"  # line: {mark}" in text]
    return number


def _count(a, n):
    with fx.region("k", **NONE) as r:
        fx.rocdl.mir("S_MOV_B32", "s5", 0)
        r.label("loop")
        fx.rocdl.mir("S_ADD_U32", "s5", "s5", 1)
        fx.rocdl.mir("S_CMP_LT_U32", "s5", "s4")
        fx.rocdl.mir("S_CBRANCH_SCC1", "loop")
        fx.rocdl.mir("S_ENDPGM", 0)


#: ``_count`` on gfx942: s_mov_b32 s5, 0; s_add_u32 s5, s5, 1; s_cmp_lt_u32 s5, s4; s_cbranch_scc1 -3; s_endpgm.
_COUNT_WORDS = [0xBE850080, 0x80058105, 0xBF0A0405, 0xBF85FFFD, 0xBF810000]


def _end(a=None, n=None):
    """A none region that only ends the kernel, for a test that is about something else."""
    with fx.region("k", **NONE):
        fx.rocdl.mir("S_ENDPGM", 0)


class _Stop(Exception):
    """Raised in place of code generation by :func:`_prepare`."""


def _launcher(body):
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
    for name in ("FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT", "FLYDSL_DUMP_IR"):
        monkeypatch.delenv(name, raising=False)


def _compile(monkeypatch, body, hints=None, arch="gfx942"):
    """Compile, without launching, a kernel whose body is ``body(a, n)``; ``a`` and ``n`` are its arguments."""
    _environment(monkeypatch, arch)
    return (flyc.compile[hints] if hints else flyc.compile)(_launcher(body), 0, 5, compile_only=True)


def _prepare(monkeypatch, body, hints=None, arch="gfx942"):
    """Trace the same kernel and lower its hints, without generating code: ``(module text, region kernels)``."""
    _environment(monkeypatch, arch)
    real = jit_function.MlirCompiler.prepare.__func__
    seen = {}

    def prepare(cls, module, **kwargs):
        asm, config = real(cls, module, **kwargs)
        seen.update(asm=asm, kernels=config.region_kernels, llvm_options=config.llvm_opts)
        raise _Stop

    # Undone on the way out: a test may compile after it has looked at the prepared module.
    with monkeypatch.context() as patch:
        patch.setattr(jit_function.MlirCompiler, "prepare", classmethod(prepare))
        with pytest.raises(_Stop):
            (flyc.compile[hints] if hints else flyc.compile)(_launcher(body), 0, 5, compile_only=True)
    return seen["asm"], seen["kernels"], seen["llvm_options"]


def _section(blob: bytes, name: str) -> bytes:
    """The bytes of one section of an ELF64 code object."""
    (shoff,) = struct.unpack_from("<Q", blob, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", blob, 0x3A)
    headers = [struct.unpack_from("<IIQQQQ", blob, shoff + i * shentsize) for i in range(shnum)]
    names = headers[shstrndx][4]
    for name_offset, _type, _flags, _address, offset, size in headers:
        if blob[names + name_offset :].split(b"\0", 1)[0] == name.encode():
            return blob[offset : offset + size]
    raise KeyError(name)


def _text_words(compiled) -> list:
    """The instruction words of the one kernel of ``compiled``, without the nops LLVM pads the section with."""
    (blob,) = compiled.binaries().values()
    text = _section(blob, ".text")
    words = list(struct.unpack(f"<{len(text) // 4}I", text))
    while words and words[-1] == _NOP:
        words.pop()
    return words


def _descriptor(compiled) -> dict:
    """The three register fields of the kernel descriptor of the one kernel of ``compiled``."""
    (blob,) = compiled.binaries().values()
    rsrc3, rsrc1 = struct.unpack_from("<II", _section(blob, ".rodata"), 44)
    return {
        "granulated_workitem_vgpr_count": rsrc1 & 0x3F,
        "granulated_wavefront_sgpr_count": (rsrc1 >> 6) & 0xF,
        "accum_offset": rsrc3 & 0x3F,
    }


def _raw(compiled) -> dict:
    """What LLVM reports about the none region of the one kernel of ``compiled``."""
    (report,) = compiled.region_reports().values()
    return report["raw"]


def _refused(error, mark: str) -> str:
    """The message of a compile error whose first finding is about the line of this file that holds ``mark``."""
    frame = error.value.diagnostics[0].chain[0]
    assert (frame.filename, frame.line) == (__file__, _line(mark))
    return str(error.value)


# ──────────────────────────────────────────────────────────────
# Writing a none region
# ──────────────────────────────────────────────────────────────


def test_a_none_region_compiles_to_the_written_instructions(monkeypatch):
    compiled = _compile(monkeypatch, _count, IDS)
    (blob,) = compiled.binaries().values()
    assert blob.startswith(b"\x7fELF")
    assert _text_words(compiled) == _COUNT_WORDS
    # The report is the proof that LLVM took the raw path: a label is not an instruction.
    raw = _raw(compiled)
    assert (raw["id"], raw["instructions"], raw["bytes"]) == (1, 5, 20)
    assert raw["launch_registers"] == ["s4"]


def test_the_arguments_are_declared_with_any_type_and_not_used(monkeypatch):
    torch = pytest.importorskip("torch")
    _environment(monkeypatch, "gfx942")

    @flyc.kernel
    def kernel(A: fx.Tensor, P: fx.Pointer, a: fx.Int64, n: fx.Int32):
        _count(a, n)

    @flyc.jit
    def launch(A: fx.Tensor, P: fx.Pointer, a: fx.Int64, n: fx.Int32, stream: fx.Stream = fx.Stream(None)):
        kernel(A, P, a, n).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(64, dtype=torch.int32)
    pointer = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    # What the tracer makes of an argument nobody uses is nothing: the kernel is the region and the return.
    compiled = flyc.compile[IDS](launch, torch.zeros(4, 4), pointer, 0, 5, compile_only=True)
    assert _text_words(compiled) == _COUNT_WORDS


def test_a_cache_hit_is_the_same_code_with_its_report(monkeypatch, tmp_path):
    _environment(monkeypatch, "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "1")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    real = jit_function.MlirCompiler.compile.__func__
    compiles = []

    def counting(cls, *args, **kwargs):
        compiles.append(1)
        return real(cls, *args, **kwargs)

    monkeypatch.setattr(jit_function.MlirCompiler, "compile", classmethod(counting))
    launch = _launcher(_count)
    first = flyc.compile[IDS](launch, 0, 5, compile_only=True)
    launch._mem_cache.clear()  # only the disk cache may answer
    second = flyc.compile[IDS](launch, 0, 5, compile_only=True)
    assert len(compiles) == 1
    assert _text_words(second) == _text_words(first) == _COUNT_WORDS
    assert _raw(second) == _raw(first) and _raw(second)["id"] == 1


def test_a_report_without_the_none_region_fails_the_compile():
    declared = {1: region_report.RegionInfo("k", mode="manual", compiler="none")}
    report = {"kernel": "k_0", "kernel_mode": "auto", "regions": []}
    # What LLVM says about a none region is under "raw": without it the raw path did not run for the kernel.
    for raw in ({}, {"raw": None}, {"raw": {"id": 2}}):
        with pytest.raises(region_report.RegionError, match='region "k" .id 1. was declared compiler="none"') as no:
            region_report.check_complete({**report, **raw}, declared, "auto")
        assert "the region report of k_0 has no such region under 'raw'" in str(no.value)
    region_report.check_complete({**report, "raw": {"id": 1}}, declared, "auto")


def test_the_region_is_one_op_without_markers(monkeypatch):
    asm, kernels, llvm_options = _prepare(monkeypatch, _count, IDS)
    assert (
        'rocdl.fly.mir.raw 1 [["S_MOV_B32", "s5", 0], "loop", ["S_ADD_U32", "s5", "s5", 1], '
        '["S_CMP_LT_U32", "s5", "s4"], ["S_CBRANCH_SCC1", "loop"], ["S_ENDPGM", 0]]' in asm
    )
    assert "fly.region.begin" not in asm and "fly.region.end" not in asm
    # A region report is asked for, and LLVM selects the op only under the machine-op switch.
    (kernel,) = kernels.values()
    (entry,) = kernel["regions"]
    assert (entry["name"], entry["mode"], entry["compiler"], entry["lock"]) == ("k", "manual", "none", False)
    assert llvm_options["amdgpu-fly-machine-op"] is True and llvm_options[rocm.REGION_MODES_LLVM_SWITCH] is True


def test_the_region_entry_says_where_each_item_is_written(monkeypatch):
    _asm, kernels, _options = _prepare(monkeypatch, _count, IDS)
    (kernel,) = kernels.values()
    raw = kernel["regions"][0]["raw"]
    first = inspect.getsourcelines(_count)[1]
    assert raw["files"] == [__file__]
    assert raw["region"] == [0, first + 1]
    # Every entry of the body, the label included, in the order LLVM numbers its items.
    assert raw["items"] == [[0, first + 2 + k] for k in range(6)]
    assert raw["labels"] == [1]


def test_an_instruction_on_registers_is_its_encoding(monkeypatch):
    def body(a, n):
        with fx.region("k", **NONE):
            fx.rocdl.mir("V_ADD_U32_e64", "v2", "v0", "s2")
            fx.rocdl.mir("S_ENDPGM", 0)

    # v0 holds the work-item id x and s2 the work-group id x.
    compiled = _compile(monkeypatch, body, IDS)
    # v_add_u32_e64 v2, v0, s2
    assert _text_words(compiled) == [0xD1340002, 0x00000500, 0xBF810000]
    assert _raw(compiled)["instructions"] == 2


def test_mir_returns_nothing_in_a_none_region(monkeypatch):
    seen = []

    def body(a, n):
        with fx.region("k", **NONE):
            seen.append(fx.rocdl.mir("S_MOV_B32", "s5", 0))
            seen.append(fx.rocdl.mir("S_ENDPGM", 0))

    _prepare(monkeypatch, body)
    assert seen == [None, None]


@pytest.mark.parametrize(
    "keyword",
    [
        {"type": fx.Int32},
        {"out": reg.rocdl.VGPR32[2]},
        {"out": "vcc"},
        {"side_effects": True},
        {"keep": True},
        {"keep": False},
        {"scc": "scc"},
        {"vcc": "vcc"},
        {"m0": "m0"},
        {"alias": ([], [])},
    ],
    ids=lambda keyword: next(iter(keyword)),
)
def test_a_none_region_takes_no_keyword_of_the_value_form(monkeypatch, keyword):
    def body(a, n):
        with fx.region("k", **NONE):
            fx.rocdl.mir("V_ADD_U32_e64", "v2", "v0", "v1", **keyword)

    (name,) = keyword
    with pytest.raises(TypeError, match=f'mir: {name}= is written for V_ADD_U32_e64 in the compiler="none"') as no:
        _prepare(monkeypatch, body)
    assert f"Leave {name}= out" in str(no.value)


@pytest.mark.parametrize("operand", [1.5, None, True, ["v0"], "traced"])
def test_an_operand_that_is_a_value_is_refused_in_a_none_region(monkeypatch, operand):
    def body(a, n):
        with fx.region("k", **NONE):
            fx.rocdl.mir("S_ADD_U32", "s5", "s5", n if operand == "traced" else operand)

    with pytest.raises(TypeError, match="mir: operand 3 of S_ADD_U32 is a ") as no:
        _prepare(monkeypatch, body)
    assert "a register or a label (str) or an immediate (int)" in str(no.value)


def test_an_immediate_is_its_64_bit_pattern(monkeypatch):
    def body(a, n):
        with fx.region("k", **NONE):
            fx.rocdl.mir("S_MOV_B32", "s5", 2**64 - 1)
            fx.rocdl.mir("S_MOV_B32", "s5", -(2**63))
            fx.rocdl.mir("S_MOV_B32", "s5", 2**63)

    asm, _kernels, _options = _prepare(monkeypatch, body)
    assert '["S_MOV_B32", "s5", -1], ["S_MOV_B32", "s5", -9223372036854775808]' in asm
    assert asm.count('["S_MOV_B32", "s5", -9223372036854775808]') == 2

    for wide in (2**64, -(2**63) - 1):

        def too_wide(a, n, wide=wide):
            with fx.region("k", **NONE):
                fx.rocdl.mir("S_MOV_B32", "s5", wide)

        with pytest.raises(ValueError, match="mir: operand 2 of S_MOV_B32 does not fit 64 bits"):
            _prepare(monkeypatch, too_wide)


@pytest.mark.parametrize("level", [None, {"mode": "auto"}, {"mode": "manual"}, {"mode": "manual", "compiler": "check"}])
def test_a_register_name_is_an_operand_only_in_a_none_region(monkeypatch, level):
    def body(a, n):
        if level is None:
            fx.rocdl.mir("V_ADD_U32_e64", n, "v1", type=fx.Int32)
        else:
            with fx.region("r", **level):
                fx.rocdl.mir("V_ADD_U32_e64", n, "v1", type=fx.Int32, out=reg.rocdl.VGPR32[20])

    with pytest.raises(TypeError, match="mir: operand 2 of V_ADD_U32_e64 is the string 'v1'") as no:
        _prepare(monkeypatch, body)
    assert 'fx.region(name, mode="manual", compiler="none")' in str(no.value)


def _branches(a, n):
    with fx.region("k", **NONE) as r:
        fx.rocdl.mir("S_MOV_B32", "s5", 0)
        fx.rocdl.mir("S_BRANCH", "test")  # in front of its label
        r.label("loop")
        fx.rocdl.mir("S_ADD_U32", "s5", "s5", 1)
        r.label("test")
        fx.rocdl.mir("S_CMP_LT_U32", "s5", "s4")
        fx.rocdl.mir("S_CBRANCH_SCC1", "loop")  # behind its label
        fx.rocdl.mir("S_ENDPGM", 0)


def test_a_branch_names_a_label_in_front_of_it_or_behind_it(monkeypatch):
    compiled = _compile(monkeypatch, _branches, IDS)
    # s_branch +1 skips the add; s_cbranch_scc1 -3 goes back to it.
    assert _text_words(compiled) == [0xBE850080, 0xBF820001, 0x80058105, 0xBF0A0405, 0xBF85FFFD, 0xBF810000]
    # A label is a method of the region object and no instruction.
    assert _raw(compiled)["instructions"] == 6
    assert not hasattr(fx.rocdl, "label")


def test_a_branch_to_a_label_the_region_does_not_have_names_its_line(monkeypatch):
    def body(a, n):
        with fx.region("k", **NONE) as r:
            r.label("loop")
            fx.rocdl.mir("S_ADD_U32", "s5", "s5", 1)
            fx.rocdl.mir("S_CBRANCH_SCC1", "lopp")  # line: no such label
            fx.rocdl.mir("S_ENDPGM", 0)

    with pytest.raises(DSLCompileError, match="mir: operand 1 of S_CBRANCH_SCC1 is 'lopp'") as no:
        _prepare(monkeypatch, body)
    text = _refused(no, "no such label")
    assert 'neither a register nor a label of region "k" (its labels: loop)' in text
    assert 'r.label("lopp")' in text


@pytest.mark.parametrize(
    "register", ["v0", "v255", "s[0:1]", "a[0:15]", "ttmp[14:15]", "ttmp3", "vcc", "vcc_lo", "exec_hi", "m0", "scc"]
)
def test_the_register_spellings_are_those_of_the_code_generator(register):
    assert region_mod.is_register(register)


@pytest.mark.parametrize("text", ["loop", "v", "V0", "s[0]", "s[0:1", "v0 ", "x5", "", 5, None])
def test_what_is_not_spelled_as_a_register(text):
    assert not region_mod.is_register(text)


def test_a_label_is_defined_once_and_is_a_name(monkeypatch):
    def body(what):
        def traced(a, n):
            with fx.region("k", **NONE) as r:
                r.label("loop")
                r.label(what)

        return traced

    with pytest.raises(ValueError, match="label: 'loop' is defined twice in region \"k\""):
        _prepare(monkeypatch, body("loop"))
    for name in (5, None, ["loop"]):
        with pytest.raises(TypeError, match="label: a label is a name that matches"):
            _prepare(monkeypatch, body(name))
    for name in ("", "two words", "1st"):
        with pytest.raises(ValueError, match="label: a label is a name that matches"):
            _prepare(monkeypatch, body(name))


def test_a_label_is_for_a_none_region_and_written_inside_it(monkeypatch):
    def other_level(a, n):
        with fx.region("body", mode="manual") as r:
            r.label("loop")

    with pytest.raises(ValueError, match="label is for a none region") as no:
        _prepare(monkeypatch, other_level)
    assert 'compiler="none"' in str(no.value) and 'Region "body" is compiler="assist"' in str(no.value)

    def behind(a, n):
        with fx.region("k", **NONE) as r:
            fx.rocdl.mir("S_ENDPGM", 0)
        r.label("late")

    with pytest.raises(ValueError, match='label is written inside the with block of region "k"'):
        _prepare(monkeypatch, behind)


def test_the_mode_and_the_level_inside(monkeypatch):
    seen = []

    def body(a, n):
        seen.append((region_mod.current_mode(), region_mod.current_compiler()))
        with fx.region("k", **NONE):
            seen.append((region_mod.current_mode(), region_mod.current_compiler()))
            fx.rocdl.mir("S_ENDPGM", 0)
        seen.append((region_mod.current_mode(), region_mod.current_compiler()))

    _prepare(monkeypatch, body)
    assert seen == [("auto", "assist"), ("manual", "none"), ("auto", "assist")]


def test_the_raw_builder_and_the_parked_calls_are_not_exported():
    for name in ("fly_mir_raw", "launch_ids", "asm_inst", "asm_label", "asm_in", "asm_out"):
        assert not hasattr(fx.rocdl, name)


# ──────────────────────────────────────────────────────────────
# What the region holds (a region inside other code: test_region_none_mixed.py)
# ──────────────────────────────────────────────────────────────


def test_a_statement_inside_that_is_no_instruction_is_refused_with_its_line(monkeypatch):
    def body(a, n):
        with fx.region("k", **NONE):
            fx.rocdl.mir("S_MOV_B32", "s5", 0)
            fx.rocdl.s_waitcnt(vmcnt=0)  # line: inside
            fx.rocdl.mir("S_ENDPGM", 0)

    with pytest.raises(DSLCompileError, match="holds machine instructions") as no:
        _prepare(monkeypatch, body)
    text = _refused(no, "inside")
    assert "this statement is none of them (rocdl.s.waitcnt)" in text


def test_arithmetic_inside_is_refused_with_its_line(monkeypatch):
    def body(a, n):
        with fx.region("k", **NONE):
            fx.rocdl.mir("S_MOV_B32", "s5", 0)
            n += 1  # line: arithmetic
            fx.rocdl.mir("S_ENDPGM", 0)

    with pytest.raises(DSLCompileError, match="holds machine instructions") as no:
        _prepare(monkeypatch, body)
    assert "this statement is none of them (" in _refused(no, "arithmetic")


@pytest.mark.parametrize(
    "behind",
    [
        lambda r: fx.rocdl.mir("S_ENDPGM", 0),  # line: an instruction behind the nop
        lambda r: r.label("end"),  # line: a label behind the nop
    ],
    ids=["an instruction", "a label"],
)
def test_a_statement_without_a_line_of_its_own_is_refused_with_the_line_behind_it(monkeypatch, request, behind):
    """The op of a raw builder has the line of the kernel: the error names the line of what is written behind it."""

    def body(a, n):
        with fx.region("k", **NONE) as r:
            fx.rocdl.mir("S_MOV_B32", "s5", 0)
            fx.rocdl.s_nop(3)
            behind(r)
            fx.rocdl.mir("S_ENDPGM", 0)

    with pytest.raises(DSLCompileError, match="holds machine instructions") as no:
        _prepare(monkeypatch, body)
    text = _refused(no, f"{request.node.callspec.id} behind the nop")
    assert "r.read only: the statement in front of this line is none of them (rocdl.s.nop). Write it as" in text
    assert "this statement" not in text


def test_a_statement_without_a_line_of_its_own_in_front_of_a_helper_is_refused_with_the_line_of_the_call(monkeypatch):
    """What is written behind it is in a helper: the lines are the user's, innermost first, up to the region's body."""

    def end():
        fx.rocdl.mir("S_ENDPGM", 0)  # line: an instruction in a helper

    def body(a, n):
        with fx.region("k", **NONE):
            fx.rocdl.mir("S_MOV_B32", "s5", 0)
            fx.rocdl.s_nop(3)
            end()  # line: the call of the helper

    with pytest.raises(DSLCompileError, match="holds machine instructions") as no:
        _prepare(monkeypatch, body)
    text = _refused(no, "an instruction in a helper")
    assert "the statement in front of this line is none of them (rocdl.s.nop)" in text
    lines = [(frame.filename, frame.line) for frame in no.value.diagnostics[0].chain]
    assert lines[:2] == [(__file__, _line(mark)) for mark in ("an instruction in a helper", "the call of the helper")]


def test_two_statements_without_a_line_of_their_own_are_refused_as_one(monkeypatch):
    def body(a, n):
        with fx.region("k", **NONE):
            fx.rocdl.mir("S_MOV_B32", "s5", 0)
            fx.rocdl.s_nop(3)
            fx.rocdl.s_barrier()
            fx.rocdl.mir("S_ENDPGM", 0)  # line: behind two statements

    with pytest.raises(DSLCompileError, match="holds machine instructions") as no:
        _prepare(monkeypatch, body)
    text = _refused(no, "behind two statements")
    assert "the statements in front of this line are none of them (rocdl.s.nop, rocdl.s.barrier)" in text
    assert "Write them as machine instructions" in text
    assert len(no.value.diagnostics) == 1


def test_a_statement_without_a_line_of_its_own_at_the_end_is_refused_with_the_line_of_the_kernel(monkeypatch):
    """Nothing is written behind it: the message and the line stay those of every other statement."""

    def body(a, n):
        with fx.region("k", **NONE):
            fx.rocdl.mir("S_ENDPGM", 0)
            fx.rocdl.s_nop(3)

    with pytest.raises(DSLCompileError, match="holds machine instructions") as no:
        _prepare(monkeypatch, body)
    assert "this statement is none of them (rocdl.s.nop)" in str(no.value)
    frame = no.value.diagnostics[0].chain[0]
    # The line of ``@flyc.kernel``, the first of the function ``_launcher`` makes.
    assert (frame.filename, frame.line) == (__file__, inspect.getsourcelines(_launcher)[1] + 1)


def test_a_none_region_holds_no_region(monkeypatch):
    def body(a, n):
        with fx.region("k", **NONE):
            with fx.region("inner", mode="manual"):
                fx.rocdl.mir("S_ENDPGM", 0)

    with pytest.raises(ValueError, match='region "inner" is inside the compiler="none" region "k"') as no:
        _prepare(monkeypatch, body)
    assert "and no other region" in str(no.value)


def test_keep_hidden_args_would_add_code_to_a_none_kernel(monkeypatch):
    with pytest.raises(ValueError, match="keep_hidden_args adds code in front of the kernel's own"):
        _prepare(monkeypatch, _end, {"keep_hidden_args": True})


# ──────────────────────────────────────────────────────────────
# Compile hints
# ──────────────────────────────────────────────────────────────


def test_the_descriptor_hints_set_the_three_fields_of_the_descriptor(monkeypatch):
    hints = {**IDS, "descriptor_vgprs": 9, "descriptor_agprs": 13, "descriptor_sgprs": 40}
    compiled = _compile(monkeypatch, _count, hints)
    # accum_offset = ceil(9 / 4) - 1; vector registers = ceil((12 + 13) / 8) - 1; scalar = ceil(40 / 8) - 1.
    assert _descriptor(compiled) == {
        "accum_offset": 2,
        "granulated_workitem_vgpr_count": 3,
        "granulated_wavefront_sgpr_count": 4,
    }
    counts = _raw(compiled)["descriptor"]
    assert {key: counts[key] for key in ("vgprs", "agprs", "sgprs")} == {
        "vgprs": {"value": 9, "from": "attribute"},
        "agprs": {"value": 13, "from": "attribute"},
        "sgprs": {"value": 40, "from": "attribute"},
    }
    assert _text_words(compiled) == _COUNT_WORDS


def test_without_a_descriptor_hint_the_counts_come_from_the_code(monkeypatch):
    asm, _kernels, _options = _prepare(monkeypatch, _count, IDS)
    for attr in rocm.RAW_COUNT_ATTRS.values():
        assert attr not in asm
    counts = _raw(_compile(monkeypatch, _count, IDS))["descriptor"]
    assert [counts[key]["from"] for key in ("vgprs", "agprs", "sgprs")] == ["code", "code", "code"]
    # The highest scalar register the code names is s5; the rule from there to the count is LLVM's.
    assert counts["sgprs"]["value"] >= 6 and counts["vgprs"]["value"] == 0


def test_the_hints_are_function_attributes_of_the_kernel(monkeypatch):
    hints = {
        "launch_ids": {"workgroup": "xz", "workitem": "xy", "dispatch_ptr": True, "dispatch_id": True},
        "descriptor_vgprs": 8,
        "descriptor_agprs": 0,
        "descriptor_sgprs": 16,
    }
    asm, _kernels, _options = _prepare(monkeypatch, _end, hints)
    for attribute in (
        '["amdgpu-fly-mir-raw-ids", "xz/xy"]',
        '["amdgpu-fly-mir-raw-inputs", "dispatch-ptr,dispatch-id"]',
        '["amdgpu-fly-mir-raw-vgprs", "8"]',
        '["amdgpu-fly-mir-raw-agprs", "0"]',
        '["amdgpu-fly-mir-raw-sgprs", "16"]',
    ):
        assert attribute in asm


@pytest.mark.parametrize(
    "launch_ids, ids, inputs",
    [
        ({}, "/x", ""),
        ({"workgroup": "xyz"}, "xyz/x", ""),
        ({"workitem": ""}, "/", ""),
        ({"workgroup": "", "workitem": "xyz"}, "/xyz", ""),
        ({"workgroup": "yz", "queue_ptr": True}, "yz/x", "queue-ptr"),
        ({"dispatch_id": True, "queue_ptr": True, "dispatch_ptr": True}, "/x", "dispatch-ptr,queue-ptr,dispatch-id"),
        ({"dispatch_ptr": False}, "/x", ""),
    ],
)
def test_the_ids_and_the_inputs_of_the_launch_ids_hint(monkeypatch, launch_ids, ids, inputs):
    asm, _kernels, _options = _prepare(monkeypatch, _end, {"launch_ids": launch_ids})
    assert f'["amdgpu-fly-mir-raw-ids", "{ids}"]' in asm
    assert f'["amdgpu-fly-mir-raw-inputs", "{inputs}"]' in asm


def test_without_the_launch_ids_hint_the_ids_are_derived_and_the_inputs_are_off(monkeypatch):
    asm, _kernels, _options = _prepare(monkeypatch, _end)
    assert rocm.RAW_IDS_ATTR not in asm
    # Every none kernel says which of the other inputs the hardware loads: none here.
    assert '["amdgpu-fly-mir-raw-inputs", ""]' in asm
    # The one switch for an LLVM that refuses the attribute.
    monkeypatch.setattr(rocm, "EMIT_RAW_INPUTS_ATTR", False)
    asm, _kernels, _options = _prepare(monkeypatch, _end, IDS)
    assert rocm.RAW_INPUTS_ATTR not in asm and '["amdgpu-fly-mir-raw-ids", "xyz/x"]' in asm


def test_the_attributes_reach_the_function_in_the_llvm_ir(monkeypatch, tmp_path, capsys):
    hints = {**IDS, "descriptor_vgprs": 8, "descriptor_agprs": 0, "descriptor_sgprs": 16}
    _environment(monkeypatch, "gfx942")
    monkeypatch.setenv("FLYDSL_DUMP_IR", "1")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path))
    flyc.compile[hints](_launcher(_count), 0, 5, compile_only=True)
    capsys.readouterr()  # the dump names its files on stdout
    (llvm_ir,) = tmp_path.glob("*/*_llvm_ir.ll")
    text = llvm_ir.read_text()
    (attributes,) = [line for line in text.splitlines() if line.startswith("attributes #0 = ")]
    # LLVM prints an attribute whose value is empty as its name alone.
    for attribute in (
        '"amdgpu-fly-mir-raw-ids"="xyz/x"',
        '"amdgpu-fly-mir-raw-inputs" ',
        '"amdgpu-fly-mir-raw-vgprs"="8"',
        '"amdgpu-fly-mir-raw-agprs"="0"',
        '"amdgpu-fly-mir-raw-sgprs"="16"',
    ):
        assert attribute in attributes
    # The function is the call and the return.
    assert "call void @llvm.amdgcn.fly.mir.raw(metadata " in text and text.count("\n  ") == 2


@pytest.mark.parametrize(
    "launch_ids, error, message",
    [
        ({"workgroups": "xyz"}, ValueError, "launch_ids has the keys workgroup, workitem, dispatch_ptr, queue_ptr, "),
        ({"workgroup": "xw"}, ValueError, "launch_ids[\"workgroup\"] is one of '', 'x', 'y', 'z', 'xy', 'xz', 'yz', "),
        ({"workgroup": "yx"}, ValueError, 'launch_ids["workgroup"] is one of'),
        ({"workitem": "y"}, ValueError, "launch_ids[\"workitem\"] is one of '', 'x', 'xy', 'xyz', got 'y'"),
        ({"workitem": "xz"}, ValueError, 'launch_ids["workitem"] is one of'),
        ({"workgroup": ["x", "y"]}, TypeError, 'launch_ids["workgroup"] is a string of axis letters'),
        ({"workitem": 1}, TypeError, 'launch_ids["workitem"] is a string of axis letters'),
        ({"dispatch_ptr": 1}, TypeError, 'launch_ids["dispatch_ptr"] must be True or False, got 1'),
        ({"queue_ptr": "yes"}, TypeError, 'launch_ids["queue_ptr"] must be True or False'),
        ({"dispatch_id": None}, TypeError, 'launch_ids["dispatch_id"] must be True or False'),
        ("xyz/x", TypeError, "launch_ids is a dict with the keys workgroup, workitem, dispatch_ptr, queue_ptr, "),
    ],
)
def test_a_launch_ids_hint_that_is_not_one(monkeypatch, launch_ids, error, message):
    with pytest.raises(error) as no:
        _prepare(monkeypatch, _end, {"launch_ids": launch_ids})
    assert message in str(no.value)
    if "has the keys" in message or "is a dict" in message:
        assert "workgroup, workitem, dispatch_ptr, queue_ptr, dispatch_id" in str(no.value)


@pytest.mark.parametrize("key", ["descriptor_vgprs", "descriptor_agprs", "descriptor_sgprs"])
def test_a_descriptor_hint_is_a_count(monkeypatch, key):
    for value in ("8", 8.0, True, [8]):
        with pytest.raises(TypeError, match=f"{key} is the number of registers the kernel descriptor declares, an int"):
            _prepare(monkeypatch, _end, {key: value})
    with pytest.raises(ValueError, match=f"{key} is the number of registers the kernel descriptor declares, >= 0"):
        _prepare(monkeypatch, _end, {key: -1})
    asm, _kernels, _options = _prepare(monkeypatch, _end, {key: 0})
    assert f'["{rocm.RAW_COUNT_ATTRS[key]}", "0"]' in asm


@pytest.mark.parametrize(
    "hints",
    [{"descriptor_vgprs": 8}, {"descriptor_agprs": 0}, {"descriptor_sgprs": 16}, {"launch_ids": {"workgroup": "x"}}],
    ids=lambda hints: next(iter(hints)),
)
def test_a_hint_of_the_none_level_on_a_compile_without_a_none_kernel_is_an_error(monkeypatch, hints):
    def body(a, n):
        fx.rocdl.s_waitcnt(vmcnt=0)

    (name,) = hints
    with pytest.raises(ValueError, match=f"{name}: for a kernel that is one none region") as no:
        _prepare(monkeypatch, body, hints)
    assert "no kernel of this compile is one" in str(no.value)
    # Nothing was applied on the way.
    asm, _kernels, _options = _prepare(monkeypatch, body)
    assert "amdgpu-fly-mir-raw" not in asm


def test_the_none_level_is_on_two_targets(monkeypatch):
    with pytest.raises(ValueError, match="the none level is on gfx942 and gfx950 in this version") as no:
        _prepare(monkeypatch, _end, arch="gfx1250")
    assert "the target is gfx1250" in str(no.value)
    assert _text_words(_compile(monkeypatch, _count, IDS, arch="gfx950")) == _COUNT_WORDS


# ──────────────────────────────────────────────────────────────
# What a none region refuses on fx.region and the switches
# ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("lock", [True, "literal"])
def test_a_none_region_has_no_lock(lock):
    with pytest.raises(ValueError, match=f'lock={lock!r} on a compiler="none" region') as no:
        fx.region("k", lock=lock, **NONE)
    assert "emitted as written, so there is nothing a lock could keep" in str(no.value)
    fx.region("k", lock=False, **NONE)


@pytest.mark.parametrize("hazards", ["warn", "error", "fix"])
def test_hazards_is_not_for_a_none_region(hazards):
    with pytest.raises(ValueError, match=f'hazards={hazards!r} on a compiler="none" region') as no:
        fx.region("k", hazards=hazards, **NONE)
    assert 'what a compiler="check" region does' in str(no.value)
    assert "what the compiler would have added is listed in the region report" in str(no.value)


def test_the_retired_padding_is_refused_as_on_every_region():
    with pytest.raises(TypeError, match=r"fx\.region\(padding=\.\.\.\) is gone\. Write:\n    hazards=\"fix\""):
        fx.region("k", padding="report", **NONE)


@pytest.mark.parametrize("mode", [None, "auto"])
def test_the_none_level_goes_with_a_written_manual_mode(mode):
    arguments = {} if mode is None else {"mode": mode}
    with pytest.raises(ValueError, match='compiler= goes with a written mode="manual"') as no:
        fx.region("k", compiler="none", **arguments)
    assert str(no.value).endswith(
        f"got mode={mode!r}, compiler='none'. fix: write mode=\"manual\" on the region, or leave compiler= out"
    )


@pytest.mark.parametrize("switch", ["k=auto", "k=manual", "*=auto,k=manual"])
def test_a_switch_that_names_a_none_region_is_an_error(monkeypatch, switch):
    monkeypatch.delenv("FLYDSL_REGION_MODE", raising=False)
    with pytest.raises(ValueError, match='the region_mode hint: region "k" is compiler="none"') as no:
        _prepare(monkeypatch, _count, {**IDS, "region_mode": switch})
    assert 'Take "k=" out of the switch' in str(no.value)
    monkeypatch.setenv("FLYDSL_REGION_MODE", switch)
    with pytest.raises(ValueError, match='FLYDSL_REGION_MODE: region "k" is compiler="none"'):
        _prepare(monkeypatch, _count, IDS)


@pytest.mark.parametrize("switch", ["auto", "manual", "*=auto", "*=manual"])
def test_a_switch_for_the_whole_kernel_leaves_a_none_region_as_it_is(monkeypatch, switch):
    monkeypatch.delenv("FLYDSL_REGION_MODE", raising=False)
    compiled = _compile(monkeypatch, _count, {**IDS, "region_mode": switch})
    assert _text_words(compiled) == _COUNT_WORDS and _raw(compiled)["instructions"] == 5
    monkeypatch.setenv("FLYDSL_REGION_MODE", switch)
    compiled = _compile(monkeypatch, _count, IDS)
    assert _text_words(compiled) == _COUNT_WORDS and _raw(compiled)["instructions"] == 5


# ──────────────────────────────────────────────────────────────
# What LLVM refuses: its text, at the line of the instruction
# ──────────────────────────────────────────────────────────────


def _with(*instruction):
    """A none region whose third entry, behind a label, is ``instruction``: LLVM counts it as item 2."""

    def body(a, n):
        with fx.region("k", **NONE) as r:
            fx.rocdl.mir("S_MOV_B32", "s5", 0)
            r.label("loop")
            fx.rocdl.mir(*instruction)  # line: refused by llvm
            fx.rocdl.mir("S_ENDPGM", 0)

    return body


_REFUSED = {
    "an unknown instruction": (("S_NO_SUCH", "s5"), "unknown machine instruction 'S_NO_SUCH'"),
    "a pseudo": (("COPY", "s5", "s6"), "'COPY' is not an AMDGPU instruction"),
    "an instruction of another target": (
        ("V_MFMA_F32_16X16X32_F16_e64", "a[0:3]", "v[0:7]", "v[8:15]", "a[0:3]", 0, 0, 0),
        "'V_MFMA_F32_16X16X32_F16_e64' is not available on gfx942",
    ),
    "too few operands": (("S_ADD_U32", "s5", "s5"), "'S_ADD_U32' has 3 operand(s) (SReg_32, SReg_32, SReg_32), got 2"),
    "too many operands": (
        ("S_ADD_U32", "s5", "s5", 1, 2),
        "'S_ADD_U32' has 3 operand(s) (SReg_32, SReg_32, SReg_32), got 4",
    ),
    "a scalar register for a vector one": (
        ("V_ADD_U32_e64", "s4", "v0", "v1"),
        "operand 1 of 'V_ADD_U32_e64' takes a register of VGPR_32, got s4",
    ),
    "a register the target does not have": (
        ("V_ADD_U32_e64", "v300", "v0", "v1"),
        "operand 1 of 'V_ADD_U32_e64': there is no register 'v300' on gfx942",
    ),
    "two registers for one": (
        ("S_ADD_U32", "s[4:5]", "s5", 1),
        "operand 1 of 'S_ADD_U32' takes a register of SReg_32, got s[4:5]",
    ),
    "an immediate outside its field": (
        ("S_MOVK_I32", "s5", 70000),
        "operand 2 of 'S_MOVK_I32' is the 16-bit field simm16, got 70000",
    ),
}


@pytest.mark.parametrize("case", list(_REFUSED))
def test_what_llvm_refuses_is_a_region_error_with_its_text_at_the_line_of_the_instruction(monkeypatch, case):
    instruction, text = _REFUSED[case]
    with pytest.raises(region_report.RegionError) as no:
        _compile(monkeypatch, _with(*instruction), IDS)
    message = _refused(no, "refused by llvm")
    # An item counts the label in front of the instruction; the line is the one of the instruction.
    assert f"fly.mir.raw: none region 1: item 2: {text}" in message
    assert "DSL Traceback (most recent operation last):" in message and "fx.rocdl.mir(*instruction)" in message


def _reach(nops):
    def body(a, n):
        with fx.region("k", **NONE) as r:
            r.label("start")
            fx.rocdl.mir("S_BRANCH", "end")  # line: branch out of reach
            for _ in range(nops):
                fx.rocdl.mir("S_NOP", 0)
            r.label("end")
            fx.rocdl.mir("S_ENDPGM", 0)

    return body


def test_a_branch_reaches_as_far_as_its_field_and_no_further(monkeypatch):
    # s_branch with the largest offset its 16-bit field holds.
    assert _text_words(_compile(monkeypatch, _reach(32767)))[0] == 0xBF827FFF
    with pytest.raises(region_report.RegionError) as no:
        _compile(monkeypatch, _reach(32768))
    # A pos counts instructions only: the label in front of the branch is not one.
    message = _refused(no, "branch out of reach")
    assert "none region 1: pos 0 ('S_BRANCH'): the label 'end' is 131076 bytes ahead, out of the reach" in message


def test_a_read_of_v1_at_launch_is_refused_where_the_target_packs_the_work_item_ids(monkeypatch):
    def body(a, n):
        with fx.region("k", **NONE):
            fx.rocdl.mir("V_ADD_U32_e64", "v2", "v0", "v1")  # line: reads v1 at launch
            fx.rocdl.mir("S_ENDPGM", 0)

    # The hint turns on the three work-item ids: gfx942 loads all of them into v0 and no id into v1.
    with pytest.raises(region_report.RegionError) as no:
        _compile(monkeypatch, body, {"launch_ids": {"workitem": "xyz"}})
    message = _refused(no, "reads v1 at launch")
    assert (
        "none region 1: pos 0 ('V_ADD_U32_e64'): reads v1 at launch: this target packs the work-item ids into v0 "
        "and loads no id into v1" in message
    )


def _reads_an_id(a, n):
    with fx.region("k", **NONE) as r:
        fx.rocdl.mir("S_MOV_B32", "s5", 0)
        r.label("loop")
        fx.rocdl.mir("S_ADD_U32", "s5", "s5", 1)
        fx.rocdl.mir("S_CMP_LT_U32", "s5", "s4")  # line: reads the id z
        fx.rocdl.mir("S_CBRANCH_SCC1", "loop")
        fx.rocdl.mir("S_ENDPGM", 0)


@pytest.mark.parametrize(
    "hints", [None, {"launch_ids": {"workgroup": "xy", "workitem": "x"}}], ids=["no hint", "the axis is off"]
)
def test_a_read_of_a_register_the_hardware_does_not_load_names_its_line_and_the_hint(monkeypatch, hints):
    # LLVM reports this one while it generates code and goes on: the pass succeeds with an error diagnostic,
    # which the binding does not hand to a run that succeeded.
    with pytest.raises(region_report.RegionError) as no:
        _compile(monkeypatch, _reads_an_id, hints)
    message = _refused(no, "reads the id z")
    assert "none region 1: pos 2 ('S_CMP_LT_U32'): reads s4 at launch: the hardware loads" in message
    assert "note: compile hint launch_ids: what the hardware loads into registers at launch" in message
    assert _raw(_compile(monkeypatch, _reads_an_id, IDS))["launch_registers"] == ["s4"]


@pytest.mark.parametrize("register", ["v1", "v2"])
def test_a_read_of_a_register_no_input_loads_gets_no_hint(register):
    # gfx942 and gfx950 pack the work-item ids into v0: no launch_ids value makes a read of v1 or v2 pass.
    hint = rocm.RocmBackend(rocm.RocmBackend.make_target("gfx942")).region_refusal_hint
    why = f"this target packs the work-item ids into v0 and loads no id into {register}"
    assert hint(f"fly.mir.raw: raw region 1: pos 0 ('V_ADD_U32_e32'): reads {register} at launch: {why}") is None
    # On a target that loads each id into a register of its own an input loads it: that text keeps the hint.
    why = f"the hardware loads it only with the work-item id {'y' if register == 'v1' else 'z'} enabled"
    loaded = hint(f"fly.mir.raw: raw region 1: pos 0 ('V_ADD_U32_e32'): reads {register} at launch: {why}")
    assert loaded.startswith("compile hint launch_ids: ")


def _uses(*instruction):
    def body(a, n):
        with fx.region("k", **NONE):
            fx.rocdl.mir("S_MOV_B32", "s5", 0)
            fx.rocdl.mir(*instruction)  # line: beyond the declared count
            fx.rocdl.mir("S_ENDPGM", 0)

    return body


@pytest.mark.parametrize(
    "hint, count, instruction, text",
    [
        ("descriptor_vgprs", 4, ("V_MOV_B32_e32", "v4", "v0"), 'uses v4: "amdgpu-fly-mir-raw-vgprs"="4" with'),
        (
            "descriptor_agprs",
            3,
            ("V_ACCVGPR_WRITE_B32_e64", "a3", "v0"),
            'uses a3: "amdgpu-fly-mir-raw-agprs"="3" declares a0 to a2',
        ),
        (
            "descriptor_sgprs",
            20,
            ("S_MOV_B32", "s20", 0),
            'uses s20: "amdgpu-fly-mir-raw-sgprs"="20" declares s0 to s19',
        ),
    ],
    ids=["vgprs", "agprs", "sgprs"],
)
def test_a_descriptor_hint_below_the_use_names_the_register_the_hint_and_the_line(
    monkeypatch, hint, count, instruction, text
):
    with pytest.raises(region_report.RegionError) as no:
        _compile(monkeypatch, _uses(*instruction), {hint: count})
    message = _refused(no, "beyond the declared count")
    assert f"none region 1: pos 1 ('{instruction[0]}'): {text}" in message
    assert f"note: compile hint {hint}: the registers the kernel descriptor declares" in message
    # One more, and the descriptor declares the register.
    declared = _raw(_compile(monkeypatch, _uses(*instruction), {hint: count + 1}))["descriptor"]
    assert declared[hint.split("_")[1]]["from"] == "attribute"


def test_a_refusal_that_names_no_instruction_is_at_the_with_statement(monkeypatch):
    def body(a, n):
        with fx.region("k", **NONE):  # line: the region itself
            fx.rocdl.mir("V_MOV_B32_e32", "v1", "v0")
            fx.rocdl.mir("S_ENDPGM", 0)

    with pytest.raises(region_report.RegionError) as no:
        _compile(monkeypatch, body, {"descriptor_vgprs": 0})
    message = _refused(no, "the region itself")
    assert 'none region 1: "amdgpu-fly-mir-raw-vgprs"="0": expected the number of vector registers' in message
    assert "note: compile hint descriptor_vgprs: the registers the kernel descriptor declares" in message


def test_the_kernel_of_a_refusal_is_the_function_llvm_names(monkeypatch):
    _environment(monkeypatch, "gfx942")

    @flyc.kernel
    def first(a: fx.Int64, n: fx.Int32):
        _end()

    @flyc.kernel
    def second(a: fx.Int64, n: fx.Int32):
        with fx.region("k", **NONE):
            fx.rocdl.mir("S_NO_SUCH", "s5")  # line: in the second kernel
            fx.rocdl.mir("S_ENDPGM", 0)

    @flyc.jit
    def launch(a: fx.Int64, n: fx.Int32, stream: fx.Stream = fx.Stream(None)):
        first(a, n).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)
        second(a, n).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    # Both kernels have a region 1: the function in LLVM's text says which one is meant.
    with pytest.raises(region_report.RegionError) as no:
        flyc.compile(launch, 0, 5, compile_only=True)
    message = _refused(no, "in the second kernel")
    assert "in function second_" in message and "none region 1: item 0: unknown machine instruction" in message


def test_a_refused_kernel_leaves_no_object(monkeypatch, tmp_path):
    _environment(monkeypatch, "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "1")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    launch = _launcher(_reads_an_id)
    messages = []
    for _ in range(2):
        with pytest.raises(region_report.RegionError) as no:
            flyc.compile(launch, 0, 5, compile_only=True)
        messages.append(str(no.value))
        # Nothing is kept in memory or on disk, so the next compile compiles again and fails the same way.
        assert not launch._mem_cache and not list(tmp_path.rglob("*.pkl"))
    assert messages[0] == messages[1] and "reads s4 at launch" in messages[0]


# ──────────────────────────────────────────────────────────────
# The error diagnostics of a compile with region-mode code
# ──────────────────────────────────────────────────────────────


def _ordinary(a, n):
    """A kernel without a region, manual-mode code or a machine instruction."""
    return n + 1


def _region_config():
    """The configuration of a compile the backend passed a region-modes switch to."""
    return jit_function.PipelineConfig([], None, None, None, False, required_llvm_opts=("amdgpu-fly-region-modes",))


class _Reports:
    """A pass run that reports an error on the context and returns, as a code generator that goes on does."""

    def __init__(self, text=None, raises=None):
        self.text, self.raises = text, raises

    def run(self, operation):
        if self.text:
            ir.Location.unknown(operation.context).emit_error(self.text)
        if self.raises:
            raise self.raises


def test_the_region_code_of_a_compile_is_what_the_backend_passed_a_switch_for(monkeypatch):
    def required(body, hints=None):
        seen = {}
        real = jit_function._pipeline_fragments_for_mode

        def spy(backend, **kwargs):
            seen["config"] = real(backend, **kwargs)
            return seen["config"]

        with monkeypatch.context() as patch:
            patch.setattr(jit_function, "_pipeline_fragments_for_mode", spy)
            _prepare(monkeypatch, body, hints)
        return seen["config"]

    def manual_region(a, n):
        with fx.region("wait", mode="manual"):
            fx.rocdl.s_waitcnt(vmcnt=0)

    def machine_instruction(a, n):
        fx.rocdl.mir("V_ADD_U32_e64", n, n, type=fx.Int32)

    # One decision, the backend's: the switches it passes for the compile.
    for body, hints in ((_count, IDS), (manual_region, None), (machine_instruction, None), (_ordinary, "manual")):
        config = required(body, {"region_mode": hints} if isinstance(hints, str) else hints)
        assert config.required_llvm_opts and config.region_code
    config = required(_ordinary)
    assert config.required_llvm_opts == () and not config.region_code


@pytest.mark.parametrize("before", [False, True])
def test_an_error_diagnostic_fails_a_run_of_region_code_that_returned(before):
    with jit_function._create_mlir_context() as ctx:
        module = ir.Module.parse("module {}", context=ctx)
        ctx.emit_error_diagnostics = before
        with pytest.raises(DSLCompileError) as failed:
            jit_function._run_pass_manager(_Reports("reported, and the run went on"), module, _region_config())
        assert type(failed.value) is DSLCompileError and str(failed.value) == "reported, and the run went on"
        # The context hands its errors to the handlers for the run only, also of a run that fails.
        assert ctx.emit_error_diagnostics is before
        with pytest.raises(DSLCompileError, match="reported first") as failed:
            run = _Reports("reported first", raises=RuntimeError("then the run failed"))
            jit_function._run_pass_manager(run, module, _region_config())
        assert isinstance(failed.value.__cause__, RuntimeError) and ctx.emit_error_diagnostics is before
        assert jit_function._run_pass_manager(_Reports(), module, _region_config()) is None
        assert ctx.emit_error_diagnostics is before


def test_a_run_without_region_code_is_the_run_it_was(monkeypatch):
    called = []
    monkeypatch.setattr(jit_function, "_run_region_pass_manager", lambda *args: called.append(args))
    with jit_function._create_mlir_context() as ctx:
        module = ir.Module.parse("module {}", context=ctx)
        ordinary = jit_function.PipelineConfig([], None, None, None, False)
        # What its handlers collect is used when the run fails, and only then: as before.
        for config in ((), (None,), (ordinary,)):
            assert jit_function._run_pass_manager(_Reports("reported, and the run went on"), module, *config) is None
            with pytest.raises(DSLCompileError, match="reported first"):
                run = _Reports("reported first", raises=RuntimeError("then the run failed"))
                jit_function._run_pass_manager(run, module, *config)
        assert not called and ctx.emit_error_diagnostics is False


class _RunsThenReports:
    """``PassManager`` whose every run succeeds and then reports an error diagnostic on the context."""

    def __init__(self, manager):
        self._manager = manager

    @classmethod
    def parse(cls, *args, **kwargs):
        return cls(PassManager.parse(*args, **kwargs))

    def __getattr__(self, name):
        return getattr(self._manager, name)

    def run(self, operation):
        self._manager.run(operation)
        ir.Location.unknown(operation.context).emit_error("reported behind a run that succeeded")


def test_an_error_diagnostic_of_a_run_that_succeeded_leaves_no_object(monkeypatch, tmp_path):
    _environment(monkeypatch, "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "1")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(jit_function, "PassManager", _RunsThenReports)
    launch = _launcher(_count)
    for _ in range(2):
        # The run returned normally: the error is made from the diagnostic alone.
        with pytest.raises(DSLCompileError, match="reported behind a run that succeeded") as failed:
            flyc.compile[IDS](launch, 0, 5, compile_only=True)
        assert type(failed.value) is DSLCompileError
        assert not launch._mem_cache and not list(tmp_path.rglob("*.pkl"))
    # A compile without region-mode code does with the diagnostic what it always did: nothing.
    ordinary = _launcher(_ordinary)
    assert flyc.compile(ordinary, 0, 5, compile_only=True).binaries()
    assert ordinary._mem_cache and list(tmp_path.rglob("*.pkl"))


def test_only_a_compile_with_region_code_touches_the_error_switch_of_the_context(monkeypatch):
    real = inspect.getattr_static(ir.Context, "emit_error_diagnostics")
    writes = []

    def write(context, value):
        writes.append(value)
        real.__set__(context, value)

    spy = property(lambda context: real.__get__(context, type(context)), write)
    monkeypatch.setattr(ir.Context, "emit_error_diagnostics", spy)

    def switched(body, hints=None):
        del writes[:]
        try:
            _compile(monkeypatch, body, hints)
        except region_report.RegionError:
            pass
        return list(writes)

    # Around every pass run of the compile, and back to what it was, also when the compile fails.
    for body, hints in ((_count, IDS), (_reads_an_id, None)):
        seen = switched(body, hints)
        assert seen and seen == [True, False] * (len(seen) // 2)
    # A compile without region-mode code behind one that failed: the switch is never written.
    assert switched(_ordinary) == []


def test_a_pass_failure_of_region_code_shows_its_diagnostics_as_before():
    def failure(config):
        with ir.Context(), ir.Location.unknown():
            module = ir.Module.parse("func.func @f(%a: i32, %b: i64) { return }")
            block = module.body.operations[0].regions[0].blocks[0]
            with ir.InsertionPoint.at_block_begin(block):
                # An add of an i32 and an i64, written on the first line of this file.
                ir.Operation.create(
                    "arith.addi",
                    results=[ir.IntegerType.get_signless(32)],
                    operands=list(block.arguments),
                    loc=ir.Location.file(__file__, 1, 1),
                )
            with pytest.raises(DSLCompileError) as raised:
                jit_function._run_pipeline(module, ["symbol-dce"], verifier=True, print_after_all=False, config=config)
            return raised.value

    # The verifier fails the run: the error of a compile with region-mode code is the one of any other compile,
    # which gets its diagnostics from the exception of the run and not from a handler.
    ordinary, region = failure(None), failure(_region_config())
    assert type(region) is type(ordinary) is DSLCompileError
    assert str(region) == str(ordinary)
    assert "'arith.addi' op" in str(region) and "DSL Traceback (most recent operation last):" in str(region)
    assert f'File "{__file__}", line 1' in str(region)
    assert region.diagnostics[0].chain == ordinary.diagnostics[0].chain != []


def test_a_clean_compile_prints_what_it_printed_before(monkeypatch, capfd):
    for body, hints in ((_count, IDS), (_ordinary, None)):
        capfd.readouterr()
        _compile(monkeypatch, body, hints)
        out, err = capfd.readouterr()
        # LLVM's warning about the target triple is no error: it goes where it went, the standard error stream.
        assert out == "" and "error" not in err.replace("will become an error", "")
        assert all("codegen with no subarch in the target triple is deprecated" in line for line in err.splitlines())


# ──────────────────────────────────────────────────────────────
# The report of a none kernel
# ──────────────────────────────────────────────────────────────


def _planted(a, n):
    """A load whose result is read without a wait, and a compare whose mask the next instruction reads."""
    with fx.region("k", **NONE):
        for register in ("s8", "s9", "s10", "s11", "s12"):
            fx.rocdl.mir("S_MOV_B32", register, 0)
        fx.rocdl.mir("V_MOV_B32_e32", "v1", "v0")
        fx.rocdl.mir("BUFFER_LOAD_DWORD_OFFSET", "v1", "s[8:11]", "s12", 0, 0, 0)
        fx.rocdl.mir("V_ADD_U32_e64", "v2", "v1", "v1")  # line: needs a wait
        fx.rocdl.mir("V_CMP_GT_U32_e64", "vcc", "v0", "v1")
        fx.rocdl.mir("V_CNDMASK_B32_e64", "v2", "v0", "v1", "vcc")  # line: needs a nop
        fx.rocdl.mir("S_ENDPGM", 0)


def test_the_report_of_a_none_kernel_has_the_front_ends_words(monkeypatch, tmp_path):
    _environment(monkeypatch, "gfx942")
    monkeypatch.setenv("FLYDSL_REGION_REPORT", str(tmp_path))
    compiled = flyc.compile[{**IDS, "descriptor_sgprs": 16}](_launcher(_count), 0, 5, compile_only=True)
    (report,) = compiled.region_reports().values()
    (kept,) = tmp_path.glob("*.regions.json")
    assert json.loads(kept.read_text()) == report
    # LLVM has no region for it and no word for its level: the front end writes both.
    raw = report["raw"]
    assert report["regions"] == [] and report["kernel_mode"] == "auto"
    assert (raw["id"], raw["name"], raw["mode"], raw["compiler"]) == (1, "k", "manual", "none")
    assert (raw["instructions"], raw["bytes"]) == (5, 20)
    assert raw["launch_registers"] == ["s4"] and raw["undefined_reads"] == []
    assert raw["written"] == ["s5", "scc"]
    assert (raw["highest_vgpr"], raw["highest_agpr"], raw["highest_sgpr"]) == (-1, -1, 5)
    assert raw["descriptor"]["sgprs"] == {"value": 16, "from": "attribute"}
    assert raw["descriptor"]["vgprs"]["from"] == raw["descriptor"]["agprs"]["from"] == "code"
    assert raw["occupancy"] == report["occupancy"]["waves_per_simd"]
    assert (raw["finding_count"], raw["finding_counts"], raw["findings"]) == (0, {}, [])

    text = region_report.format_report(report)
    assert re.search(
        r'region "k" \(test_region_none\.py:\d+\): none, 5 instructions, 20 bytes, emitted as written\n', text
    )
    assert "  launch registers: s4\n  undefined reads: none\n  registers written: s5 scc\n" in text
    assert "  highest register: VGPR -, AGPR -, SGPR 5\n" in text
    assert "16 SGPRs (from the hint)\n" in text and "VGPRs (from the code), 0 AGPRs (from the code)" in text
    assert f"  occupancy: {raw['occupancy']} waves per SIMD\n" in text
    assert "  findings, what the compiler would have added and did not: 0\n" in text
    # Such a kernel has no table of regions.
    assert "status" not in text


def test_what_the_compiler_would_have_added_is_counted_and_not_inserted(monkeypatch):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        compiled = _compile(monkeypatch, _planted, IDS)
    (report,) = compiled.region_reports().values()
    raw = report["raw"]
    assert raw["finding_counts"] == {"wait": 1, "nop": 1} and raw["finding_count"] == 2
    wait, nop = raw["findings"]
    assert (wait["kind"], wait["pos"], wait["would_add"]) == ("wait", 7, "s_waitcnt vmcnt(0)")
    assert (nop["kind"], nop["pos"], nop["would_add"], nop["hazard"]) == ("nop", 9, "s_nop 1", "VALU")
    assert wait["src"] == f"{__file__}:{_line('needs a wait')}" and nop["src"] == f"{__file__}:{_line('needs a nop')}"
    # Nothing was inserted: the code is the 11 instructions written, without a wait or a nop.
    words = _text_words(compiled)
    assert raw["instructions"] == 11 and raw["bytes"] == 4 * len(words) == 60
    assert not [word for word in words if word >> 16 in (0xBF8C, 0xBF80)]

    text = region_report.format_report(report)
    assert "  findings, what the compiler would have added and did not: 2 (wait 1, nop 1)\n" in text
    assert "v_cndmask_b32" not in text
    listed = region_report.format_report(report, listing=True)
    assert f"    pos 7: v_add_u32_e64 v2, v1, v1 ({wait['src']}): would add 's_waitcnt vmcnt(0)' [wait, " in listed
    assert f"    pos 9: v_cndmask_b32_e64 v2, v0, v1, vcc ({nop['src']}): would add 's_nop 1' [nop, VALU, " in listed


def test_a_read_of_a_register_nothing_wrote_is_in_the_report(monkeypatch):
    def body(a, n):
        with fx.region("k", **NONE):
            fx.rocdl.mir("V_ADD_U32_e64", "v2", "v9", "v9")
            fx.rocdl.mir("S_ADD_U32", "s5", "s30", 1)
            fx.rocdl.mir("S_ENDPGM", 0)

    (report,) = _compile(monkeypatch, body).region_reports().values()
    assert report["raw"]["undefined_reads"] == ["s30", "v9"]
    assert "  undefined reads: s30 v9\n" in region_report.format_report(report)


def test_a_written_wait_at_the_maximum_of_a_counter_waits_for_no_event_of_that_counter(monkeypatch):
    def body(a, n):
        with fx.region("k", **NONE):
            fx.rocdl.mir("V_MOV_B32_e32", "v1", 0)
            # 17 reads of the LDS: 16 of them are younger than the first, more than lgkmcnt counts.
            for k in range(17):
                fx.rocdl.mir("DS_READ_B32_gfx9", f"v{2 + k}", "v1", 4 * k, 0)
            fx.rocdl.mir("S_WAITCNT", 0x0F70)  # s_waitcnt vmcnt(0), with lgkmcnt at its maximum, 15
            fx.rocdl.mir("V_ADD_U32_e64", "v20", "v2", "v2")  # line: reads the first read
            fx.rocdl.mir("S_ENDPGM", 0)

    raw = _raw(_compile(monkeypatch, body))
    (wait,) = raw["findings"]
    assert (wait["kind"], wait["pos"], wait["would_add"]) == ("wait", 19, "s_waitcnt lgkmcnt(14)")
    assert wait["src"] == f"{__file__}:{_line('reads the first read')}"
    # Nothing was inserted: the code is the 21 instructions written.
    assert raw["instructions"] == 21


def test_a_cache_hit_has_the_report_with_its_counts_and_gives_no_warning(monkeypatch, tmp_path):
    _environment(monkeypatch, "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "1")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    real = jit_function.MlirCompiler.compile.__func__
    compiles = []

    def counting(cls, *args, **kwargs):
        compiles.append(1)
        return real(cls, *args, **kwargs)

    monkeypatch.setattr(jit_function.MlirCompiler, "compile", classmethod(counting))
    launch = _launcher(_planted)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        first = flyc.compile[IDS](launch, 0, 5, compile_only=True)
        in_memory = flyc.compile[IDS](launch, 0, 5, compile_only=True)
        launch._mem_cache.clear()  # only the disk cache may answer
        on_disk = flyc.compile[IDS](launch, 0, 5, compile_only=True)
    assert len(compiles) == 1
    for hit in (in_memory, on_disk):
        assert hit.binaries() == first.binaries()
        assert _raw(hit) == _raw(first) and _raw(hit)["finding_counts"] == {"wait": 1, "nop": 1}


_SECOND_PROCESS = """
import hashlib
import json

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler import jit_function


@flyc.kernel
def kernel(a: fx.Int64, n: fx.Int32):
    with fx.region("k", mode="manual", compiler="none"):
        fx.rocdl.mir("V_MOV_B32_e32", "v1", "v0")
        fx.rocdl.mir("V_CMP_GT_U32_e64", "vcc", "v0", "v1")
        fx.rocdl.mir("V_CNDMASK_B32_e64", "v2", "v0", "v1", "vcc")
        fx.rocdl.mir("S_ENDPGM", 0)


@flyc.jit
def launch(a: fx.Int64, n: fx.Int32, stream: fx.Stream = fx.Stream(None)):
    kernel(a, n).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)


real = jit_function.MlirCompiler.compile.__func__
compiles = []


def counting(cls, *args, **kwargs):
    compiles.append(1)
    return real(cls, *args, **kwargs)


jit_function.MlirCompiler.compile = classmethod(counting)
compiled = flyc.compile(launch, 0, 5, compile_only=True)
(blob,) = compiled.binaries().values()
(report,) = compiled.region_reports().values()
print(json.dumps({"compiles": len(compiles), "object": hashlib.sha256(blob).hexdigest(), "raw": report["raw"]}))
"""


def test_a_second_process_on_the_same_cache_has_the_object_and_the_report(tmp_path):
    script = tmp_path / "none_kernel.py"
    script.write_text(_SECOND_PROCESS)
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(path for path in sys.path if path),
        "FLYDSL_GPU_ARCH": "gfx942",
        "FLYDSL_RUNTIME_ENABLE_CACHE": "1",
        "FLYDSL_RUNTIME_CACHE_DIR": str(tmp_path / "cache"),
    }
    for name in ("FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT", "FLYDSL_DUMP_IR", "FLYDSL_REGION_MODE"):
        environment.pop(name, None)

    def run():
        done = subprocess.run(
            [sys.executable, str(script)], env=environment, capture_output=True, text=True, timeout=300, check=True
        )
        return json.loads(done.stdout.splitlines()[-1])

    first, second = run(), run()
    assert (first["compiles"], second["compiles"]) == (1, 0)
    assert second["object"] == first["object"]
    assert second["raw"] == first["raw"]
    assert second["raw"]["finding_counts"] == {"nop": 1} and second["raw"]["compiler"] == "none"


# ──────────────────────────────────────────────────────────────
# The same through the external tool (FLYDSL_COMPILE_LLVM_DIR)
# ──────────────────────────────────────────────────────────────


def _llvm_of_the_build():
    """The install prefix of the LLVM this build of the bindings was made with, if its ``mlir-opt`` is there."""
    for directory in Path(flyc.__file__).resolve().parents:
        cache = directory / "CMakeCache.txt"
        if cache.is_file():
            found = re.search(r"^MLIR_DIR:[A-Z]*=(.+)/lib/cmake/mlir$", cache.read_text(), re.MULTILINE)
            if found and (Path(found.group(1)) / "bin" / "mlir-opt").is_file():
                return found.group(1)
            return None
    return None


@pytest.fixture
def external(monkeypatch):
    """Generate code with the external tool; the value is the list of its runs."""
    prefix = _llvm_of_the_build()
    if not prefix:
        pytest.skip("the mlir-opt of the LLVM this build was made with is not there")
    monkeypatch.setenv("FLYDSL_COMPILE_LLVM_DIR", prefix)
    real, runs = external_llvm.run_external_binary_codegen, []

    def counting(module, fragment, **kwargs):
        runs.append(fragment)
        return real(module, fragment, **kwargs)

    monkeypatch.setattr(external_llvm, "run_external_binary_codegen", counting)
    return runs


def test_the_external_tool_emits_a_none_kernel_as_written(monkeypatch, external):
    compiled = _compile(monkeypatch, _count, IDS)
    assert len(external) == 1 and _text_words(compiled) == _COUNT_WORDS
    assert (_raw(compiled)["instructions"], _raw(compiled)["launch_registers"]) == (5, ["s4"])


_EXTERNAL = {
    "an unknown instruction": (
        _with("S_NO_SUCH", "s5"),
        IDS,
        "refused by llvm",
        "none region 1: item 2: unknown machine instruction 'S_NO_SUCH'",
    ),
    "a branch out of reach": (
        _reach(32768),
        None,
        "branch out of reach",
        "none region 1: pos 0 ('S_BRANCH'): the label 'end' is 131076 bytes ahead, out of the reach",
    ),
    "a register the hardware does not load": (
        _reads_an_id,
        None,
        "reads the id z",
        "none region 1: pos 2 ('S_CMP_LT_U32'): reads s4 at launch: the hardware loads",
    ),
    "a register beyond the declared count": (
        _uses("S_MOV_B32", "s20", 0),
        {"descriptor_sgprs": 20},
        "beyond the declared count",
        'none region 1: pos 1 (\'S_MOV_B32\'): uses s20: "amdgpu-fly-mir-raw-sgprs"="20" declares s0 to s19',
    ),
}


@pytest.mark.parametrize("case", list(_EXTERNAL))
def test_the_external_tool_refuses_what_the_compile_in_process_refuses(monkeypatch, tmp_path, request, case):
    body, hints, mark, text = _EXTERNAL[case]
    _environment(monkeypatch, "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "1")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    launch = _launcher(body)

    def refused():
        with pytest.raises(region_report.RegionError) as no:
            (flyc.compile[hints] if hints else flyc.compile)(launch, 0, 5, compile_only=True)
        assert text in _refused(no, mark)
        assert not launch._mem_cache and not list(tmp_path.rglob("*.pkl"))
        return [(record.message, record.chain, record.notes) for record in no.value.diagnostics]

    in_process = refused()
    runs = request.getfixturevalue("external")
    # The tool prints the refusal and, for the last three, goes on and exits with 0: the text, the line and
    # the hint are the ones of the compile in process, and nothing is kept either.
    assert refused() == in_process and len(runs) == 1


# ──────────────────────────────────────────────────────────────
# A region that does not end the program
# ──────────────────────────────────────────────────────────────


def _does_not_end(a, n):
    with fx.region("k", **NONE):
        fx.rocdl.mir("S_MOV_B32", "s5", 0)
        fx.rocdl.mir("S_ADD_U32", "s5", "s5", 1)  # line: the last one written


def test_a_region_that_does_not_end_runs_into_the_end_of_the_compiler_and_the_report_says_so(monkeypatch):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        compiled = _compile(monkeypatch, _does_not_end)
    (report,) = compiled.region_reports().values()
    raw = report["raw"]
    if not raw["findings"]:
        pytest.skip("this LLVM does not report the code behind a region that does not end")
    # The one finding that is in the code: behind the two instructions written, the end of the program.
    assert _text_words(compiled) == [0xBE850080, 0x80058105, 0xBF810000]
    assert (raw["instructions"], raw["bytes"]) == (2, 8)
    (tail,) = raw["findings"]
    assert (tail["kind"], tail["pos"], tail["asm"], tail["would_add"]) == ("tail", 2, "", "s_endpgm")
    # Behind the last instruction: its line.
    assert tail["src"] == f"{__file__}:{_line('the last one written')}"
    assert (raw["finding_count"], raw["finding_counts"]) == (1, {"tail": 1})

    text = region_report.format_report(report)
    assert "8 bytes, emitted as written, and it runs into code of the compiler behind it\n" in text
    # It is not among what the compiler left out.
    assert "  findings, what the compiler would have added and did not: 0\n" in text
    assert text.endswith("  emitted by the compiler behind the region (tail): 1\n")
    listed = region_report.format_report(report, listing=True)
    assert listed.endswith(f"    pos 2 ({tail['src']}): emitted 's_endpgm' [tail, amdgpu-fly-mir-raw]\n")


def _shifts(a, n):
    """A 64-bit shift whose amount is in the last register of a group of eight, which a hardware bug is about."""
    with fx.region("k", **NONE):
        for register in ("v7", "v2", "v3"):
            fx.rocdl.mir("V_MOV_B32_e32", register, "v0")
        fx.rocdl.mir("V_LSHLREV_B64_e64", "v[2:3]", "v7", "v[2:3]")  # line: the shift
        fx.rocdl.mir("S_ENDPGM", 0)


def test_what_a_workaround_would_have_rewritten_is_a_finding_like_any_other(monkeypatch):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            compiled = _compile(monkeypatch, _shifts)
    except region_report.RegionError as refused:
        # An LLVM without this kind of finding applies the workaround and then refuses what it made of the code.
        if "the code to emit is not the code written" not in str(refused):
            raise
        pytest.skip("this LLVM does not report what the workaround of a hardware bug would have rewritten")
    (report,) = compiled.region_reports().values()
    raw = report["raw"]
    (fixup,) = raw["findings"]
    assert (fixup["kind"], fixup["hazard"], fixup["pos"]) == ("fixup", "Shift64HighReg", 3)
    assert fixup["src"] == f"{__file__}:{_line('the shift')}" and raw["finding_counts"] == {"fixup": 1}
    # Nothing of the workaround is in the code: the five instructions written, the shift in two words.
    assert raw["instructions"] == 5 and raw["bytes"] == 4 * len(_text_words(compiled)) == 24
    text = region_report.format_report(report, listing=True)
    assert "  findings, what the compiler would have added and did not: 1 (fixup 1)\n" in text
    assert f"    pos 3: v_lshlrev_b64 v[2:3], v7, v[2:3] ({fixup['src']}): would add 's_waitcnt " in text
    assert "' [fixup, Shift64HighReg, gcn-hazard-recognizer]\n" in text and "emitted as written\n" in text
