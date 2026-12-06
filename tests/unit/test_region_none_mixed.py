# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""A ``compiler="none"`` region inside a kernel with other code: ``r.bind``, ``r.read``, ``preserves=``.

Compile-only, so no device is needed. The calls and their errors need the
fly-mir-raw patch only; a kernel whose region stands inside other code needs
the two raw-region ops (``rocdl.fly.mir.raw.region`` and its ``read``), and
the tests that trace or compile one skip on an LLVM without them.
"""

import struct
from pathlib import Path

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import rocdl as mlir_rocdl
from flydsl.compiler import jit_function, region_report
from flydsl.compiler.diagnostics import DSLCompileError

pytestmark = [
    pytest.mark.l1b_target_dialect,
    pytest.mark.rocm_lower,
    pytest.mark.skipif(
        not hasattr(mlir_rocdl, "fly_mir_raw"),
        reason="rocdl.fly.mir.raw op not available (needs the fly-mir-raw LLVM patch)",
    ),
]

#: On every test that makes a region op: a region with a value or a promise, or one inside other code.
needs_region_ops = pytest.mark.skipif(
    not hasattr(mlir_rocdl, "fly_mir_raw_region"), reason="LLVM without the raw-region ops"
)

NONE = {"mode": "manual", "compiler": "none"}
_NOP = 0xBF800000
#: gfx942: s_mov_b32 s80, 5; s_add_u32 s81, s80, 1; s_add_u32 s83, s82, 2.
_MOV_S80_5, _ADD_S81_S80_1, _ADD_S83_S82_2 = 0xBED00085, 0x80518150, 0x80538252
#: s_mov_b64 exec, -1.
_MOV_EXEC_ALL = 0xBEFE01C1


def _line(mark: str) -> int:
    """The number of the one line of this file that ends in the comment ``# line: <mark>``."""
    lines = Path(__file__).read_text().splitlines()
    (number,) = [n for n, text in enumerate(lines, 1) if f"  # line: {mark}" in text]
    return number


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
    for name in ("FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT", "FLYDSL_REGION_MODE", "FLYDSL_DUMP_IR"):
        monkeypatch.delenv(name, raising=False)


def _compile(monkeypatch, body, hints=None, arch="gfx942"):
    """Compile, without launching, a kernel whose body is ``body(a, n)``; ``a`` and ``n`` are its arguments."""
    _environment(monkeypatch, arch)
    return (flyc.compile[hints] if hints else flyc.compile)(_launcher(body), 0, 5, compile_only=True)


def _prepare(monkeypatch, body, hints=None, arch="gfx942", launch=None):
    """Trace the same kernel, or ``launch``, and lower its hints, without generating code.

    Returns the module text, the region kernels and the LLVM options.
    """
    _environment(monkeypatch, arch)
    real = jit_function.MlirCompiler.prepare.__func__
    seen = {}

    def prepare(cls, module, **kwargs):
        asm, config = real(cls, module, **kwargs)
        seen.update(asm=asm, kernels=config.region_kernels, llvm_options=config.llvm_opts)
        raise _Stop

    with monkeypatch.context() as patch:
        patch.setattr(jit_function.MlirCompiler, "prepare", classmethod(prepare))
        with pytest.raises(_Stop):
            (flyc.compile[hints] if hints else flyc.compile)(launch or _launcher(body), 0, 5, compile_only=True)
    return seen["asm"], seen["kernels"], seen["llvm_options"]


def _raw_entries(kernels) -> list:
    """Where the none regions of the one kernel are written: ``raw`` of each table entry, in the order written."""
    (kernel,) = kernels.values()
    return [entry["raw"] for entry in kernel["regions"]]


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


def _refused(error, mark: str) -> str:
    """The message of a compile error whose first finding is about the line of this file that holds ``mark``."""
    frame = error.value.diagnostics[0].chain[0]
    assert (frame.filename, frame.line) == (__file__, _line(mark))
    return str(error.value)


def _whole(a, n):
    """A kernel that is one none region and nothing else."""
    with fx.region("k", **NONE):
        fx.rocdl.mir("S_ENDPGM", 0)


def _between(a, n):
    """A none region without values between ordinary code."""
    fx.rocdl.s_waitcnt(vmcnt=0)
    with fx.region("mid", **NONE):  # line: between
        fx.rocdl.mir("S_MOV_B32", "s80", 5)
    fx.rocdl.s_waitcnt(vmcnt=0)


def _values(a, n):
    """Two values in and two out."""
    with fx.region("step", **NONE) as r:  # line: values
        r.bind("s80", n)  # line: bind s80
        r.bind("s[82:83]", a)  # line: bind the pair
        r.label("top")
        fx.rocdl.mir("S_ADD_U32", "s81", "s80", 1)
        low = r.read("s81", fx.Int32)  # line: read s81
        both = r.read("s[82:83]", fx.Int64)  # line: read the pair
    return low, both


# ──────────────────────────────────────────────────────────────
# preserves=
# ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "written, promised",
    [
        ({}, ()),
        ({"preserves": ()}, ()),
        ({"preserves": []}, ()),
        ({"preserves": ("exec",)}, ("exec",)),
        ({"preserves": ["mode"]}, ("mode",)),
        ({"preserves": ("mode", "exec")}, ("exec", "mode")),
        ({"preserves": ("exec", "exec")}, ("exec",)),
    ],
    ids=str,
)
def test_preserves_is_a_tuple_of_names_and_empty_is_not_written(written, promised):
    assert fx.region("k", **written, **NONE).preserves == promised


@pytest.mark.parametrize("value", [None, "exec", "mode", 1, {"exec": True}])
def test_preserves_that_is_not_a_tuple_shows_the_tuple_form(value):
    with pytest.raises(TypeError, match=f'region "k": preserves={value!r} is not a tuple of names') as no:
        fx.region("k", preserves=value, **NONE)
    assert 'write preserves=("exec", "mode")' in str(no.value)
    assert "or leave it out to promise nothing" in str(no.value)


def test_preserves_takes_two_names():
    with pytest.raises(ValueError, match='region "k": preserves= takes the names "exec", "mode", got \'scc\''):
        fx.region("k", preserves=("exec", "scc"), **NONE)
    with pytest.raises(TypeError, match='region "k": preserves= takes the names "exec", "mode", got 1'):
        fx.region("k", preserves=("exec", 1), **NONE)


@pytest.mark.parametrize(
    "level",
    [
        {},
        {"mode": "auto"},
        {"mode": "manual"},
        {"mode": "manual", "compiler": "assist"},
        {"mode": "manual", "compiler": "check"},
    ],
    ids=str,
)
@pytest.mark.parametrize("value", [("exec",), ()])
def test_preserves_goes_with_the_none_level(level, value):
    with pytest.raises(ValueError, match='region "k": preserves= goes with compiler="none", got mode=') as no:
        fx.region("k", preserves=value, **level)
    assert "Leave preserves= out" in str(no.value)


# ──────────────────────────────────────────────────────────────
# r.bind
# ──────────────────────────────────────────────────────────────


def _binds(register, value="n", then=None):
    """A none region that binds ``value`` (``"n"``: the kernel argument) to ``register``."""

    def body(a, n):
        with fx.region("k", **NONE) as r:
            r.bind(register, n if value == "n" else value)
            if then:
                then(r)

    return body


@pytest.mark.parametrize("register", ["vcc", "vcc_lo", "exec", "exec_lo", "m0", "scc", "ttmp4", "ttmp[4:5]"])
def test_bind_takes_a_vector_scalar_or_accumulation_register(monkeypatch, register):
    with pytest.raises(ValueError, match="bind: '.*' is not a register a value passes through") as no:
        _prepare(monkeypatch, _binds(register))
    text = str(no.value)
    assert text.startswith(f"bind: '{register}' is not a register")
    assert 'in region "k"' in text and '("v100", "s[80:81]", "a60")' in text
    # What to write instead: the value goes through such a register, and the copy is an instruction of the region.
    # Nothing copies into SCC: it is computed in the region.
    copy = 'r.bind("s80", value), then fx.rocdl.mir("S_MOV_B32", "m0", "s80")'
    compute = "No instruction copies a value into it: compute it in the region, with an instruction that sets it"
    assert text.endswith(compute if register == "scc" else copy) and (copy in text) == (register != "scc")


@pytest.mark.parametrize("register", ["loop", "V100", "s[80]", "s80 ", "", 80, None, ("s80",)])
def test_bind_of_what_is_not_spelled_as_a_register(monkeypatch, register):
    error = ValueError if isinstance(register, str) else TypeError
    with pytest.raises(error, match='bind: the register is a name such as "v100", "s\\[80:81\\]" or "a60", got ') as no:
        _prepare(monkeypatch, _binds(register))
    assert str(no.value).endswith(f'got {register!r}, in region "k"')


def test_bind_stands_in_front_of_the_first_instruction_and_label(monkeypatch):
    def behind_an_instruction(a, n):
        with fx.region("k", **NONE) as r:
            fx.rocdl.mir("S_MOV_B32", "s81", 0)
            r.bind("s80", n)

    def behind_a_label(a, n):
        with fx.region("k", **NONE) as r:
            r.label("top")
            r.bind("s80", n)

    for body in (behind_an_instruction, behind_a_label):
        with pytest.raises(ValueError, match=r'r\.bind\("s80", \.\.\.\) stands behind an instruction or a label') as no:
            _prepare(monkeypatch, body)
        assert 'of region "k": the values are bound first' in str(no.value)
        assert "Write it in front of the first instruction and label" in str(no.value)


def test_a_register_is_bound_once(monkeypatch):
    def body(a, n):
        with fx.region("k", **NONE) as r:
            r.bind("s80", n)
            r.bind("v100", n)
            r.bind("s80", n)

    with pytest.raises(ValueError, match=r'r\.bind\("s80", \.\.\.\): s80 is bound twice in region "k"') as no:
        _prepare(monkeypatch, body)
    assert "a register is bound once" in str(no.value)


@pytest.mark.parametrize("value", [True, False, 1.5, "s81", None, [1, 2]], ids=repr)
def test_a_bound_value_is_a_value_or_an_int(monkeypatch, value):
    with pytest.raises(TypeError, match=r'r\.bind\("s80", \.\.\.\) of region "k": the value is ') as no:
        _prepare(monkeypatch, _binds("s80", value))
    text = str(no.value)
    assert f"the value is {value!r}, a {type(value).__name__}" in text
    assert "a value is a FlyDSL value or a Python int" in text
    assert "Write fx.Float32(1.0) for a float and 1 or 0 for a bool" in text


def test_an_index_is_not_bound_as_it_is(monkeypatch):
    def body(a, n):
        count = fx.Index(n)
        with fx.region("k", **NONE) as r:
            r.bind("s80", count)

    with pytest.raises(TypeError, match=r'r\.bind\("s80", \.\.\.\) of region "k": the value is an index') as no:
        _prepare(monkeypatch, body)
    assert "fx.Int32(value) or fx.Int64(value), computed in front of the region" in str(no.value)


@pytest.mark.parametrize("register", ["s[80:82]", "v[100:103]", "a[60:62]"])
def test_an_int_is_the_constant_of_one_register_or_of_a_pair(monkeypatch, register):
    with pytest.raises(TypeError, match='of region "k": the value is the Python int 5') as no:
        _prepare(monkeypatch, _binds(register, 5))
    assert str(no.value).startswith(f'r.bind("{register}", ...) of region "k"')
    assert "the constant of one register (32 bits) or of a pair (64)" in str(no.value)
    assert f"Bind a value of the size of {register}" in str(no.value)


@pytest.mark.parametrize(
    "register, value, bits",
    [("s80", 2**32, 32), ("s80", -(2**31) - 1, 32), ("v[100:101]", 2**64, 64), ("s[80:81]", -(2**63) - 1, 64)],
)
def test_an_int_fits_its_register(monkeypatch, register, value, bits):
    with pytest.raises(ValueError, match=f'of region "k": {value} does not fit the {bits} bits of ') as no:
        _prepare(monkeypatch, _binds(register, value))
    assert str(no.value).endswith(f"bits of {register}. fix: bind a value from {-(2 ** (bits - 1))} to {2**bits - 1}")


def test_bind_is_for_a_none_region_and_written_inside_it(monkeypatch):
    def other_level(a, n):
        with fx.region("body", mode="manual") as r:
            r.bind("s80", n)

    with pytest.raises(ValueError, match="bind is for a none region") as no:
        _prepare(monkeypatch, other_level)
    assert 'Region "body" is compiler="assist"' in str(no.value)

    def behind(a, n):
        with fx.region("k", **NONE) as r:
            fx.rocdl.mir("S_ENDPGM", 0)
        r.bind("s80", n)

    with pytest.raises(ValueError, match='bind is written inside the with block of region "k"'):
        _prepare(monkeypatch, behind)


def test_bind_and_read_take_no_keyword(monkeypatch):
    with pytest.raises(TypeError, match="uniform"):
        _prepare(monkeypatch, _binds("s80", then=lambda r: r.bind("s81", 1, uniform=True)))
    with pytest.raises(TypeError, match="uniform"):
        _prepare(monkeypatch, _binds("s80", then=lambda r: r.read("s80", fx.Int32, uniform=True)))
    # The type of a read is written: there is no default.
    with pytest.raises(TypeError, match="type"):
        _prepare(monkeypatch, _binds("s80", then=lambda r: r.read("s80")))


# ──────────────────────────────────────────────────────────────
# r.read
# ──────────────────────────────────────────────────────────────


def _reads(register, type_=fx.Int32):
    def body(a, n):
        with fx.region("k", **NONE) as r:
            fx.rocdl.mir("S_MOV_B32", "s80", 5)
            r.read(register, type_)

    return body


@pytest.mark.parametrize("register", ["vcc", "exec", "exec_hi", "m0", "scc", "ttmp4", "src_shared_base"])
def test_read_takes_a_vector_scalar_or_accumulation_register(monkeypatch, register):
    with pytest.raises(ValueError, match=f"read: '{register}' is not a register a value passes through") as no:
        _prepare(monkeypatch, _reads(register))
    text = str(no.value)
    assert 'in region "k"' in text and '("v100", "s[80:81]", "a60")' in text
    assert 'fx.rocdl.mir("S_MOV_B64", "s[80:81]", "vcc"), then r.read("s[80:81]", fx.Int64)' in text


@pytest.mark.parametrize("register", ["top", "S80", "v[100]", "", 100, None])
def test_read_of_what_is_not_spelled_as_a_register(monkeypatch, register):
    error = ValueError if isinstance(register, str) else TypeError
    with pytest.raises(error, match='read: the register is a name such as "v100", "s\\[80:81\\]" or "a60", got '):
        _prepare(monkeypatch, _reads(register))


@pytest.mark.parametrize("type_", [5, "i32", None, (fx.Int32, fx.Int32), int], ids=repr)
def test_the_type_of_a_read_is_a_type_that_mir_takes(monkeypatch, type_):
    with pytest.raises(TypeError, match='of region "k": the second argument is the type of the value') as no:
        _prepare(monkeypatch, _reads("s80", type_))
    text = str(no.value)
    assert text.startswith('r.read("s80", ...) of region "k"')
    assert "a DSL type such as fx.Int32 or an ir.Type, as type= of fx.rocdl.mir takes it" in text
    assert text.endswith(f"got {type_!r}")


def test_read_is_for_a_none_region_and_written_inside_it(monkeypatch):
    def other_level(a, n):
        with fx.region("body", mode="manual", compiler="check") as r:
            r.read("s80", fx.Int32)

    with pytest.raises(ValueError, match="read is for a none region") as no:
        _prepare(monkeypatch, other_level)
    assert 'Region "body" is compiler="check"' in str(no.value)

    def behind(a, n):
        with fx.region("k", **NONE) as r:
            fx.rocdl.mir("S_ENDPGM", 0)
        r.read("s80", fx.Int32)

    with pytest.raises(ValueError, match='read is written inside the with block of region "k"'):
        _prepare(monkeypatch, behind)


@needs_region_ops
def test_a_register_is_read_once(monkeypatch):
    def body(a, n):
        with fx.region("k", **NONE) as r:
            fx.rocdl.mir("S_MOV_B32", "s80", 5)
            r.read("s80", fx.Int32)
            r.read("s80", fx.Int32)

    with pytest.raises(ValueError, match=r'r\.read\("s80", \.\.\.\): s80 is read twice in region "k"') as no:
        _prepare(monkeypatch, body)
    assert "a register is read once: use the value of the first r.read" in str(no.value)


@needs_region_ops
@pytest.mark.parametrize(
    "what, late",
    [
        ("mir: S_NOP", lambda r: fx.rocdl.mir("S_NOP", 0)),
        ("label", lambda r: r.label("late")),
        ('r.bind("s82", ...)', lambda r: r.bind("s82", 1)),
    ],
    ids=["an instruction", "a label", "a bind"],
)
def test_only_reads_follow_the_first_read(monkeypatch, what, late):
    def body(a, n):
        with fx.region("k", **NONE) as r:
            fx.rocdl.mir("S_MOV_B32", "s80", 5)
            r.read("s80", fx.Int32)
            late(r)

    with pytest.raises(ValueError) as no:
        _prepare(monkeypatch, body)
    text = str(no.value)
    assert text.startswith(f'{what} stands behind r.read("s80", ...) of region "k"')
    assert "the reads are the last thing in such a region. Write it in front of the first r.read" in text


# ──────────────────────────────────────────────────────────────
# What the region holds
# ──────────────────────────────────────────────────────────────


def test_a_statement_in_front_of_a_bind_is_refused_with_its_line(monkeypatch):
    def body(a, n):
        with fx.region("k", **NONE) as r:
            more = n + 1  # line: computed inside
            r.bind("s80", more)

    with pytest.raises(DSLCompileError, match="holds machine instructions") as no:
        _prepare(monkeypatch, body)
    text = _refused(no, "computed inside")
    assert "(fx.rocdl.mir), labels, r.bind and r.read only: this statement is none of them (" in text
    assert "Write it as machine instructions, or in front of or behind the region" in text


@needs_region_ops
@pytest.mark.parametrize("last", [False, True], ids=["between two reads", "behind the last read"])
def test_a_statement_behind_a_read_is_refused_with_its_line(monkeypatch, last):
    def body(a, n):
        with fx.region("k", **NONE) as r:
            fx.rocdl.mir("S_MOV_B32", "s80", 5)
            low = r.read("s80", fx.Int32)
            fx.rocdl.s_waitcnt(vmcnt=0)  # line: behind a read
            if not last:
                r.read("s81", fx.Int32)
        return low

    with pytest.raises(DSLCompileError, match="holds machine instructions") as no:
        _prepare(monkeypatch, body)
    assert "this statement is none of them (rocdl.s.waitcnt)" in _refused(no, "behind a read")


@needs_region_ops
@pytest.mark.parametrize(
    "behind",
    [
        lambda r: r.bind("s80", 5),  # line: a bind behind the nop
        lambda r: r.read("s80", fx.Int32),  # line: a read behind the nop
    ],
    ids=["a bind", "a read"],
)
def test_a_statement_without_a_line_of_its_own_is_refused_with_the_line_behind_it(monkeypatch, request, behind):
    """The op of a raw builder has the line of the kernel: the error names the line of what is written behind it."""

    def body(a, n):
        with fx.region("k", **NONE) as r:
            fx.rocdl.s_nop(3)
            behind(r)

    with pytest.raises(DSLCompileError, match="holds machine instructions") as no:
        _prepare(monkeypatch, body)
    text = _refused(no, f"{request.node.callspec.id} behind the nop")
    assert "the statement in front of this line is none of them (rocdl.s.nop)" in text


# ──────────────────────────────────────────────────────────────
# The traced kernel
# ──────────────────────────────────────────────────────────────


def test_a_kernel_that_is_one_region_is_the_whole_kernel_level(monkeypatch):
    for written in ({}, {"preserves": ()}):

        def body(a, n, written=written):
            with fx.region("k", **written, **NONE):
                fx.rocdl.mir("S_ENDPGM", 0)

        asm, kernels, _options = _prepare(monkeypatch, body)
        assert 'rocdl.fly.mir.raw 1 [["S_ENDPGM", 0]]' in asm and "rocdl.fly.mir.raw.region" not in asm
        # The launch state of such a kernel is its own.
        assert '["amdgpu-fly-mir-raw-inputs", ""]' in asm
        (raw,) = _raw_entries(kernels)
        assert sorted(raw) == ["files", "items", "labels", "region"]


@needs_region_ops
def test_values_in_and_values_out_are_one_region_op_and_its_reads(monkeypatch):
    seen = []

    def body(a, n):
        seen.extend(_values(a, n))

    asm, _kernels, _options = _prepare(monkeypatch, body)
    lines = [line.strip() for line in asm.splitlines()]
    (at,) = [number for number, line in enumerate(lines) if line.startswith("rocdl.fly.mir.raw.region 1 ")]
    op = lines[at]
    assert op.startswith('rocdl.fly.mir.raw.region 1 ["top", ["S_ADD_U32", "s81", "s80", 1]] bind ["s80", "s[82:83]"](')
    # The values are the two kernel arguments, in the order bound.
    assert op.endswith(": i32, i64)")
    # The reads stand directly behind the region, in the order written, and give the values r.read returned.
    assert lines[at + 1].endswith('= rocdl.fly.mir.raw.region.read 1 "s81" : i32')
    assert lines[at + 2].endswith('= rocdl.fly.mir.raw.region.read 1 "s[82:83]" : i64')
    low, both = seen
    assert isinstance(low, fx.Int32) and isinstance(both, fx.Int64)
    assert "rocdl.fly.mir.raw 1" not in asm and "fly.region.begin" not in asm


@needs_region_ops
def test_the_region_entry_says_where_each_bind_and_read_is_written(monkeypatch):
    _asm, kernels, _options = _prepare(monkeypatch, _values)
    (raw,) = _raw_entries(kernels)
    assert raw["files"] == [__file__] and raw["region"] == [0, _line("values")]
    assert raw["bound"] == [
        {"reg": "s80", "line": [0, _line("bind s80")]},
        {"reg": "s[82:83]", "line": [0, _line("bind the pair")]},
    ]
    assert raw["read"] == [
        {"reg": "s81", "line": [0, _line("read s81")]},
        {"reg": "s[82:83]", "line": [0, _line("read the pair")]},
    ]
    assert "preserves" not in raw
    # The body is the label and the instruction: a bind and a read are no entries of it.
    assert raw["items"] == [[0, _line("bind the pair") + 1], [0, _line("bind the pair") + 2]] and raw["labels"] == [0]


@needs_region_ops
def test_what_a_region_promises_is_on_its_op_and_in_its_entry(monkeypatch):
    def body(a, n):
        with fx.region("k", preserves=("mode", "exec"), **NONE):
            fx.rocdl.mir("S_MOV_B32", "s80", 5)

    # A promise makes the region one inside other code, as a value does: the kernel is not its region alone.
    asm, kernels, _options = _prepare(monkeypatch, body)
    (op,) = [line.strip() for line in asm.splitlines() if "rocdl.fly.mir.raw" in line]
    assert op == 'rocdl.fly.mir.raw.region 1 [["S_MOV_B32", "s80", 5]] preserves ["exec", "mode"]'
    (raw,) = _raw_entries(kernels)
    assert raw["preserves"] == ["exec", "mode"] and "bound" not in raw and "read" not in raw


@needs_region_ops
def test_one_promise_beside_a_value_is_one_name_behind_the_values(monkeypatch):
    def body(a, n):
        with fx.region("k", preserves=("mode",), **NONE) as r:
            r.bind("s80", n)
            fx.rocdl.mir("S_ADD_U32", "s81", "s80", 1)

    asm, _kernels, _options = _prepare(monkeypatch, body)
    (op,) = [line.strip() for line in asm.splitlines() if "rocdl.fly.mir.raw" in line]
    assert op.startswith('rocdl.fly.mir.raw.region 1 [["S_ADD_U32", "s81", "s80", 1]] bind ["s80"](')
    assert op.endswith(': i32) preserves ["mode"]')


@needs_region_ops
def test_a_python_int_is_bound_as_a_constant_of_the_size_of_the_register(monkeypatch):
    def body(a, n):
        with fx.region("k", **NONE) as r:
            r.bind("s80", 16)
            r.bind("s[82:83]", -1)
            r.bind("v100", 2**32 - 1)
            fx.rocdl.mir("S_NOP", 0)

    asm, _kernels, _options = _prepare(monkeypatch, body)
    (op,) = [line.strip() for line in asm.splitlines() if "rocdl.fly.mir.raw.region 1 " in line]
    assert 'bind ["s80", "s[82:83]", "v100"](' in op and op.endswith(": i32, i64, i32)")
    # A pattern with the top bit set is the constant with those bits.
    assert asm.count("arith.constant -1 : i32") == 1 and "arith.constant -1 : i64" in asm
    assert "arith.constant 16 : i32" in asm


@needs_region_ops
def test_a_region_without_values_inside_other_code_is_a_region_op_where_it_stands(monkeypatch):
    asm, kernels, llvm_options = _prepare(monkeypatch, _between)
    lines = [line.strip() for line in asm.splitlines()]
    (at,) = [number for number, line in enumerate(lines) if line.startswith("rocdl.fly.mir.raw.region")]
    assert lines[at] == 'rocdl.fly.mir.raw.region 1 [["S_MOV_B32", "s80", 5]]'
    assert lines[at - 1].startswith("rocdl.s.waitcnt") and lines[at + 1].startswith("rocdl.s.waitcnt")
    assert "rocdl.fly.mir.raw 1" not in asm
    # No value and no promise: the entry is the one of a region that is the whole kernel.
    (raw,) = _raw_entries(kernels)
    assert sorted(raw) == ["files", "items", "labels", "region"] and raw["region"] == [0, _line("between")]
    # The switches and the report of a kernel written on registers; its launch state is the compiler's.
    assert llvm_options["amdgpu-fly-machine-op"] is True and llvm_options["amdgpu-fly-region-modes"] is True
    (kernel,) = kernels.values()
    assert [(entry["name"], entry["mode"], entry["compiler"]) for entry in kernel["regions"]] == [
        ("mid", "manual", "none")
    ]
    assert "amdgpu-fly-mir-raw" not in asm


@needs_region_ops
def test_two_none_regions_are_two_region_ops(monkeypatch):
    def body(a, n):
        with fx.region("first", **NONE):
            fx.rocdl.mir("S_MOV_B32", "s80", 5)
        with fx.region("second", **NONE) as r:
            r.bind("s81", n)
            fx.rocdl.mir("S_ADD_U32", "s82", "s81", "s80")

    asm, kernels, _options = _prepare(monkeypatch, body)
    ops = [line.strip() for line in asm.splitlines() if "rocdl.fly.mir.raw" in line]
    assert ops[0] == 'rocdl.fly.mir.raw.region 1 [["S_MOV_B32", "s80", 5]]'
    assert ops[1].startswith('rocdl.fly.mir.raw.region 2 [["S_ADD_U32", "s82", "s81", "s80"]] bind ["s81"](')
    assert len(ops) == 2
    first, second = _raw_entries(kernels)
    assert "bound" not in first and [bound["reg"] for bound in second["bound"]] == ["s81"]


@needs_region_ops
def test_a_none_region_beside_another_region_is_a_region_op_beside_its_markers(monkeypatch):
    def body(a, n):
        with fx.region("wait", mode="manual"):
            fx.rocdl.s_waitcnt(vmcnt=0)
        with fx.region("k", **NONE):
            fx.rocdl.mir("S_MOV_B32", "s80", 5)

    asm, kernels, _options = _prepare(monkeypatch, body)
    assert asm.index("fly.region.end") < asm.index('rocdl.fly.mir.raw.region 2 [["S_MOV_B32", "s80", 5]]')
    (kernel,) = kernels.values()
    assert [(entry["id"], entry["compiler"]) for entry in kernel["regions"]] == [(1, "assist"), (2, "none")]


@needs_region_ops
def test_a_none_region_in_a_loop_body_is_one_region_op_in_the_loop(monkeypatch):
    @flyc.kernel
    def kernel(a: fx.Int64, n: fx.Int32):
        for _ in range(n):
            with fx.region("body", **NONE):
                fx.rocdl.mir("S_MOV_B32", "s80", 5)

    @flyc.jit
    def launch(a: fx.Int64, n: fx.Int32, stream: fx.Stream = fx.Stream(None)):
        kernel(a, n).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    asm, _kernels, _options = _prepare(monkeypatch, None, launch=launch)
    assert asm.count('rocdl.fly.mir.raw.region 1 [["S_MOV_B32", "s80", 5]]') == 1
    assert asm.index("scf.for") < asm.index("rocdl.fly.mir.raw.region 1 ")
    assert "rocdl.fly.mir.raw 1" not in asm


def test_the_region_builders_are_not_exported():
    for name in ("fly_mir_raw_region", "fly_mir_raw_region_read", "bind", "read"):
        assert not hasattr(fx.rocdl, name)


# ──────────────────────────────────────────────────────────────
# Where the region stands
# ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("outer", [{"mode": "manual"}, {"mode": "auto"}, {}], ids=str)
def test_a_none_region_inside_another_region_is_not_supported_yet(monkeypatch, outer):
    def body(a, n):
        with fx.region("hot", **outer):
            with fx.region("k", **NONE):
                fx.rocdl.mir("S_MOV_B32", "s80", 5)

    mode = outer.get("mode", "auto")
    with pytest.raises(ValueError, match=f'region "k": compiler="none" inside the "{mode}" region "hot"') as no:
        _prepare(monkeypatch, body)
    assert str(no.value).endswith('is not supported yet: end "hot" in front of it and begin a new region behind it')


def test_a_check_region_holds_no_none_region(monkeypatch):
    def body(a, n):
        with fx.region("hot", mode="manual", compiler="check"):
            with fx.region("k", **NONE):
                fx.rocdl.mir("S_MOV_B32", "s80", 5)

    with pytest.raises(ValueError, match='region "k" is inside the compiler="check" region "hot"'):
        _prepare(monkeypatch, body)


@pytest.mark.parametrize("switch", ["manual", "*=manual"])
def test_a_none_region_inside_other_code_of_a_manual_kernel_is_not_supported_yet(monkeypatch, switch):
    text = 'region "mid" is compiler="none" in a kernel with other code, and {} sets the mode of the kernel to "manual"'
    with pytest.raises(region_report.RegionError, match=text.format("the region_mode hint")) as no:
        _prepare(monkeypatch, _between, {"region_mode": switch})
    message = _refused(no, "between")
    assert 'that is not supported yet: such a region stands in "auto" code' in message
    _environment(monkeypatch, "gfx942")
    monkeypatch.setenv("FLYDSL_REGION_MODE", switch)
    with pytest.raises(region_report.RegionError, match=text.format("FLYDSL_REGION_MODE")):
        flyc.compile(_launcher(_between), 0, 5, compile_only=True)


def test_a_switch_for_the_whole_kernel_leaves_a_kernel_that_is_one_region_as_it_is(monkeypatch):
    asm, _kernels, _options = _prepare(monkeypatch, _whole, {"region_mode": "manual"})
    assert 'rocdl.fly.mir.raw 1 [["S_ENDPGM", 0]]' in asm


@needs_region_ops
def test_the_none_level_inside_other_code_is_on_two_targets(monkeypatch):
    def body(a, n):
        with fx.region("first", **NONE):
            fx.rocdl.mir("S_MOV_B32", "s80", 5)
        with fx.region("second", **NONE):
            fx.rocdl.mir("S_MOV_B32", "s81", 6)

    with pytest.raises(ValueError, match="the none level is on gfx942 and gfx950 in this version") as no:
        _prepare(monkeypatch, body, arch="gfx1250")
    assert 'region "first" is compiler="none"' in str(no.value) and "the target is gfx1250" in str(no.value)
    asm, _kernels, _options = _prepare(monkeypatch, body, arch="gfx950")
    assert "rocdl.fly.mir.raw.region 1 " in asm and "rocdl.fly.mir.raw.region 2 " in asm


@needs_region_ops
@pytest.mark.parametrize(
    "hints",
    [{"descriptor_vgprs": 8}, {"descriptor_agprs": 0}, {"descriptor_sgprs": 16}, {"launch_ids": {"workgroup": "x"}}],
    ids=lambda hints: next(iter(hints)),
)
def test_the_hints_of_the_whole_kernel_level_are_not_for_a_region_inside_other_code(monkeypatch, hints):
    (name,) = hints
    with pytest.raises(ValueError, match=f"{name}: for a kernel that is one none region") as no:
        _prepare(monkeypatch, _between, hints)
    text = str(no.value)
    assert 'region "mid" of this kernel stands inside other code' in text and text.endswith("Drop the hint")
    # The same kernel as one region takes the hint.
    asm, _kernels, _options = _prepare(monkeypatch, _whole, hints)
    assert "amdgpu-fly-mir-raw-" in asm


@needs_region_ops
def test_keep_hidden_args_is_for_a_kernel_with_other_code(monkeypatch):
    asm, _kernels, _options = _prepare(monkeypatch, _between, {"keep_hidden_args": True})
    assert "rocdl.fly.mir.raw.region 1 " in asm


# ──────────────────────────────────────────────────────────────
# Compiled
# ──────────────────────────────────────────────────────────────


def _chain(a, n):
    """A value into one region, out of it, and into the next."""
    with fx.region("first", **NONE) as r:
        r.bind("s80", n)
        fx.rocdl.mir("S_ADD_U32", "s81", "s80", 1)
        more = r.read("s81", fx.Int32)
    with fx.region("second", **NONE) as r:
        r.bind("s82", more)
        fx.rocdl.mir("S_ADD_U32", "s83", "s82", 2)


@needs_region_ops
def test_values_pass_into_a_region_and_out_of_it(monkeypatch):
    words = _text_words(_compile(monkeypatch, _chain))
    # Each region is emitted once, as written, in the order written; the compiler ends the kernel.
    assert words.count(_ADD_S81_S80_1) == 1 and words.count(_ADD_S83_S82_2) == 1
    assert words.index(_ADD_S81_S80_1) < words.index(_ADD_S83_S82_2)
    assert words[-1] == 0xBF810000


@needs_region_ops
def test_a_region_without_values_compiles_between_ordinary_code(monkeypatch):
    words = _text_words(_compile(monkeypatch, _between))
    assert words.count(_MOV_S80_5) == 1 and words[-1] == 0xBF810000


@needs_region_ops
def test_what_llvm_refuses_of_a_read_is_an_error_of_the_compile(monkeypatch):
    def body(a, n):
        with fx.region("k", **NONE) as r:
            fx.rocdl.mir("S_MOV_B32", "s80", 5)
            r.read("s85", fx.Int32)

    # Which registers the region writes is LLVM's to say: nothing in the front end knows.
    with pytest.raises(
        region_report.RegionError, match="the value read from s85 is neither written by the none region"
    ):
        _compile(monkeypatch, body)


@needs_region_ops
def test_a_region_inside_other_code_does_not_end_the_program(monkeypatch):
    def body(a, n):
        fx.rocdl.s_waitcnt(vmcnt=0)
        with fx.region("k", **NONE):
            fx.rocdl.mir("S_MOV_B32", "s80", 5)
            fx.rocdl.mir("S_ENDPGM", 0)  # line: ends the program

    with pytest.raises(region_report.RegionError, match="cannot end the program or branch through a register") as no:
        _compile(monkeypatch, body)
    assert "pos 1 ('S_ENDPGM')" in _refused(no, "ends the program")


@needs_region_ops
def test_a_whole_kernel_region_that_ends_the_program_is_told_what_preserves_made_of_it(monkeypatch):
    refusal = "cannot end the program or branch through a register"

    def whole(a, n):
        with fx.region("k", preserves=("exec",), **NONE):
            fx.rocdl.mir("S_MOV_B32", "s80", 5)
            fx.rocdl.mir("S_ENDPGM", 0)  # line: ends the whole kernel

    with pytest.raises(region_report.RegionError, match=refusal) as no:
        _compile(monkeypatch, whole)
    text = _refused(no, "ends the whole kernel")
    assert 'note: region "k" is a region inside other code' in text
    assert 'written with preserves=("exec",)' in text and "leave preserves= out" in text
    assert "write nothing outside it" in text

    def bound(a, n):
        with fx.region("k", preserves=("exec",), **NONE) as r:
            r.bind("s80", n)
            fx.rocdl.mir("S_ENDPGM", 0)

    def second(a, n):
        with fx.region("first", **NONE):
            fx.rocdl.mir("S_MOV_B32", "s80", 5)
        with fx.region("k", preserves=("exec",), **NONE):
            fx.rocdl.mir("S_ENDPGM", 0)

    # A value, or another region, makes it a region inside other code without the promise: no such note.
    for body in (bound, second):
        with pytest.raises(region_report.RegionError, match=refusal) as no:
            _compile(monkeypatch, body)
        assert "written with preserves=" not in str(no.value)


def _writes_exec(**written):
    """A none region inside other code that writes EXEC and does not put it back."""

    def body(a, n):
        fx.rocdl.s_waitcnt(vmcnt=0)
        with fx.region("k", **written, **NONE):
            fx.rocdl.mir("S_MOV_B64", "exec", -1)
        fx.rocdl.s_waitcnt(vmcnt=0)

    return body


def _reported(compiled) -> dict:
    """What LLVM reports about the one none region of the one kernel of ``compiled``."""
    (report,) = compiled.region_reports().values()
    (raw,) = region_report.raw_regions(report).values()
    return raw


@needs_region_ops
def test_exec_that_a_region_writes_is_saved_in_front_of_it_and_restored_behind_it(monkeypatch):
    compiled = _compile(monkeypatch, _writes_exec())
    raw = _reported(compiled)
    assert raw["saved"] == ["exec"]
    assert [(edge["kind"], edge["where"]) for edge in raw["edge"]] == [("save", "front"), ("restore", "behind")]
    save, restore = (edge["asm"] for edge in raw["edge"])
    assert save.startswith("s_mov_b64 s[") and save.endswith(", exec") and restore.startswith("s_mov_b64 exec, s[")
    # In the code: s_mov_b64 s[n:n+1], exec; the written instruction, once; s_mov_b64 exec, s[n:n+1].
    words = _text_words(compiled)
    assert words.count(_MOV_EXEC_ALL) == 1
    at = words.index(_MOV_EXEC_ALL)
    assert words[at - 1] & 0xFF80FFFF == 0xBE80017E and words[at + 1] & 0xFFFFFF80 == 0xBEFE0100


@needs_region_ops
def test_exec_that_a_region_preserves_is_not_saved(monkeypatch):
    compiled = _compile(monkeypatch, _writes_exec(preserves=("exec",)))
    raw = _reported(compiled)
    assert raw["saved"] == [] and raw["edge"] == []
    # The same code without the two instructions around the region.
    words, saved = _text_words(compiled), _text_words(_compile(monkeypatch, _writes_exec()))
    at = saved.index(_MOV_EXEC_ALL)
    assert words == saved[: at - 1] + [_MOV_EXEC_ALL] + saved[at + 2 :]


def _compile_stored(monkeypatch, body):
    """Compile, without launching, a kernel that stores ``body(tid)`` per thread."""
    _environment(monkeypatch, "gfx942")

    @flyc.kernel
    def kernel(C: fx.Pointer):
        tid = fx.thread_idx.x
        C[tid] = body(tid)

    @flyc.jit
    def launch(C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return flyc.compile(launch, flyc.from_c_void_p(fx.Int32, 0), compile_only=True)


#: gfx942: v_mov_b32_e32 v100, v0; v_add_u32_e32 v101, v100, v100; v_mov_b32_e32 v101, 7.
_MOV_V100_V0, _ADD_V101_V100_V100, _MOV_V101_7 = 0x7EC80300, 0x68CAC964, 0x7ECA0287


@needs_region_ops
def test_a_kept_move_directly_in_front_of_a_region_is_the_move_into_the_bound_register(monkeypatch):
    def body(tid):
        moved = fx.rocdl.mir("V_MOV_B32_e32", tid, type=fx.Int32, keep=True)
        with fx.region("k", **NONE) as r:
            r.bind("v100", moved)
            fx.rocdl.mir("V_ADD_U32_e32", "v101", "v100", "v100")
            out = r.read("v101", fx.Int32)
        return out

    compiled = _compile_stored(monkeypatch, body)
    # The kept move writes the bound register itself: the compiler adds no move of its own.
    assert _reported(compiled)["edge"] == []
    words = _text_words(compiled)
    at = words.index(_ADD_V101_V100_V100)
    assert words[at - 1] == _MOV_V100_V0 and words.count(_MOV_V100_V0) == 1


@needs_region_ops
def test_a_kept_move_directly_behind_a_region_reads_the_register_the_value_is_read_from(monkeypatch):
    def body(tid):
        with fx.region("k", **NONE) as r:
            fx.rocdl.mir("V_MOV_B32_e32", "v101", 7)
            out = r.read("v101", fx.Int32)
        return fx.rocdl.mir("V_MOV_B32_e32", out, type=fx.Int32, keep=True)

    compiled = _compile_stored(monkeypatch, body)
    assert _reported(compiled)["edge"] == []
    # Behind the written instruction: v_mov_b32_e32 vN, v101, the kept move.
    words = _text_words(compiled)
    at = words.index(_MOV_V101_7)
    assert words[at + 1] & 0xFE01FFFF == 0x7E000365


@needs_region_ops
def test_the_wait_that_the_copy_of_a_bound_argument_needs_is_listed_in_front_of_the_copy(monkeypatch):
    def body(a, n):
        with fx.region("k", **NONE) as r:
            # One argument in two registers: it is loaded into one and copied into the other.
            r.bind("s80", n)
            r.bind("s82", n)
            fx.rocdl.mir("S_ADD_U32", "s81", "s80", "s82")
            r.read("s81", fx.Int32)

    compiled = _compile(monkeypatch, body)
    (report,) = compiled.region_reports().values()
    (raw,) = region_report.raw_regions(report).values()
    assert [(edge["kind"], edge["where"], edge["pass"], edge["asm"]) for edge in raw["edge"]] == [
        ("wait", "front", "si-insert-waitcnts", "s_waitcnt lgkmcnt(0)"),
        ("copy", "front", "amdgpu-fly-mir-raw", "s_mov_b32 s82, s80"),
    ]
    # In the code: s_waitcnt lgkmcnt(0); s_mov_b32 s82, s80; s_add_u32 s81, s80, s82, the written instruction.
    words = _text_words(compiled)
    at = words.index(0x80515250)
    assert words[at - 2 : at] == [0xBF8CC07F, 0xBED20050]
    text = region_report.format_report(report)
    assert "  added by the compiler in front of the region: s_waitcnt lgkmcnt(0) [wait, si-insert-waitcnts]\n" in text
