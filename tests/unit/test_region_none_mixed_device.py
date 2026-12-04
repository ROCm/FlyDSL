# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""``compiler="none"`` regions inside kernels with other code, launched and checked on the device.

Each kernel passes values into a region written on registers (``r.bind``) and takes values out of it
(``r.read``). Its no-device half runs everywhere: it compiles, the region's instructions are in the code
object once, as written, and the region report has each region with its name, its binds and its reads. The
device half compares the output with the numbers expected and with an ordinary kernel that computes the
same. Every expected value depends on every written instruction. What the compiler adds at the edge of a
region (a save, a restore, a wait, a copy into a bound register) is checked in the report and in the code
object, directly in front of or behind the region's code. Requires an LLVM with the raw-region ops
(``rocdl.fly.mir.raw.region``) that lists that edge, and for the region that writes EXEC one that saves and
restores it around the region (``preserves``); gfx942 encodings. The region that writes a field of the mode
register is compiled only.
"""

import re
import struct
from pathlib import Path

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import rocdl as mlir_rocdl

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.l1b_target_dialect,
    pytest.mark.rocm_lower,
    pytest.mark.skipif(
        not hasattr(mlir_rocdl, "fly_mir_raw_region"),
        reason="LLVM without the raw-region ops",
    ),
]

_needs_device = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm not available")
#: On the tests of a region that writes EXEC: an LLVM that saves and restores it around the region.
_needs_preserves = pytest.mark.skipif(
    not hasattr(getattr(mlir_rocdl, "FlyMIRRawRegionOp", None), "preserves"),
    reason="LLVM without preserves on the raw-region op",
)

NONE = {"mode": "manual", "compiler": "none"}
_GROUPS = 4
_BLOCK = 64
_N = _GROUPS * _BLOCK
_NOP = 0xBF800000


def _line(mark: str) -> int:
    """The number of the one line of this file that ends in the comment ``# line: <mark>``."""
    lines = Path(__file__).read_text().splitlines()
    (number,) = [n for n, text in enumerate(lines, 1) if f"  # line: {mark}" in text]
    return number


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


def _words(code) -> list:
    return [word for _asm, words in code for word in words]


#: What the compiler adds at the edge of a region, ``(kind, where, pass, asm, words)``, gfx942. The wait for the
#: load of the value bound in the region, in front of it:
_WAIT = ("wait", "front", "si-insert-waitcnts", "s_waitcnt vmcnt(0)", [0xBF8C0F70])


def _edge_words(edge, where) -> list:
    return [word for _kind, side, _pass, _asm, words in edge if side == where for word in words]


def _assert_in_code(compiled, *regions):
    """Each region's code (one ``(asm, words)`` per written instruction) is in the code object once, unbroken;
    what the compiler adds at its edge stands directly in front of it and directly behind it, in that order."""
    text = _text_words(compiled)
    for name, code, _bound, _read, edge in regions:
        for words in (_words(code), _edge_words(edge, "front") + _words(code) + _edge_words(edge, "behind")):
            at = [n for n in range(len(text) - len(words) + 1) if text[n : n + len(words)] == words]
            assert len(at) == 1, (name, [hex(word) for word in words], [hex(word) for word in text])


def _src(mark: str) -> str:
    return f"{__file__}:{_line(mark)}"


def _assert_reported(compiled, *regions, saved=()):
    """The report has the none regions ``regions`` and nothing else: ``(name, code, bound, read, edge)`` each.

    ``bound`` and ``read`` are ``(register, mark)`` pairs, the mark of the line of the ``r.bind`` or
    ``r.read``. The region is emitted as written (its instruction count and bytes), with no finding, the
    compiler saved ``saved`` around it and added ``edge`` at its edge, in that order, and it is no region the
    compiler compiles.
    """
    (report,) = compiled.region_reports().values()
    assert report["status"] == "ok" and report["regions"] == [] and "raw" not in report
    objects = report["raw_regions"]
    assert [raw["name"] for raw in objects] == [region[0] for region in regions]
    for raw, (name, code, bound, read, edge) in zip(objects, regions):
        assert (raw["mode"], raw["compiler"]) == ("manual", "none"), name
        assert (raw["instructions"], raw["bytes"]) == (len(code), 4 * len(_words(code))), name
        assert raw["findings"] == [] and raw["finding_count"] == 0, name
        assert raw.get("saved", []) == list(saved), name
        assert [(entry["kind"], entry["where"], entry["pass"], entry["asm"]) for entry in raw["edge"]] == [
            entry[:4] for entry in edge
        ], name
        assert [(record["reg"], record["value"], record["src"]) for record in raw["bound"]] == [
            (register, n, _src(mark)) for n, (register, mark) in enumerate(bound)
        ]
        assert [(record["reg"], record["value"], record["src"]) for record in raw.get("read", [])] == [
            (register, n, _src(mark)) for n, (register, mark) in enumerate(read)
        ]


def _environment(monkeypatch, arch=None):
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    for name in ("FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT", "FLYDSL_REGION_MODE", "FLYDSL_DUMP_IR"):
        monkeypatch.delenv(name, raising=False)
    if arch:
        monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)


def _launcher(kernel):
    @flyc.jit
    def launch(A: fx.Tensor, C: fx.Tensor, k: fx.Int32, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C, k).launch(grid=(_GROUPS, 1, 1), block=(_BLOCK, 1, 1), stream=stream)

    return launch


def _inputs():
    """Two inputs per lane: random numbers and a ramp through 0, small enough that nothing overflows."""
    torch.manual_seed(0)
    return [
        torch.randint(-(2**12), 2**12, (_N,), dtype=torch.int32, device="cuda"),
        torch.arange(-_N // 2, _N - _N // 2, dtype=torch.int32, device="cuda"),
    ]


def _run(launch, *args):
    """Launch ``launch`` on the device with an output of -1s behind the first of ``args``; return (compiled, output)."""
    out = torch.full((_N,), -1, dtype=torch.int32, device="cuda")
    head, tail = args[:1], args[1:]
    compiled = flyc.compile(launch, *head, out, *tail, torch.cuda.current_stream())
    torch.cuda.synchronize()
    return compiled, out


# ──────────────────────────────────────────────────────────────
# One region: a value per lane and a value of the wave in, a value per lane out
# out[i] = (a[i] * k + 7) ^ a[i]
# ──────────────────────────────────────────────────────────────


@flyc.kernel
def _scale_kernel(A: fx.Tensor, C: fx.Tensor, k: fx.Int32):
    i = fx.block_idx.x * _BLOCK + fx.thread_idx.x
    x = A[i]
    with fx.region("scale", **NONE) as r:
        r.bind("v100", x)  # line: scale bind v100
        r.bind("s80", k)  # line: scale bind s80
        fx.rocdl.mir("V_MUL_LO_U32_e64", "v101", "v100", "s80")
        fx.rocdl.mir("V_ADD_U32_e32", "v102", 7, "v101")
        fx.rocdl.mir("V_XOR_B32_e32", "v103", "v102", "v100")
        y = r.read("v103", fx.Int32)  # line: scale read v103
    C[i] = y


_SCALE_CODE = [
    ("v_mul_lo_u32 v101, v100, s80", [0xD2850065, 0x0000A164]),
    ("v_add_u32_e32 v102, 7, v101", [0x68CCCA87]),
    ("v_xor_b32_e32 v103, v102, v100", [0x2ACEC966]),
]
_SCALE = (
    "scale",
    _SCALE_CODE,
    [("v100", "scale bind v100"), ("s80", "scale bind s80")],
    [("v103", "scale read v103")],
    [_WAIT],
)


@flyc.kernel
def _plain_scale_kernel(A: fx.Tensor, C: fx.Tensor, k: fx.Int32):
    i = fx.block_idx.x * _BLOCK + fx.thread_idx.x
    x = A[i]
    C[i] = (x * k + 7) ^ x


def test_a_region_with_values_in_and_out_is_the_written_code(monkeypatch):
    _environment(monkeypatch, "gfx942")
    a = torch.zeros(_N, dtype=torch.int32)
    compiled = flyc.compile(_launcher(_scale_kernel), a, torch.zeros_like(a), 37, compile_only=True)
    _assert_in_code(compiled, _SCALE)
    _assert_reported(compiled, _SCALE)
    # The kernel the device test compares with compiles too.
    flyc.compile(_launcher(_plain_scale_kernel), a, torch.zeros_like(a), 37, compile_only=True)


@_needs_device
@pytest.mark.l2_device
@pytest.mark.parametrize("k", [37, -3])
def test_a_region_with_values_in_and_out_computes_what_the_ordinary_kernel_does(monkeypatch, k):
    _environment(monkeypatch)
    for a in _inputs():
        compiled, out = _run(_launcher(_scale_kernel), a, k)
        _plain, plain_out = _run(_launcher(_plain_scale_kernel), a, k)
        assert torch.equal(out, (a * k + 7) ^ a)
        assert torch.equal(out, plain_out)
        _assert_reported(compiled, _SCALE)


# ──────────────────────────────────────────────────────────────
# A region in the body of a loop, a value of the wave in and out
# acc = start; for j in range(n): acc = acc * 3 + j; out[i] = acc + i
# ──────────────────────────────────────────────────────────────


@flyc.kernel
def _loop_kernel(C: fx.Tensor, start: fx.Int32, n: fx.Int32):
    i = fx.block_idx.x * _BLOCK + fx.thread_idx.x
    for j, state in range(0, n, 1, init=[start]):
        step = fx.Int32(j)  # computed in front of the region: the region holds no other statement
        with fx.region("step", **NONE) as r:
            r.bind("s80", state[0])  # line: step bind s80
            r.bind("s81", step)  # line: step bind s81
            fx.rocdl.mir("S_MUL_I32", "s82", "s80", 3)
            fx.rocdl.mir("S_ADD_U32", "s83", "s82", "s81")
            acc = r.read("s83", fx.Int32)  # line: step read s83
        results = yield [acc]
    C[i] = results + i


_STEP_CODE = [
    ("s_mul_i32 s82, s80, 3", [0x92528350]),
    ("s_add_u32 s83, s82, s81", [0x80535152]),
]
_STEP_BOUND = [("s80", "step bind s80"), ("s81", "step bind s81")]
_STEP_READ = [("s83", "step read s83")]


def _step(compiled):
    """The region "step" with the one thing the compiler adds at its edge: the loop counter is copied into the
    register it is bound to, in front of the region. Which register the compiler keeps the counter in is its
    choice, so the source of the copy is read from the report; the form of the copy and its words are not."""
    (report,) = compiled.region_reports().values()
    (raw,) = report["raw_regions"]
    (copy,) = raw["edge"]
    source = re.fullmatch(r"s_mov_b32 s81, s(\d+)", copy["asm"])
    assert source, copy
    edge = [("copy", "front", "amdgpu-fly-mir-raw", copy["asm"], [0xBED10000 | int(source[1])])]
    return ("step", _STEP_CODE, _STEP_BOUND, _STEP_READ, edge)


@flyc.kernel
def _plain_loop_kernel(C: fx.Tensor, start: fx.Int32, n: fx.Int32):
    i = fx.block_idx.x * _BLOCK + fx.thread_idx.x
    for j, state in range(0, n, 1, init=[start]):
        acc = fx.Int32(state[0]) * 3 + fx.Int32(j)
        results = yield [acc]
    C[i] = results + i


def _loop_launcher(kernel):
    @flyc.jit
    def launch(C: fx.Tensor, start: fx.Int32, n: fx.Int32, stream: fx.Stream = fx.Stream(None)):
        kernel(C, start, n).launch(grid=(_GROUPS, 1, 1), block=(_BLOCK, 1, 1), stream=stream)

    return launch


def _loop_expected(start: int, count: int) -> int:
    acc = start
    for j in range(count):
        acc = acc * 3 + j
    return acc


def test_a_region_in_a_loop_body_is_the_written_code(monkeypatch):
    _environment(monkeypatch, "gfx942")
    c = torch.zeros(_N, dtype=torch.int32)
    compiled = flyc.compile(_loop_launcher(_loop_kernel), c, 5, 4, compile_only=True)
    _assert_in_code(compiled, _step(compiled))
    _assert_reported(compiled, _step(compiled))
    flyc.compile(_loop_launcher(_plain_loop_kernel), c, 5, 4, compile_only=True)


@_needs_device
@pytest.mark.l2_device
@pytest.mark.parametrize("start", [5, -2])
@pytest.mark.parametrize("count", [1, 4])
def test_a_region_in_a_loop_body_computes_what_the_ordinary_loop_does(monkeypatch, start, count):
    _environment(monkeypatch)
    i = torch.arange(_N, dtype=torch.int32, device="cuda")
    out = torch.full_like(i, -1)
    compiled = flyc.compile(_loop_launcher(_loop_kernel), out, start, count, torch.cuda.current_stream())
    plain_out = torch.full_like(i, -1)
    flyc.compile(_loop_launcher(_plain_loop_kernel), plain_out, start, count, torch.cuda.current_stream())
    torch.cuda.synchronize()
    assert torch.equal(out, i + _loop_expected(start, count))
    assert torch.equal(out, plain_out)
    _assert_reported(compiled, _step(compiled))


# ──────────────────────────────────────────────────────────────
# Two regions: the value read from the first is bound in the second
# out[i] = (a[i] * 7 + k) * 2
# ──────────────────────────────────────────────────────────────


@flyc.kernel
def _two_kernel(A: fx.Tensor, C: fx.Tensor, k: fx.Int32):
    i = fx.block_idx.x * _BLOCK + fx.thread_idx.x
    x = A[i]
    with fx.region("seven", **NONE) as r:
        r.bind("v100", x)  # line: seven bind v100
        fx.rocdl.mir("V_LSHLREV_B32_e32", "v101", 3, "v100")
        fx.rocdl.mir("V_SUB_U32_e32", "v101", "v101", "v100")
        y = r.read("v101", fx.Int32)  # line: seven read v101
    with fx.region("offset", **NONE) as r:
        r.bind("v102", y)  # line: offset bind v102
        r.bind("s81", k)  # line: offset bind s81
        fx.rocdl.mir("V_ADD_U32_e32", "v103", "s81", "v102")
        fx.rocdl.mir("V_LSHLREV_B32_e32", "v103", 1, "v103")
        z = r.read("v103", fx.Int32)  # line: offset read v103
    C[i] = z


_SEVEN_CODE = [
    ("v_lshlrev_b32_e32 v101, 3, v100", [0x24CAC883]),
    ("v_sub_u32_e32 v101, v101, v100", [0x6ACAC965]),
]
_OFFSET_CODE = [
    ("v_add_u32_e32 v103, s81, v102", [0x68CECC51]),
    ("v_lshlrev_b32_e32 v103, 1, v103", [0x24CECE81]),
]
_TWO = (
    ("seven", _SEVEN_CODE, [("v100", "seven bind v100")], [("v101", "seven read v101")], [_WAIT]),
    (
        "offset",
        _OFFSET_CODE,
        [("v102", "offset bind v102"), ("s81", "offset bind s81")],
        [("v103", "offset read v103")],
        # The value read from v101 of the first region is copied into v102, where the second one binds it.
        [("copy", "front", "amdgpu-fly-mir-raw", "v_mov_b32_e32 v102, v101", [0x7ECC0365])],
    ),
)


@flyc.kernel
def _plain_two_kernel(A: fx.Tensor, C: fx.Tensor, k: fx.Int32):
    i = fx.block_idx.x * _BLOCK + fx.thread_idx.x
    x = A[i]
    C[i] = (x * 7 + k) * 2


def test_two_regions_that_pass_a_value_are_the_written_code(monkeypatch):
    _environment(monkeypatch, "gfx942")
    a = torch.zeros(_N, dtype=torch.int32)
    compiled = flyc.compile(_launcher(_two_kernel), a, torch.zeros_like(a), 37, compile_only=True)
    _assert_in_code(compiled, *_TWO)
    _assert_reported(compiled, *_TWO)
    flyc.compile(_launcher(_plain_two_kernel), a, torch.zeros_like(a), 37, compile_only=True)


@_needs_device
@pytest.mark.l2_device
@pytest.mark.parametrize("k", [37, -3])
def test_two_regions_that_pass_a_value_compute_what_the_ordinary_kernel_does(monkeypatch, k):
    _environment(monkeypatch)
    for a in _inputs():
        compiled, out = _run(_launcher(_two_kernel), a, k)
        _plain, plain_out = _run(_launcher(_plain_two_kernel), a, k)
        assert torch.equal(out, (a * 7 + k) * 2)
        assert torch.equal(out, plain_out)
        _assert_reported(compiled, *_TWO)


# ──────────────────────────────────────────────────────────────
# A region that turns off lanes 0-31 for one instruction and leaves EXEC so:
# out[i] = a[i] + 7 on lanes 32-63 of each wave, a[i] on lanes 0-31, stored by the ordinary code on every lane
# ──────────────────────────────────────────────────────────────


@flyc.kernel
def _half_kernel(A: fx.Tensor, C: fx.Tensor, k: fx.Int32):
    i = fx.block_idx.x * _BLOCK + fx.thread_idx.x
    x = A[i]
    with fx.region("half", **NONE) as r:
        r.bind("v100", x)  # line: half bind v100
        fx.rocdl.mir("S_MOV_B32", "exec_lo", 0)  # lanes 0-31 off; nothing in the region turns them on
        fx.rocdl.mir("V_ADD_U32_e32", "v100", 7, "v100")
        y = r.read("v100", fx.Int32)  # line: half read v100
    C[i] = y


@flyc.kernel
def _half_preserved_kernel(A: fx.Tensor, C: fx.Tensor, k: fx.Int32):
    i = fx.block_idx.x * _BLOCK + fx.thread_idx.x
    x = A[i]
    # The region leaves EXEC as it found it, and says so: the compiler adds nothing around it.
    with fx.region("half", preserves=("exec",), **NONE) as r:
        r.bind("v100", x)  # line: preserved bind v100
        fx.rocdl.mir("S_MOV_B64", "s[80:81]", "exec")
        fx.rocdl.mir("S_MOV_B32", "exec_lo", 0)
        fx.rocdl.mir("V_ADD_U32_e32", "v100", 7, "v100")
        fx.rocdl.mir("S_MOV_B64", "exec", "s[80:81]")
        y = r.read("v100", fx.Int32)  # line: preserved read v100
    C[i] = y


_HALF_CODE = [
    ("s_mov_b32 exec_lo, 0", [0xBEFE0080]),
    ("v_add_u32_e32 v100, 7, v100", [0x68C8C887]),
]
#: The compiler's save of EXEC in front of the region and its restore behind it, from and into the same pair.
_SAVE = ("save", "front", "amdgpu-fly-mir-raw", "s_mov_b64 s[0:1], exec", [0xBE80017E])
_RESTORE = ("restore", "behind", "amdgpu-fly-mir-raw", "s_mov_b64 exec, s[0:1]", [0xBEFE0100])
_HALF = ("half", _HALF_CODE, [("v100", "half bind v100")], [("v100", "half read v100")], [_SAVE, _WAIT, _RESTORE])
_HALF_PRESERVED_CODE = [
    ("s_mov_b64 s[80:81], exec", [0xBED0017E]),
    *_HALF_CODE,
    ("s_mov_b64 exec, s[80:81]", [0xBEFE0150]),
]
_HALF_PRESERVED = (
    "half",
    _HALF_PRESERVED_CODE,
    [("v100", "preserved bind v100")],
    [("v100", "preserved read v100")],
    [_WAIT],
)


@flyc.kernel
def _plain_half_kernel(A: fx.Tensor, C: fx.Tensor, k: fx.Int32):
    i = fx.block_idx.x * _BLOCK + fx.thread_idx.x
    x = A[i]
    C[i] = x + (fx.Int32(fx.thread_idx.x) >> 5) * 7


def _assert_saved_around(compiled, region):
    """The compiler's save of EXEC is the first thing it adds in front of ``region``, its restore the last
    thing behind it: found by kind in the report, their words directly around the region's code and the edge
    between (``_assert_in_code``)."""
    (report,) = compiled.region_reports().values()
    (raw,) = report["raw_regions"]
    kinds = [entry["kind"] for entry in raw["edge"]]
    assert "save" in kinds and "restore" in kinds
    assert raw["edge"][0]["kind"] == "save" and raw["edge"][0]["where"] == "front"
    assert raw["edge"][-1]["kind"] == "restore" and raw["edge"][-1]["where"] == "behind"
    _assert_in_code(compiled, region)


@_needs_preserves
def test_exec_a_region_leaves_changed_is_restored_behind_it(monkeypatch):
    _environment(monkeypatch, "gfx942")
    a = torch.zeros(_N, dtype=torch.int32)
    compiled = flyc.compile(_launcher(_half_kernel), a, torch.zeros_like(a), 0, compile_only=True)
    _assert_saved_around(compiled, _HALF)
    _assert_reported(compiled, _HALF, saved=["exec"])
    preserved = flyc.compile(_launcher(_half_preserved_kernel), a, torch.zeros_like(a), 0, compile_only=True)
    _assert_in_code(preserved, _HALF_PRESERVED)
    _assert_reported(preserved, _HALF_PRESERVED)
    flyc.compile(_launcher(_plain_half_kernel), a, torch.zeros_like(a), 0, compile_only=True)


@_needs_device
@_needs_preserves
@pytest.mark.l2_device
@pytest.mark.parametrize(
    "kernel, region, saved",
    [(_half_kernel, _HALF, ["exec"]), (_half_preserved_kernel, _HALF_PRESERVED, [])],
    ids=["saved", "preserved"],
)
def test_the_code_behind_a_region_that_changes_exec_runs_on_every_lane(monkeypatch, kernel, region, saved):
    _environment(monkeypatch)
    lane = torch.arange(_N, dtype=torch.int32, device="cuda") % _BLOCK
    for a in _inputs():
        compiled, out = _run(_launcher(kernel), a, 0)
        _plain, plain_out = _run(_launcher(_plain_half_kernel), a, 0)
        # Every lane is stored: lanes 0-31 with the value they had, lanes 32-63 with the instruction's.
        assert torch.equal(out, a + 7 * (lane >= 32).to(torch.int32))
        assert torch.equal(out, plain_out)
        _assert_reported(compiled, region, saved=saved)


@flyc.kernel
def _round_kernel(A: fx.Tensor, C: fx.Tensor, k: fx.Int32):
    i = fx.block_idx.x * _BLOCK + fx.thread_idx.x
    x = A[i]
    with fx.region("round", **NONE) as r:
        r.bind("v100", x)  # line: round bind v100
        fx.rocdl.mir("S_SETREG_IMM32_B32", 3, 2049)  # the field of the mode register at bit 0, 2 bits wide
        fx.rocdl.mir("V_ADD_U32_e32", "v101", 5, "v100")
        y = r.read("v101", fx.Int32)  # line: round read v101
    C[i] = y


@flyc.kernel
def _round_preserved_kernel(A: fx.Tensor, C: fx.Tensor, k: fx.Int32):
    i = fx.block_idx.x * _BLOCK + fx.thread_idx.x
    x = A[i]
    # The region says that it leaves the mode register as it found it: the compiler adds nothing for it.
    with fx.region("round", preserves=("mode",), **NONE) as r:
        r.bind("v100", x)  # line: kept bind v100
        fx.rocdl.mir("S_SETREG_IMM32_B32", 3, 2049)
        fx.rocdl.mir("V_ADD_U32_e32", "v101", 5, "v100")
        y = r.read("v101", fx.Int32)  # line: kept read v101
    C[i] = y


_ROUND_CODE = [
    ("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 2), 3", [0xBA000801, 0x00000003]),
    ("v_add_u32_e32 v101, 5, v100", [0x68CAC885]),
]
_ROUND_PRESERVED = ("round", _ROUND_CODE, [("v100", "kept bind v100")], [("v101", "kept read v101")], [_WAIT])


def _round(compiled):
    """The region "round" with what the compiler adds at its edge: the field of the mode register the region
    writes is read into a scalar register in front and written back from it behind, with the nop the
    compiler puts in front of that write. Which register holds the field is the compiler's choice, so it is
    read from the report; the form of the two instructions and their words are not."""
    (report,) = compiled.region_reports().values()
    (raw,) = report["raw_regions"]
    save = re.fullmatch(r"s_getreg_b32 s(\d+), hwreg\(HW_REG_MODE, 0, 2\)", raw["edge"][0]["asm"])
    assert save, raw["edge"]
    kept = int(save[1])
    edge = [
        ("save", "front", "amdgpu-fly-mir-raw", save[0], [0xB8800801 | kept << 16]),
        _WAIT,
        ("nop", "behind", "gcn-hazard-recognizer", "s_nop 0", [_NOP]),
        (
            "restore",
            "behind",
            "amdgpu-fly-mir-raw",
            f"s_setreg_b32 hwreg(HW_REG_MODE, 0, 2), s{kept}",
            [0xB9000801 | kept << 16],
        ),
    ]
    return ("round", _ROUND_CODE, [("v100", "round bind v100")], [("v101", "round read v101")], edge)


@_needs_preserves
def test_a_field_of_the_mode_register_a_region_writes_is_restored_behind_it(monkeypatch):
    _environment(monkeypatch, "gfx942")
    a = torch.zeros(_N, dtype=torch.int32)
    compiled = flyc.compile(_launcher(_round_kernel), a, torch.zeros_like(a), 0, compile_only=True)
    _assert_in_code(compiled, _round(compiled))
    _assert_reported(compiled, _round(compiled), saved=["mode"])
    preserved = flyc.compile(_launcher(_round_preserved_kernel), a, torch.zeros_like(a), 0, compile_only=True)
    _assert_in_code(preserved, _ROUND_PRESERVED)
    _assert_reported(preserved, _ROUND_PRESERVED)
