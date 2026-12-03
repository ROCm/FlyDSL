# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Whole kernels written on registers (``compiler="none"``), launched like any kernel and checked on the device.

Each kernel has a no-device half that runs everywhere: it compiles, its code is the written instructions and the
region report is clean. The device half compares the output with torch. Requires an LLVM build with the
fly-mir-raw patch (``rocdl.fly.mir.raw``); gfx942 encodings.
"""

import struct

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import rocdl as mlir_rocdl

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.l1b_target_dialect,
    pytest.mark.rocm_lower,
    pytest.mark.skipif(
        not hasattr(mlir_rocdl, "fly_mir_raw"),
        reason="rocdl.fly.mir.raw op not available (needs the fly-mir-raw LLVM patch)",
    ),
]

_needs_device = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm not available")

NONE = {"mode": "manual", "compiler": "none"}
#: The code reads the work-group id x (s2, behind the kernarg pointer in s[0:1]) and the work-item id x (v0).
IDS = {"launch_ids": {"workgroup": "x", "workitem": "x"}}
_GROUPS = 4
#: v_lshl_or_b32 shifts the work-group id by 6: the kernels are written for 64 work items per group.
_BLOCK = 64
_NOP = 0xBF800000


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


#: Both kernels read the kernarg pointer and the work-group id x (s[0:2]), the work-item id x and EXEC at launch.
_LAUNCH = ["s[0:2]", "v0", "exec"]


def _assert_written(compiled, code):
    """The code object holds exactly ``code``, as a compiler="none" region, and LLVM found nothing to add."""
    assert _text_words(compiled) == _words(code)
    (report,) = compiled.region_reports().values()
    # A none region is the kernel: LLVM reports it under "raw" and as no entry of "regions".
    assert report["status"] == "ok" and report["regions"] == []
    raw = report["raw"]
    assert raw["id"] == 1
    assert (raw["mode"], raw["compiler"]) == ("manual", "none")
    assert (raw["instructions"], raw["bytes"]) == (len(code), 4 * len(_words(code)))
    assert raw["findings"] == [] and raw["finding_count"] == 0 and raw["undefined_reads"] == []
    assert raw["launch_registers"] == _LAUNCH
    # No descriptor hint: the counts come from the highest registers the code names.
    assert (raw["highest_vgpr"], raw["highest_agpr"], raw["highest_sgpr"]) == (2, -1, 7)
    assert [raw["descriptor"][key]["from"] for key in ("vgprs", "agprs", "sgprs")] == ["code"] * 3


def _environment(monkeypatch, arch=None):
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    for name in ("FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT", "FLYDSL_REGION_MODE", "FLYDSL_DUMP_IR"):
        monkeypatch.delenv(name, raising=False)
    if arch:
        monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)


# ──────────────────────────────────────────────────────────────
# Straight line: out[i] = a[i] * 3 + 7
# ──────────────────────────────────────────────────────────────


@flyc.kernel
def _affine_none_kernel(A: fx.Tensor, C: fx.Tensor):
    # A tensor argument is its base pointer and a 32-bit size: A at kernarg offset 0, C at 16.
    with fx.region("affine", **NONE):
        fx.rocdl.mir("S_LOAD_DWORDX2_IMM", "s[4:5]", "s[0:1]", 0, 0)
        fx.rocdl.mir("S_LOAD_DWORDX2_IMM", "s[6:7]", "s[0:1]", 16, 0)
        fx.rocdl.mir("V_LSHL_OR_B32_e64", "v0", "s2", 6, "v0")
        fx.rocdl.mir("V_LSHLREV_B32_e32", "v1", 2, "v0")
        fx.rocdl.mir("S_WAITCNT", 0xC07F)
        fx.rocdl.mir("GLOBAL_LOAD_DWORD_SADDR", "v2", "s[4:5]", "v1", 0, 0)
        fx.rocdl.mir("S_WAITCNT", 0x0F70)
        fx.rocdl.mir("V_MUL_LO_U32_e64", "v2", "v2", 3)
        fx.rocdl.mir("V_ADD_U32_e32", "v2", 7, "v2")
        fx.rocdl.mir("GLOBAL_STORE_DWORD_SADDR", "v1", "v2", "s[6:7]", 0, 0)
        fx.rocdl.mir("S_ENDPGM", 0)


#: What ``_affine_none_kernel`` is on gfx942, one entry per written instruction.
_AFFINE_CODE = [
    ("s_load_dwordx2 s[4:5], s[0:1], 0x0", [0xC0060100, 0x00000000]),
    ("s_load_dwordx2 s[6:7], s[0:1], 0x10", [0xC0060180, 0x00000010]),
    ("v_lshl_or_b32 v0, s2, 6, v0", [0xD2000000, 0x04010C02]),
    ("v_lshlrev_b32_e32 v1, 2, v0", [0x24020082]),
    ("s_waitcnt lgkmcnt(0)", [0xBF8CC07F]),
    ("global_load_dword v2, v1, s[4:5]", [0xDC508000, 0x02040001]),
    ("s_waitcnt vmcnt(0)", [0xBF8C0F70]),
    ("v_mul_lo_u32 v2, v2, 3", [0xD2850002, 0x00010702]),
    ("v_add_u32_e32 v2, 7, v2", [0x68040487]),
    ("global_store_dword v1, v2, s[6:7]", [0xDC708000, 0x00060201]),
    ("s_endpgm", [0xBF810000]),
]


@flyc.kernel
def _affine_kernel(A: fx.Tensor, C: fx.Tensor):
    i = fx.block_idx.x * _BLOCK + fx.thread_idx.x
    C[i] = A[i] * 3 + 7


def _launcher(kernel):
    @flyc.jit
    def launch(A: fx.Tensor, C: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(_GROUPS, 1, 1), block=(_BLOCK, 1, 1), stream=stream)

    return launch


def test_straight_line_none_kernel_is_the_written_code(monkeypatch):
    _environment(monkeypatch, "gfx942")
    a = torch.zeros(_GROUPS * _BLOCK, dtype=torch.int32)
    compiled = flyc.compile[IDS](_launcher(_affine_none_kernel), a, torch.zeros_like(a), compile_only=True)
    _assert_written(compiled, _AFFINE_CODE)


@_needs_device
@pytest.mark.l2_device
def test_straight_line_none_kernel_computes_what_the_ordinary_kernel_does(monkeypatch):
    _environment(monkeypatch)
    n = _GROUPS * _BLOCK
    torch.manual_seed(0)
    inputs = [
        torch.randint(-(2**28), 2**28, (n,), dtype=torch.int32, device="cuda"),
        torch.arange(-n // 2, n - n // 2, dtype=torch.int32, device="cuda"),
    ]
    for a in inputs:
        none_out = torch.full_like(a, -1)
        compiled = flyc.compile[IDS](_launcher(_affine_none_kernel), a, none_out, torch.cuda.current_stream())
        plain_out = torch.full_like(a, -1)
        flyc.compile(_launcher(_affine_kernel), a, plain_out, torch.cuda.current_stream())
        torch.cuda.synchronize()
        assert torch.equal(none_out, a * 3 + 7)
        assert torch.equal(none_out, plain_out)
        _assert_written(compiled, _AFFINE_CODE)


# ──────────────────────────────────────────────────────────────
# Loop, label, branches: out[i] = i * n (+ 1000 when flag is set)
# ──────────────────────────────────────────────────────────────

_FLAG_ADDS = 1000


@flyc.kernel
def _loop_none_kernel(C: fx.Tensor, n: fx.Int32, flag: fx.Int32):
    # C at kernarg offset 0, n at 12 and flag at 16, loaded as one pair. The loop runs at least once: n >= 1.
    with fx.region("loop", **NONE) as r:
        fx.rocdl.mir("S_LOAD_DWORDX2_IMM", "s[4:5]", "s[0:1]", 0, 0)
        fx.rocdl.mir("S_LOAD_DWORDX2_IMM", "s[6:7]", "s[0:1]", 12, 0)
        fx.rocdl.mir("V_LSHL_OR_B32_e64", "v0", "s2", 6, "v0")
        fx.rocdl.mir("V_MOV_B32_e32", "v1", 0)
        fx.rocdl.mir("S_WAITCNT", 0xC07F)
        r.label("again")
        fx.rocdl.mir("V_ADD_U32_e32", "v1", "v0", "v1")
        fx.rocdl.mir("S_SUB_U32", "s6", "s6", 1)
        fx.rocdl.mir("S_CMP_LG_U32", "s6", 0)
        fx.rocdl.mir("S_CBRANCH_SCC1", "again")
        # flag is a kernel argument, the same for every lane: a branch of the wave, no per-lane control flow.
        fx.rocdl.mir("S_CMP_EQ_U32", "s7", 0)
        fx.rocdl.mir("S_CBRANCH_SCC1", "store")
        fx.rocdl.mir("V_ADD_U32_e32", "v1", _FLAG_ADDS, "v1")
        r.label("store")
        fx.rocdl.mir("V_LSHLREV_B32_e32", "v2", 2, "v0")
        fx.rocdl.mir("GLOBAL_STORE_DWORD_SADDR", "v2", "v1", "s[4:5]", 0, 0)
        fx.rocdl.mir("S_ENDPGM", 0)


_LOOP_CODE = [
    ("s_load_dwordx2 s[4:5], s[0:1], 0x0", [0xC0060100, 0x00000000]),
    ("s_load_dwordx2 s[6:7], s[0:1], 0xc", [0xC0060180, 0x0000000C]),
    ("v_lshl_or_b32 v0, s2, 6, v0", [0xD2000000, 0x04010C02]),
    ("v_mov_b32_e32 v1, 0", [0x7E020280]),
    ("s_waitcnt lgkmcnt(0)", [0xBF8CC07F]),
    ("v_add_u32_e32 v1, v0, v1", [0x68020300]),
    ("s_sub_u32 s6, s6, 1", [0x80868106]),
    ("s_cmp_lg_u32 s6, 0", [0xBF078006]),
    ("s_cbranch_scc1 -4", [0xBF85FFFC]),
    ("s_cmp_eq_u32 s7, 0", [0xBF068007]),
    ("s_cbranch_scc1 2", [0xBF850002]),
    ("v_add_u32_e32 v1, 0x3e8, v1", [0x680202FF, 0x000003E8]),
    ("v_lshlrev_b32_e32 v2, 2, v0", [0x24040082]),
    ("global_store_dword v2, v1, s[4:5]", [0xDC708000, 0x00040102]),
    ("s_endpgm", [0xBF810000]),
]


@flyc.jit
def _loop_launch(C: fx.Tensor, n: fx.Int32, flag: fx.Int32, stream: fx.Stream = fx.Stream(None)):
    _loop_none_kernel(C, n, flag).launch(grid=(_GROUPS, 1, 1), block=(_BLOCK, 1, 1), stream=stream)


def test_loop_none_kernel_is_the_written_code(monkeypatch):
    _environment(monkeypatch, "gfx942")
    c = torch.zeros(_GROUPS * _BLOCK, dtype=torch.int32)
    compiled = flyc.compile[IDS](_loop_launch, c, 3, 1, compile_only=True)
    _assert_written(compiled, _LOOP_CODE)


@_needs_device
@pytest.mark.l2_device
@pytest.mark.parametrize("count", [1, 5])
@pytest.mark.parametrize("flag", [0, 1])
def test_loop_none_kernel_counts_and_branches_on_the_device(monkeypatch, count, flag):
    _environment(monkeypatch)
    i = torch.arange(_GROUPS * _BLOCK, dtype=torch.int32, device="cuda")
    out = torch.full_like(i, -1)
    compiled = flyc.compile[IDS](_loop_launch, out, count, flag, torch.cuda.current_stream())
    torch.cuda.synchronize()
    assert torch.equal(out, i * count + _FLAG_ADDS * flag)
    _assert_written(compiled, _LOOP_CODE)
