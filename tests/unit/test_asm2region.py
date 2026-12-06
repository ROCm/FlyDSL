# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""tools/asm2region.py: a fragment of assembly lifted into a ``compiler="check"`` region and compiled again.

Compile-only, so no device is needed. Two fragments: 16 instructions and 4
waits of the preshuffle GEMM on gfx942 (LDS reads, MFMAs and two buffer
loads), and 16 instructions written by hand that read or write SCC, VCC or M0
(gfx950).
"""

import ast
import importlib.util
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

import flydsl
import flydsl.compiler as flyc
from flydsl._mlir.dialects import rocdl as mlir_rocdl
from flydsl.compiler import region_report as rr

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.l1b_target_dialect,
    pytest.mark.rocm_lower,
    pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir"), reason="needs the fly-machine-op LLVM patch"),
]

REPO_ROOT = Path(__file__).resolve().parents[2]

# A hot-loop listing: one instruction per line, "~" in front of waits and nops.
FRAGMENT = """\
# hot-loop listing v1: instruction order and registers; '~' lines are waits and nops (compared separately)
# function=gemm_kernel_0 arch=gfx942
ds_read_b128 v[80:83], v66 offset:16384
ds_read_b128 v[84:87], v66 offset:18432
~ s_waitcnt vmcnt(3) lgkmcnt(1)
v_mfma_f32_16x16x16_f16 v[60:63], v[80:81], v[116:117], v[60:63]
v_mfma_f32_16x16x16_f16 v[60:63], v[82:83], v[118:119], v[60:63]
ds_read_b128 v[100:103], v66 offset:20480
~ s_waitcnt vmcnt(2)
v_mfma_f32_16x16x16_f16 v[48:51], v[80:81], v[124:125], v[48:51]
ds_read_b128 v[104:107], v66 offset:22528
~ s_waitcnt lgkmcnt(2)
v_mfma_f32_16x16x16_f16 v[44:47], v[84:85], v[116:117], v[44:47]
v_mfma_f32_16x16x16_f16 v[48:51], v[82:83], v[126:127], v[48:51]
buffer_load_dwordx4 v[120:123], v75, s[16:19], s9 offen
v_mfma_f32_16x16x16_f16 v[44:47], v[86:87], v[118:119], v[44:47]
v_mfma_f32_16x16x16_f16 v[36:39], v[84:85], v[124:125], v[36:39]
ds_read_b128 v[112:115], v66 offset:24576
~ s_waitcnt lgkmcnt(2)
v_mfma_f32_16x16x16_f16 v[80:83], v[100:101], v[116:117], v[88:91]
v_mfma_f32_16x16x16_f16 v[36:39], v[86:87], v[126:127], v[36:39]
buffer_load_dwordx4 v[128:131], v74, s[16:19], s9 offen
"""

# Written by hand, cut from no code object: the forms in which an instruction reads or writes VCC, SCC or
# M0, a lane mask in two scalar registers, a carry that nothing reads, two loads into LDS and an LDS read.
CARRIED = """\
v_cmp_lt_i32_e32 vcc, v1, v2
v_cndmask_b32_e32 v3, v1, v2, vcc
v_add_co_u32_e32 v4, vcc, v1, v2
v_addc_co_u32_e32 v5, vcc, v1, v2, vcc
v_cmp_gt_i32_e64 s[2:3], v1, v2
v_cndmask_b32_e64 v6, v1, v2, s[2:3]
s_cmp_lt_i32 s6, 0
s_cselect_b32 s5, s6, s7
s_add_u32 s8, s6, s7
s_addc_u32 s9, s6, 0
v_mad_u64_u32 v[8:9], s[10:11], v1, v2, v[12:13]
s_mov_b32 m0, s16
buffer_load_dwordx4 v20, s[20:23], s17 offen lds
s_add_u32 m0, 0x1000, m0
buffer_load_dwordx4 v21, s[20:23], s17 offen lds
ds_read_b128 v[24:27], v22
"""


# Spellings and operand forms that need a mapping (gfx942): the gfx940
# names of bf16 MFMAs, the destination op_sel of v_cvt_pk_fp8_f32, ds_swizzle macros, s_buffer_load and the
# SGPR offset forms of scalar loads, a float constant in a 64-bit operand, a packed operand of which op_sel_hi
# reads one word only (s5 is not read there; another instruction reads it).
MAPPED = """\
v_mfma_f32_16x16x16_bf16 v[0:3], v[4:5], v[6:7], v[0:3]
v_mfma_f32_32x32x4_2b_bf16 v[32:63], v[4:5], v[6:7], 0
v_cvt_pk_fp8_f32 v10, v11, v12
v_cvt_pk_fp8_f32 v10, v13, v14 op_sel:[0,0,1]
ds_swizzle_b32 v15, v16 offset:swizzle(SWAP,16)
ds_swizzle_b32 v17, v16 offset:swizzle(QUAD_PERM,1,0,3,2)
ds_swizzle_b32 v18, v16 offset:swizzle(BITMASK_PERM,"01pip")
ds_swizzle_b32 v19, v16 offset:swizzle(BROADCAST,8,3)
s_buffer_load_dword s20, s[8:11], 0x10
s_buffer_load_dword s21, s[8:11], s22 offset:0x20
s_buffer_load_dwordx2 s[26:27], s[8:11], s22
s_load_dwordx2 s[24:25], s[0:1], s22 offset:0x8
v_pk_mul_f32 v[20:21], v[20:21], s[4:5] op_sel_hi:[1,0]
v_pk_add_f32 v[22:23], v[22:23], 1.0 op_sel_hi:[1,0]
v_add_f64 v[24:25], v[26:27], 1.0
s_add_u32 s30, s5, 1
"""

# Written by hand: one line per further form the lifter maps (gfx942). DPP row_newbcast with the old value of
# the destination, one with bound_ctrl and partial masks; global and buffer atomics with and without return; a
# scalar store; SMFMAC; v_writelane with an SGPR value and with a constant one; d16 loads and a d16 store (lo and
# hi); SDWA dst_unused:UNUSED_PRESERVE under dst_sel:DWORD (written as UNUSED_PAD: the same result); v_nop
# (written as s_nop 0); a global load into LDS, whose address M0 holds.
FORMS = """\
ds_read_u8_d16_hi v44, v18 offset:40
v_writelane_b32 v57, s41, 5
v_add_f32_dpp v27, v19, v33 row_newbcast:6 row_mask:0xf bank_mask:0xf
s_mov_b32 m0, s45
v_mov_b32_dpp v31, v50 row_newbcast:11 row_mask:0xf bank_mask:0xf
buffer_atomic_smax v41, v19, s[24:27], 0 idxen offset:12 sc0
global_atomic_umax v[4:5], v27, off offset:72
buffer_load_ubyte_d16 v35, v12, s[24:27], s3 offen offset:6
v_max_u32_dpp v52, v31, v57 row_newbcast:2 row_mask:0xa bank_mask:0x5 bound_ctrl:1
v_nop
global_atomic_pk_add_bf16 v18, v52, s[50:51]
s_store_dwordx2 s[34:35], s[50:51], s9 glc
global_atomic_smin v60, v12, v27, s[50:51] offset:-16 sc0 nt
v_smfmac_i32_16x16x64_i8 v[20:23], v[46:47], v[8:11], v31 abid:1
buffer_atomic_xor v53, v12, s[24:27], s3 offen offset:20
global_load_sbyte_d16_hi v26, v12, s[50:51] offset:-8
v_writelane_b32 v29, -3, s6
buffer_store_byte_d16_hi v44, v12, s[24:27], 0 offen
v_cvt_f32_u32_sdwa v49, v53 dst_sel:DWORD dst_unused:UNUSED_PRESERVE src0_sel:WORD_1
global_load_lds_ushort v[38:39], off
"""

# What mir cannot write as it stands (no compile): EXEC as a destination and as a source, a half of EXEC as a
# source and a half of VCC as a destination, VGPR indexing, an aperture register, an s_setvskip range (a uniform if
# for the driver), SDWA UNUSED_PRESERVE under a partial dst_sel, a flat load (FLAT_SCR); each with its reason and,
# where one exists, its rewrite. Between them, written lines: a scalar atomic, the line the range skips, and two
# vector lines, of which the last reads a result of the EXEC half's line.
LIMITS = """\
v_cvt_f32_u32_e32 v3, s12
s_mov_b64 exec, s[44:45]
v_mbcnt_hi_u32_b32 v5, exec_hi, v7
s_set_gpr_idx_on s57, gpr_idx(SRC0,DST)
v_writelane_b32 v19, s27, 2
s_set_gpr_idx_off
s_mov_b64 s[18:19], src_private_base
s_atomic_umax s70, s[48:49], s23
s_setvskip s51, 3
global_atomic_xor v24, v9, s[2:3] offset:40
s_setvskip 8, 2
v_not_b32_sdwa v96, v97 dst_sel:BYTE_1 dst_unused:UNUSED_PRESERVE src0_sel:WORD_1
s_xor_b64 s[16:17], exec, s[36:37]
flat_load_dwordx2 v[30:31], v[6:7] offset:24 sc1
s_mov_b32 vcc_hi, s9
v_sub_u32_e32 v2, v5, v3
"""

# A prologue: an unwritten line (it writes EXEC) whose result a written one reads, a wide load whose middle
# words are overwritten, and a loop counter's start value that only the loop's control reads (s8).
PROLOGUE = """\
s_and_saveexec_b64 s[2:3], s[20:21]
s_add_u32 s16, s2, 1
s_load_dwordx8 s[4:11], s[0:1], 0x0
s_mov_b32 s7, 5
s_mov_b32 s8, -1
s_add_u32 s12, s6, s9
"""


# A prologue pattern: a wide kernarg load whose middle words (s7, s8) are read, then overwritten,
# while the words on both sides are still read behind them.
WIDE = """\
s_load_dwordx8 s[4:11], s[0:1], 0x0
~ s_waitcnt lgkmcnt(0)
s_and_b32 s13, s7, 0xffff
s_mov_b32 s16, s8
s_mul_i32 s7, s2, 0x82000
s_mul_i32 s8, s3, 0x208000
s_add_u32 s12, s6, s9
s_add_u32 s14, s10, s7
s_add_u32 s15, s11, s8
s_add_u32 s17, s4, s5
"""


# The gfx950 forms: swaps
# that write both of their registers, a bit set that keeps the other bits, an FP4 conversion that keeps the
# other bytes of its destination and selects one with op_sel.
GFX950 = """\
v_add_f32_e32 v35, v1, v2
v_add_f32_e32 v36, v3, v4
s_nop 1
v_permlane32_swap_b32_e64 v35, v36 bound_ctrl:1
s_nop 1
v_permlane16_swap_b32_e32 v35, v36
v_swap_b32 v4, v6
s_mov_b32 s5, 0x27000
s_bitset1_b32 s5, 8
v_cvt_scalef32_pk_fp4_bf16 v26, v2, v32
v_cvt_scalef32_pk_fp4_bf16 v26, v3, v32 op_sel:[0,0,1,0]
"""


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# A compile with this hint writes the names and operand classes of the machine instructions of the LLVM
# in use, for the arch it compiles for.
WRITE_LIST = """\
import sys

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.llvm_options import internal_llvm_options


@flyc.kernel
def kernel(A: fx.Pointer):
    tid = fx.thread_idx.x
    A[tid] = tid


@flyc.jit
def launch(A: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
    kernel(A).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)


buf = torch.zeros(64, dtype=torch.int32)
with internal_llvm_options({"amdgpu-fly-machine-op": True, "amdgpu-fly-machine-op-list": sys.argv[1]}):
    flyc.compile(launch, flyc.from_c_void_p(fx.Int32, buf.data_ptr()), compile_only=True)
"""


def _instruction_list(tmp_path: Path, arch: str) -> Path:
    """The instruction list for ``arch``. LLVM writes it once per process, so a process of its own makes it."""
    script, names = tmp_path / "write_list.py", tmp_path / f"mi-list-{arch}.tsv"
    if names.exists():  # made by an earlier lift of the test
        return names
    script.write_text(WRITE_LIST)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    env.update(FLYDSL_GPU_ARCH=arch, FLYDSL_RUNTIME_CACHE_DIR=str(tmp_path / "list-cache"), COMPILE_ONLY="1")
    done = subprocess.run([sys.executable, str(script), str(names)], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    return names


def _lift(monkeypatch, tmp_path, arch, text, name, *options):
    """Lift ``text`` for ``arch`` with the asm2region ``options``: the region's source and the generated test case."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("COMPILE_ONLY", "1")
    for variable in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))  # the generated test kernel adds its directory

    names = _instruction_list(tmp_path, arch)
    assert names.stat().st_size > 0, "the compile did not write the instruction list"
    listing = tmp_path / f"{name}.lst"
    listing.write_text(text)
    tool = _load(REPO_ROOT / "tools" / "asm2region.py", "asm2region_tool")
    out = tmp_path / "lifted"
    arguments = [str(listing), "--arch", arch, "--out", str(out), "--name", name, "--oplist", str(names)]
    assert tool.main(arguments + ["--test-kernel", *options]) == 0
    source = (out / f"{name}_region.py").read_text()
    return source, _load(out / f"{name}_test.py", f"{name}_test")


def _compile(case, name, level=("manual", "check")):
    """Compile a generated test case: the report of the region ``name``, at the level (mode, compiler)."""
    inputs = case.make_inputs()
    compiled = flyc.compile(case.JIT, *inputs["args"], compile_only=True)
    (report,) = compiled.region_reports().values()
    assert report["status"] == "ok"
    (region,) = [r for r in report["regions"] if r.get("name") == name]
    assert (region["mode"], region["compiler"], region["status"]) == (*level, "ok")
    return region


def _lift_and_compile(monkeypatch, tmp_path, arch, text, name, hazards):
    """Lift ``text`` for ``arch`` into a check region with ``--hazards``, compile the generated test kernel; the
    region's source and its report."""
    source, case = _lift(monkeypatch, tmp_path, arch, text, name, "--hazards", hazards)
    assert 'mode="manual", compiler="check"' in source
    return source, _compile(case, name)


def test_a_lifted_fragment_compiles_to_the_listing_it_was_lifted_from(monkeypatch, tmp_path):
    # hazards="error": a wait or nop the compiler needed and the listing lacks would refuse the compile
    source, region = _lift_and_compile(monkeypatch, tmp_path, "gfx942", FRAGMENT, "frag", "error")
    assert source.count("fx.rocdl.mir(") == 16
    # What was emitted is the listing: instructions, registers, and the waits, which the region writes itself.
    expected = [line.removeprefix("~ ") for line in FRAGMENT.splitlines() if not line.startswith("#")]
    assert rr.lock_lines(region, kind="literal") == expected
    assert {pad["origin"] for pad in region["added_lines"]} == {"author"}


def test_a_lifted_fragment_that_reads_and_writes_scc_vcc_and_m0(monkeypatch, tmp_path):
    """The value of SCC, VCC or M0 goes to its reader by keyword; a flag that is written is one more result."""
    # The fragment was written without the wait states gfx950 wants behind a write of VCC or M0: the
    # compiler adds them, as the region lifted with --hazards fix lets it.
    source, region = _lift_and_compile(monkeypatch, tmp_path, "gfx950", CARRIED, "carried", "fix")
    assert source.count("fx.rocdl.mir(") == 16
    for written in (
        '"V_CNDMASK_B32_e32", in_v1, in_v2, vcc=vcc_1',
        '"V_ADD_CO_U32_e32", in_v1, in_v2, type=(fx.Int32, fx.Boolean), out=(V[4], None)',
        '"S_CSELECT_B32", in_s6, in_s7, scc=scc_1',
        '"S_ADDC_U32", in_s6, 0, scc=scc_2',
        '"V_MAD_U64_U32_e64", in_v1, in_v2, in_v12_13, type=(W2, W2), out=(V[8:10], SG[10:12])',
        'm0_1 = fx.rocdl.mir("S_MOV_B32", in_s16, type=fx.Int32',
        'm0_2 = fx.rocdl.mir("S_ADD_U32", 4096, m0_1, type=fx.Int32',
        "False, False, m0=m0_2, alias=(lds_loads, lds_accesses)",
    ):
        assert written in source, written

    # Every instruction of the listing is emitted as written, in its order; the compiler added nops only.
    lines = rr.lock_lines(region, kind="literal")
    assert [line for line in lines if not line.startswith("~ ")] == CARRIED.splitlines()
    assert region["added_lines"] and all(
        pad["origin"] == "compiler" and pad["asm"].startswith("s_nop") for pad in region["added_lines"]
    )


def test_the_spellings_and_operand_forms_that_need_a_mapping_are_lifted_and_emitted_back(monkeypatch, tmp_path):
    """Each line is lifted, and the region emits it back as written (the compiler may only add waits and nops)."""
    source, region = _lift_and_compile(monkeypatch, tmp_path, "gfx942", MAPPED, "mapped", "fix")
    assert source.count("fx.rocdl.mir(") == len(MAPPED.splitlines())
    for written in (
        '"V_MFMA_F32_16X16X16BF16_1K_vgprcd_e64"',
        '"V_MFMA_F32_32X32X4BF16_1K_vgprcd_e64"',
        '"V_CVT_PK_FP8_F32_e64", 8, in_v13, 0, in_v14, v10_1, 0',  # DST_OP_SEL in src0_modifiers
        '"DS_SWIZZLE_B32", in_v16, 16415,',  # swizzle(SWAP,16) = 0x401f
        '"S_BUFFER_LOAD_DWORD_SGPR_IMM", in_s8_11, in_s22, 32, 0',
        "fx.Vector.from_elements([in_s4, _unread_word()], fx.Int32)",
        "fx.Int64(1065353216)",  # 1.0 in a packed f32 operand: the f32 pattern
    ):
        assert written in source, written
    lines = rr.lock_lines(region, kind="literal")
    assert [line for line in lines if not line.startswith("~ ")] == MAPPED.splitlines()


def test_a_wide_load_whose_middle_words_are_overwritten_stays_as_written(monkeypatch, tmp_path):
    """The load is not split: the region returns only the words that survive, and the plan checks each word."""
    source, region = _lift_and_compile(monkeypatch, tmp_path, "gfx942", WIDE, "wide", "error")
    assert '"S_LOAD_DWORDX8_IMM", in_s0_1, 0, 0, type=W8, out=SG[4:12]' in source
    assert rr.lock_lines(region, kind="literal") == [line.removeprefix("~ ") for line in WIDE.splitlines()]


def test_dpp_atomic_scalar_store_smfmac_writelane_d16_sdwa_and_lds_load_forms_are_mapped(monkeypatch, tmp_path):
    """Each line is lifted and emitted back as written; two are rewritten to a line with the same result."""
    # made-up live-ins: the compiler may add hazard nops and waits (--hazards fix)
    source, region = _lift_and_compile(monkeypatch, tmp_path, "gfx942", FORMS, "forms", "fix")
    assert source.count("fx.rocdl.mir(") == len(FORMS.splitlines()) - 1  # v_nop is a wait state
    for written in (
        '"V_ADD_F32_dpp", in_v27, in_v19, in_v33, 342, 15, 15, 0,',  # row_newbcast:6 = 0x150 + 6
        '"V_MAX_U32_dpp", in_v52, v31_1, v57_1, 338, 10, 5, 1,',
        'fx.rocdl.mir("GLOBAL_ATOMIC_PK_ADD_BF16_SADDR", in_v18, v52_1, in_s50_51, 0, 0)',
        '"GLOBAL_ATOMIC_SMIN_SADDR_RTN", in_v12, v27_1, in_s50_51, -16, 3, type=fx.Int32, out=V[60]',
        'fx.rocdl.mir("BUFFER_ATOMIC_XOR_OFFEN", in_v53, in_v12, in_s24_27, in_s3, 20, 0)',
        '"BUFFER_ATOMIC_SMAX_IDXEN_RTN", in_v41, in_v19, in_s24_27, 0, 12, 1, type=fx.Int32, out=V[41]',
        'fx.rocdl.mir("S_STORE_DWORDX2_SGPR", in_s34_35, in_s50_51, in_s9, 1)',
        '"V_SMFMAC_I32_16X16X64_I8_e64", in_v46_47, in_v8_11, v31_1, 0, 1, in_v20_23, type=W4',
        '"V_WRITELANE_B32", in_s41, 5, in_v57, type=fx.Int32',  # the old value: lanes not written keep it
        '"BUFFER_LOAD_UBYTE_D16_OFFEN", in_v12, in_s24_27, in_s3, 6, 0, False, in_v35, type=fx.Int32',
        '"GLOBAL_LOAD_SBYTE_D16_HI_SADDR", in_s50_51, in_v12, -8, 0, in_v26, type=fx.Int32',
        '"DS_READ_U8_D16_HI", in_v18, 40, False, in_v44,',
        '"V_CVT_F32_U32_sdwa", in_v53, 6, 0, 5, type=fx.Int32',  # dst_unused 0: UNUSED_PAD
        "fx.rocdl.s_nop(0)  # v_nop",
        '"GLOBAL_LOAD_LDS_USHORT", in_v38_39, 0, 0, False, m0=m0_1,',
    ):
        assert written in source, written
    expected = [line.replace("UNUSED_PRESERVE", "UNUSED_PAD") for line in FORMS.splitlines()]
    expected[expected.index("v_nop")] = "s_nop 0"
    lines = rr.lock_lines(region, kind="literal")
    assert [line for line in lines if not line.startswith("~ ")] == expected


def test_the_mappings_the_gfx950_reversals_needed(monkeypatch, tmp_path):
    """Each line is lifted (none is a gap, none stops the lift) and emitted back as written. The sources follow
    LLVM's ties: v_swap_b32 vA, vB reads (vB, vA), a permlane swap (vA, vB); s_bitset1 and the FP4 conversion read
    the old value of their destination, the conversion's op_sel:[0,0,1,0] is that source's op_sel bit."""
    # made-up live-ins: the compiler may add hazard nops (--hazards fix)
    source, region = _lift_and_compile(monkeypatch, tmp_path, "gfx950", GFX950, "g950", "fix")
    assert "NOT WRITTEN" not in source
    for written in (
        '"V_PERMLANE32_SWAP_B32_e64", v35_1, v36_1, 0, 1, type=(fx.Int32, fx.Int32), out=(V[35], V[36])',
        '"V_PERMLANE16_SWAP_B32_e32", v35_2, v36_2, type=(fx.Int32, fx.Int32), out=(V[35], V[36])',
        '"V_SWAP_B32", in_v6, in_v4, type=(fx.Int32, fx.Int32), out=(V[4], V[6])',
        '"S_BITSET1_B32", 8, s5_1, type=fx.Int32, out=SG[5]',
        '"V_CVT_SCALEF32_PK_FP4_BF16_e64", 0, in_v2, 0, in_v32, 0, in_v26, 0, type=fx.Int32, out=V[26]',
        '"V_CVT_SCALEF32_PK_FP4_BF16_e64", 0, in_v3, 0, in_v32, 4, v26_1, 0, type=fx.Int32, out=V[26]',
    ):
        assert written in source, written
    lines = rr.lock_lines(region, kind="literal")
    assert [line for line in lines if not line.startswith("~ ")] == GFX950.splitlines()


def test_what_mir_cannot_write_is_reported_with_its_reason_and_rewrite(tmp_path):
    """No compile of the region: the reason of every unwritten line, the rewrites, and the s_setvskip markers."""
    names = _instruction_list(tmp_path, "gfx942")
    tool = _load(REPO_ROOT / "tools" / "asm2region.py", "asm2region_tool")
    listing = tmp_path / "limits.lst"
    listing.write_text(LIMITS)
    out = tmp_path / "out"
    assert tool.main([str(listing), "--out", str(out), "--name", "lim", "--oplist", str(names)]) == 0
    data = json.loads((out / "lim_report.json").read_text())
    reasons = {g["asm"].split()[0] + ("" if g["k"] != 4 else "@idx"): g["reason"] for g in data["gaps"]}
    assert reasons == {
        "s_setvskip": "vskip",
        "s_set_gpr_idx_on": "vgpr-index",
        "v_writelane_b32@idx": "vgpr-index",  # relative to the index: not written as v19
        "s_set_gpr_idx_off": "vgpr-index",
        "v_not_b32_sdwa": "tied-preserve",
        "v_mbcnt_hi_u32_b32": "register-half",
        "s_mov_b32": "register-half",
        "s_xor_b64": "special-register",
        "s_mov_b64": "special-register",  # src_private_base; the EXEC write is above
        "flat_load_dwordx2": "implicit-read",
    }
    gaps = {g["k"]: g for g in data["gaps"]}
    assert gaps[1]["reason"] == "exec-write"
    # s_setvskip: never an mir; the range and the region of its skipped line are marked for the driver (8, 2
    # closes the range: bit 2 of 8 is clear)
    assert gaps[8]["vskip"] == {"sreg": "s51", "bit": 3} and gaps[10]["vskip"] == {"off": True}
    assert data["vskip_ranges"] == [{"on": 8, "off": 10, "sreg": "s51", "bit": 3, "skipped": [9], "always": []}]
    skipped = [p for p in data["pieces"] if p.get("skip_if")]
    assert [(p["first_line"], p["skip_if"]) for p in skipped] == [(9, {"sreg": "s51", "bit": 3})]
    assert "SKIP_IF = {'sreg': 's51', 'bit': 3}" in (out / f"{skipped[0]['name']}_region.py").read_text()
    # the rewrites: a merge with the old value, EXEC from the mask of the active lanes, a global load
    assert '"V_BFI_B32_e64", 0xff00, new, G.get(R, "v96")' in gaps[11]["rewrite"]
    assert "(fx.rocdl.exec_mask() >> 32).to(fx.Int32)" in gaps[2]["rewrite"]
    assert 'w0, w1 = fx.rocdl.mir("S_XOR_B64", fx.rocdl.exec_mask(), G.get(R, "s[36:37]")' in gaps[12]["rewrite"]
    assert gaps[12]["rewrite"].endswith('G.put(R, "s[16:17]", w0)\nG.put(R, "scc", w1)')
    assert '"GLOBAL_LOAD_DWORDX2", G.get(R, "v[6:7]"), 24, 16' in gaps[13]["rewrite"]
    # VGPR indexing: v19 + the index is element i of v19..v97 (the highest VGPR named) as one fx.Vector
    # M0 as s_set_gpr_idx_on s57, gpr_idx(SRC0,DST) leaves it
    assert '| (G.get(R, "s57") & 0xFF) | 0x9000' in gaps[3]["rewrite"]
    for written in (
        'rel_v19 = fx.Vector.from_elements([G.get(R, f"v{19 + k}") for k in range(79)], fx.Int32)',
        'new = fx.rocdl.mir("V_WRITELANE_B32", G.get(R, "s27"), 2, rel_v19[i], type=fx.Int32)',
        "rel_v19 = fx.Vector(vector.insert(new.ir_value(), rel_v19, [fx.Index(i).ir_value()],",
        '[G.put(R, f"v{19 + k}", rel_v19[k]) for k in range(79)]',
    ):
        assert written in gaps[4]["rewrite"], written
    # src_private_base: the flat address of private address 0
    assert "llvm.inttoptr(llvm.PointerType.get(5)" in gaps[6]["rewrite"]
    put = 'G.put(R, "s[18:19]", fx.rocdl.mir("S_MOV_B64", aperture, type=fx.Vector[fx.Int32, 2]))'
    assert put in gaps[6]["rewrite"]
    assert not any("TODO" in (g.get("rewrite") or "") for g in data["gaps"])
    # one register-file convention: G.get / G.put by register text (the glue of asm2kernel.py), never R[...]
    assert not any('R["' in (g.get("rewrite") or "") for g in data["gaps"])
    # a scalar atomic is written (the LLVM side still has to give it a memory operand it accepts)
    region = "".join(p.read_text() for p in out.glob("lim_p*_region.py"))
    assert '"S_ATOMIC_UMAX_SGPR", in_s70, in_s48_49, in_s23, 0)' in region


def test_live_ins_live_outs_and_the_live_out_option(tmp_path):
    """No compile: what the generated region takes and returns."""
    tool = _load(REPO_ROOT / "tools" / "asm2region.py", "asm2region_tool")
    names = tmp_path / "ops.tsv"  # the three instructions of PROLOGUE the lifter writes, in the list's format
    names.write_text(
        "S_ADD_U32\tok\tSReg_32 = (SReg_32, SReg_32)\t\tresults+=SCC\n"
        "S_MOV_B32\tok\tSReg_32 = (SReg_32)\t\n"
        "S_LOAD_DWORDX8_IMM\tok\tSReg_256 = (SReg_64, imm, imm)\tside-effects\n"
    )
    listing = tmp_path / "pro.lst"
    listing.write_text(PROLOGUE)

    def lift(*extra):
        out = tmp_path / f"out{len(extra)}"
        assert tool.main([str(listing), "--out", str(out), "--name", "pro", "--oplist", str(names), *extra]) == 0
        module = _load(out / "pro_region.py", f"pro_region_{len(extra)}")
        return module, (out / "pro_region.py").read_text()

    module, source = lift()
    # The unwritten line's result that a written line reads is a live-in like the others; what only the
    # unwritten line reads (s[20:21]) is not.
    assert module.LIVE_IN == [("in_s0_1", "s[0:1]", 2), ("gap0_s2", "s[2:3]", 2)]
    # What is left of s[4:11] behind the overwritten s7, s8: two runs, each with its own key.
    outs = {key: (regs, n) for key, regs, n, _inside in module.LIVE_OUT}
    assert outs["s4_1"] == ("s[4:6]", 3) and outs["s4_1_w5"] == ("s[9:11]", 3)
    assert '"s4_1": s4_1[0:3]' in source and '"s4_1_w5": s4_1[5:8]' in source

    # Behind the fragment only s[9:11], s12, s16 and s7 are read: the start value in s8 is left to FlyDSL's
    # loop, and LIVE_OUT lists only what is read behind.
    module, source = lift("--live-out", "s[9:11],s12,s16,s7")
    assert "# read only by control flow, left to FlyDSL: s_mov_b32 s8, -1" in source
    assert [key for key, *_ in module.LIVE_OUT] == ["s16_1", "s4_1_w5", "s7_1", "s12_1"]


def test_vcc_as_an_explicit_operand_and_destination(tmp_path):
    """No compile: a lane mask chain through VCC is
    written as it stands, VCC read as an operand and written as a destination."""
    tool = _load(REPO_ROOT / "tools" / "asm2region.py", "asm2region_tool")
    names = tmp_path / "ops.tsv"
    names.write_text(
        "V_CMP_LT_F32_e32\tok\t(VS_32, VGPR_32)\t\tresults+=VCC\n"
        "S_OR_B64\tok\tSReg_64 = (SReg_64_Encodable, SReg_64_Encodable)\t\tresults+=SCC\n"
        "S_AND_B64\tok\tSReg_64 = (SReg_64_Encodable, SReg_64_Encodable)\t\tresults+=SCC\n"
        "V_CNDMASK_B32_e32\tok\tVGPR_32 = (VS_32, VGPR_32)\t\toperands+=VCC\n"
    )
    listing = tmp_path / "chain.lst"
    listing.write_text(
        "v_cmp_lt_f32_e32 vcc, v12, v18\n"
        "s_or_b64 vcc, vcc, s[4:5]\n"
        "v_cndmask_b32_e32 v12, v12, v18, vcc\n"
        "s_and_b64 s[6:7], s[6:7], vcc\n"
    )
    out = tmp_path / "out"
    assert tool.main([str(listing), "--out", str(out), "--name", "chain", "--oplist", str(names)]) == 0
    source = (out / "chain_region.py").read_text()
    assert source.count("fx.rocdl.mir(") == 4 and "NOT WRITTEN" not in source
    for written in (
        'vcc_1 = fx.rocdl.mir("V_CMP_LT_F32_e32", in_v12, in_v18, type=fx.Boolean',
        # read implicitly behind (vcc=, one bit per lane) and as an operand: a Boolean written to VCC
        'vcc_2 = fx.rocdl.mir("S_OR_B64", vcc_1, in_s4_5, type=fx.Boolean, out="vcc"',
        '"V_CNDMASK_B32_e32", in_v12, in_v18, vcc=vcc_2,',
        '"S_AND_B64", in_s6_7, vcc_2, type=W2, out=SG[6:8])',
    ):
        assert written in source, written


GAP_OPS = (
    "V_LSHLREV_B32_e32\tok\tVGPR_32 = (VS_32, VGPR_32)\t\n"
    "V_MOV_B32_e32\tok\tVGPR_32 = (VS_32)\t\n"
    "V_CMP_GT_I64_e32\tok\t(VS_64_Align2, VReg_64_Align2)\t\tresults+=VCC\n"
    "V_CMP_NE_U32_e32\tok\t(VS_32, VGPR_32)\t\tresults+=VCC\n"
    "V_NOT_B32_e32\tok\tVGPR_32 = (VS_32)\t\n"
    "V_XOR_B32_e32\tok\tVGPR_32 = (VS_32, VGPR_32)\t\n"
    "V_AND_B32_e32\tok\tVGPR_32 = (VS_32, VGPR_32)\t\n"
    "V_LSHL_ADD_U64_e64\tok\tVReg_64_Align2 = (VS_64_Align2, VS_32, VS_64_Align2)\t\n"
    "V_ADD_CO_U32_e32\tok\tVGPR_32 = (VS_32, VGPR_32)\t\tresults+=VCC\n"
    "S_CMP_LG_U64\tok\t(SReg_64_Encodable, SReg_64_Encodable)\t\tresults+=SCC\n"
    "S_ADDC_U32\tok\tSReg_32 = (SReg_32, SReg_32)\t\toperands+=SCC results+=SCC\n"
    "S_FF1_I32_B64\tok\tSReg_32 = (SReg_64_Encodable)\t\n"
    "S_MOV_B32\tok\tSReg_32 = (SReg_32)\t\n"
    "V_WRITELANE_B32\tok\tVGPR_32 = (SReg_32, SReg_32, VGPR_32)\t\n"
    "V_SUBREV_CO_U32_e64\tok\tVGPR_32, SReg_64 = (VS_32, VS_32, clamp=0)\t\n"
    "S_SUBB_U32\tok\tSReg_32 = (SReg_32, SReg_32)\t\toperands+=SCC results+=SCC\n"
    "S_AND_B64\tok\tSReg_64 = (SReg_64_Encodable, SReg_64_Encodable)\t\tresults+=SCC\n"
    "V_CMP_GT_U32_e64\tok\tSReg_64 = (VS_32, VS_32)\t\n"
    "V_ADD_U32_e32\tok\tVGPR_32 = (VS_32, VGPR_32)\t\n"
    "V_CNDMASK_B32_e32\tok\tVGPR_32 = (VS_32, VGPR_32)\t\toperands+=VCC\n"
)


def _lift_report(tmp_path, name, text, live_out):
    tool = _load(REPO_ROOT / "tools" / "asm2region.py", "asm2region_tool")
    names = tmp_path / "ops.tsv"
    names.write_text(GAP_OPS)
    listing = tmp_path / f"{name}.lst"
    listing.write_text(text)
    out = tmp_path / name
    argv = [str(listing), "--out", str(out), "--name", name, "--oplist", str(names), "--live-out", live_out]
    assert tool.main(argv) == 0
    report = json.loads((out / f"{name}_report.json").read_text())
    return out, report


def test_lines_an_unwritten_line_reads_are_written_and_exported(tmp_path):
    """No compile: the lines that compute what an unwritten line reads are not "read only by control flow"; the
    fragment is cut at the unwritten lines, and the region in front of each one returns what it reads, so the
    author's code for it runs between the regions on the right values. Here a compare whose flag only a line
    reading a half of VCC takes, with written lines in front of, between and behind the two."""
    out, report = _lift_report(
        tmp_path,
        "feed",
        "v_not_b32_e32 v4, v12\n"
        "v_add_u32_e32 v23, -9, v4\n"
        "v_lshlrev_b32_e32 v17, 11, v6\n"
        "v_cmp_ne_u32_e32 vcc, v23, v17\n"
        "v_and_b32_e32 v8, 63, v17\n"
        "v_add_u32_e32 v8, -21, v8\n"
        "v_and_b32_e32 v19, vcc_lo, v8\n"
        "v_xor_b32_e32 v30, v19, v30\n",
        "v30",
    )
    assert [(g["k"], g["reason"]) for g in report["gaps"]] == [(3, "flag-only-result"), (6, "register-half")]
    # the compare whose flag only the unwritten line reads: the instruction, its flag in the register file
    assert (
        'G.put(R, "vcc", fx.rocdl.mir("V_CMP_NE_U32_e32", G.get(R, "v23"), G.get(R, "v17"), type=fx.Boolean))'
        in report["gaps"][0]["rewrite"]
    )
    assert 'G.ballot(G.mask(R, "vcc")).to(fx.Int32)' in report["gaps"][1]["rewrite"]
    assert [(p["first_line"], p["last_line"], p["instructions"]) for p in report["pieces"]] == [
        (0, 2, 3),
        (4, 5, 2),
        (7, 7, 1),
    ]
    sources = [(out / f"feed_p{i}_region.py").read_text() for i in range(3)]
    assert not any("read only by control flow" in s for s in sources)
    p0 = _load(out / "feed_p0_region.py", "feed_p0_region")
    assert sorted(regs for _key, regs, _n, _inside in p0.LIVE_OUT) == ["v17", "v23"]  # what v_cmp reads
    p1 = _load(out / "feed_p1_region.py", "feed_p1_region")
    assert [regs for _key, regs, _n, _inside in p1.LIVE_OUT] == ["v8"]  # what the line on vcc_lo reads
    p2 = _load(out / "feed_p2_region.py", "feed_p2_region")
    assert ("in_v19", "v19", 1) in p2.LIVE_IN  # what that line wrote, from the register file

    # Unwritten lines behind the last written one: what they read of the region's results is a live-out, as
    # it was in front of them (the two on the halves of VCC overwrite v10 and v11 themselves).
    out, report = _lift_report(
        tmp_path,
        "tail",
        "v_lshl_add_u64 v[10:11], v[14:15], 2, v[4:5]\n"
        "v_not_b32_e32 v7, v14\n"
        "v_cmp_ne_u32_e32 vcc, v7, v11\n"
        "v_and_b32_e32 v10, vcc_lo, v10\n"
        "v_add_u32_e32 v11, vcc_hi, v11\n",
        "v10,v11",
    )
    assert "pieces" not in report
    tail = _load(out / "tail_region.py", "tail_region")
    assert [(key, regs) for key, regs, _n, _inside in tail.LIVE_OUT] == [("v10_1", "v[10:11]"), ("v7_1", "v7")]


def test_a_lane_mask_read_as_a_scalar_and_m0_as_a_writelane_lane_select(tmp_path):
    """No compile: s_cmp_lg_u64 of the carry-out a vector add wrote to VCC, and v_writelane_b32 with an SGPR
    value and M0 as the lane select, are unwritten lines with a rewrite; the lines that depend on them through
    SCC and M0 follow as register-carry rewrites. The two chains are interleaved."""
    _out, report = _lift_report(
        tmp_path,
        "carry",
        "s_ff1_i32_b64 s20, s[16:17]\n"
        "v_add_co_u32_e32 v12, vcc, v5, v12\n"
        "s_mov_b32 m0, s20\n"
        "s_cmp_lg_u64 vcc, s[22:23]\n"
        "v_writelane_b32 v21, s28, m0\n"
        "s_subb_u32 s30, s30, s9\n",
        "s30,v12,v21",
    )
    gaps = {g["k"]: g for g in report["gaps"]}
    assert {k: g["reason"] for k, g in gaps.items()} == {
        2: "register-carry",
        3: "mask-as-scalar",
        4: "m0-operand",
        5: "register-carry",
    }
    assert (
        'G.put(R, "scc", fx.rocdl.mir("S_CMP_LG_U64", G.ballot(G.mask(R, "vcc")), G.get(R, "s[22:23]"), '
        "type=fx.Boolean" in gaps[3]["rewrite"]
    )
    assert 'scc=G.get(R, "scc")' in gaps[5]["rewrite"]
    assert 'G.put(R, "m0", fx.rocdl.mir("S_MOV_B32", G.get(R, "s20")' in gaps[2]["rewrite"]
    assert (
        'G.put(R, "v21", fx.rocdl.mir("V_WRITELANE_B32", G.get(R, "s28"), G.get(R, "m0"), G.get(R, "v21"), '
        "type=fx.Int32))" in gaps[4]["rewrite"]
    )


def test_a_carry_out_sgpr_pair_read_as_a_scalar(tmp_path):
    """No compile: the carry-out a vector subtract wrote to an SGPR pair is per lane for LLVM (the instruction
    also writes a VGPR), and a scalar operand refuses it: s_and_b64 and s_cmp_lg_u64 of the pair are unwritten
    lines whose rewrite takes the ballot of its lanes. The mask of v_cmp_*_e64, whose results are all scalar, is
    one value: s_and_b64 reads it as it stands, and s_ff1_i32_b64 of it stays in the region."""
    out, report = _lift_report(
        tmp_path,
        "pair",
        "v_cmp_gt_u32_e64 s[12:13], v6, s31\n"
        "s_ff1_i32_b64 s3, s[12:13]\n"
        "v_subrev_co_u32_e64 v9, s[18:19], s31, v4\n"
        "s_and_b64 s[26:27], s[18:19], s[12:13]\n"
        "s_cmp_lg_u64 s[18:19], 0\n"
        "s_addc_u32 s20, s20, s5\n",
        "v9,s3,s20,s[26:27]",
    )
    gaps = {g["k"]: g for g in report["gaps"]}
    assert {k: g["reason"] for k, g in gaps.items()} == {3: "mask-as-scalar", 4: "mask-as-scalar", 5: "register-carry"}
    assert "S_CMP_LG_U64 reads s[18:19] as a 64-bit value; V_SUBREV_CO_U32_e64 wrote it" in gaps[4]["detail"]
    assert (
        'G.put(R, "scc", fx.rocdl.mir("S_CMP_LG_U64", G.ballot(G.mask(R, "s[18:19]")), fx.Int64(0), type=fx.Boolean'
        in gaps[4]["rewrite"]
    )
    assert 'fx.rocdl.mir("S_AND_B64", G.ballot(G.mask(R, "s[18:19]")), G.get(R, "s[12:13]"),' in gaps[3]["rewrite"]
    assert 'fx.rocdl.mir("S_FF1_I32_B64", s12_1,' in (out / "pair_region.py").read_text()


def test_what_an_unwritten_line_touches_is_guessed_without_hiding_a_value(tmp_path):
    """No compile: a line the tool cannot read (here v_swap_b32, which this list lacks) reads every register its
    text names, and the first one (both of a swap) is a result as well; a guessed result does not end the value
    that was there. VCC, or a half of it, is a register of the file R."""
    out, report = _lift_report(
        tmp_path,
        "swap",
        "v_add_u32_e32 v4, 7, v1\nv_add_u32_e32 v6, 7, v1\nv_swap_b32 v4, v6\nv_lshlrev_b32_e32 v2, 2, v0\n",
        "v2,v4,v6",
    )
    assert [g["k"] for g in report["gaps"]] == [2]
    text = (out / "swap_report.txt").read_text()
    assert "v_swap_b32 v4, v6   reads v4, v6; writes v4, v6" in text
    assert "read only by control flow" not in text
    p0 = _load(out / "swap_p0_region.py", "swap_p0_region")
    assert sorted(regs for _key, regs, _n, _inside in p0.LIVE_OUT) == ["v4", "v6"]  # both v_add are kept
    assert "v_add_u32_e32 v4, 7, v1" in (out / "swap_p0.expected.lst").read_text()

    out, report = _lift_report(
        tmp_path,
        "half",
        "v_lshlrev_b32_e32 v14, 5, v3\n"
        "s_mov_b32 vcc_hi, 9\n"
        "v_add_u32_e32 v20, 6, v14\n"
        "s_mov_b32 vcc_lo, -4\n"
        "v_cndmask_b32_e32 v14, v20, v14, vcc\n"
        "v_xor_b32_e32 v27, s40, v27\n",
        "v14,v27",
    )
    assert [(g["k"], g["reason"]) for g in report["gaps"]] == [
        (1, "register-half"),
        (3, "register-half"),
        (4, "register-carry"),
    ]
    text = (out / "half_report.txt").read_text()
    assert "s_mov_b32 vcc_lo, -4   reads vcc; writes vcc" in text
    assert "v_cndmask_b32_e32 v14, v20, v14, vcc   reads v20, v14, vcc; writes v14" in text
    p1 = _load(out / "half_p1_region.py", "half_p1_region")
    assert [regs for _key, regs, _n, _inside in p1.LIVE_OUT] == ["v20"]  # what v_cndmask reads of it


def test_a_line_the_tool_trips_over_is_a_gap_not_the_end_of_the_lift(monkeypatch, tmp_path):
    """No compile (an IndexError in lift_generic does not abort the whole lift): an exception while
    one line is read makes that line a gap of its own; the lines around it are lifted."""
    tool = _load(REPO_ROOT / "tools" / "asm2region.py", "asm2region_trip")
    real = tool.lift_generic

    def trip(inst, mnemonic, ops, mods, oplist):
        if mnemonic == "v_not_b32_e32":
            raise IndexError("list index out of range")
        return real(inst, mnemonic, ops, mods, oplist)

    monkeypatch.setattr(tool, "lift_generic", trip)
    names = tmp_path / "ops.tsv"
    names.write_text(GAP_OPS)
    listing = tmp_path / "trip.lst"
    listing.write_text("v_mov_b32_e32 v1, v0\nv_not_b32_e32 v2, v1\nv_xor_b32_e32 v3, v1, v0\n")
    out = tmp_path / "trip"
    argv = [str(listing), "--out", str(out), "--name", "trip", "--oplist", str(names), "--live-out", "v2,v3"]
    assert tool.main(argv) == 0
    report = json.loads((out / "trip_report.json").read_text())
    assert [(g["k"], g["reason"]) for g in report["gaps"]] == [(1, "lifter")]
    assert "the tool cannot read the line (IndexError: list index out of range)" in report["gaps"][0]["detail"]
    source = "".join(p.read_text() for p in sorted(out.glob("trip*_region.py")))
    assert source.count("fx.rocdl.mir(") == 2  # v_mov_b32 and v_xor_b32


# The three instructions of PROLOGUE the lifter writes, in the list's format.
PROLOGUE_OPS = (
    "S_ADD_U32\tok\tSReg_32 = (SReg_32, SReg_32)\t\tresults+=SCC\n"
    "S_MOV_B32\tok\tSReg_32 = (SReg_32)\t\n"
    "S_LOAD_DWORDX8_IMM\tok\tSReg_256 = (SReg_64, imm, imm)\tside-effects\n"
)


def _lift_prologue(tmp_path, out, *options):
    """No compile: PROLOGUE lifted with the asm2region ``options``; the region's source and its test kernel's."""
    tool = _load(REPO_ROOT / "tools" / "asm2region.py", "asm2region_tool")
    names = tmp_path / "ops.tsv"
    names.write_text(PROLOGUE_OPS)
    listing = tmp_path / "pro.lst"
    listing.write_text(PROLOGUE)
    argv = [str(listing), "--out", str(tmp_path / out), "--name", "pro", "--oplist", str(names), "--test-kernel"]
    assert tool.main(argv + list(options)) == 0
    return (tmp_path / out / "pro_region.py").read_text(), (tmp_path / out / "pro_test.py").read_text()


def _region_line(source):
    (line,) = [line.strip() for line in source.splitlines() if "fx.region(name" in line]
    return line


def test_the_level_is_written_in_the_region_call_and_is_no_parameter(tmp_path):
    """The generated function takes the live-ins, name and lock; the level (compiler= and hazards=) is written
    literally into its fx.region call; a hazards= that is not asked is not written."""
    source, test = _lift_prologue(tmp_path, "default")
    (fn,) = [f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef) and f.name == "pro"]
    assert [arg.arg for arg in fn.args.kwonlyargs] == ["name", "lock"]
    assert _region_line(source) == 'with fx.region(name, mode="manual", compiler="check", lock=lock):'
    assert "added_lines" not in source and "hazards" not in source
    # the test kernel calls the region with its live-ins only
    assert "out = lifted.pro(**ins)" in test and "PADDING" not in test and "padding" not in test
    for hazards in ("warn", "error", "fix"):
        line = _region_line(_lift_prologue(tmp_path, hazards, "--hazards", hazards)[0])
        assert line == f'with fx.region(name, mode="manual", compiler="check", hazards="{hazards}", lock=lock):'


def test_compiler_assist_writes_the_kept_form_and_takes_no_hazards(tmp_path, capsys):
    """--compiler assist: a manual region with every fx.rocdl.mir kept as written; --hazards (a check region's) is
    refused with it, whatever its value. The driver's --plain-manual leaves kept_as_written out."""
    source, _test = _lift_prologue(tmp_path, "assist", "--compiler", "assist")
    assert "\nfrom flydsl.expr.rocdl.mir import kept_as_written\n" in source
    assert _region_line(source) == 'with fx.region(name, mode="manual", lock=lock), kept_as_written():'
    plain, _test = _lift_prologue(tmp_path, "plain", "--compiler", "assist", "--plain-manual")
    assert _region_line(plain) == 'with fx.region(name, mode="manual", lock=lock):' and "kept_as_written" not in plain
    for hazards in ("warn", "error", "fix"):
        with pytest.raises(SystemExit) as refused:
            _lift_prologue(tmp_path, f"assist_{hazards}", "--compiler", "assist", "--hazards", hazards)
        assert refused.value.code == 2 and "--hazards" in capsys.readouterr().err
        assert not (tmp_path / f"assist_{hazards}").exists()


def test_the_mode_option_is_gone(tmp_path, capsys):
    for mode in ("exact", "manual"):
        with pytest.raises(SystemExit) as refused:
            _lift_prologue(tmp_path, f"mode_{mode}", "--mode", mode)
        assert refused.value.code == 2 and "unrecognized arguments: --mode" in capsys.readouterr().err


def test_a_lift_with_compiler_assist_compiles_to_a_manual_region(monkeypatch, tmp_path):
    source, case = _lift(monkeypatch, tmp_path, "gfx942", FRAGMENT, "frag_assist", "--compiler", "assist")
    assert "kept_as_written():" in source
    region = _compile(case, "frag_assist", level=("manual", "assist"))
    lines = rr.lock_lines(region, kind="literal")
    assert [line for line in lines if not line.startswith(("~", "s_waitcnt"))] == [
        line for line in FRAGMENT.splitlines() if not line.startswith(("#", "~"))
    ]


# An LDS read whose result the next line reads, with no wait between them: the compiler needs one.
LATE = """\
ds_read_b128 v[80:83], v66 offset:16384
v_mfma_f32_16x16x16_f16 v[60:63], v[80:81], v[116:117], v[60:63]
"""


def test_a_wait_the_region_does_not_hold_warns_by_default_and_is_the_compilers_with_hazards_fix(monkeypatch, tmp_path):
    """Lifted with the defaults, a fragment whose compile needs a wait compiles with a flydsl.RegionWarning, which
    fails the compile when warnings of that category are errors; lifted with --hazards fix it compiles with no
    warning and the report lists the wait as the compiler's."""
    source, case = _lift(monkeypatch, tmp_path, "gfx942", LATE, "late")
    assert "hazards" not in source
    with pytest.warns(flydsl.RegionWarning, match="s_waitcnt"):
        _compile(case, "late")

    _source, case = _lift(monkeypatch, tmp_path, "gfx942", LATE, "late_error")
    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        with pytest.raises(flydsl.RegionWarning):
            flyc.compile(case.JIT, *case.make_inputs()["args"], compile_only=True)

    source, case = _lift(monkeypatch, tmp_path, "gfx942", LATE, "late_fix", "--hazards", "fix")
    assert 'hazards="fix"' in source
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        region = _compile(case, "late_fix")
    assert not [w for w in seen if issubclass(w.category, flydsl.RegionWarning)]
    assert any(pad["origin"] == "compiler" and pad["asm"].startswith("s_waitcnt") for pad in region["added_lines"])


def test_the_arch_of_a_code_object_is_the_one_its_elf_flags_name(tmp_path, capsys):
    """No compile: without --arch a code object is read for the processor its ELF flags name, an --arch they
    contradict is a usage error, and a listing keeps gfx942."""
    bin_dir = os.path.join(os.environ.get("MLIR_PATH") or os.environ.get("REF_LLVM") or "", "bin")
    if not os.path.isfile(os.path.join(bin_dir, "llvm-mc")):
        pytest.skip("needs llvm-mc and llvm-objdump ($MLIR_PATH or $REF_LLVM)")
    tool = _load(REPO_ROOT / "tools" / "asm2region.py", "asm2region_tool")
    names = tmp_path / "ops.tsv"
    names.write_text(GAP_OPS)
    source, code_object = tmp_path / "k.s", tmp_path / "k.o"
    source.write_text("\t.text\n\t.globl\tk\n\t.type\tk,@function\nk:\n\tv_mov_b32_e32 v1, v0\n\ts_endpgm\n")
    mc = [os.path.join(bin_dir, "llvm-mc"), "-triple=amdgcn-amd-amdhsa", "-mcpu=gfx950", "-filetype=obj"]
    subprocess.run(mc + [str(source), "-o", str(code_object)], check=True, capture_output=True)
    argv = ["--name", "k", "--oplist", str(names), "--objdump", os.path.join(bin_dir, "llvm-objdump"), "--census"]
    assert tool.main([str(code_object), "--out", str(tmp_path / "co"), *argv]) == 0
    assert "(arch gfx950)" in (tmp_path / "co" / "k_census.txt").read_text().splitlines()[0]
    with pytest.raises(SystemExit) as stop:
        tool.main([str(code_object), "--out", str(tmp_path / "given"), "--arch", "gfx942", *argv])
    message = "--arch gfx942 was given and the code object's ELF flags name gfx950 (EF_AMDGPU_MACH 0x4f)"
    assert stop.value.code == 2 and message in capsys.readouterr().err
    assert not (tmp_path / "given").exists()
    listing = tmp_path / "k.lst"
    listing.write_text("v_mov_b32_e32 v1, v0\n")
    assert tool.main([str(listing), "--out", str(tmp_path / "lst"), *argv]) == 0
    assert "(arch gfx942)" in (tmp_path / "lst" / "k_census.txt").read_text().splitlines()[0]


def test_a_kernel_of_a_code_object_holds_the_labels_inside_it(tmp_path):
    """No compile: a label symbol inside a kernel (a symbol with no type) gets its own line in the objdump text.
    For a code object, --func names the kernel as the ELF has it, from its symbol to its end, labels included;
    an objdump text given as a file is read as it is, so there the label starts a function of its own."""
    bin_dir = os.path.join(os.environ.get("MLIR_PATH") or os.environ.get("REF_LLVM") or "", "bin")
    if not os.path.isfile(os.path.join(bin_dir, "llvm-mc")):
        pytest.skip("needs llvm-mc and llvm-objdump ($MLIR_PATH or $REF_LLVM)")
    tool = _load(REPO_ROOT / "tools" / "asm2region.py", "asm2region_tool")
    names = tmp_path / "ops.tsv"
    names.write_text(GAP_OPS)
    source, code_object = tmp_path / "k.s", tmp_path / "k.o"
    body = ["v_mov_b32_e32 v1, v0", "v_not_b32_e32 v2, v1", "v_xor_b32_e32 v3, v2, v1", "v_and_b32_e32 v4, v3, v0"]
    asm = "".join(f"\t{line}\n" for line in body)
    source.write_text("\t.text\n\t.globl\tk\n\t.type\tk,@function\nk:\n" + asm.replace("\tv_xor", "inner:\n\tv_xor"))
    mc = [os.path.join(bin_dir, "llvm-mc"), "-triple=amdgcn-amd-amdhsa", "-mcpu=gfx950", "-filetype=obj"]
    subprocess.run(mc + [str(source), "-o", str(code_object)], check=True, capture_output=True)
    objdump = os.path.join(bin_dir, "llvm-objdump")
    argv = ["--name", "k", "--oplist", str(names), "--objdump", objdump]

    def lifted(path, out, *options):
        assert tool.main([str(path), "--out", str(tmp_path / out), *argv, *options]) == 0
        expected = (tmp_path / out / "k.expected.lst").read_text().splitlines()
        return [line for line in expected if not line.startswith("#")]

    # the instructions behind the label, picked by address in the kernel
    assert lifted(code_object, "behind", "--func", "k", "--addr", "8:c") == body[2:]
    # the kernel's name, and no --func at all, select the whole kernel
    assert lifted(code_object, "whole", "--func", "k") == body
    assert lifted(code_object, "largest") == body
    # the same code as objdump text: the label ends the kernel there
    text = tmp_path / "k.txt"
    text.write_text(tool.load_text(str(code_object), objdump))
    with pytest.raises(SystemExit, match="asm2region: no instructions"):
        tool.main([str(text), "--out", str(tmp_path / "text"), *argv, "--func", "k", "--addr", "8:c"])
    assert lifted(text, "text_k", "--func", "k") == body[:2]
    assert lifted(text, "text_inner", "--func", "inner") == body[2:]


def test_the_generated_files_name_the_listing_without_its_directory(tmp_path):
    """No compile: the files a lift writes name the listing (and the instruction list) by file name; the
    directory, here given as the absolute path, is the machine's and stays out of what a user keeps. Covered:
    a whole fragment with its test kernel, a fragment cut into pieces, and a census."""
    tool = _load(REPO_ROOT / "tools" / "asm2region.py", "asm2region_tool")
    deep = tmp_path / "in" / "deep"
    deep.mkdir(parents=True)
    names = deep / "ops.tsv"
    names.write_text(GAP_OPS)
    whole = "v_lshl_add_u64 v[0:1], v[8:9], 0, -1\nv_cmp_ne_u32_e32 vcc, 0, v8\n"
    cut = "v_lshlrev_b32_e32 v1, 30, v2\nv_mov_b32_e32 v0, v9\nv_cmp_gt_i64_e32 vcc, 0, v[0:1]\nv_not_b32_e32 v0, v1\n"
    runs = (("whole", whole, ["--test-kernel"]), ("cut", cut, ["--live-out", "v0"]), ("count", whole, ["--census"]))
    for name, text, options in runs:
        listing = deep / f"{name}.lst"
        listing.write_text(text)
        out = tmp_path / "out" / name
        assert tool.main([str(listing), "--out", str(out), "--name", name, "--oplist", str(names), *options]) == 0
        written = sorted(out.iterdir())
        assert written, name
        for p in written:
            content = p.read_text()
            assert str(deep) not in content and "deep" not in content, p
            assert str(tmp_path) not in content, p
        reports = [p for p in written if p.name.endswith((".json", ".txt"))]
        assert reports and all(f"{name}.lst" in p.read_text() for p in reports), reports
        for p in written:
            if p.name.endswith("_region.py"):
                assert f" lifted from {name}.lst" in p.read_text().splitlines()[0], p
            if p.name.endswith(".expected.lst"):
                assert f", from {name}.lst:" in p.read_text().splitlines()[0], p
        if name != "count":
            assert any(p.name.endswith("_region.py") for p in written) and any(
                p.name.endswith(".expected.lst") for p in written
            ), written
    assert (tmp_path / "out" / "cut" / "cut_p1_region.py").exists()  # the cut run did write pieces
    assert json.loads((tmp_path / "out" / "whole" / "whole_report.json").read_text())["oplist"] == "ops.tsv"


def test_the_help_writes_no_file(tmp_path):
    tool = REPO_ROOT / "tools" / "asm2region.py"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run([sys.executable, str(tool), "--help"], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert done.returncode == 0 and "--oplist" in done.stdout
    assert list(tmp_path.iterdir()) == []


def test_the_instruction_list_has_one_option_name(tmp_path, capsys):
    """--list is no name of the instruction list: the refusal says which name to write."""
    listing = tmp_path / "frag.lst"
    listing.write_text(FRAGMENT)
    tool = _load(REPO_ROOT / "tools" / "asm2region.py", "asm2region_tool")
    with pytest.raises(SystemExit) as refused:
        tool.main([str(listing), "--out", str(tmp_path / "out"), "--list", str(tmp_path / "ops.tsv")])
    assert refused.value.code == 2
    assert "--list is spelled --oplist. fix: write --oplist FILE" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_the_instruction_filter_is_spelled_only(tmp_path, capsys):
    """--keep is the work directory of region_compare.py; the filter of this tool says the name to write."""
    listing = tmp_path / "frag.lst"
    listing.write_text(FRAGMENT)
    tool = _load(REPO_ROOT / "tools" / "asm2region.py", "asm2region_tool")
    with pytest.raises(SystemExit) as refused:
        tool.main([str(listing), "--out", str(tmp_path / "out"), "--keep", "v_"])
    assert refused.value.code == 2
    assert "--keep is spelled --only. fix: write --only REGEX" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_without_an_instruction_list_llc_writes_one_into_the_output_directory(monkeypatch, tmp_path):
    root = os.environ.get("MLIR_PATH") or os.environ.get("REF_LLVM") or ""
    if not os.path.exists(os.path.join(root, "bin", "llc")):
        pytest.skip("needs llc ($MLIR_PATH or $REF_LLVM)")
    listing = tmp_path / "frag.lst"
    listing.write_text(FRAGMENT)
    tool = _load(REPO_ROOT / "tools" / "asm2region.py", "asm2region_tool")
    out = tmp_path / "out"
    assert tool.main([str(listing), "--out", str(out), "--name", "own"]) == 0
    written = out / "machine-op-list-gfx942.tsv"
    # the list llc writes is the one a compile writes: the lift it gives is the lift of the compile's list
    assert written.read_text() == _instruction_list(tmp_path, "gfx942").read_text()
    assert json.loads((out / "own_report.json").read_text())["oplist"] == written.name

    # an LLVM without the extension, or none: the tool says what to give, and lifts nothing
    monkeypatch.setenv("MLIR_PATH", str(tmp_path / "no-llvm"))
    with pytest.raises(SystemExit) as refused:
        tool.main([str(listing), "--out", str(tmp_path / "out2"), "--name", "own"])
    text = str(refused.value)
    assert "wrote no instruction list for gfx942" in text and "fix: give --oplist FILE" in text
    assert not list((tmp_path / "out2").glob("own*"))


def _steps(tmp_path, name, text, *options):
    """The step table of ``text``: (the rows of <name>_steps.json, the text file)."""
    names = _instruction_list(tmp_path, "gfx942")
    listing = tmp_path / f"{name}.lst"
    listing.write_text(text)
    tool = _load(REPO_ROOT / "tools" / "asm2region.py", "asm2region_tool")
    out = tmp_path / f"{name}-steps"
    assert (
        tool.main([str(listing), "--steps", "--out", str(out), "--name", name, "--oplist", str(names), *options]) == 0
    )
    assert sorted(p.name for p in out.iterdir()) == [f"{name}_steps.json", f"{name}_steps.txt"]  # nothing is lifted
    return json.loads((out / f"{name}_steps.json").read_text()), (out / f"{name}_steps.txt").read_text()


def _producers(row):
    return {r["reg"]: (r["producer"], r.get("word", 0)) for r in row["reads"]}


def test_the_step_table_names_the_kind_and_the_producer_of_every_read(tmp_path):
    data, text = _steps(tmp_path, "frag", FRAGMENT)
    rows = data["rows"]
    real = [row for row in rows if row["pos"] is not None]
    assert [row["pos"] for row in real] == list(range(16)) and data["instructions"] == 16
    assert [row["kind"] for row in rows if row["pos"] is None] == ["wait"] * 4  # a wait has a row and no position
    assert data["kinds"] == {"lds-read": 5, "mma": 9, "load": 2}
    assert [row["kind"] for row in real[:5]] == ["lds-read", "lds-read", "mma", "mma", "lds-read"]

    # the two halves of one LDS read feed two MFMAs: the position of the read, and the word the half starts at
    assert _producers(real[2]) == {"v[80:81]": (0, 0), "v[116:117]": ("live-in", 0), "v[60:63]": ("live-in", 0)}
    assert _producers(real[3]) == {"v[82:83]": (0, 2), "v[118:119]": ("live-in", 0), "v[60:63]": (2, 0)}
    assert _producers(real[10]) == {"v[86:87]": (1, 2), "v[118:119]": ("live-in", 0), "v[44:47]": (7, 0)}
    # an MFMA that writes another register than the accumulator it reads: v[80:83] is no longer the LDS read
    assert real[13]["writes"] == ["v[80:83]"] and _producers(real[13])["v[88:91]"] == ("live-in", 0)
    assert _producers(real[9]) == {"v75": ("live-in", 0), "s[16:19]": ("live-in", 0), "s9": ("live-in", 0)}

    lines = text.splitlines()
    assert lines[0] == "asm2region steps: frag.lst  (arch gfx942)"
    assert lines[1] == "instructions 16, waits and nops 4: mma 9, lds-read 5, load 2"
    table = [" ".join(line.split()) for line in lines]
    assert "pos kind producer lds carried instruction" in table
    assert "0 lds-read v66=live-in 16384 - ds_read_b128 v[80:83], v66 offset:16384" in table
    assert "~ wait - - - s_waitcnt vmcnt(3) lgkmcnt(1)" in table
    mfma = "v_mfma_f32_16x16x16_f16 v[60:63], v[82:83], v[118:119], v[60:63]"
    assert f"3 mma v[82:83]=0+2 v[118:119]=live-in v[60:63]=2 - - {mfma}" in table
    # no branch at its end: not a loop body, so nothing is carried and the table says so
    assert lines[2] == "not a loop body (the last line is no branch): nothing is carried" and data["loop"] is False
    assert not any(r.get("carried") for row in rows for r in row["reads"])
    assert [row["lds"] for row in real[:3]] == [[16384], [18432], None]


def test_two_instructions_in_the_other_order_change_the_step_table(tmp_path):
    """The table is the listing's data flow, not its text: a swapped pair shows in the producers."""
    lines = FRAGMENT.splitlines()
    first = next(k for k, line in enumerate(lines) if line.startswith("v_mfma"))
    assert lines[first + 1].startswith("v_mfma")
    swapped = lines[:first] + [lines[first + 1], lines[first]] + lines[first + 2 :]
    rows = [r for r in _steps(tmp_path, "frag", FRAGMENT)[0]["rows"] if r["pos"] is not None]
    other = [r for r in _steps(tmp_path, "swap", "\n".join(swapped) + "\n")[0]["rows"] if r["pos"] is not None]
    differ = [k for k, (a, b) in enumerate(zip(rows, other)) if (a["asm"], a["reads"]) != (b["asm"], b["reads"])]
    assert differ == [2, 3]
    assert _producers(other[2])["v[60:63]"] == ("live-in", 0) and _producers(other[3])["v[60:63]"] == (2, 0)


def test_a_step_reads_words_of_several_producers_flags_and_a_slice_keeps_the_positions(tmp_path):
    text = """\
v_mov_b32 v1, v0
v_mov_b32 v2, v0
ds_write_b64 v9, v[1:2]
s_cmp_lt_u32 s2, 60
~ s_nop 0
s_barrier
s_cbranch_scc1 20
"""
    rows = [r for r in _steps(tmp_path, "parts", text)[0]["rows"]]
    assert [r["kind"] for r in rows] == ["other", "other", "lds-write", "other", "nop", "barrier", "branch"]
    assert _producers(rows[2]) == {"v9": ("live-in", 0), "v1": (0, 0), "v2": (1, 0)}
    assert _producers(rows[6]) == {"scc": (3, 0)}  # the branch reads the flag the compare wrote
    cut = [r for r in _steps(tmp_path, "cut", text, "--slice", "2:3")[0]["rows"]]
    assert [r["pos"] for r in cut] == [2, 3]  # the positions of the whole listing
    assert _producers(cut[0]) == {"v9": ("live-in", 0), "v[1:2]": ("live-in", 0)}  # their writers are not in the slice


def test_the_step_table_alone_is_printed_and_leaves_no_file(tmp_path, monkeypatch, capsys):
    names = _instruction_list(tmp_path, "gfx942")
    listing = tmp_path / "frag.lst"
    listing.write_text(FRAGMENT)
    tool = _load(REPO_ROOT / "tools" / "asm2region.py", "asm2region_tool")
    before = sorted(p.name for p in tmp_path.iterdir())
    monkeypatch.chdir(tmp_path)
    assert tool.main([str(listing), "--steps", "--oplist", str(names)]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("asm2region steps: frag.lst") and "written:" not in printed
    assert sorted(p.name for p in tmp_path.iterdir()) == before

    for argv, said in (
        ([str(listing), "--oplist", str(names)], "no --out: only --steps prints its result. fix: write --out DIR"),
        ([str(listing), "--steps", "--census", "--oplist", str(names)], "fix: give one of the two"),
    ):
        with pytest.raises(SystemExit) as refused:
            tool.main(argv)
        assert refused.value.code == 2 and said in capsys.readouterr().err


# The fragment as the body of a loop: an LDS write of a loaded value, a barrier, the loop counter and the
# back branch in the form of a hotloop.py listing (@<instruction>).
LOOP_BODY = FRAGMENT + """\
ds_write_b128 v67, v[120:123] offset:4096
ds_write_b64 v67, v[128:129]
s_barrier
buffer_load_dwordx4 v[116:119], v73, s[16:19], s9 offen
s_add_i32 s2, s2, 2
s_cmp_lt_u32 s2, 60
s_cbranch_scc1 @0
"""


def test_the_step_table_of_a_loop_body_names_what_the_iteration_before_left(tmp_path):
    data, text = _steps(tmp_path, "body", LOOP_BODY)
    real = [row for row in data["rows"] if row["pos"] is not None]
    assert data["loop"] is True and text.splitlines()[2] == "a loop body (the last line branches back to @0)"
    carried = {row["pos"]: [r["reg"] for r in row["reads"] if r.get("carried")] for row in real}
    # v[116:119] is loaded at 19, behind the MFMAs that read its halves; an accumulator is carried into its
    # first MFMA only; s2 is carried into the instruction that writes it; v66, v75, s9 are never written
    assert _producers(real[2]) == {"v[80:81]": (0, 0), "v[116:117]": (19, 0), "v[60:63]": (3, 0)}
    assert carried[2] == ["v[116:117]", "v[60:63]"] and carried[3] == ["v[118:119]"] and carried[0] == []
    assert _producers(real[3]) == {"v[82:83]": (0, 2), "v[118:119]": (19, 2), "v[60:63]": (2, 0)}
    assert _producers(real[20]) == {"s2": (20, 0)} and carried[20] == ["s2"]
    assert _producers(real[21]) == {"s2": (20, 0)} and carried[21] == []
    assert _producers(real[9])["s9"] == ("live-in", 0)
    assert [real[k]["kind"] for k in (16, 17, 18, 22)] == ["lds-write", "lds-write", "barrier", "branch"]
    # the LDS write reads the load: an offset the text gives, and 0 where it gives none
    assert _producers(real[16]) == {"v67": ("live-in", 0), "v[120:123]": (9, 0)} and real[16]["lds"] == [4096]
    assert real[17]["lds"] == [0] and real[18]["lds"] is None
    table = [" ".join(line.split()) for line in text.splitlines()]
    assert "20 other s2=20 - s2 s_add_i32 s2, s2, 2" in table
    assert "16 lds-write v67=live-in v[120:123]=9 4096 - ds_write_b128 v67, v[120:123] offset:4096" in table

    # a slice that ends in front of the branch is no loop body; an objdump text has no @N: --loop says it
    cut = _steps(tmp_path, "cut", LOOP_BODY, "--slice", "0:15")[0]
    assert cut["loop"] is False and not any(r.get("carried") for row in cut["rows"] for r in row["reads"])
    plain = LOOP_BODY.replace("s_cbranch_scc1 @0", "s_cbranch_scc1 65300")
    assert _steps(tmp_path, "plain", plain)[0]["loop"] is False
    named = _steps(tmp_path, "named", plain, "--loop")
    assert named[0]["loop"] is True and named[1].splitlines()[2] == "a loop body (--loop)"


ENTERED = """\
v_mov_b32 v1, v0
v_add_u32 v2, v1, v3
v_add_u32 v1, v1, v4
s_cmp_lt_u32 s2, 60
s_cbranch_scc1 @1
"""


def test_a_listing_that_holds_lines_in_front_of_its_loop_is_no_loop_body(tmp_path):
    """v1 at position 1 is the result of position 0 only in the first iteration: the table of the whole listing
    carries nothing and names the slice that is the body."""
    whole = _steps(tmp_path, "whole", ENTERED)
    said = "not a loop body (the last line branches back to @1, behind the first line): nothing is carried; "
    assert whole[0]["loop"] is False and whole[1].splitlines()[2] == said + "--slice 1:4 is the body"
    assert not any(r.get("carried") for row in whole[0]["rows"] for r in row["reads"])
    assert _steps(tmp_path, "said", ENTERED, "--loop")[0]["loop"] is False
    body, text = _steps(tmp_path, "body", ENTERED, "--slice", "1:4")
    assert body["loop"] is True and text.splitlines()[2] == "a loop body (the last line branches back to @1)"
    first = body["rows"][0]
    assert first["pos"] == 1 and _producers(first)["v1"] == (2, 0) and first["reads"][0]["carried"] is True


UNSURE = """\
v_mov_b32 v1, v0
v_nop
s_cbranch_scc0 @4
ds_load_b128 v[80:83], v1 offset:16
v_mov_b32 v2, v1
ds_read2_b32 v[4:5], v2 offset0:1 offset1:2
s_endpgm
"""


def test_the_head_of_the_step_table_says_what_the_table_cannot(tmp_path):
    data, text = _steps(tmp_path, "unsure", UNSURE)
    head = text[: text.index("\n\n")].splitlines()
    assert head[4].startswith("lds: the offset of an LDS read or write as the line gives it (offset0,offset1 of")
    assert head[5] == (
        "a row is one step: name it by its pos, an mma also by the steps its producer cells name, a load or an "
        "LDS read by its address register and offset"
    )
    assert head[6:] == [
        "not in the instruction list: 1 lines (positions 3): every register such a line names is taken as read "
        "and the first one as written too, so its result also stands as a read",
        "branches in front of the last line: 1 (positions 2): a producer is the last writer in the order of the "
        "lines, whichever path runs",
    ]
    rows = data["rows"]
    # a v_nop is counted as --slice counts it: the line behind it has the same position in a slice
    assert [(row["pos"], row["kind"]) for row in rows[:4]] == [(0, "other"), (1, "nop"), (2, "branch"), (3, "lds-read")]
    assert rows[3]["lds"] == [16] and rows[5]["lds"] == [1, 2] and _producers(rows[4]) == {"v1": (0, 0)}
    cut = _steps(tmp_path, "cut", UNSURE, "--slice", "3:5")[0]["rows"]
    assert [(row["pos"], row["asm"]) for row in cut] == [(row["pos"], row["asm"]) for row in rows[3:6]]
    assert len(_steps(tmp_path, "sure", FRAGMENT)[1].split("\n\n")[0].splitlines()) == 6

    # a list without the column of implicit operands: the table says that the flags are not followed
    names = tmp_path / "four-columns.tsv"
    full = _instruction_list(tmp_path, "gfx942").read_text().splitlines()
    names.write_text("\n".join("\t".join(line.split("\t")[:4]) for line in full) + "\n")
    tool = _load(REPO_ROOT / "tools" / "asm2region.py", "asm2region_tool")
    listing, out = tmp_path / "flags.lst", tmp_path / "flags-steps"
    listing.write_text(FRAGMENT)
    assert tool.main([str(listing), "--steps", "--out", str(out), "--name", "flags", "--oplist", str(names)]) == 0
    assert (out / "flags_steps.txt").read_text().split("\n\n")[0].splitlines()[6:] == [
        "the instruction list has no column of implicit operands: SCC, VCC and M0 are followed only where a line "
        "names them"
    ]


# Two pipeline stages of a 2 x 2 x 2 MMA tile: A from LDS (two reads per stage, two K atoms each), B from loads
# of the other stage (carried into stage 0), one load on its way to LDS, and an accumulator that changes its
# register in the middle (its chain follows the producer, not the register).
TWO_STAGES = """\
ds_read_b128 v[40:43], v66
ds_read_b128 v[44:47], v66 offset:1024
v_mfma_f32_16x16x16_f16 v[0:3], v[40:41], v[20:21], v[0:3]
v_mfma_f32_16x16x16_f16 v[4:7], v[40:41], v[24:25], v[4:7]
buffer_load_dwordx4 v[28:31], v70, s[16:19], s9 offen
v_mfma_f32_16x16x16_f16 v[8:11], v[44:45], v[20:21], v[8:11]
v_mfma_f32_16x16x16_f16 v[0:3], v[42:43], v[22:23], v[0:3]
buffer_load_dwordx4 v[36:39], v71, s[16:19], s9 offen
v_mfma_f32_16x16x16_f16 v[12:15], v[44:45], v[24:25], v[12:15]
buffer_load_dwordx4 v[32:35], v70, s[16:19], s10 offen
v_mfma_f32_16x16x16_f16 v[56:59], v[42:43], v[26:27], v[4:7]
v_mfma_f32_16x16x16_f16 v[8:11], v[46:47], v[22:23], v[8:11]
~ s_waitcnt vmcnt(1)
ds_write_b128 v72, v[36:39]
s_barrier
v_mfma_f32_16x16x16_f16 v[12:15], v[46:47], v[26:27], v[12:15]
ds_read_b128 v[48:51], v67
ds_read_b128 v[52:55], v67 offset:1024
v_mfma_f32_16x16x16_f16 v[0:3], v[48:49], v[28:29], v[0:3]
v_mfma_f32_16x16x16_f16 v[4:7], v[48:49], v[32:33], v[56:59]
v_mfma_f32_16x16x16_f16 v[8:11], v[52:53], v[28:29], v[8:11]
buffer_load_dwordx4 v[20:23], v70, s[16:19], s11 offen
v_mfma_f32_16x16x16_f16 v[0:3], v[50:51], v[30:31], v[0:3]
v_mfma_f32_16x16x16_f16 v[4:7], v[50:51], v[34:35], v[4:7]
buffer_load_dwordx4 v[24:27], v70, s[16:19], s12 offen
v_mfma_f32_16x16x16_f16 v[12:15], v[52:53], v[32:33], v[12:15]
v_mfma_f32_16x16x16_f16 v[8:11], v[54:55], v[30:31], v[8:11]
v_mfma_f32_16x16x16_f16 v[12:15], v[54:55], v[34:35], v[12:15]
s_add_i32 s2, s2, 2
s_cmp_lt_u32 s2, 60
s_cbranch_scc1 @0
"""

STAGE_TEXTS = [
    "R(0,0) R(1,0) M(0,0,0) M(0,1,0) LB(0) M(1,0,0) M(0,0,1) LA(0) M(1,1,0) LB(1) M(0,1,1) M(1,0,1) W(0) BAR "
    "M(1,1,1)",
    "R(0,0) R(1,0) M(0,0,0) M(0,1,0) M(1,0,0) LB(0) M(0,0,1) M(0,1,1) LB(1) M(1,1,0) M(1,0,1) M(1,1,1)",
]


def _schedule_of(text):
    """The words of every stage of the printed SCHEDULE_TEXT."""
    block = text[text.index("SCHEDULE_TEXT = (") :].splitlines()[1:]
    stages = []
    for row in block:
        row = row.strip()
        if row.startswith("# stage"):
            stages.append("")
        elif row.startswith('"'):
            stages[-1] += row.rstrip(",").strip('"')
    return [" ".join(s.split()) for s in stages]


def test_the_steps_of_a_loop_body_as_a_schedule_text_of_two_stages(tmp_path):
    data, text = _steps(tmp_path, "two", TWO_STAGES, "--stages", "2")
    assert data["schedule"] == STAGE_TEXTS
    assert _schedule_of(text) == STAGE_TEXTS
    head = text[text.index("schedule: ") :].splitlines()[0]
    assert head == (
        "schedule: the steps as a schedule text in the words of the skill's references/schedule-table.md, 2 stage(s); "
        "rows without a word (waits and nops not counted): branch 1, other 2"
    )
    words = {row["pos"]: row.get("step") for row in data["rows"] if row["pos"] is not None}
    assert words[0] == "R(0,0)" and words[2] == "M(0,0,0)" and words[13] == "BAR" and words[27] is None
    # One stage: the K atoms run on along each accumulator, the reads of both stages are ranked together.
    one = _steps(tmp_path, "one", TWO_STAGES)[0]["schedule"]
    assert len(one) == 1 and one[0].startswith("R(0,0) R(1,0) M(0,0,0)") and "M(1,1,3)" in one[0]
    assert "R(0,1) R(1,1)" in one[0]


# Two LDS writes through two address registers, each fed by its own load; one read feeds A, one B, one no MMA.
TWO_WRITES = """\
buffer_load_dwordx4 v[28:31], v70, s[16:19], s9 offen
buffer_load_dwordx4 v[32:35], v71, s[16:19], s9 offen
ds_read_b128 v[40:43], v66
ds_read_b128 v[44:47], v67
ds_read_b32 v60, v66 offset:64
v_mfma_f32_16x16x16_f16 v[0:3], v[40:41], v[44:45], v[0:3]
v_mfma_f32_16x16x16_f16 v[0:3], v[42:43], v[46:47], v[0:3]
~ s_waitcnt vmcnt(0)
ds_write_b128 v72, v[28:31]
ds_write_b128 v73, v[32:35]
s_barrier
s_add_i32 s2, s2, 1
s_cmp_lt_u32 s2, 60
s_cbranch_scc1 @0
"""


def test_a_load_takes_the_whole_word_of_its_write_and_a_read_is_named_by_the_operand_it_feeds(tmp_path):
    data, text = _steps(tmp_path, "twow", TWO_WRITES)
    assert data["schedule"] == ["LA(0,0) LA(0,1) R(0,0) RB(0,0) RO(0) M(0,0,0) M(0,0,1) W(0,0) W(0,1) BAR"]
    assert _schedule_of(text) == data["schedule"]


def test_a_read_that_feeds_the_mmas_of_another_stage_is_named_ro_and_a_note_says_so(tmp_path):
    # The second read of stage 1 moved up behind the barrier of stage 0: its m would be one of the other stage.
    read = "ds_read_b128 v[52:55], v67 offset:1024\n"
    early = TWO_STAGES.replace(read, "").replace("s_barrier\n", "s_barrier\n" + read)
    data, text = _steps(tmp_path, "early", early, "--stages", "2")
    assert data["schedule"] == [
        STAGE_TEXTS[0].replace("BAR ", "BAR RO(0) "),
        STAGE_TEXTS[1].replace("R(0,0) R(1,0) ", "R(0,0) "),
    ]
    assert "stage 0: 1 LDS read feeds MMAs of another stage: it is named RO(i) (check --stages)" in text


# A load issued behind the last MMA of stage 0, in front of the barrier that starts stage 1.
LOAD_BEFORE_BAR = """\
ds_read_b128 v[40:43], v66
v_mfma_f32_16x16x16_f16 v[0:3], v[40:41], v[20:21], v[0:3]
v_mfma_f32_16x16x16_f16 v[0:3], v[42:43], v[22:23], v[0:3]
buffer_load_dwordx4 v[28:31], v70, s[16:19], s9 offen
s_barrier
ds_read_b128 v[44:47], v67
v_mfma_f32_16x16x16_f16 v[4:7], v[44:45], v[28:29], v[4:7]
v_mfma_f32_16x16x16_f16 v[4:7], v[46:47], v[30:31], v[4:7]
s_add_i32 s2, s2, 1
s_cmp_lt_u32 s2, 60
s_cbranch_scc1 @0
"""


def test_a_stage_ends_at_the_barrier_behind_its_last_mma(tmp_path):
    data, text = _steps(tmp_path, "bar", LOAD_BEFORE_BAR, "--stages", "2")
    assert data["schedule"] == ["R(0,0) M(0,0,0) M(0,0,1) LB(0)", "BAR R(0,0) M(0,0,0) M(0,0,1)"]

    # With two barriers between the stages, the next stage opens at the first: the load between them is its.
    two = LOAD_BEFORE_BAR.replace(
        "s_barrier\n", "s_barrier\nbuffer_load_dwordx4 v[32:35], v71, s[16:19], s9 offen\ns_barrier\n"
    )
    data, text = _steps(tmp_path, "bar2", two, "--stages", "2")
    assert data["schedule"] == ["R(0,0) M(0,0,0) M(0,0,1) LB(0)", "BAR LB(0) BAR R(0,0) M(0,0,0) M(0,0,1)"]


def test_a_slice_keeps_the_waits_in_front_of_its_first_instruction(tmp_path):
    data, text = _steps(tmp_path, "front", TWO_STAGES, "--slice", "12:13")
    assert [(row["pos"], row["asm"]) for row in data["rows"]] == [
        (None, "s_waitcnt vmcnt(1)"),
        (12, "ds_write_b128 v72, v[36:39]"),
        (13, "s_barrier"),
    ]
    assert "[12:13; kept in front of 12: s_waitcnt vmcnt(1)]" in text


def test_stages_is_refused_without_steps_and_when_the_mmas_do_not_split(tmp_path, capsys):
    names = _instruction_list(tmp_path, "gfx942")
    listing = tmp_path / "two.lst"
    listing.write_text(TWO_STAGES)
    tool = _load(REPO_ROOT / "tools" / "asm2region.py", "asm2region_tool")
    for argv, said in (
        (
            ["--stages", "2", "--out", str(tmp_path / "o")],
            "--stages cuts the schedule text of --steps. fix: add --steps",
        ),
        (["--steps", "--stages", "0"], "--stages counts pipeline stages. fix: give 1 or more"),
    ):
        with pytest.raises(SystemExit) as refused:
            tool.main([str(listing), "--oplist", str(names), *argv])
        assert refused.value.code == 2 and said in capsys.readouterr().err
    with pytest.raises(SystemExit) as refused:
        tool.main([str(listing), "--oplist", str(names), "--steps", "--stages", "3"])
    assert str(refused.value) == (
        "asm2region: --stages 3: the listing has 16 MMAs, which do not split into 3 stages of the same count. fix: "
        "give the number of pipeline stages of the loop body (a divisor of 16), or leave --stages out"
    )
    assert not (tmp_path / "o").exists()


@pytest.mark.parametrize(
    "table, options, named",
    [
        ("--steps", ["--m0-nop"], "--m0-nop"),
        ("--census", ["--compiler", "assist", "--group", "v4:2"], "--compiler, --group"),
    ],
)
def test_an_option_of_the_region_with_a_table_that_writes_no_region_is_a_usage_error(
    tmp_path, capsys, table, options, named
):
    listing = tmp_path / "frag.lst"
    listing.write_text(FRAGMENT)
    tool = _load(REPO_ROOT / "tools" / "asm2region.py", "asm2region_tool")
    with pytest.raises(SystemExit) as refused:
        tool.main([str(listing), "--out", str(tmp_path / "out"), table, *options])
    assert refused.value.code == 2
    err = capsys.readouterr().err
    assert f"{named}: an option of the region written, and {table} writes no region. fix: leave" in err, err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "option, value, sample",
    [("--addr", "1f00-2040", "1f00:2040"), ("--addr", "1f00:zz", "1f00:2040"), ("--slice", "3:x", "12:40")],
)
def test_a_range_that_is_not_two_numbers_is_one_line(tmp_path, capsys, option, value, sample):
    listing = tmp_path / "frag.lst"
    listing.write_text(FRAGMENT)
    tool = _load(REPO_ROOT / "tools" / "asm2region.py", "asm2region_tool")
    with pytest.raises(SystemExit) as refused:
        tool.main([str(listing), "--out", str(tmp_path / "out"), option, value])
    assert refused.value.code == 2
    err = capsys.readouterr().err
    assert err.startswith(f"asm2region: {option} takes A:B") and err.endswith(f"fix: write it as {sample}\n"), err
    assert err.count("\n") == 1, err


def test_a_missing_listing_or_instruction_list_is_one_line_and_exit_status_1(tmp_path):
    listing = tmp_path / "frag.lst"
    listing.write_text(FRAGMENT)
    tool = REPO_ROOT / "tools" / "asm2region.py"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for argv, text in (
        ([str(tmp_path / "none.lst")], f"{tmp_path / 'none.lst'}: no such file, the listing or code object"),
        (
            [str(listing), "--oplist", str(tmp_path / "none.tsv")],
            f"{tmp_path / 'none.tsv'}: no such file, the machine-op list",
        ),
    ):
        done = subprocess.run(
            [sys.executable, str(tool), *argv, "--out", str(tmp_path / "out")], env=env, capture_output=True, text=True
        )
        assert done.returncode == 1 and done.stdout == "", done.stderr
        assert done.stderr.startswith(f"asm2region: {text}") and done.stderr.count("\n") == 1, done.stderr
        assert done.stderr.rstrip().endswith("fix: give the path of an existing file"), done.stderr
