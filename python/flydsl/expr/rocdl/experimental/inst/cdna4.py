# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""CDNA4 (gfx950) instruction declarations.

Each generated signature shows the logical operand types and default result.
Input keywords follow the ISA fields of the default encoding. For register
classes, inspect the operands in ``op.forms``. A source named ``vdst`` or
``sdst`` supplies the previous destination value.
Passing ``out=`` writes to register tensors and returns ``None``.
Use ``dtype=`` to select a result of the same width.
Supplying a field marked ``forced`` selects the machine form. See ``cdna4.pyi`` for overloads
and ``cdna4.Mod`` for source modifiers. Use ``help(V_ADD_F32)`` for an example.
"""

from ....._mlir.dialects import _rocdl_ops_gen as _rocdl
from ....numeric import (
    BFloat16,
    Boolean,
    Float8E4M3FN,
    Float8E5M2,
    Float16,
    Float32,
    Int8,
    Int32,
    Int64,
)
from . import _copy as mem
from . import _core, _operands
from . import _generated as m
from . import _mma as matrix
from . import _valu as valu
from ._core import Arg, Imm
from ._generated import (
    BFloat16x2,
    BFloat16x8,
    BFloat16x32,
    Float8E4M3FNx8,
    Float8E5M2x8,
    Float16x2,
    Float16x8,
    Float16x32,
    Float32x2,
    Float32x4,
    Float32x16,
    Float32x32,
    Int8x16,
    Int16x2,
    Int16x4,
    Int32x2,
    Int32x3,
    Int32x4,
    Int32x6,
    Int32x16,
)
from .cdna3 import (  # noqa: F401
    ASYNCMARK,
    BUFFER_ATOMIC_ADD_F32,
    BUFFER_ATOMIC_ADD_F64,
    BUFFER_ATOMIC_CMPSWAP,
    BUFFER_ATOMIC_CMPSWAP_X2,
    BUFFER_ATOMIC_MAX_F64,
    BUFFER_ATOMIC_PK_ADD_F16,
    BUFFER_ATOMIC_SMAX,
    BUFFER_ATOMIC_SMAX_X2,
    BUFFER_ATOMIC_UMIN,
    BUFFER_ATOMIC_UMIN_X2,
    BUFFER_LOAD_DWORD,
    BUFFER_LOAD_DWORD_LDS,
    BUFFER_LOAD_DWORDX2,
    BUFFER_LOAD_DWORDX3,
    BUFFER_LOAD_DWORDX4,
    BUFFER_LOAD_UBYTE,
    BUFFER_LOAD_UBYTE_LDS,
    BUFFER_LOAD_USHORT,
    BUFFER_LOAD_USHORT_LDS,
    BUFFER_STORE_BYTE,
    BUFFER_STORE_DWORD,
    BUFFER_STORE_DWORDX2,
    BUFFER_STORE_DWORDX3,
    BUFFER_STORE_DWORDX4,
    BUFFER_STORE_SHORT,
    DS_ADD_F32,
    DS_ADD_F64,
    DS_ADD_RTN_F32,
    DS_ADD_RTN_F64,
    DS_ADD_RTN_U32,
    DS_ADD_RTN_U64,
    DS_ADD_U32,
    DS_ADD_U64,
    DS_AND_B32,
    DS_AND_B64,
    DS_AND_RTN_B32,
    DS_AND_RTN_B64,
    DS_BPERMUTE_B32,
    DS_CMPST_RTN_B32,
    DS_CMPST_RTN_B64,
    DS_DEC_RTN_U32,
    DS_DEC_RTN_U64,
    DS_DEC_U32,
    DS_DEC_U64,
    DS_INC_RTN_U32,
    DS_INC_RTN_U64,
    DS_INC_U32,
    DS_INC_U64,
    DS_MAX_F32,
    DS_MAX_F64,
    DS_MAX_I32,
    DS_MAX_I64,
    DS_MAX_RTN_F32,
    DS_MAX_RTN_F64,
    DS_MAX_RTN_I32,
    DS_MAX_RTN_I64,
    DS_MAX_RTN_U32,
    DS_MAX_RTN_U64,
    DS_MAX_U32,
    DS_MAX_U64,
    DS_MIN_F32,
    DS_MIN_F64,
    DS_MIN_I32,
    DS_MIN_I64,
    DS_MIN_RTN_F32,
    DS_MIN_RTN_F64,
    DS_MIN_RTN_I32,
    DS_MIN_RTN_I64,
    DS_MIN_RTN_U32,
    DS_MIN_RTN_U64,
    DS_MIN_U32,
    DS_MIN_U64,
    DS_OR_B32,
    DS_OR_B64,
    DS_OR_RTN_B32,
    DS_OR_RTN_B64,
    DS_PERMUTE_B32,
    DS_PK_ADD_BF16,
    DS_PK_ADD_F16,
    DS_PK_ADD_RTN_BF16,
    DS_PK_ADD_RTN_F16,
    DS_READ_B32,
    DS_READ_B64,
    DS_READ_B96,
    DS_READ_B128,
    DS_READ_I8,
    DS_READ_I16,
    DS_READ_U8,
    DS_READ_U16,
    DS_SUB_RTN_U32,
    DS_SUB_RTN_U64,
    DS_SUB_U32,
    DS_SUB_U64,
    DS_SWIZZLE_B32,
    DS_WRITE_B8,
    DS_WRITE_B16,
    DS_WRITE_B32,
    DS_WRITE_B64,
    DS_WRITE_B96,
    DS_WRITE_B128,
    DS_WRXCHG_RTN_B32,
    DS_WRXCHG_RTN_B64,
    DS_XOR_B32,
    DS_XOR_B64,
    DS_XOR_RTN_B32,
    DS_XOR_RTN_B64,
    GLOBAL_LOAD_DWORD,
    GLOBAL_LOAD_DWORDX2,
    GLOBAL_LOAD_DWORDX3,
    GLOBAL_LOAD_DWORDX4,
    GLOBAL_LOAD_LDS_DWORD,
    GLOBAL_LOAD_LDS_UBYTE,
    GLOBAL_LOAD_LDS_USHORT,
    GLOBAL_LOAD_UBYTE,
    GLOBAL_LOAD_USHORT,
    GLOBAL_STORE_BYTE,
    GLOBAL_STORE_DWORD,
    GLOBAL_STORE_DWORDX2,
    GLOBAL_STORE_DWORDX3,
    GLOBAL_STORE_DWORDX4,
    GLOBAL_STORE_SHORT,
    S_ADD_I32,
    S_ADD_U32,
    S_ADDC_U32,
    S_ADDK_I32,
    S_AND_B32,
    S_BARRIER,
    S_BUFFER_LOAD_DWORD,
    S_BUFFER_LOAD_DWORDX2,
    S_BUFFER_LOAD_DWORDX4,
    S_BUFFER_LOAD_DWORDX8,
    S_BUFFER_LOAD_DWORDX16,
    S_CMP_EQ_U32,
    S_CMP_EQ_U64,
    S_CMP_LE_U32,
    S_CMP_LT_I32,
    S_LOAD_DWORD,
    S_LOAD_DWORDX2,
    S_LSHL_B32,
    S_LSHR_B32,
    S_MIN_U32,
    S_MOV_B32,
    S_MUL_HI_U32,
    S_MUL_I32,
    S_NOP,
    S_SETPRIO,
    S_SLEEP,
    S_SUB_I32,
    S_SUB_U32,
    S_WAITCNT,
    V_ADD_F16,
    V_ADD_F32,
    V_ADD_F64,
    V_ADD_U32,
    V_AND_B32,
    V_ASHRREV_I32,
    V_CVT_F32_BF8,
    V_CVT_F32_FP8,
    V_CVT_PK_BF8_F32,
    V_CVT_PK_F32_BF8,
    V_CVT_PK_F32_FP8,
    V_CVT_PK_FP8_F32,
    V_CVT_PKNORM_U16_F32,
    V_CVT_PKRTZ_F16_F32,
    V_CVT_SR_BF8_F32,
    V_CVT_SR_FP8_F32,
    V_DOT2_F32_F16,
    V_DOT2_I32_I16,
    V_DOT2_U32_U16,
    V_DOT4_I32_I8,
    V_DOT4_U32_U8,
    V_DOT8_I32_I4,
    V_DOT8_U32_U4,
    V_EXP_F32,
    V_FMA_F16,
    V_FMA_F32,
    V_FMA_F64,
    V_FMAC_F32,
    V_LOG_F32,
    V_LSHLREV_B32,
    V_LSHRREV_B32,
    V_MAX3_F32,
    V_MAX_F32,
    V_MBCNT_HI_U32_B32,
    V_MBCNT_LO_U32_B32,
    V_MED3_F16,
    V_MED3_F32,
    V_MFMA_F32_4X4X1_16B_F32,
    V_MFMA_F32_4X4X4_16B_BF16,
    V_MFMA_F32_4X4X4_16B_F16,
    V_MFMA_F32_16X16X1_4B_F32,
    V_MFMA_F32_16X16X4_4B_BF16,
    V_MFMA_F32_16X16X4_4B_F16,
    V_MFMA_F32_16X16X4_F32,
    V_MFMA_F32_16X16X16_BF16,
    V_MFMA_F32_16X16X16_F16,
    V_MFMA_F32_32X32X1_2B_F32,
    V_MFMA_F32_32X32X2_F32,
    V_MFMA_F32_32X32X4_2B_BF16,
    V_MFMA_F32_32X32X4_2B_F16,
    V_MFMA_F32_32X32X8_BF16,
    V_MFMA_F32_32X32X8_F16,
    V_MFMA_F64_4X4X4_4B_F64,
    V_MFMA_F64_16X16X4_F64,
    V_MFMA_I32_4X4X4_16B_I8,
    V_MFMA_I32_16X16X4_4B_I8,
    V_MFMA_I32_16X16X32_I8,
    V_MFMA_I32_32X32X4_2B_I8,
    V_MFMA_I32_32X32X16_I8,
    V_MIN_F32,
    V_MOV_B32,
    V_MOV_B64,
    V_MUL_F16,
    V_MUL_F32,
    V_MUL_F64,
    V_MUL_LO_U32,
    V_NOP,
    V_OR_B32,
    V_PERM_B32,
    V_PK_MUL_F32,
    V_RCP_F32,
    V_READFIRSTLANE_B32,
    V_READLANE_B32,
    V_RSQ_F32,
    V_SMFMAC_F32_16X16X32_BF16,
    V_SMFMAC_F32_16X16X32_F16,
    V_SMFMAC_F32_32X32X16_BF16,
    V_SMFMAC_F32_32X32X16_F16,
    V_SMFMAC_I32_16X16X64_I8,
    V_SMFMAC_I32_32X32X32_I8,
    V_SQRT_F32,
    V_SUB_F32,
    V_SUB_U32,
    V_SUBREV_U32,
    V_XOR_B32,
    WAIT_ASYNCMARK,
    V_ADD_CO_U32_e64,
    V_ADD_F16_e32,
    V_ADD_F32_e32,
    V_ADD_F32_e64,
    V_ADD_F64_e64,
    V_ADD_U32_e32,
    V_ADD_U32_e64,
    V_ADDC_CO_U32_e64,
    V_AND_B32_e32,
    V_AND_B32_e64,
    V_ASHRREV_I32_e32,
    V_BFE_U32_e64,
    V_CMP_EQ_F32_e64,
    V_CMP_EQ_U32_e64,
    V_CMP_GE_F32_e64,
    V_CMP_LE_U32_e32,
    V_CMP_LE_U32_e64,
    V_CMP_LT_F32_e32,
    V_CMP_LT_F32_e64,
    V_CMP_LT_I32_e64,
    V_CMP_LT_U32_e64,
    V_CNDMASK_B32_e32,
    V_CNDMASK_B32_e64,
    V_CVT_F32_I32_e32,
    V_CVT_F32_U32_e32,
    V_CVT_I32_F32_e32,
    V_CVT_U32_F32_e32,
    V_EXP_F32_e32,
    V_EXP_F32_e64,
    V_FMA_F16_e64,
    V_FMA_F32_e64,
    V_FMA_F64_e64,
    V_FMAC_F32_e32,
    V_LOG_F32_e32,
    V_LOG_F32_e64,
    V_LSHLREV_B32_e32,
    V_LSHRREV_B32_e32,
    V_MAX3_F32_e64,
    V_MAX_F32_e32,
    V_MAX_F32_e64,
    V_MIN_F32_e32,
    V_MIN_F32_e64,
    V_MOV_B32_e32,
    V_MOV_B64_e32,
    V_MUL_F16_e32,
    V_MUL_F32_e32,
    V_MUL_F32_e64,
    V_MUL_F64_e64,
    V_MUL_HI_U32_e64,
    V_MUL_I32_I24_e32,
    V_MUL_LO_U32_e64,
    V_OR_B32_e32,
    V_OR_B32_e64,
    V_RCP_F32_e32,
    V_RCP_F32_e64,
    V_RCP_IFLAG_F32_e32,
    V_RSQ_F32_e32,
    V_RSQ_F32_e64,
    V_SQRT_F32_e32,
    V_SQRT_F32_e64,
    V_SUB_F32_e32,
    V_SUB_F32_e64,
    V_SUB_I32_e64,
    V_SUB_U32_e32,
    V_SUB_U32_e64,
    V_SUBREV_U32_e32,
    V_XOR_B32_e32,
    V_XOR_B32_e64,
)


class Mod:
    """CDNA4 (gfx950) source modifiers."""

    ABS = _operands.ABS
    NEG = _operands.NEG
    NEG_ABS = _operands.NEG_ABS


# Buffer atomics
BUFFER_ATOMIC_PK_ADD_BF16 = mem.buffer_atomic(m.BUFFER_ATOMIC_PK_ADD_BF16, "fadd", BFloat16x2)
"""(vdata: BFloat16x2, srsrc: Ptr.BUFFER, vaddr: Int32, soffset: Int32 = 0,
    *, aux=0, offset=0, out=None, force=False) -> type(vdata) [forced: offset]"""

# Async LDS transfers
BUFFER_LOAD_DWORDX3_LDS = mem.lds_dma(m.BUFFER_LOAD_DWORDX3_LDS)
"""(srsrc: Ptr.BUFFER, lds_ptr: Ptr.LDS, vaddr: Int32, soffset: Int32 = 0, *, offset=0, aux=0, force=False) -> None"""

BUFFER_LOAD_DWORDX4_LDS = mem.lds_dma(m.BUFFER_LOAD_DWORDX4_LDS)
"""(srsrc: Ptr.BUFFER, lds_ptr: Ptr.LDS, vaddr: Int32, soffset: Int32 = 0, *, offset=0, aux=0, force=False) -> None"""

GLOBAL_LOAD_LDS_DWORDX3 = mem.lds_dma(m.GLOBAL_LOAD_LDS_DWORDX3)
"""(addr: Ptr.GLOBAL, lds_ptr: Ptr.LDS, *, offset=0, aux=0, force=False) -> None"""

GLOBAL_LOAD_LDS_DWORDX4 = mem.lds_dma(m.GLOBAL_LOAD_LDS_DWORDX4)
"""(addr: Ptr.GLOBAL, lds_ptr: Ptr.LDS, *, offset=0, aux=0, force=False) -> None"""

# LDS transpose reads
DS_READ_B64_TR_B4 = mem.ds_read_tr(m.DS_READ_B64_TR_B4, 4, Int32x2)
"""(addr: Ptr.LDS, *, dtype=None, offset=0, out=None, force=False) -> Int32x2 [forced: offset]"""

DS_READ_B64_TR_B8 = mem.ds_read_tr(m.DS_READ_B64_TR_B8, 8, Int32x2)
"""(addr: Ptr.LDS, *, dtype=None, offset=0, out=None, force=False) -> Int32x2 [forced: offset]"""

DS_READ_B64_TR_B16 = mem.ds_read_tr(m.DS_READ_B64_TR_B16, 16, Int16x4)
"""(addr: Ptr.LDS, *, dtype=None, offset=0, out=None, force=False) -> Int16x4 [forced: offset]"""

DS_READ_B96_TR_B6 = mem.ds_read_tr(m.DS_READ_B96_TR_B6, 6, Int32x3)
"""(addr: Ptr.LDS, *, dtype=None, offset=0, out=None, force=False) -> Int32x3 [forced: offset]"""

# Matrix operations
V_MFMA_F32_16X16X32_BF16 = matrix.mfma(
    m.V_MFMA_F32_16X16X32_BF16, "rocdl.mfma.f32.16x16x32.bf16", BFloat16x8, Float32x4, atom=True
)
"""(src0: BFloat16x8, src1: BFloat16x8, src2: Float32x4,
    *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x4"""

V_MFMA_F32_16X16X32_F16 = matrix.mfma(
    m.V_MFMA_F32_16X16X32_F16, "rocdl.mfma.f32.16x16x32.f16", Float16x8, Float32x4, atom=True
)
"""(src0: Float16x8, src1: Float16x8, src2: Float32x4, *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x4"""

V_MFMA_F32_32X32X16_BF16 = matrix.mfma(
    m.V_MFMA_F32_32X32X16_BF16, "rocdl.mfma.f32.32x32x16.bf16", BFloat16x8, Float32x16, atom=True
)
"""(src0: BFloat16x8, src1: BFloat16x8, src2: Float32x16,
    *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x16"""

V_MFMA_F32_32X32X16_F16 = matrix.mfma(
    m.V_MFMA_F32_32X32X16_F16, "rocdl.mfma.f32.32x32x16.f16", Float16x8, Float32x16, atom=True
)
"""(src0: Float16x8, src1: Float16x8, src2: Float32x16,
    *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x16"""

V_MFMA_I32_16X16X64_I8 = matrix.mfma(
    m.V_MFMA_I32_16X16X64_I8, "rocdl.mfma.i32.16x16x64.i8", Int8x16, Int32x4, packed=Int32x4, atom=True
)
"""(src0: Int8x16, src1: Int8x16, src2: Int32x4, *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Int32x4"""

V_MFMA_I32_32X32X32_I8 = matrix.mfma(
    m.V_MFMA_I32_32X32X32_I8, "rocdl.mfma.i32.32x32x32.i8", Int8x16, Int32x16, packed=Int32x4, atom=True
)
"""(src0: Int8x16, src1: Int8x16, src2: Int32x16, *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Int32x16"""

# Scaled matrix operations
V_MFMA_SCALE_F32_16X16X128_F8F6F4 = matrix.scale_mfma(
    m.V_MFMA_SCALE_F32_16X16X128_F8F6F4, "rocdl.mfma.scale.f32.16x16x128.f8f6f4", Float32x4
)
"""(src0: Float8E4M3FNx32 | Float8E5M2x32 | Float6E2M3FNx32 | Float6E3M2FNx32 | Float4E2M1FNx32,
    src1: Float8E4M3FNx32 | Float8E5M2x32 | Float6E2M3FNx32 | Float6E3M2FNx32 | Float4E2M1FNx32, src2: Float32x4,
    scale_src0: Float8E8M0FNUx4, scale_src1: Float8E8M0FNUx4,
    *, opsel_a=0, opsel_b=0, out=None, force=False) -> Float32x4"""

V_MFMA_SCALE_F32_32X32X64_F8F6F4 = matrix.scale_mfma(
    m.V_MFMA_SCALE_F32_32X32X64_F8F6F4, "rocdl.mfma.scale.f32.32x32x64.f8f6f4", Float32x16
)
"""(src0: Float8E4M3FNx32 | Float8E5M2x32 | Float6E2M3FNx32 | Float6E3M2FNx32 | Float4E2M1FNx32,
    src1: Float8E4M3FNx32 | Float8E5M2x32 | Float6E2M3FNx32 | Float6E3M2FNx32 | Float4E2M1FNx32,
    src2: Float32x16, scale_src0: Float8E8M0FNUx4, scale_src1: Float8E8M0FNUx4,
    *, opsel_a=0, opsel_b=0, out=None, force=False) -> Float32x16"""

# Sparse matrix operations
V_SMFMAC_F32_16X16X128_BF8_BF8 = matrix.smfmac(m.V_SMFMAC_F32_16X16X128_BF8_BF8, Float8E5M2)
"""(src0: Float8E5M2x16, src1: Float8E5M2x32, src2: Int32, vdst: Float32x4,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x4"""

V_SMFMAC_F32_16X16X128_BF8_FP8 = matrix.smfmac(m.V_SMFMAC_F32_16X16X128_BF8_FP8, Float8E5M2, Float8E4M3FN)
"""(src0: Float8E5M2x16, src1: Float8E4M3FNx32, src2: Int32, vdst: Float32x4,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x4"""

V_SMFMAC_F32_16X16X128_FP8_BF8 = matrix.smfmac(m.V_SMFMAC_F32_16X16X128_FP8_BF8, Float8E4M3FN, Float8E5M2)
"""(src0: Float8E4M3FNx16, src1: Float8E5M2x32, src2: Int32, vdst: Float32x4,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x4"""

V_SMFMAC_F32_16X16X128_FP8_FP8 = matrix.smfmac(m.V_SMFMAC_F32_16X16X128_FP8_FP8, Float8E4M3FN)
"""(src0: Float8E4M3FNx16, src1: Float8E4M3FNx32, src2: Int32, vdst: Float32x4,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x4"""

V_SMFMAC_F32_16X16X64_BF16 = matrix.smfmac(m.V_SMFMAC_F32_16X16X64_BF16, BFloat16)
"""(src0: BFloat16x8, src1: BFloat16x16, src2: Int32, vdst: Float32x4,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x4"""

V_SMFMAC_F32_16X16X64_BF8_BF8 = matrix.smfmac(m.V_SMFMAC_F32_16X16X64_BF8_BF8, Float8E5M2)
"""(src0: Float8E5M2x8, src1: Float8E5M2x16, src2: Int32, vdst: Float32x4,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x4"""

V_SMFMAC_F32_16X16X64_BF8_FP8 = matrix.smfmac(m.V_SMFMAC_F32_16X16X64_BF8_FP8, Float8E5M2, Float8E4M3FN)
"""(src0: Float8E5M2x8, src1: Float8E4M3FNx16, src2: Int32, vdst: Float32x4,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x4"""

V_SMFMAC_F32_16X16X64_F16 = matrix.smfmac(m.V_SMFMAC_F32_16X16X64_F16, Float16)
"""(src0: Float16x8, src1: Float16x16, src2: Int32, vdst: Float32x4,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x4"""

V_SMFMAC_F32_16X16X64_FP8_BF8 = matrix.smfmac(m.V_SMFMAC_F32_16X16X64_FP8_BF8, Float8E4M3FN, Float8E5M2)
"""(src0: Float8E4M3FNx8, src1: Float8E5M2x16, src2: Int32, vdst: Float32x4,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x4"""

V_SMFMAC_F32_16X16X64_FP8_FP8 = matrix.smfmac(m.V_SMFMAC_F32_16X16X64_FP8_FP8, Float8E4M3FN)
"""(src0: Float8E4M3FNx8, src1: Float8E4M3FNx16, src2: Int32, vdst: Float32x4,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x4"""

V_SMFMAC_F32_32X32X32_BF16 = matrix.smfmac(m.V_SMFMAC_F32_32X32X32_BF16, BFloat16)
"""(src0: BFloat16x8, src1: BFloat16x16, src2: Int32, vdst: Float32x16,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x16"""

V_SMFMAC_F32_32X32X32_BF8_BF8 = matrix.smfmac(m.V_SMFMAC_F32_32X32X32_BF8_BF8, Float8E5M2)
"""(src0: Float8E5M2x8, src1: Float8E5M2x16, src2: Int32, vdst: Float32x16,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x16"""

V_SMFMAC_F32_32X32X32_BF8_FP8 = matrix.smfmac(m.V_SMFMAC_F32_32X32X32_BF8_FP8, Float8E5M2, Float8E4M3FN)
"""(src0: Float8E5M2x8, src1: Float8E4M3FNx16, src2: Int32, vdst: Float32x16,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x16"""

V_SMFMAC_F32_32X32X32_F16 = matrix.smfmac(m.V_SMFMAC_F32_32X32X32_F16, Float16)
"""(src0: Float16x8, src1: Float16x16, src2: Int32, vdst: Float32x16,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x16"""

V_SMFMAC_F32_32X32X32_FP8_BF8 = matrix.smfmac(m.V_SMFMAC_F32_32X32X32_FP8_BF8, Float8E4M3FN, Float8E5M2)
"""(src0: Float8E4M3FNx8, src1: Float8E5M2x16, src2: Int32, vdst: Float32x16,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x16"""

V_SMFMAC_F32_32X32X32_FP8_FP8 = matrix.smfmac(m.V_SMFMAC_F32_32X32X32_FP8_FP8, Float8E4M3FN)
"""(src0: Float8E4M3FNx8, src1: Float8E4M3FNx16, src2: Int32, vdst: Float32x16,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x16"""

V_SMFMAC_F32_32X32X64_BF8_BF8 = matrix.smfmac(m.V_SMFMAC_F32_32X32X64_BF8_BF8, Float8E5M2)
"""(src0: Float8E5M2x16, src1: Float8E5M2x32, src2: Int32, vdst: Float32x16,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x16"""

V_SMFMAC_F32_32X32X64_BF8_FP8 = matrix.smfmac(m.V_SMFMAC_F32_32X32X64_BF8_FP8, Float8E5M2, Float8E4M3FN)
"""(src0: Float8E5M2x16, src1: Float8E4M3FNx32, src2: Int32, vdst: Float32x16,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x16"""

V_SMFMAC_F32_32X32X64_FP8_BF8 = matrix.smfmac(m.V_SMFMAC_F32_32X32X64_FP8_BF8, Float8E4M3FN, Float8E5M2)
"""(src0: Float8E4M3FNx16, src1: Float8E5M2x32, src2: Int32, vdst: Float32x16,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x16"""

V_SMFMAC_F32_32X32X64_FP8_FP8 = matrix.smfmac(m.V_SMFMAC_F32_32X32X64_FP8_FP8, Float8E4M3FN)
"""(src0: Float8E4M3FNx16, src1: Float8E4M3FNx32, src2: Int32, vdst: Float32x16,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x16"""

V_SMFMAC_I32_16X16X128_I8 = matrix.smfmac(m.V_SMFMAC_I32_16X16X128_I8, Int8)
"""(src0: Int8x16, src1: Int8x32, src2: Int32, vdst: Int32x4, *, cbsz=0, abid=0, out=None, force=False) -> Int32x4"""

V_SMFMAC_I32_32X32X64_I8 = matrix.smfmac(m.V_SMFMAC_I32_32X32X64_I8, Int8)
"""(src0: Int8x16, src1: Int8x32, src2: Int32, vdst: Int32x16, *, cbsz=0, abid=0, out=None, force=False) -> Int32x16"""

# FP8 and BF8 matrix operations (OCP)
V_MFMA_F32_16X16X32_BF8_BF8 = matrix.mfma(
    m.V_MFMA_F32_16X16X32_BF8_BF8, "rocdl.mfma.f32.16x16x32.bf8.bf8", Float8E5M2x8, Float32x4, packed=Int64, atom=True
)
"""(src0: Float8E5M2x8, src1: Float8E5M2x8, src2: Float32x4,
    *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x4"""

V_MFMA_F32_16X16X32_BF8_FP8 = matrix.mfma(
    m.V_MFMA_F32_16X16X32_BF8_FP8,
    "rocdl.mfma.f32.16x16x32.bf8.fp8",
    Float8E5M2x8,
    Float32x4,
    b=Float8E4M3FNx8,
    packed=Int64,
    atom=True,
)
"""(src0: Float8E5M2x8, src1: Float8E4M3FNx8, src2: Float32x4,
    *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x4"""

V_MFMA_F32_16X16X32_FP8_BF8 = matrix.mfma(
    m.V_MFMA_F32_16X16X32_FP8_BF8,
    "rocdl.mfma.f32.16x16x32.fp8.bf8",
    Float8E4M3FNx8,
    Float32x4,
    b=Float8E5M2x8,
    packed=Int64,
    atom=True,
)
"""(src0: Float8E4M3FNx8, src1: Float8E5M2x8, src2: Float32x4,
    *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x4"""

V_MFMA_F32_16X16X32_FP8_FP8 = matrix.mfma(
    m.V_MFMA_F32_16X16X32_FP8_FP8, "rocdl.mfma.f32.16x16x32.fp8.fp8", Float8E4M3FNx8, Float32x4, packed=Int64, atom=True
)
"""(src0: Float8E4M3FNx8, src1: Float8E4M3FNx8, src2: Float32x4,
    *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x4"""

V_MFMA_F32_32X32X16_BF8_BF8 = matrix.mfma(
    m.V_MFMA_F32_32X32X16_BF8_BF8, "rocdl.mfma.f32.32x32x16.bf8.bf8", Float8E5M2x8, Float32x16, packed=Int64, atom=True
)
"""(src0: Float8E5M2x8, src1: Float8E5M2x8, src2: Float32x16,
    *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x16"""

V_MFMA_F32_32X32X16_BF8_FP8 = matrix.mfma(
    m.V_MFMA_F32_32X32X16_BF8_FP8,
    "rocdl.mfma.f32.32x32x16.bf8.fp8",
    Float8E5M2x8,
    Float32x16,
    b=Float8E4M3FNx8,
    packed=Int64,
    atom=True,
)
"""(src0: Float8E5M2x8, src1: Float8E4M3FNx8, src2: Float32x16,
    *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x16"""

V_MFMA_F32_32X32X16_FP8_BF8 = matrix.mfma(
    m.V_MFMA_F32_32X32X16_FP8_BF8,
    "rocdl.mfma.f32.32x32x16.fp8.bf8",
    Float8E4M3FNx8,
    Float32x16,
    b=Float8E5M2x8,
    packed=Int64,
    atom=True,
)
"""(src0: Float8E4M3FNx8, src1: Float8E5M2x8, src2: Float32x16,
    *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x16"""

V_MFMA_F32_32X32X16_FP8_FP8 = matrix.mfma(
    m.V_MFMA_F32_32X32X16_FP8_FP8,
    "rocdl.mfma.f32.32x32x16.fp8.fp8",
    Float8E4M3FNx8,
    Float32x16,
    packed=Int64,
    atom=True,
)
"""(src0: Float8E4M3FNx8, src1: Float8E4M3FNx8, src2: Float32x16,
    *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x16"""

# Lane exchange
V_PERMLANE16_SWAP_B32 = valu.permlane_swap(
    m.V_PERMLANE16_SWAP_B32_e32, m.V_PERMLANE16_SWAP_B32_e64, 16, _rocdl.Permlane16SwapOp
)
"""(vdst: Int32, src0: Int32, *, fi=False, bound_ctrl=False, out=None, force=False) -> Int32x2"""

V_PERMLANE16_SWAP_B32_e32 = valu.explicit_swap(m.V_PERMLANE16_SWAP_B32_e32)
"""(vdst: Int32, src0: Int32, *, out=None, force=False) -> (Int32, Int32)"""

V_PERMLANE16_SWAP_B32_e64 = valu.explicit_swap(m.V_PERMLANE16_SWAP_B32_e64)
"""(vdst: Int32, src0: Int32, *, fi=False, bound_ctrl=False, out=None, force=False) -> (Int32, Int32)"""

V_PERMLANE32_SWAP_B32 = valu.permlane_swap(
    m.V_PERMLANE32_SWAP_B32_e32, m.V_PERMLANE32_SWAP_B32_e64, 32, _rocdl.Permlane32SwapOp
)
"""(vdst: Int32, src0: Int32, *, fi=False, bound_ctrl=False, out=None, force=False) -> Int32x2"""

V_PERMLANE32_SWAP_B32_e32 = valu.explicit_swap(m.V_PERMLANE32_SWAP_B32_e32)
"""(vdst: Int32, src0: Int32, *, out=None, force=False) -> (Int32, Int32)"""

V_PERMLANE32_SWAP_B32_e64 = valu.explicit_swap(m.V_PERMLANE32_SWAP_B32_e64)
"""(vdst: Int32, src0: Int32, *, fi=False, bound_ctrl=False, out=None, force=False) -> (Int32, Int32)"""

# Packed dot products
V_DOT2_F32_BF16 = valu.dot(
    m.V_DOT2_F32_BF16, "rocdl.fdot2.f32.bf16", BFloat16x2, Float32, "``src0[0] * src1[0] + src0[1] * src1[1] + src2``."
)
"""(src0: BFloat16x2, src1: BFloat16x2, src2: Float32, *, clamp=False, out=None, force=False) -> Float32"""

# Conversions
_SRC_SEL_INDEX = Imm("src_sel_index", Int32, values=range(4))
_SRC_LO_HI_SEL = Imm("src_lo_hi_sel", Boolean)
_DST_SEL_INDEX = Imm("dst_sel_index", Int32, values=range(4))
_DST_LO_HI_SEL = Imm("dst_lo_hi_sel", Boolean)
V_CVT_SCALEF32_2XPK16_BF6_F32 = valu.cvt(
    m.V_CVT_SCALEF32_2XPK16_BF6_F32, (Arg("src0", Float32x16), Arg("src1", Float32x16), Arg("scale", Float32)), Int32x6
)
"""(src0: Float32x16, src1: Float32x16, src2: Float32, *, out=None, force=False) -> Int32x6"""

V_CVT_SCALEF32_2XPK16_FP6_F32 = valu.cvt(
    m.V_CVT_SCALEF32_2XPK16_FP6_F32, (Arg("src0", Float32x16), Arg("src1", Float32x16), Arg("scale", Float32)), Int32x6
)
"""(src0: Float32x16, src1: Float32x16, src2: Float32, *, out=None, force=False) -> Int32x6"""

V_CVT_SCALEF32_F16_BF8 = valu.cvt(
    m.V_CVT_SCALEF32_F16_BF8,
    (Arg("old_vdst", Float16x2), Arg("src", Int32), Arg("scale", Float32)),
    Float16x2,
    (
        _SRC_SEL_INDEX,
        _DST_LO_HI_SEL,
    ),
)
"""(vdst: Float16x2, src0: Int32, src1: Float32, src_sel_index: Int32, dst_lo_hi_sel: Boolean,
    *, out=None, force=False) -> Float16x2"""

V_CVT_SCALEF32_F16_FP8 = valu.cvt(
    m.V_CVT_SCALEF32_F16_FP8,
    (Arg("old_vdst", Float16x2), Arg("src", Int32), Arg("scale", Float32)),
    Float16x2,
    (
        _SRC_SEL_INDEX,
        _DST_LO_HI_SEL,
    ),
)
"""(vdst: Float16x2, src0: Int32, src1: Float32, src_sel_index: Int32, dst_lo_hi_sel: Boolean,
    *, out=None, force=False) -> Float16x2"""

V_CVT_SCALEF32_F32_BF8 = valu.cvt(
    m.V_CVT_SCALEF32_F32_BF8, (Arg("src", Int32), Arg("scale", Float32)), Float32, (_SRC_SEL_INDEX,)
)
"""(src0: Int32, src1: Float32, src_sel_index: Int32, *, out=None, force=False) -> Float32"""

V_CVT_SCALEF32_F32_FP8 = valu.cvt(
    m.V_CVT_SCALEF32_F32_FP8, (Arg("src", Int32), Arg("scale", Float32)), Float32, (_SRC_SEL_INDEX,)
)
"""(src0: Int32, src1: Float32, src_sel_index: Int32, *, out=None, force=False) -> Float32"""

V_CVT_SCALEF32_PK_BF16_BF8 = valu.cvt(
    m.V_CVT_SCALEF32_PK_BF16_BF8, (Arg("src", Int32), Arg("scale", Float32)), BFloat16x2, (_SRC_LO_HI_SEL,)
)
"""(src0: Int32, src1: Float32, src_lo_hi_sel: Boolean, *, out=None, force=False) -> BFloat16x2"""

V_CVT_SCALEF32_PK_BF16_FP4 = valu.cvt(
    m.V_CVT_SCALEF32_PK_BF16_FP4, (Arg("src", Int32), Arg("scale", Float32)), BFloat16x2, (_SRC_SEL_INDEX,)
)
"""(src0: Int32, src1: Float32, src_sel_index: Int32, *, out=None, force=False) -> BFloat16x2"""

V_CVT_SCALEF32_PK_BF16_FP8 = valu.cvt(
    m.V_CVT_SCALEF32_PK_BF16_FP8, (Arg("src", Int32), Arg("scale", Float32)), BFloat16x2, (_SRC_LO_HI_SEL,)
)
"""(src0: Int32, src1: Float32, src_lo_hi_sel: Boolean, *, out=None, force=False) -> BFloat16x2"""

V_CVT_SCALEF32_PK_BF8_BF16 = valu.cvt(
    m.V_CVT_SCALEF32_PK_BF8_BF16,
    (Arg("old_vdst", Int16x2), Arg("src0", BFloat16x2), Arg("scale", Float32)),
    Int16x2,
    (_DST_LO_HI_SEL,),
)
"""(vdst: Int16x2, src0: BFloat16x2, src1: Float32, dst_lo_hi_sel: Boolean, *, out=None, force=False) -> Int16x2"""

V_CVT_SCALEF32_PK_BF8_F16 = valu.cvt(
    m.V_CVT_SCALEF32_PK_BF8_F16,
    (Arg("old_vdst", Int16x2), Arg("src0", Float16x2), Arg("scale", Float32)),
    Int16x2,
    (_DST_LO_HI_SEL,),
)
"""(vdst: Int16x2, src0: Float16x2, src1: Float32, dst_lo_hi_sel: Boolean, *, out=None, force=False) -> Int16x2"""

V_CVT_SCALEF32_PK_BF8_F32 = valu.cvt(
    m.V_CVT_SCALEF32_PK_BF8_F32,
    (Arg("old_vdst", Int16x2), Arg("src0", Float32), Arg("src1", Float32), Arg("scale", Float32)),
    Int16x2,
    (_DST_LO_HI_SEL,),
)
"""(vdst: Int16x2, src0: Float32, src1: Float32, src2: Float32, dst_lo_hi_sel: Boolean,
    *, out=None, force=False) -> Int16x2"""

V_CVT_SCALEF32_PK_F16_BF8 = valu.cvt(
    m.V_CVT_SCALEF32_PK_F16_BF8, (Arg("src", Int32), Arg("scale", Float32)), Float16x2, (_SRC_LO_HI_SEL,)
)
"""(src0: Int32, src1: Float32, src_lo_hi_sel: Boolean, *, out=None, force=False) -> Float16x2"""

V_CVT_SCALEF32_PK_F16_FP4 = valu.cvt(
    m.V_CVT_SCALEF32_PK_F16_FP4, (Arg("src", Int32), Arg("scale", Float32)), Float16x2, (_SRC_SEL_INDEX,)
)
"""(src0: Int32, src1: Float32, src_sel_index: Int32, *, out=None, force=False) -> Float16x2"""

V_CVT_SCALEF32_PK_F16_FP8 = valu.cvt(
    m.V_CVT_SCALEF32_PK_F16_FP8, (Arg("src", Int32), Arg("scale", Float32)), Float16x2, (_SRC_LO_HI_SEL,)
)
"""(src0: Int32, src1: Float32, src_lo_hi_sel: Boolean, *, out=None, force=False) -> Float16x2"""

V_CVT_SCALEF32_PK_F32_BF8 = valu.cvt(
    m.V_CVT_SCALEF32_PK_F32_BF8, (Arg("src", Int32), Arg("scale", Float32)), Float32x2, (_SRC_LO_HI_SEL,)
)
"""(src0: Int32, src1: Float32, src_lo_hi_sel: Boolean, *, out=None, force=False) -> Float32x2"""

V_CVT_SCALEF32_PK_F32_FP4 = valu.cvt(
    m.V_CVT_SCALEF32_PK_F32_FP4, (Arg("src", Int32), Arg("scale", Float32)), Float32x2, (_SRC_SEL_INDEX,)
)
"""(src0: Int32, src1: Float32, src_sel_index: Int32, *, out=None, force=False) -> Float32x2"""

V_CVT_SCALEF32_PK_F32_FP8 = valu.cvt(
    m.V_CVT_SCALEF32_PK_F32_FP8, (Arg("src", Int32), Arg("scale", Float32)), Float32x2, (_SRC_LO_HI_SEL,)
)
"""(src0: Int32, src1: Float32, src_lo_hi_sel: Boolean, *, out=None, force=False) -> Float32x2"""

V_CVT_SCALEF32_PK_FP4_BF16 = valu.cvt(
    m.V_CVT_SCALEF32_PK_FP4_BF16,
    (Arg("old_vdst", Int32), Arg("src", BFloat16x2), Arg("scale", Float32)),
    Int32,
    (_DST_SEL_INDEX,),
)
"""(vdst: Int32, src0: BFloat16x2, src1: Float32, dst_sel_index: Int32, *, out=None, force=False) -> Int32"""

V_CVT_SCALEF32_PK_FP4_F16 = valu.cvt(
    m.V_CVT_SCALEF32_PK_FP4_F16,
    (Arg("old_vdst", Int32), Arg("src", Float16x2), Arg("scale", Float32)),
    Int32,
    (_DST_SEL_INDEX,),
)
"""(vdst: Int32, src0: Float16x2, src1: Float32, dst_sel_index: Int32, *, out=None, force=False) -> Int32"""

V_CVT_SCALEF32_PK_FP4_F32 = valu.cvt(
    m.V_CVT_SCALEF32_PK_FP4_F32,
    (Arg("old_vdst", Int32), Arg("src0", Float32), Arg("src1", Float32), Arg("scale", Float32)),
    Int32,
    (_DST_SEL_INDEX,),
)
"""(vdst: Int32, src0: Float32, src1: Float32, src2: Float32, dst_sel_index: Int32,
    *, out=None, force=False) -> Int32"""

V_CVT_SCALEF32_PK_FP8_BF16 = valu.cvt(
    m.V_CVT_SCALEF32_PK_FP8_BF16,
    (Arg("old_vdst", Int16x2), Arg("src0", BFloat16x2), Arg("scale", Float32)),
    Int16x2,
    (_DST_LO_HI_SEL,),
)
"""(vdst: Int16x2, src0: BFloat16x2, src1: Float32, dst_lo_hi_sel: Boolean, *, out=None, force=False) -> Int16x2"""

V_CVT_SCALEF32_PK_FP8_F16 = valu.cvt(
    m.V_CVT_SCALEF32_PK_FP8_F16,
    (Arg("old_vdst", Int16x2), Arg("src0", Float16x2), Arg("scale", Float32)),
    Int16x2,
    (_DST_LO_HI_SEL,),
)
"""(vdst: Int16x2, src0: Float16x2, src1: Float32, dst_lo_hi_sel: Boolean, *, out=None, force=False) -> Int16x2"""

V_CVT_SCALEF32_PK_FP8_F32 = valu.cvt(
    m.V_CVT_SCALEF32_PK_FP8_F32,
    (Arg("old_vdst", Int16x2), Arg("src0", Float32), Arg("src1", Float32), Arg("scale", Float32)),
    Int16x2,
    (_DST_LO_HI_SEL,),
)
"""(vdst: Int16x2, src0: Float32, src1: Float32, src2: Float32, dst_lo_hi_sel: Boolean,
    *, out=None, force=False) -> Int16x2"""

V_CVT_SCALEF32_PK32_BF16_BF6 = valu.cvt(
    m.V_CVT_SCALEF32_PK32_BF16_BF6, (Arg("src", Int32x6), Arg("scale", Float32)), BFloat16x32
)
"""(src0: Int32x6, src1: Float32, *, out=None, force=False) -> BFloat16x32"""

V_CVT_SCALEF32_PK32_BF16_FP6 = valu.cvt(
    m.V_CVT_SCALEF32_PK32_BF16_FP6, (Arg("src", Int32x6), Arg("scale", Float32)), BFloat16x32
)
"""(src0: Int32x6, src1: Float32, *, out=None, force=False) -> BFloat16x32"""

V_CVT_SCALEF32_PK32_BF6_BF16 = valu.cvt(
    m.V_CVT_SCALEF32_PK32_BF6_BF16, (Arg("src", BFloat16x32), Arg("scale", Float32)), Int32x6
)
"""(src0: BFloat16x32, src1: Float32, *, out=None, force=False) -> Int32x6"""

V_CVT_SCALEF32_PK32_BF6_F16 = valu.cvt(
    m.V_CVT_SCALEF32_PK32_BF6_F16, (Arg("src", Float16x32), Arg("scale", Float32)), Int32x6
)
"""(src0: Float16x32, src1: Float32, *, out=None, force=False) -> Int32x6"""

V_CVT_SCALEF32_PK32_F16_BF6 = valu.cvt(
    m.V_CVT_SCALEF32_PK32_F16_BF6, (Arg("src", Int32x6), Arg("scale", Float32)), Float16x32
)
"""(src0: Int32x6, src1: Float32, *, out=None, force=False) -> Float16x32"""

V_CVT_SCALEF32_PK32_F16_FP6 = valu.cvt(
    m.V_CVT_SCALEF32_PK32_F16_FP6, (Arg("src", Int32x6), Arg("scale", Float32)), Float16x32
)
"""(src0: Int32x6, src1: Float32, *, out=None, force=False) -> Float16x32"""

V_CVT_SCALEF32_PK32_F32_BF6 = valu.cvt(
    m.V_CVT_SCALEF32_PK32_F32_BF6, (Arg("src", Int32x6), Arg("scale", Float32)), Float32x32
)
"""(src0: Int32x6, src1: Float32, *, out=None, force=False) -> Float32x32"""

V_CVT_SCALEF32_PK32_F32_FP6 = valu.cvt(
    m.V_CVT_SCALEF32_PK32_F32_FP6, (Arg("src", Int32x6), Arg("scale", Float32)), Float32x32
)
"""(src0: Int32x6, src1: Float32, *, out=None, force=False) -> Float32x32"""

V_CVT_SCALEF32_PK32_FP6_BF16 = valu.cvt(
    m.V_CVT_SCALEF32_PK32_FP6_BF16, (Arg("src", BFloat16x32), Arg("scale", Float32)), Int32x6
)
"""(src0: BFloat16x32, src1: Float32, *, out=None, force=False) -> Int32x6"""

V_CVT_SCALEF32_PK32_FP6_F16 = valu.cvt(
    m.V_CVT_SCALEF32_PK32_FP6_F16, (Arg("src", Float16x32), Arg("scale", Float32)), Int32x6
)
"""(src0: Float16x32, src1: Float32, *, out=None, force=False) -> Int32x6"""

V_CVT_SCALEF32_SR_BF8_BF16 = valu.cvt(
    m.V_CVT_SCALEF32_SR_BF8_BF16,
    (Arg("old_vdst", Int32), Arg("src0", BFloat16), Arg("seed", Int32), Arg("scale", Float32)),
    Int32,
    (_DST_SEL_INDEX,),
)
"""(vdst: Int32, src0: BFloat16, src1: Int32, src2: Float32, dst_sel_index: Int32, *, out=None, force=False) -> Int32"""

V_CVT_SCALEF32_SR_BF8_F16 = valu.cvt(
    m.V_CVT_SCALEF32_SR_BF8_F16,
    (Arg("old_vdst", Int32), Arg("src0", Float16), Arg("seed", Int32), Arg("scale", Float32)),
    Int32,
    (_DST_SEL_INDEX,),
)
"""(vdst: Int32, src0: Float16, src1: Int32, src2: Float32, dst_sel_index: Int32, *, out=None, force=False) -> Int32"""

V_CVT_SCALEF32_SR_BF8_F32 = valu.cvt(
    m.V_CVT_SCALEF32_SR_BF8_F32,
    (Arg("old_vdst", Int32), Arg("src0", Float32), Arg("seed", Int32), Arg("scale", Float32)),
    Int32,
    (_DST_SEL_INDEX,),
)
"""(vdst: Int32, src0: Float32, src1: Int32, src2: Float32, dst_sel_index: Int32, *, out=None, force=False) -> Int32"""

V_CVT_SCALEF32_SR_FP8_BF16 = valu.cvt(
    m.V_CVT_SCALEF32_SR_FP8_BF16,
    (Arg("old_vdst", Int32), Arg("src0", BFloat16), Arg("seed", Int32), Arg("scale", Float32)),
    Int32,
    (_DST_SEL_INDEX,),
)
"""(vdst: Int32, src0: BFloat16, src1: Int32, src2: Float32, dst_sel_index: Int32, *, out=None, force=False) -> Int32"""

V_CVT_SCALEF32_SR_FP8_F16 = valu.cvt(
    m.V_CVT_SCALEF32_SR_FP8_F16,
    (Arg("old_vdst", Int32), Arg("src0", Float16), Arg("seed", Int32), Arg("scale", Float32)),
    Int32,
    (_DST_SEL_INDEX,),
)
"""(vdst: Int32, src0: Float16, src1: Int32, src2: Float32, dst_sel_index: Int32, *, out=None, force=False) -> Int32"""

V_CVT_SCALEF32_SR_FP8_F32 = valu.cvt(
    m.V_CVT_SCALEF32_SR_FP8_F32,
    (Arg("old_vdst", Int32), Arg("src0", Float32), Arg("seed", Int32), Arg("scale", Float32)),
    Int32,
    (_DST_SEL_INDEX,),
)
"""(vdst: Int32, src0: Float32, src1: Int32, src2: Float32, dst_sel_index: Int32, *, out=None, force=False) -> Int32"""

V_CVT_SCALEF32_SR_PK_FP4_BF16 = valu.cvt(
    m.V_CVT_SCALEF32_SR_PK_FP4_BF16,
    (Arg("old_vdst", Int32), Arg("src", BFloat16x2), Arg("seed", Int32), Arg("scale", Float32)),
    Int32,
    (_DST_SEL_INDEX,),
)
"""(vdst: Int32, src0: BFloat16x2, src1: Int32, src2: Float32, dst_sel_index: Int32,
    *, out=None, force=False) -> Int32"""

V_CVT_SCALEF32_SR_PK_FP4_F16 = valu.cvt(
    m.V_CVT_SCALEF32_SR_PK_FP4_F16,
    (Arg("old_vdst", Int32), Arg("src", Float16x2), Arg("seed", Int32), Arg("scale", Float32)),
    Int32,
    (_DST_SEL_INDEX,),
)
"""(vdst: Int32, src0: Float16x2, src1: Int32, src2: Float32, dst_sel_index: Int32,
    *, out=None, force=False) -> Int32"""

V_CVT_SCALEF32_SR_PK_FP4_F32 = valu.cvt(
    m.V_CVT_SCALEF32_SR_PK_FP4_F32,
    (Arg("old_vdst", Int32), Arg("src", Float32x2), Arg("seed", Int32), Arg("scale", Float32)),
    Int32,
    (_DST_SEL_INDEX,),
)
"""(vdst: Int32, src0: Float32x2, src1: Int32, src2: Float32, dst_sel_index: Int32,
    *, out=None, force=False) -> Int32"""

V_CVT_SCALEF32_SR_PK32_BF6_BF16 = valu.cvt(
    m.V_CVT_SCALEF32_SR_PK32_BF6_BF16, (Arg("src", BFloat16x32), Arg("seed", Int32), Arg("scale", Float32)), Int32x6
)
"""(src0: BFloat16x32, src1: Int32, src2: Float32, *, out=None, force=False) -> Int32x6"""

V_CVT_SCALEF32_SR_PK32_BF6_F16 = valu.cvt(
    m.V_CVT_SCALEF32_SR_PK32_BF6_F16, (Arg("src", Float16x32), Arg("seed", Int32), Arg("scale", Float32)), Int32x6
)
"""(src0: Float16x32, src1: Int32, src2: Float32, *, out=None, force=False) -> Int32x6"""

V_CVT_SCALEF32_SR_PK32_BF6_F32 = valu.cvt(
    m.V_CVT_SCALEF32_SR_PK32_BF6_F32, (Arg("src", Float32x32), Arg("seed", Int32), Arg("scale", Float32)), Int32x6
)
"""(src0: Float32x32, src1: Int32, src2: Float32, *, out=None, force=False) -> Int32x6"""

V_CVT_SCALEF32_SR_PK32_FP6_BF16 = valu.cvt(
    m.V_CVT_SCALEF32_SR_PK32_FP6_BF16, (Arg("src", BFloat16x32), Arg("seed", Int32), Arg("scale", Float32)), Int32x6
)
"""(src0: BFloat16x32, src1: Int32, src2: Float32, *, out=None, force=False) -> Int32x6"""

V_CVT_SCALEF32_SR_PK32_FP6_F16 = valu.cvt(
    m.V_CVT_SCALEF32_SR_PK32_FP6_F16, (Arg("src", Float16x32), Arg("seed", Int32), Arg("scale", Float32)), Int32x6
)
"""(src0: Float16x32, src1: Int32, src2: Float32, *, out=None, force=False) -> Int32x6"""

V_CVT_SCALEF32_SR_PK32_FP6_F32 = valu.cvt(
    m.V_CVT_SCALEF32_SR_PK32_FP6_F32, (Arg("src", Float32x32), Arg("seed", Int32), Arg("scale", Float32)), Int32x6
)
"""(src0: Float32x32, src1: Int32, src2: Float32, *, out=None, force=False) -> Int32x6"""

# Unscaled FP8, FP6 and FP4 inputs
V_MFMA_F32_16X16X128_F8F6F4 = matrix.unscaled_mfma(m.V_MFMA_F32_16X16X128_F8F6F4, Float32x4)
"""(src0: Float8E4M3FNx32 | Float8E5M2x32 | Float6E2M3FNx32 | Float6E3M2FNx32 | Float4E2M1FNx32,
    src1: Float8E4M3FNx32 | Float8E5M2x32 | Float6E2M3FNx32 | Float6E3M2FNx32 | Float4E2M1FNx32, src2: Float32x4,
    *, out=None, force=False) -> Float32x4"""

V_MFMA_F32_32X32X64_F8F6F4 = matrix.unscaled_mfma(m.V_MFMA_F32_32X32X64_F8F6F4, Float32x16)
"""(src0: Float8E4M3FNx32 | Float8E5M2x32 | Float6E2M3FNx32 | Float6E3M2FNx32 | Float4E2M1FNx32,
    src1: Float8E4M3FNx32 | Float8E5M2x32 | Float6E2M3FNx32 | Float6E3M2FNx32 | Float4E2M1FNx32,
    src2: Float32x16, *, out=None, force=False) -> Float32x16"""

V_CVT_PK_BF16_F32 = valu.pack(m.V_CVT_PK_BF16_F32)
"""(src0: Float32, src1: Float32, *, out=None, force=False) -> BFloat16x2"""

_instructions = _core.instruction_table(globals())
_catalog = _core.instruction_catalog(_instructions)

__all__ = list(_instructions)


def __dir__():
    return __all__
