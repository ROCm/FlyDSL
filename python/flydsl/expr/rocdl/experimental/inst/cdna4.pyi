# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

# Generated from the architecture declarations.
"""Import ScheduleMode and ScheduleRegion from flydsl.expr.rocdl.experimental.inst.
Manual selects machine implementations for all explicit calls. Use force=True to select one call.
Use this architecture's Mod for source modifiers and inst.Literal for a trailing literal word.
Data tensors and out= use register memory. With out= the call writes back and returns None.
The types below describe the logical operands before packing into machine registers."""

from collections.abc import Mapping as _Mapping
from typing import Any as _Any
from typing import TypeVar as _TypeVar
from typing import overload as _overload

from ....._mlir import ir as _ir
from .... import numeric as _numeric
from .... import typing as _types
from . import _core, _operands

from .cdna3 import (  # isort: skip
    ASYNCMARK as ASYNCMARK,
    BUFFER_ATOMIC_ADD_F32 as BUFFER_ATOMIC_ADD_F32,
    BUFFER_ATOMIC_ADD_F64 as BUFFER_ATOMIC_ADD_F64,
    BUFFER_ATOMIC_CMPSWAP as BUFFER_ATOMIC_CMPSWAP,
    BUFFER_ATOMIC_CMPSWAP_X2 as BUFFER_ATOMIC_CMPSWAP_X2,
    BUFFER_ATOMIC_MAX_F64 as BUFFER_ATOMIC_MAX_F64,
    BUFFER_ATOMIC_PK_ADD_F16 as BUFFER_ATOMIC_PK_ADD_F16,
    BUFFER_ATOMIC_SMAX as BUFFER_ATOMIC_SMAX,
    BUFFER_ATOMIC_SMAX_X2 as BUFFER_ATOMIC_SMAX_X2,
    BUFFER_ATOMIC_UMIN as BUFFER_ATOMIC_UMIN,
    BUFFER_ATOMIC_UMIN_X2 as BUFFER_ATOMIC_UMIN_X2,
    BUFFER_LOAD_DWORD as BUFFER_LOAD_DWORD,
    BUFFER_LOAD_DWORDX2 as BUFFER_LOAD_DWORDX2,
    BUFFER_LOAD_DWORDX3 as BUFFER_LOAD_DWORDX3,
    BUFFER_LOAD_DWORDX4 as BUFFER_LOAD_DWORDX4,
    BUFFER_LOAD_DWORD_LDS as BUFFER_LOAD_DWORD_LDS,
    BUFFER_LOAD_UBYTE as BUFFER_LOAD_UBYTE,
    BUFFER_LOAD_UBYTE_LDS as BUFFER_LOAD_UBYTE_LDS,
    BUFFER_LOAD_USHORT as BUFFER_LOAD_USHORT,
    BUFFER_LOAD_USHORT_LDS as BUFFER_LOAD_USHORT_LDS,
    BUFFER_STORE_BYTE as BUFFER_STORE_BYTE,
    BUFFER_STORE_DWORD as BUFFER_STORE_DWORD,
    BUFFER_STORE_DWORDX2 as BUFFER_STORE_DWORDX2,
    BUFFER_STORE_DWORDX3 as BUFFER_STORE_DWORDX3,
    BUFFER_STORE_DWORDX4 as BUFFER_STORE_DWORDX4,
    BUFFER_STORE_SHORT as BUFFER_STORE_SHORT,
    DS_ADD_F32 as DS_ADD_F32,
    DS_ADD_F64 as DS_ADD_F64,
    DS_ADD_RTN_F32 as DS_ADD_RTN_F32,
    DS_ADD_RTN_F64 as DS_ADD_RTN_F64,
    DS_ADD_RTN_U32 as DS_ADD_RTN_U32,
    DS_ADD_RTN_U64 as DS_ADD_RTN_U64,
    DS_ADD_U32 as DS_ADD_U32,
    DS_ADD_U64 as DS_ADD_U64,
    DS_AND_B32 as DS_AND_B32,
    DS_AND_B64 as DS_AND_B64,
    DS_AND_RTN_B32 as DS_AND_RTN_B32,
    DS_AND_RTN_B64 as DS_AND_RTN_B64,
    DS_BPERMUTE_B32 as DS_BPERMUTE_B32,
    DS_CMPST_RTN_B32 as DS_CMPST_RTN_B32,
    DS_CMPST_RTN_B64 as DS_CMPST_RTN_B64,
    DS_DEC_RTN_U32 as DS_DEC_RTN_U32,
    DS_DEC_RTN_U64 as DS_DEC_RTN_U64,
    DS_DEC_U32 as DS_DEC_U32,
    DS_DEC_U64 as DS_DEC_U64,
    DS_INC_RTN_U32 as DS_INC_RTN_U32,
    DS_INC_RTN_U64 as DS_INC_RTN_U64,
    DS_INC_U32 as DS_INC_U32,
    DS_INC_U64 as DS_INC_U64,
    DS_MAX_F32 as DS_MAX_F32,
    DS_MAX_F64 as DS_MAX_F64,
    DS_MAX_I32 as DS_MAX_I32,
    DS_MAX_I64 as DS_MAX_I64,
    DS_MAX_RTN_F32 as DS_MAX_RTN_F32,
    DS_MAX_RTN_F64 as DS_MAX_RTN_F64,
    DS_MAX_RTN_I32 as DS_MAX_RTN_I32,
    DS_MAX_RTN_I64 as DS_MAX_RTN_I64,
    DS_MAX_RTN_U32 as DS_MAX_RTN_U32,
    DS_MAX_RTN_U64 as DS_MAX_RTN_U64,
    DS_MAX_U32 as DS_MAX_U32,
    DS_MAX_U64 as DS_MAX_U64,
    DS_MIN_F32 as DS_MIN_F32,
    DS_MIN_F64 as DS_MIN_F64,
    DS_MIN_I32 as DS_MIN_I32,
    DS_MIN_I64 as DS_MIN_I64,
    DS_MIN_RTN_F32 as DS_MIN_RTN_F32,
    DS_MIN_RTN_F64 as DS_MIN_RTN_F64,
    DS_MIN_RTN_I32 as DS_MIN_RTN_I32,
    DS_MIN_RTN_I64 as DS_MIN_RTN_I64,
    DS_MIN_RTN_U32 as DS_MIN_RTN_U32,
    DS_MIN_RTN_U64 as DS_MIN_RTN_U64,
    DS_MIN_U32 as DS_MIN_U32,
    DS_MIN_U64 as DS_MIN_U64,
    DS_OR_B32 as DS_OR_B32,
    DS_OR_B64 as DS_OR_B64,
    DS_OR_RTN_B32 as DS_OR_RTN_B32,
    DS_OR_RTN_B64 as DS_OR_RTN_B64,
    DS_PERMUTE_B32 as DS_PERMUTE_B32,
    DS_PK_ADD_BF16 as DS_PK_ADD_BF16,
    DS_PK_ADD_F16 as DS_PK_ADD_F16,
    DS_PK_ADD_RTN_BF16 as DS_PK_ADD_RTN_BF16,
    DS_PK_ADD_RTN_F16 as DS_PK_ADD_RTN_F16,
    DS_READ_B128 as DS_READ_B128,
    DS_READ_B32 as DS_READ_B32,
    DS_READ_B64 as DS_READ_B64,
    DS_READ_B96 as DS_READ_B96,
    DS_READ_I16 as DS_READ_I16,
    DS_READ_I8 as DS_READ_I8,
    DS_READ_U16 as DS_READ_U16,
    DS_READ_U8 as DS_READ_U8,
    DS_SUB_RTN_U32 as DS_SUB_RTN_U32,
    DS_SUB_RTN_U64 as DS_SUB_RTN_U64,
    DS_SUB_U32 as DS_SUB_U32,
    DS_SUB_U64 as DS_SUB_U64,
    DS_SWIZZLE_B32 as DS_SWIZZLE_B32,
    DS_WRITE_B128 as DS_WRITE_B128,
    DS_WRITE_B16 as DS_WRITE_B16,
    DS_WRITE_B32 as DS_WRITE_B32,
    DS_WRITE_B64 as DS_WRITE_B64,
    DS_WRITE_B8 as DS_WRITE_B8,
    DS_WRITE_B96 as DS_WRITE_B96,
    DS_WRXCHG_RTN_B32 as DS_WRXCHG_RTN_B32,
    DS_WRXCHG_RTN_B64 as DS_WRXCHG_RTN_B64,
    DS_XOR_B32 as DS_XOR_B32,
    DS_XOR_B64 as DS_XOR_B64,
    DS_XOR_RTN_B32 as DS_XOR_RTN_B32,
    DS_XOR_RTN_B64 as DS_XOR_RTN_B64,
    GLOBAL_LOAD_DWORD as GLOBAL_LOAD_DWORD,
    GLOBAL_LOAD_DWORDX2 as GLOBAL_LOAD_DWORDX2,
    GLOBAL_LOAD_DWORDX3 as GLOBAL_LOAD_DWORDX3,
    GLOBAL_LOAD_DWORDX4 as GLOBAL_LOAD_DWORDX4,
    GLOBAL_LOAD_LDS_DWORD as GLOBAL_LOAD_LDS_DWORD,
    GLOBAL_LOAD_LDS_UBYTE as GLOBAL_LOAD_LDS_UBYTE,
    GLOBAL_LOAD_LDS_USHORT as GLOBAL_LOAD_LDS_USHORT,
    GLOBAL_LOAD_UBYTE as GLOBAL_LOAD_UBYTE,
    GLOBAL_LOAD_USHORT as GLOBAL_LOAD_USHORT,
    GLOBAL_STORE_BYTE as GLOBAL_STORE_BYTE,
    GLOBAL_STORE_DWORD as GLOBAL_STORE_DWORD,
    GLOBAL_STORE_DWORDX2 as GLOBAL_STORE_DWORDX2,
    GLOBAL_STORE_DWORDX3 as GLOBAL_STORE_DWORDX3,
    GLOBAL_STORE_DWORDX4 as GLOBAL_STORE_DWORDX4,
    GLOBAL_STORE_SHORT as GLOBAL_STORE_SHORT,
    S_ADDC_U32 as S_ADDC_U32,
    S_ADDK_I32 as S_ADDK_I32,
    S_ADD_I32 as S_ADD_I32,
    S_ADD_U32 as S_ADD_U32,
    S_AND_B32 as S_AND_B32,
    S_BARRIER as S_BARRIER,
    S_BUFFER_LOAD_DWORD as S_BUFFER_LOAD_DWORD,
    S_BUFFER_LOAD_DWORDX16 as S_BUFFER_LOAD_DWORDX16,
    S_BUFFER_LOAD_DWORDX2 as S_BUFFER_LOAD_DWORDX2,
    S_BUFFER_LOAD_DWORDX4 as S_BUFFER_LOAD_DWORDX4,
    S_BUFFER_LOAD_DWORDX8 as S_BUFFER_LOAD_DWORDX8,
    S_CMP_EQ_U32 as S_CMP_EQ_U32,
    S_CMP_EQ_U64 as S_CMP_EQ_U64,
    S_CMP_LE_U32 as S_CMP_LE_U32,
    S_CMP_LT_I32 as S_CMP_LT_I32,
    S_LOAD_DWORD as S_LOAD_DWORD,
    S_LOAD_DWORDX2 as S_LOAD_DWORDX2,
    S_LSHL_B32 as S_LSHL_B32,
    S_LSHR_B32 as S_LSHR_B32,
    S_MIN_U32 as S_MIN_U32,
    S_MOV_B32 as S_MOV_B32,
    S_MUL_HI_U32 as S_MUL_HI_U32,
    S_MUL_I32 as S_MUL_I32,
    S_NOP as S_NOP,
    S_SETPRIO as S_SETPRIO,
    S_SLEEP as S_SLEEP,
    S_SUB_I32 as S_SUB_I32,
    S_SUB_U32 as S_SUB_U32,
    S_WAITCNT as S_WAITCNT,
    V_ADDC_CO_U32_e64 as V_ADDC_CO_U32_e64,
    V_ADD_CO_U32_e64 as V_ADD_CO_U32_e64,
    V_ADD_F16 as V_ADD_F16,
    V_ADD_F16_e32 as V_ADD_F16_e32,
    V_ADD_F32 as V_ADD_F32,
    V_ADD_F32_e32 as V_ADD_F32_e32,
    V_ADD_F32_e64 as V_ADD_F32_e64,
    V_ADD_F64 as V_ADD_F64,
    V_ADD_F64_e64 as V_ADD_F64_e64,
    V_ADD_U32 as V_ADD_U32,
    V_ADD_U32_e32 as V_ADD_U32_e32,
    V_ADD_U32_e64 as V_ADD_U32_e64,
    V_AND_B32 as V_AND_B32,
    V_AND_B32_e32 as V_AND_B32_e32,
    V_AND_B32_e64 as V_AND_B32_e64,
    V_ASHRREV_I32 as V_ASHRREV_I32,
    V_ASHRREV_I32_e32 as V_ASHRREV_I32_e32,
    V_BFE_U32_e64 as V_BFE_U32_e64,
    V_CMP_EQ_F32_e64 as V_CMP_EQ_F32_e64,
    V_CMP_EQ_U32_e64 as V_CMP_EQ_U32_e64,
    V_CMP_GE_F32_e64 as V_CMP_GE_F32_e64,
    V_CMP_LE_U32_e32 as V_CMP_LE_U32_e32,
    V_CMP_LE_U32_e64 as V_CMP_LE_U32_e64,
    V_CMP_LT_F32_e32 as V_CMP_LT_F32_e32,
    V_CMP_LT_F32_e64 as V_CMP_LT_F32_e64,
    V_CMP_LT_I32_e64 as V_CMP_LT_I32_e64,
    V_CMP_LT_U32_e64 as V_CMP_LT_U32_e64,
    V_CNDMASK_B32_e32 as V_CNDMASK_B32_e32,
    V_CNDMASK_B32_e64 as V_CNDMASK_B32_e64,
    V_CVT_F32_BF8 as V_CVT_F32_BF8,
    V_CVT_F32_FP8 as V_CVT_F32_FP8,
    V_CVT_F32_I32_e32 as V_CVT_F32_I32_e32,
    V_CVT_F32_U32_e32 as V_CVT_F32_U32_e32,
    V_CVT_I32_F32_e32 as V_CVT_I32_F32_e32,
    V_CVT_PKNORM_U16_F32 as V_CVT_PKNORM_U16_F32,
    V_CVT_PKRTZ_F16_F32 as V_CVT_PKRTZ_F16_F32,
    V_CVT_PK_BF8_F32 as V_CVT_PK_BF8_F32,
    V_CVT_PK_F32_BF8 as V_CVT_PK_F32_BF8,
    V_CVT_PK_F32_FP8 as V_CVT_PK_F32_FP8,
    V_CVT_PK_FP8_F32 as V_CVT_PK_FP8_F32,
    V_CVT_SR_BF8_F32 as V_CVT_SR_BF8_F32,
    V_CVT_SR_FP8_F32 as V_CVT_SR_FP8_F32,
    V_CVT_U32_F32_e32 as V_CVT_U32_F32_e32,
    V_DOT2_F32_F16 as V_DOT2_F32_F16,
    V_DOT2_I32_I16 as V_DOT2_I32_I16,
    V_DOT2_U32_U16 as V_DOT2_U32_U16,
    V_DOT4_I32_I8 as V_DOT4_I32_I8,
    V_DOT4_U32_U8 as V_DOT4_U32_U8,
    V_DOT8_I32_I4 as V_DOT8_I32_I4,
    V_DOT8_U32_U4 as V_DOT8_U32_U4,
    V_EXP_F32 as V_EXP_F32,
    V_EXP_F32_e32 as V_EXP_F32_e32,
    V_EXP_F32_e64 as V_EXP_F32_e64,
    V_FMAC_F32 as V_FMAC_F32,
    V_FMAC_F32_e32 as V_FMAC_F32_e32,
    V_FMA_F16 as V_FMA_F16,
    V_FMA_F16_e64 as V_FMA_F16_e64,
    V_FMA_F32 as V_FMA_F32,
    V_FMA_F32_e64 as V_FMA_F32_e64,
    V_FMA_F64 as V_FMA_F64,
    V_FMA_F64_e64 as V_FMA_F64_e64,
    V_LOG_F32 as V_LOG_F32,
    V_LOG_F32_e32 as V_LOG_F32_e32,
    V_LOG_F32_e64 as V_LOG_F32_e64,
    V_LSHLREV_B32 as V_LSHLREV_B32,
    V_LSHLREV_B32_e32 as V_LSHLREV_B32_e32,
    V_LSHRREV_B32 as V_LSHRREV_B32,
    V_LSHRREV_B32_e32 as V_LSHRREV_B32_e32,
    V_MAX3_F32 as V_MAX3_F32,
    V_MAX3_F32_e64 as V_MAX3_F32_e64,
    V_MAX_F32 as V_MAX_F32,
    V_MAX_F32_e32 as V_MAX_F32_e32,
    V_MAX_F32_e64 as V_MAX_F32_e64,
    V_MBCNT_HI_U32_B32 as V_MBCNT_HI_U32_B32,
    V_MBCNT_LO_U32_B32 as V_MBCNT_LO_U32_B32,
    V_MED3_F16 as V_MED3_F16,
    V_MED3_F32 as V_MED3_F32,
    V_MFMA_F32_16X16X16_BF16 as V_MFMA_F32_16X16X16_BF16,
    V_MFMA_F32_16X16X16_F16 as V_MFMA_F32_16X16X16_F16,
    V_MFMA_F32_16X16X1_4B_F32 as V_MFMA_F32_16X16X1_4B_F32,
    V_MFMA_F32_16X16X4_4B_BF16 as V_MFMA_F32_16X16X4_4B_BF16,
    V_MFMA_F32_16X16X4_4B_F16 as V_MFMA_F32_16X16X4_4B_F16,
    V_MFMA_F32_16X16X4_F32 as V_MFMA_F32_16X16X4_F32,
    V_MFMA_F32_32X32X1_2B_F32 as V_MFMA_F32_32X32X1_2B_F32,
    V_MFMA_F32_32X32X2_F32 as V_MFMA_F32_32X32X2_F32,
    V_MFMA_F32_32X32X4_2B_BF16 as V_MFMA_F32_32X32X4_2B_BF16,
    V_MFMA_F32_32X32X4_2B_F16 as V_MFMA_F32_32X32X4_2B_F16,
    V_MFMA_F32_32X32X8_BF16 as V_MFMA_F32_32X32X8_BF16,
    V_MFMA_F32_32X32X8_F16 as V_MFMA_F32_32X32X8_F16,
    V_MFMA_F32_4X4X1_16B_F32 as V_MFMA_F32_4X4X1_16B_F32,
    V_MFMA_F32_4X4X4_16B_BF16 as V_MFMA_F32_4X4X4_16B_BF16,
    V_MFMA_F32_4X4X4_16B_F16 as V_MFMA_F32_4X4X4_16B_F16,
    V_MFMA_F64_16X16X4_F64 as V_MFMA_F64_16X16X4_F64,
    V_MFMA_F64_4X4X4_4B_F64 as V_MFMA_F64_4X4X4_4B_F64,
    V_MFMA_I32_16X16X32_I8 as V_MFMA_I32_16X16X32_I8,
    V_MFMA_I32_16X16X4_4B_I8 as V_MFMA_I32_16X16X4_4B_I8,
    V_MFMA_I32_32X32X16_I8 as V_MFMA_I32_32X32X16_I8,
    V_MFMA_I32_32X32X4_2B_I8 as V_MFMA_I32_32X32X4_2B_I8,
    V_MFMA_I32_4X4X4_16B_I8 as V_MFMA_I32_4X4X4_16B_I8,
    V_MIN_F32 as V_MIN_F32,
    V_MIN_F32_e32 as V_MIN_F32_e32,
    V_MIN_F32_e64 as V_MIN_F32_e64,
    V_MOV_B32 as V_MOV_B32,
    V_MOV_B32_e32 as V_MOV_B32_e32,
    V_MOV_B64 as V_MOV_B64,
    V_MOV_B64_e32 as V_MOV_B64_e32,
    V_MUL_F16 as V_MUL_F16,
    V_MUL_F16_e32 as V_MUL_F16_e32,
    V_MUL_F32 as V_MUL_F32,
    V_MUL_F32_e32 as V_MUL_F32_e32,
    V_MUL_F32_e64 as V_MUL_F32_e64,
    V_MUL_F64 as V_MUL_F64,
    V_MUL_F64_e64 as V_MUL_F64_e64,
    V_MUL_HI_U32_e64 as V_MUL_HI_U32_e64,
    V_MUL_I32_I24_e32 as V_MUL_I32_I24_e32,
    V_MUL_LO_U32 as V_MUL_LO_U32,
    V_MUL_LO_U32_e64 as V_MUL_LO_U32_e64,
    V_NOP as V_NOP,
    V_OR_B32 as V_OR_B32,
    V_OR_B32_e32 as V_OR_B32_e32,
    V_OR_B32_e64 as V_OR_B32_e64,
    V_PERM_B32 as V_PERM_B32,
    V_PK_MUL_F32 as V_PK_MUL_F32,
    V_RCP_F32 as V_RCP_F32,
    V_RCP_F32_e32 as V_RCP_F32_e32,
    V_RCP_F32_e64 as V_RCP_F32_e64,
    V_RCP_IFLAG_F32_e32 as V_RCP_IFLAG_F32_e32,
    V_READFIRSTLANE_B32 as V_READFIRSTLANE_B32,
    V_READLANE_B32 as V_READLANE_B32,
    V_RSQ_F32 as V_RSQ_F32,
    V_RSQ_F32_e32 as V_RSQ_F32_e32,
    V_RSQ_F32_e64 as V_RSQ_F32_e64,
    V_SMFMAC_F32_16X16X32_BF16 as V_SMFMAC_F32_16X16X32_BF16,
    V_SMFMAC_F32_16X16X32_F16 as V_SMFMAC_F32_16X16X32_F16,
    V_SMFMAC_F32_32X32X16_BF16 as V_SMFMAC_F32_32X32X16_BF16,
    V_SMFMAC_F32_32X32X16_F16 as V_SMFMAC_F32_32X32X16_F16,
    V_SMFMAC_I32_16X16X64_I8 as V_SMFMAC_I32_16X16X64_I8,
    V_SMFMAC_I32_32X32X32_I8 as V_SMFMAC_I32_32X32X32_I8,
    V_SQRT_F32 as V_SQRT_F32,
    V_SQRT_F32_e32 as V_SQRT_F32_e32,
    V_SQRT_F32_e64 as V_SQRT_F32_e64,
    V_SUBREV_U32 as V_SUBREV_U32,
    V_SUBREV_U32_e32 as V_SUBREV_U32_e32,
    V_SUB_F32 as V_SUB_F32,
    V_SUB_F32_e32 as V_SUB_F32_e32,
    V_SUB_F32_e64 as V_SUB_F32_e64,
    V_SUB_I32_e64 as V_SUB_I32_e64,
    V_SUB_U32 as V_SUB_U32,
    V_SUB_U32_e32 as V_SUB_U32_e32,
    V_SUB_U32_e64 as V_SUB_U32_e64,
    V_XOR_B32 as V_XOR_B32,
    V_XOR_B32_e32 as V_XOR_B32_e32,
    V_XOR_B32_e64 as V_XOR_B32_e64,
    WAIT_ASYNCMARK as WAIT_ASYNCMARK,
)

_T = _TypeVar("_T")
_Fragment = _types.Vector | _types.Tensor | _ir.Value
_Value = _numeric.Numeric | _Fragment
_Scalar = _Value | int | float
_Address = _types.Pointer | _types.Tensor | _ir.Value
_Immediate = int | _numeric.Numeric | _ir.IntegerAttr | _ir.BoolAttr
_instructions: _Mapping[str, _core.Instruction]
_catalog: _Mapping[str, _core.CatalogEntry]

class Mod:
    """CDNA4 (gfx950) source modifiers."""

    ABS = _operands.ABS
    NEG = _operands.NEG
    NEG_ABS = _operands.NEG_ABS

# fmt: off
class _BUFFER_ATOMIC_PK_ADD_BF16(_core.Instruction):
    @_overload
    def __call__(self, vdata: _Value, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic fadd at srsrc + vaddr + soffset + offset. Returns the previous memory value.
        (vdata BFloat16x2, srsrc !llvm.ptr<8> (buffer), vaddr Int32, soffset Int32) -> type of vdata
        aux accepts flags sc0=1, nt=2, sc1=16.
        offset accepts 0..4095 (implies force=True)."""
    @_overload
    def __call__(self, vdata: _Value, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, aux: _Immediate | str = 0, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

BUFFER_ATOMIC_PK_ADD_BF16: _BUFFER_ATOMIC_PK_ADD_BF16

class _BUFFER_LOAD_DWORDX3_LDS(_core.Instruction):
    def __call__(self, srsrc: _Address, lds_ptr: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, offset: _Immediate = 0, aux: _Immediate | str = 0, force: bool = False) -> None:
        """Each lane asynchronously reads 12 bytes from srsrc + vaddr + soffset + offset and writes to lds_ptr + offset + lane * 16. Reserve 16 bytes per lane in LDS, including padding. lds_ptr must be wave-uniform. Track completion with ASYNCMARK() / WAIT_ASYNCMARK(count=n).
        (srsrc !llvm.ptr<8> (buffer), lds_ptr !llvm.ptr<3> (lds), vaddr Int32, soffset Int32) -> None
        offset accepts 0..4095.
        aux accepts flags sc0=1, nt=2, swz=8, sc1=16."""

BUFFER_LOAD_DWORDX3_LDS: _BUFFER_LOAD_DWORDX3_LDS

class _BUFFER_LOAD_DWORDX4_LDS(_core.Instruction):
    def __call__(self, srsrc: _Address, lds_ptr: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, offset: _Immediate = 0, aux: _Immediate | str = 0, force: bool = False) -> None:
        """Each lane asynchronously reads 16 bytes from srsrc + vaddr + soffset + offset and writes to lds_ptr + offset + lane * 16. Reserve 16 bytes per lane in LDS, including padding. lds_ptr must be wave-uniform. Track completion with ASYNCMARK() / WAIT_ASYNCMARK(count=n).
        (srsrc !llvm.ptr<8> (buffer), lds_ptr !llvm.ptr<3> (lds), vaddr Int32, soffset Int32) -> None
        offset accepts 0..4095.
        aux accepts flags sc0=1, nt=2, swz=8, sc1=16."""

BUFFER_LOAD_DWORDX4_LDS: _BUFFER_LOAD_DWORDX4_LDS

class _DS_READ_B64_TR_B16(_core.CopyInstruction):
    @_overload
    def __call__(self, addr: _Address, *, dtype: None = None, offset: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Transposing LDS read of 64 bits per lane in 16-bit elements.
        (addr !llvm.ptr<3> (lds)) -> Int16x4, or dtype of the same width
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, addr: _Address, *, dtype: type[_T], offset: _Immediate = 0, out: None = None, force: bool = False) -> _T: ...
    @_overload
    def __call__(self, addr: _Address, *, dtype: _ir.Type, offset: _Immediate = 0, out: None = None, force: bool = False) -> _Any: ...
    @_overload
    def __call__(self, addr: _Address, *, dtype: None = None, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_READ_B64_TR_B16: _DS_READ_B64_TR_B16

class _DS_READ_B64_TR_B4(_core.CopyInstruction):
    @_overload
    def __call__(self, addr: _Address, *, dtype: None = None, offset: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Transposing LDS read of 64 bits per lane in 4-bit elements.
        (addr !llvm.ptr<3> (lds)) -> Int32x2, or dtype of the same width
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, addr: _Address, *, dtype: type[_T], offset: _Immediate = 0, out: None = None, force: bool = False) -> _T: ...
    @_overload
    def __call__(self, addr: _Address, *, dtype: _ir.Type, offset: _Immediate = 0, out: None = None, force: bool = False) -> _Any: ...
    @_overload
    def __call__(self, addr: _Address, *, dtype: None = None, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_READ_B64_TR_B4: _DS_READ_B64_TR_B4

class _DS_READ_B64_TR_B8(_core.CopyInstruction):
    @_overload
    def __call__(self, addr: _Address, *, dtype: None = None, offset: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Transposing LDS read of 64 bits per lane in 8-bit elements.
        (addr !llvm.ptr<3> (lds)) -> Int32x2, or dtype of the same width
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, addr: _Address, *, dtype: type[_T], offset: _Immediate = 0, out: None = None, force: bool = False) -> _T: ...
    @_overload
    def __call__(self, addr: _Address, *, dtype: _ir.Type, offset: _Immediate = 0, out: None = None, force: bool = False) -> _Any: ...
    @_overload
    def __call__(self, addr: _Address, *, dtype: None = None, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_READ_B64_TR_B8: _DS_READ_B64_TR_B8

class _DS_READ_B96_TR_B6(_core.CopyInstruction):
    @_overload
    def __call__(self, addr: _Address, *, dtype: None = None, offset: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Transposing LDS read of 96 bits per lane in 6-bit elements.
        (addr !llvm.ptr<3> (lds)) -> Int32x3, or dtype of the same width
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, addr: _Address, *, dtype: type[_T], offset: _Immediate = 0, out: None = None, force: bool = False) -> _T: ...
    @_overload
    def __call__(self, addr: _Address, *, dtype: _ir.Type, offset: _Immediate = 0, out: None = None, force: bool = False) -> _Any: ...
    @_overload
    def __call__(self, addr: _Address, *, dtype: None = None, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_READ_B96_TR_B6: _DS_READ_B96_TR_B6

class _GLOBAL_LOAD_LDS_DWORDX3(_core.Instruction):
    def __call__(self, addr: _Address, lds_ptr: _Address, *, offset: _Immediate = 0, aux: _Immediate | str = 0, force: bool = False) -> None:
        """Each lane asynchronously reads 12 bytes from addr + offset and writes to lds_ptr + offset + lane * 16. Reserve 16 bytes per lane in LDS, including padding. lds_ptr must be wave-uniform. Track completion with ASYNCMARK() / WAIT_ASYNCMARK(count=n).
        (addr !llvm.ptr<1> (global), lds_ptr !llvm.ptr<3> (lds)) -> None
        offset accepts -4096..4095.
        aux accepts flags sc0=1, nt=2, sc1=16."""

GLOBAL_LOAD_LDS_DWORDX3: _GLOBAL_LOAD_LDS_DWORDX3

class _GLOBAL_LOAD_LDS_DWORDX4(_core.Instruction):
    def __call__(self, addr: _Address, lds_ptr: _Address, *, offset: _Immediate = 0, aux: _Immediate | str = 0, force: bool = False) -> None:
        """Each lane asynchronously reads 16 bytes from addr + offset and writes to lds_ptr + offset + lane * 16. Reserve 16 bytes per lane in LDS, including padding. lds_ptr must be wave-uniform. Track completion with ASYNCMARK() / WAIT_ASYNCMARK(count=n).
        (addr !llvm.ptr<1> (global), lds_ptr !llvm.ptr<3> (lds)) -> None
        offset accepts -4096..4095.
        aux accepts flags sc0=1, nt=2, sc1=16."""

GLOBAL_LOAD_LDS_DWORDX4: _GLOBAL_LOAD_LDS_DWORDX4

class _V_CVT_PK_BF16_F32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Float32, src1 Float32) -> BFloat16x2
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_PK_BF16_F32: _V_CVT_PK_BF16_F32

class _V_CVT_SCALEF32_2XPK16_BF6_F32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Value, src1: _Value, src2: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Float32x16, src1 Float32x16, src2 Float32) -> Int32x6
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src2 before the instruction."""
    @_overload
    def __call__(self, src0: _Value, src1: _Value, src2: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_2XPK16_BF6_F32: _V_CVT_SCALEF32_2XPK16_BF6_F32

class _V_CVT_SCALEF32_2XPK16_FP6_F32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Value, src1: _Value, src2: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Float32x16, src1 Float32x16, src2 Float32) -> Int32x6
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src2 before the instruction."""
    @_overload
    def __call__(self, src0: _Value, src1: _Value, src2: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_2XPK16_FP6_F32: _V_CVT_SCALEF32_2XPK16_FP6_F32

class _V_CVT_SCALEF32_F16_BF8(_core.Instruction):
    @_overload
    def __call__(self, vdst: _Value, src0: _Scalar, src1: _Scalar | _operands.SourceModifier, src_sel_index: _Immediate, dst_lo_hi_sel: _Immediate, *, out: None = None, force: bool = False) -> _types.Vector:
        """(vdst Float16x2, src0 Int32, src1 Float32) -> Float16x2
        src_sel_index accepts 0..3.
        dst_lo_hi_sel accepts 0..1.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, vdst: _Value, src0: _Scalar, src1: _Scalar | _operands.SourceModifier, src_sel_index: _Immediate, dst_lo_hi_sel: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_F16_BF8: _V_CVT_SCALEF32_F16_BF8

class _V_CVT_SCALEF32_F16_FP8(_core.Instruction):
    @_overload
    def __call__(self, vdst: _Value, src0: _Scalar, src1: _Scalar | _operands.SourceModifier, src_sel_index: _Immediate, dst_lo_hi_sel: _Immediate, *, out: None = None, force: bool = False) -> _types.Vector:
        """(vdst Float16x2, src0 Int32, src1 Float32) -> Float16x2
        src_sel_index accepts 0..3.
        dst_lo_hi_sel accepts 0..1.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, vdst: _Value, src0: _Scalar, src1: _Scalar | _operands.SourceModifier, src_sel_index: _Immediate, dst_lo_hi_sel: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_F16_FP8: _V_CVT_SCALEF32_F16_FP8

class _V_CVT_SCALEF32_F32_BF8(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar | _operands.SourceModifier, src_sel_index: _Immediate, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """(src0 Int32, src1 Float32) -> Float32
        src_sel_index accepts 0..3.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar | _operands.SourceModifier, src_sel_index: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_F32_BF8: _V_CVT_SCALEF32_F32_BF8

class _V_CVT_SCALEF32_F32_FP8(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar | _operands.SourceModifier, src_sel_index: _Immediate, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """(src0 Int32, src1 Float32) -> Float32
        src_sel_index accepts 0..3.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar | _operands.SourceModifier, src_sel_index: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_F32_FP8: _V_CVT_SCALEF32_F32_FP8

class _V_CVT_SCALEF32_PK32_BF16_BF6(_core.Instruction):
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Int32x6, src1 Float32) -> BFloat16x32
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src1 before the instruction."""
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_PK32_BF16_BF6: _V_CVT_SCALEF32_PK32_BF16_BF6

class _V_CVT_SCALEF32_PK32_BF16_FP6(_core.Instruction):
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Int32x6, src1 Float32) -> BFloat16x32
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src1 before the instruction."""
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_PK32_BF16_FP6: _V_CVT_SCALEF32_PK32_BF16_FP6

class _V_CVT_SCALEF32_PK32_BF6_BF16(_core.Instruction):
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 BFloat16x32, src1 Float32) -> Int32x6
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src1 before the instruction."""
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_PK32_BF6_BF16: _V_CVT_SCALEF32_PK32_BF6_BF16

class _V_CVT_SCALEF32_PK32_BF6_F16(_core.Instruction):
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Float16x32, src1 Float32) -> Int32x6
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src1 before the instruction."""
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_PK32_BF6_F16: _V_CVT_SCALEF32_PK32_BF6_F16

class _V_CVT_SCALEF32_PK32_F16_BF6(_core.Instruction):
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Int32x6, src1 Float32) -> Float16x32
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src1 before the instruction."""
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_PK32_F16_BF6: _V_CVT_SCALEF32_PK32_F16_BF6

class _V_CVT_SCALEF32_PK32_F16_FP6(_core.Instruction):
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Int32x6, src1 Float32) -> Float16x32
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src1 before the instruction."""
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_PK32_F16_FP6: _V_CVT_SCALEF32_PK32_F16_FP6

class _V_CVT_SCALEF32_PK32_F32_BF6(_core.Instruction):
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Int32x6, src1 Float32) -> Float32x32
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src1 before the instruction."""
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_PK32_F32_BF6: _V_CVT_SCALEF32_PK32_F32_BF6

class _V_CVT_SCALEF32_PK32_F32_FP6(_core.Instruction):
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Int32x6, src1 Float32) -> Float32x32
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src1 before the instruction."""
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_PK32_F32_FP6: _V_CVT_SCALEF32_PK32_F32_FP6

class _V_CVT_SCALEF32_PK32_FP6_BF16(_core.Instruction):
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 BFloat16x32, src1 Float32) -> Int32x6
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src1 before the instruction."""
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_PK32_FP6_BF16: _V_CVT_SCALEF32_PK32_FP6_BF16

class _V_CVT_SCALEF32_PK32_FP6_F16(_core.Instruction):
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Float16x32, src1 Float32) -> Int32x6
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src1 before the instruction."""
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_PK32_FP6_F16: _V_CVT_SCALEF32_PK32_FP6_F16

class _V_CVT_SCALEF32_PK_BF16_BF8(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar | _operands.SourceModifier, src_lo_hi_sel: _Immediate, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Int32, src1 Float32) -> BFloat16x2
        src_lo_hi_sel accepts 0..1.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar | _operands.SourceModifier, src_lo_hi_sel: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_PK_BF16_BF8: _V_CVT_SCALEF32_PK_BF16_BF8

class _V_CVT_SCALEF32_PK_BF16_FP4(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar | _operands.SourceModifier, src_sel_index: _Immediate, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Int32, src1 Float32) -> BFloat16x2
        src_sel_index accepts 0..3.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar | _operands.SourceModifier, src_sel_index: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_PK_BF16_FP4: _V_CVT_SCALEF32_PK_BF16_FP4

class _V_CVT_SCALEF32_PK_BF16_FP8(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar | _operands.SourceModifier, src_lo_hi_sel: _Immediate, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Int32, src1 Float32) -> BFloat16x2
        src_lo_hi_sel accepts 0..1.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar | _operands.SourceModifier, src_lo_hi_sel: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_PK_BF16_FP8: _V_CVT_SCALEF32_PK_BF16_FP8

class _V_CVT_SCALEF32_PK_BF8_BF16(_core.Instruction):
    @_overload
    def __call__(self, vdst: _Value, src0: _Value, src1: _Scalar | _operands.SourceModifier, dst_lo_hi_sel: _Immediate, *, out: None = None, force: bool = False) -> _types.Vector:
        """(vdst Int16x2, src0 BFloat16x2, src1 Float32) -> Int16x2
        dst_lo_hi_sel accepts 0..1.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, vdst: _Value, src0: _Value, src1: _Scalar | _operands.SourceModifier, dst_lo_hi_sel: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_PK_BF8_BF16: _V_CVT_SCALEF32_PK_BF8_BF16

class _V_CVT_SCALEF32_PK_BF8_F16(_core.Instruction):
    @_overload
    def __call__(self, vdst: _Value, src0: _Value, src1: _Scalar | _operands.SourceModifier, dst_lo_hi_sel: _Immediate, *, out: None = None, force: bool = False) -> _types.Vector:
        """(vdst Int16x2, src0 Float16x2, src1 Float32) -> Int16x2
        dst_lo_hi_sel accepts 0..1.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, vdst: _Value, src0: _Value, src1: _Scalar | _operands.SourceModifier, dst_lo_hi_sel: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_PK_BF8_F16: _V_CVT_SCALEF32_PK_BF8_F16

class _V_CVT_SCALEF32_PK_BF8_F32(_core.Instruction):
    @_overload
    def __call__(self, vdst: _Value, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Scalar | _operands.SourceModifier, dst_lo_hi_sel: _Immediate, *, out: None = None, force: bool = False) -> _types.Vector:
        """(vdst Int16x2, src0 Float32, src1 Float32, src2 Float32) -> Int16x2
        dst_lo_hi_sel accepts 0..1.
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, vdst: _Value, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Scalar | _operands.SourceModifier, dst_lo_hi_sel: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_PK_BF8_F32: _V_CVT_SCALEF32_PK_BF8_F32

class _V_CVT_SCALEF32_PK_F16_BF8(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar | _operands.SourceModifier, src_lo_hi_sel: _Immediate, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Int32, src1 Float32) -> Float16x2
        src_lo_hi_sel accepts 0..1.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar | _operands.SourceModifier, src_lo_hi_sel: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_PK_F16_BF8: _V_CVT_SCALEF32_PK_F16_BF8

class _V_CVT_SCALEF32_PK_F16_FP4(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar | _operands.SourceModifier, src_sel_index: _Immediate, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Int32, src1 Float32) -> Float16x2
        src_sel_index accepts 0..3.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar | _operands.SourceModifier, src_sel_index: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_PK_F16_FP4: _V_CVT_SCALEF32_PK_F16_FP4

class _V_CVT_SCALEF32_PK_F16_FP8(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar | _operands.SourceModifier, src_lo_hi_sel: _Immediate, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Int32, src1 Float32) -> Float16x2
        src_lo_hi_sel accepts 0..1.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar | _operands.SourceModifier, src_lo_hi_sel: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_PK_F16_FP8: _V_CVT_SCALEF32_PK_F16_FP8

class _V_CVT_SCALEF32_PK_F32_BF8(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar | _operands.SourceModifier, src_lo_hi_sel: _Immediate, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Int32, src1 Float32) -> Float32x2
        src_lo_hi_sel accepts 0..1.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar | _operands.SourceModifier, src_lo_hi_sel: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_PK_F32_BF8: _V_CVT_SCALEF32_PK_F32_BF8

class _V_CVT_SCALEF32_PK_F32_FP4(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar | _operands.SourceModifier, src_sel_index: _Immediate, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Int32, src1 Float32) -> Float32x2
        src_sel_index accepts 0..3.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar | _operands.SourceModifier, src_sel_index: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_PK_F32_FP4: _V_CVT_SCALEF32_PK_F32_FP4

class _V_CVT_SCALEF32_PK_F32_FP8(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar | _operands.SourceModifier, src_lo_hi_sel: _Immediate, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Int32, src1 Float32) -> Float32x2
        src_lo_hi_sel accepts 0..1.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar | _operands.SourceModifier, src_lo_hi_sel: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_PK_F32_FP8: _V_CVT_SCALEF32_PK_F32_FP8

class _V_CVT_SCALEF32_PK_FP4_BF16(_core.Instruction):
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Value, src1: _Scalar | _operands.SourceModifier, dst_sel_index: _Immediate, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """(vdst Int32, src0 BFloat16x2, src1 Float32) -> Int32
        dst_sel_index accepts 0..3.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Value, src1: _Scalar | _operands.SourceModifier, dst_sel_index: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_PK_FP4_BF16: _V_CVT_SCALEF32_PK_FP4_BF16

class _V_CVT_SCALEF32_PK_FP4_F16(_core.Instruction):
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Value, src1: _Scalar | _operands.SourceModifier, dst_sel_index: _Immediate, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """(vdst Int32, src0 Float16x2, src1 Float32) -> Int32
        dst_sel_index accepts 0..3.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Value, src1: _Scalar | _operands.SourceModifier, dst_sel_index: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_PK_FP4_F16: _V_CVT_SCALEF32_PK_FP4_F16

class _V_CVT_SCALEF32_PK_FP4_F32(_core.Instruction):
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Scalar | _operands.SourceModifier, dst_sel_index: _Immediate, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """(vdst Int32, src0 Float32, src1 Float32, src2 Float32) -> Int32
        dst_sel_index accepts 0..3.
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Scalar | _operands.SourceModifier, dst_sel_index: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_PK_FP4_F32: _V_CVT_SCALEF32_PK_FP4_F32

class _V_CVT_SCALEF32_PK_FP8_BF16(_core.Instruction):
    @_overload
    def __call__(self, vdst: _Value, src0: _Value, src1: _Scalar | _operands.SourceModifier, dst_lo_hi_sel: _Immediate, *, out: None = None, force: bool = False) -> _types.Vector:
        """(vdst Int16x2, src0 BFloat16x2, src1 Float32) -> Int16x2
        dst_lo_hi_sel accepts 0..1.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, vdst: _Value, src0: _Value, src1: _Scalar | _operands.SourceModifier, dst_lo_hi_sel: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_PK_FP8_BF16: _V_CVT_SCALEF32_PK_FP8_BF16

class _V_CVT_SCALEF32_PK_FP8_F16(_core.Instruction):
    @_overload
    def __call__(self, vdst: _Value, src0: _Value, src1: _Scalar | _operands.SourceModifier, dst_lo_hi_sel: _Immediate, *, out: None = None, force: bool = False) -> _types.Vector:
        """(vdst Int16x2, src0 Float16x2, src1 Float32) -> Int16x2
        dst_lo_hi_sel accepts 0..1.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, vdst: _Value, src0: _Value, src1: _Scalar | _operands.SourceModifier, dst_lo_hi_sel: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_PK_FP8_F16: _V_CVT_SCALEF32_PK_FP8_F16

class _V_CVT_SCALEF32_PK_FP8_F32(_core.Instruction):
    @_overload
    def __call__(self, vdst: _Value, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Scalar | _operands.SourceModifier, dst_lo_hi_sel: _Immediate, *, out: None = None, force: bool = False) -> _types.Vector:
        """(vdst Int16x2, src0 Float32, src1 Float32, src2 Float32) -> Int16x2
        dst_lo_hi_sel accepts 0..1.
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, vdst: _Value, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Scalar | _operands.SourceModifier, dst_lo_hi_sel: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_PK_FP8_F32: _V_CVT_SCALEF32_PK_FP8_F32

class _V_CVT_SCALEF32_SR_BF8_BF16(_core.Instruction):
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Scalar | _operands.SourceModifier, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, dst_sel_index: _Immediate, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """(vdst Int32, src0 BFloat16, src1 Int32, src2 Float32) -> Int32
        dst_sel_index accepts 0..3.
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Scalar | _operands.SourceModifier, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, dst_sel_index: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_SR_BF8_BF16: _V_CVT_SCALEF32_SR_BF8_BF16

class _V_CVT_SCALEF32_SR_BF8_F16(_core.Instruction):
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Scalar | _operands.SourceModifier, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, dst_sel_index: _Immediate, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """(vdst Int32, src0 Float16, src1 Int32, src2 Float32) -> Int32
        dst_sel_index accepts 0..3.
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Scalar | _operands.SourceModifier, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, dst_sel_index: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_SR_BF8_F16: _V_CVT_SCALEF32_SR_BF8_F16

class _V_CVT_SCALEF32_SR_BF8_F32(_core.Instruction):
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Scalar | _operands.SourceModifier, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, dst_sel_index: _Immediate, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """(vdst Int32, src0 Float32, src1 Int32, src2 Float32) -> Int32
        dst_sel_index accepts 0..3.
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Scalar | _operands.SourceModifier, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, dst_sel_index: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_SR_BF8_F32: _V_CVT_SCALEF32_SR_BF8_F32

class _V_CVT_SCALEF32_SR_FP8_BF16(_core.Instruction):
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Scalar | _operands.SourceModifier, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, dst_sel_index: _Immediate, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """(vdst Int32, src0 BFloat16, src1 Int32, src2 Float32) -> Int32
        dst_sel_index accepts 0..3.
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Scalar | _operands.SourceModifier, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, dst_sel_index: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_SR_FP8_BF16: _V_CVT_SCALEF32_SR_FP8_BF16

class _V_CVT_SCALEF32_SR_FP8_F16(_core.Instruction):
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Scalar | _operands.SourceModifier, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, dst_sel_index: _Immediate, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """(vdst Int32, src0 Float16, src1 Int32, src2 Float32) -> Int32
        dst_sel_index accepts 0..3.
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Scalar | _operands.SourceModifier, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, dst_sel_index: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_SR_FP8_F16: _V_CVT_SCALEF32_SR_FP8_F16

class _V_CVT_SCALEF32_SR_FP8_F32(_core.Instruction):
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Scalar | _operands.SourceModifier, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, dst_sel_index: _Immediate, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """(vdst Int32, src0 Float32, src1 Int32, src2 Float32) -> Int32
        dst_sel_index accepts 0..3.
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Scalar | _operands.SourceModifier, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, dst_sel_index: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_SR_FP8_F32: _V_CVT_SCALEF32_SR_FP8_F32

class _V_CVT_SCALEF32_SR_PK32_BF6_BF16(_core.Instruction):
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 BFloat16x32, src1 Int32, src2 Float32) -> Int32x6
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src2 before the instruction."""
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_SR_PK32_BF6_BF16: _V_CVT_SCALEF32_SR_PK32_BF6_BF16

class _V_CVT_SCALEF32_SR_PK32_BF6_F16(_core.Instruction):
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Float16x32, src1 Int32, src2 Float32) -> Int32x6
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src2 before the instruction."""
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_SR_PK32_BF6_F16: _V_CVT_SCALEF32_SR_PK32_BF6_F16

class _V_CVT_SCALEF32_SR_PK32_BF6_F32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Float32x32, src1 Int32, src2 Float32) -> Int32x6
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src2 before the instruction."""
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_SR_PK32_BF6_F32: _V_CVT_SCALEF32_SR_PK32_BF6_F32

class _V_CVT_SCALEF32_SR_PK32_FP6_BF16(_core.Instruction):
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 BFloat16x32, src1 Int32, src2 Float32) -> Int32x6
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src2 before the instruction."""
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_SR_PK32_FP6_BF16: _V_CVT_SCALEF32_SR_PK32_FP6_BF16

class _V_CVT_SCALEF32_SR_PK32_FP6_F16(_core.Instruction):
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Float16x32, src1 Int32, src2 Float32) -> Int32x6
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src2 before the instruction."""
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_SR_PK32_FP6_F16: _V_CVT_SCALEF32_SR_PK32_FP6_F16

class _V_CVT_SCALEF32_SR_PK32_FP6_F32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Float32x32, src1 Int32, src2 Float32) -> Int32x6
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src2 before the instruction."""
    @_overload
    def __call__(self, src0: _Value, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_SR_PK32_FP6_F32: _V_CVT_SCALEF32_SR_PK32_FP6_F32

class _V_CVT_SCALEF32_SR_PK_FP4_BF16(_core.Instruction):
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Value, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, dst_sel_index: _Immediate, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """(vdst Int32, src0 BFloat16x2, src1 Int32, src2 Float32) -> Int32
        dst_sel_index accepts 0..3.
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Value, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, dst_sel_index: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_SR_PK_FP4_BF16: _V_CVT_SCALEF32_SR_PK_FP4_BF16

class _V_CVT_SCALEF32_SR_PK_FP4_F16(_core.Instruction):
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Value, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, dst_sel_index: _Immediate, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """(vdst Int32, src0 Float16x2, src1 Int32, src2 Float32) -> Int32
        dst_sel_index accepts 0..3.
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Value, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, dst_sel_index: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_SR_PK_FP4_F16: _V_CVT_SCALEF32_SR_PK_FP4_F16

class _V_CVT_SCALEF32_SR_PK_FP4_F32(_core.Instruction):
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Value, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, dst_sel_index: _Immediate, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """(vdst Int32, src0 Float32x2, src1 Int32, src2 Float32) -> Int32
        dst_sel_index accepts 0..3.
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Value, src1: _Scalar, src2: _Scalar | _operands.SourceModifier, dst_sel_index: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SCALEF32_SR_PK_FP4_F32: _V_CVT_SCALEF32_SR_PK_FP4_F32

class _V_DOT2_F32_BF16(_core.Instruction):
    @_overload
    def __call__(self, src0: _Value, src1: _Value, src2: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = False, out: None = None, force: bool = False) -> _numeric.Float32:
        """src0[0] * src1[0] + src0[1] * src1[1] + src2. clamp saturates the result.
        (src0 BFloat16x2, src1 BFloat16x2, src2 Float32) -> Float32
        clamp accepts 0..1.
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src2 before the instruction."""
    @_overload
    def __call__(self, src0: _Value, src1: _Value, src2: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = False, out: _types.Tensor, force: bool = False) -> None: ...

V_DOT2_F32_BF16: _V_DOT2_F32_BF16

class _V_MFMA_F32_16X16X128_F8F6F4(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, out: None = None, force: bool = False) -> _types.Vector:
        """Unscaled wave matrix multiply-add. The two input formats determine cbsz and blgp.
        (src0 Float8E4M3FNx32 | Float8E5M2x32 | Float6E2M3FNx32 | Float6E3M2FNx32 | Float4E2M1FNx32, src1 Float8E4M3FNx32 | Float8E5M2x32 | Float6E2M3FNx32 | Float6E3M2FNx32 | Float4E2M1FNx32, src2 Float32x4) -> type of src2"""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_16X16X128_F8F6F4: _V_MFMA_F32_16X16X128_F8F6F4

class _V_MFMA_F32_16X16X32_BF16(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 BFloat16x8, src1 BFloat16x8, src2 Float32x4) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_16X16X32_BF16: _V_MFMA_F32_16X16X32_BF16

class _V_MFMA_F32_16X16X32_BF8_BF8(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float8E5M2x8, src1 Float8E5M2x8, src2 Float32x4) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_16X16X32_BF8_BF8: _V_MFMA_F32_16X16X32_BF8_BF8

class _V_MFMA_F32_16X16X32_BF8_FP8(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float8E5M2x8, src1 Float8E4M3FNx8, src2 Float32x4) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_16X16X32_BF8_FP8: _V_MFMA_F32_16X16X32_BF8_FP8

class _V_MFMA_F32_16X16X32_F16(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float16x8, src1 Float16x8, src2 Float32x4) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_16X16X32_F16: _V_MFMA_F32_16X16X32_F16

class _V_MFMA_F32_16X16X32_FP8_BF8(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float8E4M3FNx8, src1 Float8E5M2x8, src2 Float32x4) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_16X16X32_FP8_BF8: _V_MFMA_F32_16X16X32_FP8_BF8

class _V_MFMA_F32_16X16X32_FP8_FP8(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float8E4M3FNx8, src1 Float8E4M3FNx8, src2 Float32x4) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_16X16X32_FP8_FP8: _V_MFMA_F32_16X16X32_FP8_FP8

class _V_MFMA_F32_32X32X16_BF16(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 BFloat16x8, src1 BFloat16x8, src2 Float32x16) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_32X32X16_BF16: _V_MFMA_F32_32X32X16_BF16

class _V_MFMA_F32_32X32X16_BF8_BF8(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float8E5M2x8, src1 Float8E5M2x8, src2 Float32x16) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_32X32X16_BF8_BF8: _V_MFMA_F32_32X32X16_BF8_BF8

class _V_MFMA_F32_32X32X16_BF8_FP8(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float8E5M2x8, src1 Float8E4M3FNx8, src2 Float32x16) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_32X32X16_BF8_FP8: _V_MFMA_F32_32X32X16_BF8_FP8

class _V_MFMA_F32_32X32X16_F16(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float16x8, src1 Float16x8, src2 Float32x16) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_32X32X16_F16: _V_MFMA_F32_32X32X16_F16

class _V_MFMA_F32_32X32X16_FP8_BF8(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float8E4M3FNx8, src1 Float8E5M2x8, src2 Float32x16) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_32X32X16_FP8_BF8: _V_MFMA_F32_32X32X16_FP8_BF8

class _V_MFMA_F32_32X32X16_FP8_FP8(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float8E4M3FNx8, src1 Float8E4M3FNx8, src2 Float32x16) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_32X32X16_FP8_FP8: _V_MFMA_F32_32X32X16_FP8_FP8

class _V_MFMA_F32_32X32X64_F8F6F4(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, out: None = None, force: bool = False) -> _types.Vector:
        """Unscaled wave matrix multiply-add. The two input formats determine cbsz and blgp.
        (src0 Float8E4M3FNx32 | Float8E5M2x32 | Float6E2M3FNx32 | Float6E3M2FNx32 | Float4E2M1FNx32, src1 Float8E4M3FNx32 | Float8E5M2x32 | Float6E2M3FNx32 | Float6E3M2FNx32 | Float4E2M1FNx32, src2 Float32x16) -> type of src2"""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_32X32X64_F8F6F4: _V_MFMA_F32_32X32X64_F8F6F4

class _V_MFMA_I32_16X16X64_I8(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Int8x16, src1 Int8x16, src2 Int32x4) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_I32_16X16X64_I8: _V_MFMA_I32_16X16X64_I8

class _V_MFMA_I32_32X32X32_I8(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Int8x16, src1 Int8x16, src2 Int32x16) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_I32_32X32X32_I8: _V_MFMA_I32_32X32X32_I8

class _V_MFMA_SCALE_F32_16X16X128_F8F6F4(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, scale_src0: _Fragment, scale_src1: _Fragment, *, opsel_a: _Immediate = 0, opsel_b: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute (scale_src0 * src0) * (scale_src1 * src1) + src2 over one wave (gfx950).

        src0 and src1 each hold 32 values per lane, in fp8 e4m3 / e5m2, fp6 e2m3 / e3m2 or fp4 e2m1.
        Their element types set the instruction's cbsz and blgp format fields.
        scale_src0 and scale_src1 each hold four E8M0 scales (fx.Float8E8M0FNUx4).
        opsel_a and opsel_b select the corresponding scales. Layouts count elements in the selected format.
        (src0 Float8E4M3FNx32 | Float8E5M2x32 | Float6E2M3FNx32 | Float6E3M2FNx32 | Float4E2M1FNx32, src1 Float8E4M3FNx32 | Float8E5M2x32 | Float6E2M3FNx32 | Float6E3M2FNx32 | Float4E2M1FNx32, src2 Float32x4, scale_src0 Float8E8M0FNUx4, scale_src1 Float8E8M0FNUx4) -> type of src2
        opsel_a accepts 0..3.
        opsel_b accepts 0..3."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, scale_src0: _Fragment, scale_src1: _Fragment, *, opsel_a: _Immediate = 0, opsel_b: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_SCALE_F32_16X16X128_F8F6F4: _V_MFMA_SCALE_F32_16X16X128_F8F6F4

class _V_MFMA_SCALE_F32_32X32X64_F8F6F4(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, scale_src0: _Fragment, scale_src1: _Fragment, *, opsel_a: _Immediate = 0, opsel_b: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute (scale_src0 * src0) * (scale_src1 * src1) + src2 over one wave (gfx950).

        src0 and src1 each hold 32 values per lane, in fp8 e4m3 / e5m2, fp6 e2m3 / e3m2 or fp4 e2m1.
        Their element types set the instruction's cbsz and blgp format fields.
        scale_src0 and scale_src1 each hold four E8M0 scales (fx.Float8E8M0FNUx4).
        opsel_a and opsel_b select the corresponding scales. Layouts count elements in the selected format.
        (src0 Float8E4M3FNx32 | Float8E5M2x32 | Float6E2M3FNx32 | Float6E3M2FNx32 | Float4E2M1FNx32, src1 Float8E4M3FNx32 | Float8E5M2x32 | Float6E2M3FNx32 | Float6E3M2FNx32 | Float4E2M1FNx32, src2 Float32x16, scale_src0 Float8E8M0FNUx4, scale_src1 Float8E8M0FNUx4) -> type of src2
        opsel_a accepts 0..3.
        opsel_b accepts 0..3."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, scale_src0: _Fragment, scale_src1: _Fragment, *, opsel_a: _Immediate = 0, opsel_b: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_SCALE_F32_32X32X64_F8F6F4: _V_MFMA_SCALE_F32_32X32X64_F8F6F4

class _V_PERMLANE16_SWAP_B32(_core.Instruction):
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Scalar, *, fi: _Immediate = False, bound_ctrl: _Immediate = False, out: None = None, force: bool = False) -> _types.Vector:
        """Swap 16-lane rows between vdst and src0 (gfx950). Returns both updated values in that order.
        (vdst Int32, src0 Int32) -> Int32x2
        fi accepts 0..1.
        bound_ctrl accepts 0..1."""
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Scalar, *, fi: _Immediate = False, bound_ctrl: _Immediate = False, out: _types.Tensor, force: bool = False) -> None: ...

V_PERMLANE16_SWAP_B32: _V_PERMLANE16_SWAP_B32

class _V_PERMLANE16_SWAP_B32_e32(_core.Instruction):
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Scalar, *, out: None = None, force: bool = False) -> tuple[_numeric.Int32, _numeric.Int32]:
        """(vdst Int32, src0 Int32) -> (Int32, Int32)"""
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Scalar, *, out: tuple[_types.Tensor, _types.Tensor], force: bool = False) -> None: ...

V_PERMLANE16_SWAP_B32_e32: _V_PERMLANE16_SWAP_B32_e32

class _V_PERMLANE16_SWAP_B32_e64(_core.Instruction):
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Scalar, *, fi: _Immediate = False, bound_ctrl: _Immediate = False, out: None = None, force: bool = False) -> tuple[_numeric.Int32, _numeric.Int32]:
        """(vdst Int32, src0 Int32) -> (Int32, Int32)
        fi accepts 0..1.
        bound_ctrl accepts 0..1."""
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Scalar, *, fi: _Immediate = False, bound_ctrl: _Immediate = False, out: tuple[_types.Tensor, _types.Tensor], force: bool = False) -> None: ...

V_PERMLANE16_SWAP_B32_e64: _V_PERMLANE16_SWAP_B32_e64

class _V_PERMLANE32_SWAP_B32(_core.Instruction):
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Scalar, *, fi: _Immediate = False, bound_ctrl: _Immediate = False, out: None = None, force: bool = False) -> _types.Vector:
        """Swap 32-lane rows between vdst and src0 (gfx950). Returns both updated values in that order.
        (vdst Int32, src0 Int32) -> Int32x2
        fi accepts 0..1.
        bound_ctrl accepts 0..1."""
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Scalar, *, fi: _Immediate = False, bound_ctrl: _Immediate = False, out: _types.Tensor, force: bool = False) -> None: ...

V_PERMLANE32_SWAP_B32: _V_PERMLANE32_SWAP_B32

class _V_PERMLANE32_SWAP_B32_e32(_core.Instruction):
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Scalar, *, out: None = None, force: bool = False) -> tuple[_numeric.Int32, _numeric.Int32]:
        """(vdst Int32, src0 Int32) -> (Int32, Int32)"""
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Scalar, *, out: tuple[_types.Tensor, _types.Tensor], force: bool = False) -> None: ...

V_PERMLANE32_SWAP_B32_e32: _V_PERMLANE32_SWAP_B32_e32

class _V_PERMLANE32_SWAP_B32_e64(_core.Instruction):
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Scalar, *, fi: _Immediate = False, bound_ctrl: _Immediate = False, out: None = None, force: bool = False) -> tuple[_numeric.Int32, _numeric.Int32]:
        """(vdst Int32, src0 Int32) -> (Int32, Int32)
        fi accepts 0..1.
        bound_ctrl accepts 0..1."""
    @_overload
    def __call__(self, vdst: _Scalar, src0: _Scalar, *, fi: _Immediate = False, bound_ctrl: _Immediate = False, out: tuple[_types.Tensor, _types.Tensor], force: bool = False) -> None: ...

V_PERMLANE32_SWAP_B32_e64: _V_PERMLANE32_SWAP_B32_e64

class _V_SMFMAC_F32_16X16X128_BF8_BF8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Float8E5M2x16, src1 Float8E5M2x32, src2 Int32, vdst Float32x4) -> type of vdst
        cbsz accepts only 0.
        abid accepts only 0."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_16X16X128_BF8_BF8: _V_SMFMAC_F32_16X16X128_BF8_BF8

class _V_SMFMAC_F32_16X16X128_BF8_FP8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Float8E5M2x16, src1 Float8E4M3FNx32, src2 Int32, vdst Float32x4) -> type of vdst
        cbsz accepts only 0.
        abid accepts only 0."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_16X16X128_BF8_FP8: _V_SMFMAC_F32_16X16X128_BF8_FP8

class _V_SMFMAC_F32_16X16X128_FP8_BF8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Float8E4M3FNx16, src1 Float8E5M2x32, src2 Int32, vdst Float32x4) -> type of vdst
        cbsz accepts only 0.
        abid accepts only 0."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_16X16X128_FP8_BF8: _V_SMFMAC_F32_16X16X128_FP8_BF8

class _V_SMFMAC_F32_16X16X128_FP8_FP8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Float8E4M3FNx16, src1 Float8E4M3FNx32, src2 Int32, vdst Float32x4) -> type of vdst
        cbsz accepts only 0.
        abid accepts only 0."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_16X16X128_FP8_FP8: _V_SMFMAC_F32_16X16X128_FP8_FP8

class _V_SMFMAC_F32_16X16X64_BF16(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 BFloat16x8, src1 BFloat16x16, src2 Int32, vdst Float32x4) -> type of vdst
        cbsz accepts 0..3.
        abid accepts 0..1."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_16X16X64_BF16: _V_SMFMAC_F32_16X16X64_BF16

class _V_SMFMAC_F32_16X16X64_BF8_BF8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Float8E5M2x8, src1 Float8E5M2x16, src2 Int32, vdst Float32x4) -> type of vdst
        cbsz accepts 0..3.
        abid accepts 0..1."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_16X16X64_BF8_BF8: _V_SMFMAC_F32_16X16X64_BF8_BF8

class _V_SMFMAC_F32_16X16X64_BF8_FP8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Float8E5M2x8, src1 Float8E4M3FNx16, src2 Int32, vdst Float32x4) -> type of vdst
        cbsz accepts 0..3.
        abid accepts 0..1."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_16X16X64_BF8_FP8: _V_SMFMAC_F32_16X16X64_BF8_FP8

class _V_SMFMAC_F32_16X16X64_F16(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Float16x8, src1 Float16x16, src2 Int32, vdst Float32x4) -> type of vdst
        cbsz accepts 0..3.
        abid accepts 0..1."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_16X16X64_F16: _V_SMFMAC_F32_16X16X64_F16

class _V_SMFMAC_F32_16X16X64_FP8_BF8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Float8E4M3FNx8, src1 Float8E5M2x16, src2 Int32, vdst Float32x4) -> type of vdst
        cbsz accepts 0..3.
        abid accepts 0..1."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_16X16X64_FP8_BF8: _V_SMFMAC_F32_16X16X64_FP8_BF8

class _V_SMFMAC_F32_16X16X64_FP8_FP8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Float8E4M3FNx8, src1 Float8E4M3FNx16, src2 Int32, vdst Float32x4) -> type of vdst
        cbsz accepts 0..3.
        abid accepts 0..1."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_16X16X64_FP8_FP8: _V_SMFMAC_F32_16X16X64_FP8_FP8

class _V_SMFMAC_F32_32X32X32_BF16(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 BFloat16x8, src1 BFloat16x16, src2 Int32, vdst Float32x16) -> type of vdst
        cbsz accepts 0..3.
        abid accepts 0..1."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_32X32X32_BF16: _V_SMFMAC_F32_32X32X32_BF16

class _V_SMFMAC_F32_32X32X32_BF8_BF8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Float8E5M2x8, src1 Float8E5M2x16, src2 Int32, vdst Float32x16) -> type of vdst
        cbsz accepts 0..3.
        abid accepts 0..1."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_32X32X32_BF8_BF8: _V_SMFMAC_F32_32X32X32_BF8_BF8

class _V_SMFMAC_F32_32X32X32_BF8_FP8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Float8E5M2x8, src1 Float8E4M3FNx16, src2 Int32, vdst Float32x16) -> type of vdst
        cbsz accepts 0..3.
        abid accepts 0..1."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_32X32X32_BF8_FP8: _V_SMFMAC_F32_32X32X32_BF8_FP8

class _V_SMFMAC_F32_32X32X32_F16(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Float16x8, src1 Float16x16, src2 Int32, vdst Float32x16) -> type of vdst
        cbsz accepts 0..3.
        abid accepts 0..1."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_32X32X32_F16: _V_SMFMAC_F32_32X32X32_F16

class _V_SMFMAC_F32_32X32X32_FP8_BF8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Float8E4M3FNx8, src1 Float8E5M2x16, src2 Int32, vdst Float32x16) -> type of vdst
        cbsz accepts 0..3.
        abid accepts 0..1."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_32X32X32_FP8_BF8: _V_SMFMAC_F32_32X32X32_FP8_BF8

class _V_SMFMAC_F32_32X32X32_FP8_FP8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Float8E4M3FNx8, src1 Float8E4M3FNx16, src2 Int32, vdst Float32x16) -> type of vdst
        cbsz accepts 0..3.
        abid accepts 0..1."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_32X32X32_FP8_FP8: _V_SMFMAC_F32_32X32X32_FP8_FP8

class _V_SMFMAC_F32_32X32X64_BF8_BF8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Float8E5M2x16, src1 Float8E5M2x32, src2 Int32, vdst Float32x16) -> type of vdst
        cbsz accepts only 0.
        abid accepts only 0."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_32X32X64_BF8_BF8: _V_SMFMAC_F32_32X32X64_BF8_BF8

class _V_SMFMAC_F32_32X32X64_BF8_FP8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Float8E5M2x16, src1 Float8E4M3FNx32, src2 Int32, vdst Float32x16) -> type of vdst
        cbsz accepts only 0.
        abid accepts only 0."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_32X32X64_BF8_FP8: _V_SMFMAC_F32_32X32X64_BF8_FP8

class _V_SMFMAC_F32_32X32X64_FP8_BF8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Float8E4M3FNx16, src1 Float8E5M2x32, src2 Int32, vdst Float32x16) -> type of vdst
        cbsz accepts only 0.
        abid accepts only 0."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_32X32X64_FP8_BF8: _V_SMFMAC_F32_32X32X64_FP8_BF8

class _V_SMFMAC_F32_32X32X64_FP8_FP8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Float8E4M3FNx16, src1 Float8E4M3FNx32, src2 Int32, vdst Float32x16) -> type of vdst
        cbsz accepts only 0.
        abid accepts only 0."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_32X32X64_FP8_FP8: _V_SMFMAC_F32_32X32X64_FP8_FP8

class _V_SMFMAC_I32_16X16X128_I8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Int8x16, src1 Int8x32, src2 Int32, vdst Int32x4) -> type of vdst
        cbsz accepts only 0.
        abid accepts only 0."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_I32_16X16X128_I8: _V_SMFMAC_I32_16X16X128_I8

class _V_SMFMAC_I32_32X32X64_I8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Int8x16, src1 Int8x32, src2 Int32, vdst Int32x16) -> type of vdst
        cbsz accepts only 0.
        abid accepts only 0."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_I32_32X32X64_I8: _V_SMFMAC_I32_32X32X64_I8
