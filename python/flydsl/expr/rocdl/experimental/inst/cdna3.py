# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""CDNA3 (gfx942) instruction declarations.

Each generated signature shows the logical operand types and default result.
Input keywords follow the ISA fields of the default encoding. For register
classes, inspect the operands in ``op.forms``. A source named ``vdst`` or
``sdst`` supplies the previous destination value.
Passing ``out=`` writes to register tensors and returns ``None``.
Use ``dtype=`` to select a result of the same width.
Supplying a field marked ``forced`` selects the machine form. See ``cdna3.pyi`` for overloads
and ``cdna3.Mod`` for source modifiers. Use ``help(V_ADD_F32)`` for an example.
"""

from ....._mlir.dialects import llvm
from ....numeric import (
    BFloat16,
    Boolean,
    Float8E4M3FNUZ,
    Float8E5M2FNUZ,
    Float16,
    Float32,
    Float64,
    Int8,
    Int16,
    Int32,
    Int64,
    Uint8,
    Uint16,
    Uint32,
    Uint64,
)
from ... import cdna3 as _cdna3
from . import _copy as mem
from . import _core, _operands
from . import _generated as m
from . import _mma as matrix
from . import _scalar as scalar
from . import _valu as valu
from ._core import Arg, Imm, Instruction, Ir, Ods
from ._generated import (
    BFloat16x2,
    BFloat16x4,
    Float8E4M3FNUZx8,
    Float8E5M2FNUZx8,
    Float16x2,
    Float16x4,
    Float32x2,
    Float32x4,
    Float32x16,
    Float32x32,
    Float64x4,
    Int8x4,
    Int8x8,
    Int16x2,
    Int16x4,
    Int32x2,
    Int32x3,
    Int32x4,
    Int32x8,
    Int32x16,
    Int32x32,
    Uint16x2,
)
from ._machine import Machine


class Mod:
    """CDNA3 (gfx942) source modifiers."""

    ABS = _operands.ABS
    NEG = _operands.NEG
    NEG_ABS = _operands.NEG_ABS


V_ADD_F16_e32 = valu.explicit(m.V_ADD_F16_e32)
"""(src0: Float16, vsrc1: Float16, *, out=None, force=False) -> Float16"""

V_ADD_F32_e32 = valu.explicit(m.V_ADD_F32_e32)
"""(src0: Float32, vsrc1: Float32, *, out=None, force=False) -> Float32"""

V_ADD_F32_e64 = valu.explicit(m.V_ADD_F32_e64)
"""(src0: Float32, src1: Float32, *, clamp=0, out=None, force=False) -> Float32 [forced: clamp]"""

V_ADD_F64_e64 = valu.explicit(m.V_ADD_F64_e64)
"""(src0: Float64, src1: Float64, *, clamp=0, out=None, force=False) -> Float64 [forced: clamp]"""

V_ADD_U32_e32 = valu.explicit(m.V_ADD_U32_e32, result=Uint32)
"""(src0: Int32, vsrc1: Int32, *, out=None, force=False) -> Uint32"""

V_ADD_U32_e64 = valu.explicit(m.V_ADD_U32_e64, result=Uint32)
"""(src0: Int32, src1: Int32, *, clamp=0, out=None, force=False) -> Uint32 [forced: clamp]"""

V_AND_B32_e32 = valu.explicit(m.V_AND_B32_e32)
"""(src0: Int32, vsrc1: Int32, *, out=None, force=False) -> Int32"""

V_AND_B32_e64 = valu.explicit(m.V_AND_B32_e64)
"""(src0: Int32, src1: Int32, *, out=None, force=False) -> Int32"""

V_ASHRREV_I32_e32 = valu.explicit(m.V_ASHRREV_I32_e32)
"""(src0: Int32, vsrc1: Int32, *, out=None, force=False) -> Int32"""

V_BFE_U32_e64 = valu.explicit(m.V_BFE_U32_e64, result=Uint32)
"""(src0: Int32, src1: Int32, src2: Int32, *, out=None, force=False) -> Uint32"""

V_CVT_F32_I32_e32 = valu.explicit(m.V_CVT_F32_I32_e32)
"""(src0: Int32, *, out=None, force=False) -> Float32"""

V_CVT_F32_U32_e32 = valu.explicit(m.V_CVT_F32_U32_e32)
"""(src0: Int32, *, out=None, force=False) -> Float32"""

V_CVT_I32_F32_e32 = valu.explicit(m.V_CVT_I32_F32_e32)
"""(src0: Float32, *, out=None, force=False) -> Int32"""

V_CVT_U32_F32_e32 = valu.explicit(m.V_CVT_U32_F32_e32, result=Uint32)
"""(src0: Float32, *, out=None, force=False) -> Uint32"""

V_EXP_F32_e32 = valu.explicit(m.V_EXP_F32_e32)
"""(src0: Float32, *, out=None, force=False) -> Float32"""

V_EXP_F32_e64 = valu.explicit(m.V_EXP_F32_e64)
"""(src0: Float32, *, clamp=0, out=None, force=False) -> Float32 [forced: clamp]"""

V_FMAC_F32_e32 = valu.explicit(m.V_FMAC_F32_e32)
"""(src0: Float32, vsrc1: Float32, vdst: Float32, *, out=None, force=False) -> Float32"""

V_FMA_F16_e64 = valu.explicit(m.V_FMA_F16_e64)
"""(src0: Int32, src1: Int32, src2: Int32,
    *, clamp=0, op_sel=0, out=None, force=False) -> Int32 [forced: clamp, op_sel]"""

V_FMA_F32_e64 = valu.explicit(m.V_FMA_F32_e64)
"""(src0: Float32, src1: Float32, src2: Float32, *, clamp=0, out=None, force=False) -> Float32 [forced: clamp]"""

V_FMA_F64_e64 = valu.explicit(m.V_FMA_F64_e64)
"""(src0: Float64, src1: Float64, src2: Float64, *, clamp=0, out=None, force=False) -> Float64 [forced: clamp]"""

V_LOG_F32_e32 = valu.explicit(m.V_LOG_F32_e32)
"""(src0: Float32, *, out=None, force=False) -> Float32"""

V_LOG_F32_e64 = valu.explicit(m.V_LOG_F32_e64)
"""(src0: Float32, *, clamp=0, out=None, force=False) -> Float32 [forced: clamp]"""

V_LSHLREV_B32_e32 = valu.explicit(m.V_LSHLREV_B32_e32)
"""(src0: Int32, vsrc1: Int32, *, out=None, force=False) -> Int32"""

V_LSHRREV_B32_e32 = valu.explicit(m.V_LSHRREV_B32_e32)
"""(src0: Int32, vsrc1: Int32, *, out=None, force=False) -> Int32"""

V_MAX3_F32_e64 = valu.explicit(m.V_MAX3_F32_e64)
"""(src0: Float32, src1: Float32, src2: Float32, *, clamp=0, out=None, force=False) -> Float32 [forced: clamp]"""

V_MAX_F32_e32 = valu.explicit(m.V_MAX_F32_e32)
"""(src0: Float32, vsrc1: Float32, *, out=None, force=False) -> Float32"""

V_MAX_F32_e64 = valu.explicit(m.V_MAX_F32_e64)
"""(src0: Float32, src1: Float32, *, clamp=0, out=None, force=False) -> Float32 [forced: clamp]"""

V_MIN_F32_e32 = valu.explicit(m.V_MIN_F32_e32)
"""(src0: Float32, vsrc1: Float32, *, out=None, force=False) -> Float32"""

V_MIN_F32_e64 = valu.explicit(m.V_MIN_F32_e64)
"""(src0: Float32, src1: Float32, *, clamp=0, out=None, force=False) -> Float32 [forced: clamp]"""

V_MOV_B32_e32 = valu.explicit(m.V_MOV_B32_e32)
"""(src0: Int32, *, out=None, force=False) -> Int32"""

V_MOV_B64_e32 = valu.explicit(m.V_MOV_B64_e32)
"""(src0: Int64, *, out=None, force=False) -> Int64"""

V_MUL_F16_e32 = valu.explicit(m.V_MUL_F16_e32)
"""(src0: Float16, vsrc1: Float16, *, out=None, force=False) -> Float16"""

V_MUL_F32_e32 = valu.explicit(m.V_MUL_F32_e32)
"""(src0: Float32, vsrc1: Float32, *, out=None, force=False) -> Float32"""

V_MUL_F32_e64 = valu.explicit(m.V_MUL_F32_e64)
"""(src0: Float32, src1: Float32, *, clamp=0, out=None, force=False) -> Float32 [forced: clamp]"""

V_MUL_F64_e64 = valu.explicit(m.V_MUL_F64_e64)
"""(src0: Float64, src1: Float64, *, clamp=0, out=None, force=False) -> Float64 [forced: clamp]"""

V_MUL_HI_U32_e64 = valu.explicit(m.V_MUL_HI_U32_e64, result=Uint32)
"""(src0: Int32, src1: Int32, *, out=None, force=False) -> Uint32"""

V_MUL_I32_I24_e32 = valu.explicit(m.V_MUL_I32_I24_e32)
"""(src0: Int32, vsrc1: Int32, *, out=None, force=False) -> Int32"""

V_MUL_LO_U32_e64 = valu.explicit(m.V_MUL_LO_U32_e64, result=Uint32)
"""(src0: Int32, src1: Int32, *, out=None, force=False) -> Uint32"""

V_OR_B32_e32 = valu.explicit(m.V_OR_B32_e32)
"""(src0: Int32, vsrc1: Int32, *, out=None, force=False) -> Int32"""

V_OR_B32_e64 = valu.explicit(m.V_OR_B32_e64)
"""(src0: Int32, src1: Int32, *, out=None, force=False) -> Int32"""

V_RCP_F32_e32 = valu.explicit(m.V_RCP_F32_e32)
"""(src0: Float32, *, out=None, force=False) -> Float32"""

V_RSQ_F32_e32 = valu.explicit(m.V_RSQ_F32_e32)
"""(src0: Float32, *, out=None, force=False) -> Float32"""

V_SQRT_F32_e32 = valu.explicit(m.V_SQRT_F32_e32)
"""(src0: Float32, *, out=None, force=False) -> Float32"""

V_RCP_F32_e64 = valu.explicit(m.V_RCP_F32_e64)
"""(src0: Float32, *, clamp=0, out=None, force=False) -> Float32 [forced: clamp]"""

V_RSQ_F32_e64 = valu.explicit(m.V_RSQ_F32_e64)
"""(src0: Float32, *, clamp=0, out=None, force=False) -> Float32 [forced: clamp]"""

V_SQRT_F32_e64 = valu.explicit(m.V_SQRT_F32_e64)
"""(src0: Float32, *, clamp=0, out=None, force=False) -> Float32 [forced: clamp]"""

V_RCP_IFLAG_F32_e32 = valu.explicit(m.V_RCP_IFLAG_F32_e32)
"""(src0: Float32, *, out=None, force=False) -> Float32"""

V_SUBREV_U32_e32 = valu.explicit(m.V_SUBREV_U32_e32, result=Uint32)
"""(src0: Int32, vsrc1: Int32, *, out=None, force=False) -> Uint32"""

V_SUB_F32_e32 = valu.explicit(m.V_SUB_F32_e32)
"""(src0: Float32, vsrc1: Float32, *, out=None, force=False) -> Float32"""

V_SUB_F32_e64 = valu.explicit(m.V_SUB_F32_e64)
"""(src0: Float32, src1: Float32, *, clamp=0, out=None, force=False) -> Float32 [forced: clamp]"""

V_SUB_I32_e64 = valu.explicit(m.V_SUB_I32_e64)
"""(src0: Int32, src1: Int32, *, clamp=0, out=None, force=False) -> Int32 [forced: clamp]"""

V_SUB_U32_e32 = valu.explicit(m.V_SUB_U32_e32, result=Uint32)
"""(src0: Int32, vsrc1: Int32, *, out=None, force=False) -> Uint32"""

V_SUB_U32_e64 = valu.explicit(m.V_SUB_U32_e64, result=Uint32)
"""(src0: Int32, src1: Int32, *, clamp=0, out=None, force=False) -> Uint32 [forced: clamp]"""

V_XOR_B32_e32 = valu.explicit(m.V_XOR_B32_e32)
"""(src0: Int32, vsrc1: Int32, *, out=None, force=False) -> Int32"""

V_XOR_B32_e64 = valu.explicit(m.V_XOR_B32_e64)
"""(src0: Int32, src1: Int32, *, out=None, force=False) -> Int32"""

V_ADD_F16 = valu.arithmetic(m.V_ADD_F16_e32)
"""(src0: Float16, vsrc1: Float16, *, out=None, force=False) -> Float16"""

V_ADD_F32 = valu.arithmetic(m.V_ADD_F32_e32, modified=m.V_ADD_F32_e64)
"""(src0: Float32, vsrc1: Float32, *, out=None, force=False) -> Float32"""

V_ADD_F64 = valu.arithmetic(m.V_ADD_F64_e64)
"""(src0: Float64, src1: Float64, *, clamp=0, out=None, force=False) -> Float64 [forced: clamp]"""

V_ADD_U32 = valu.arithmetic(m.V_ADD_U32_e32, result=Uint32)
"""(src0: Int32, vsrc1: Int32, *, out=None, force=False) -> Uint32"""

V_AND_B32 = valu.arithmetic(m.V_AND_B32_e32)
"""(src0: Int32, vsrc1: Int32, *, out=None, force=False) -> Int32"""

V_ASHRREV_I32 = valu.arithmetic(m.V_ASHRREV_I32_e32)
"""(src0: Int32, vsrc1: Int32, *, out=None, force=False) -> Int32"""

V_EXP_F32 = valu.arithmetic(m.V_EXP_F32_e32, modified=m.V_EXP_F32_e64)
"""(src0: Float32, *, out=None, force=False) -> Float32"""

V_FMAC_F32 = valu.arithmetic(m.V_FMAC_F32_e32)
"""(src0: Float32, vsrc1: Float32, vdst: Float32, *, out=None, force=False) -> Float32"""

V_FMA_F16 = valu.arithmetic(m.V_FMA_F16_e64)
"""(src0: Float16, src1: Float16, src2: Float16, *, clamp=0, out=None, force=False) -> Float16 [forced: clamp]"""

V_FMA_F32 = valu.arithmetic(m.V_FMA_F32_e64)
"""(src0: Float32, src1: Float32, src2: Float32, *, clamp=0, out=None, force=False) -> Float32 [forced: clamp]"""

V_FMA_F64 = valu.arithmetic(m.V_FMA_F64_e64)
"""(src0: Float64, src1: Float64, src2: Float64, *, clamp=0, out=None, force=False) -> Float64 [forced: clamp]"""

V_LOG_F32 = valu.arithmetic(m.V_LOG_F32_e32, modified=m.V_LOG_F32_e64)
"""(src0: Float32, *, out=None, force=False) -> Float32"""

V_LSHLREV_B32 = valu.arithmetic(m.V_LSHLREV_B32_e32)
"""(src0: Int32, vsrc1: Int32, *, out=None, force=False) -> Int32"""

V_LSHRREV_B32 = valu.arithmetic(m.V_LSHRREV_B32_e32)
"""(src0: Int32, vsrc1: Int32, *, out=None, force=False) -> Int32"""

V_MAX3_F32 = valu.arithmetic(m.V_MAX3_F32_e64)
"""(src0: Float32, src1: Float32, src2: Float32, *, clamp=0, out=None, force=False) -> Float32 [forced: clamp]"""

V_MAX_F32 = valu.arithmetic(m.V_MAX_F32_e32, modified=m.V_MAX_F32_e64)
"""(src0: Float32, vsrc1: Float32, *, out=None, force=False) -> Float32"""

V_MIN_F32 = valu.arithmetic(m.V_MIN_F32_e32, modified=m.V_MIN_F32_e64)
"""(src0: Float32, vsrc1: Float32, *, out=None, force=False) -> Float32"""

V_MOV_B32 = valu.arithmetic(m.V_MOV_B32_e32)
"""(src0: Int32, *, out=None, force=False) -> Int32"""

V_MOV_B64 = valu.arithmetic(m.V_MOV_B64_e32)
"""(src0: Int64, *, out=None, force=False) -> Int64"""

V_MUL_F16 = valu.arithmetic(m.V_MUL_F16_e32)
"""(src0: Float16, vsrc1: Float16, *, out=None, force=False) -> Float16"""

V_MUL_F32 = valu.arithmetic(m.V_MUL_F32_e32, modified=m.V_MUL_F32_e64)
"""(src0: Float32, vsrc1: Float32, *, out=None, force=False) -> Float32"""

V_MUL_F64 = valu.arithmetic(m.V_MUL_F64_e64)
"""(src0: Float64, src1: Float64, *, clamp=0, out=None, force=False) -> Float64 [forced: clamp]"""

V_MUL_LO_U32 = valu.arithmetic(m.V_MUL_LO_U32_e64, result=Uint32)
"""(src0: Int32, src1: Int32, *, out=None, force=False) -> Uint32"""

V_OR_B32 = valu.arithmetic(m.V_OR_B32_e32)
"""(src0: Int32, vsrc1: Int32, *, out=None, force=False) -> Int32"""

V_RCP_F32 = valu.arithmetic(m.V_RCP_F32_e32, modified=m.V_RCP_F32_e64)
"""(src0: Float32, *, out=None, force=False) -> Float32"""

V_RSQ_F32 = valu.arithmetic(m.V_RSQ_F32_e32, modified=m.V_RSQ_F32_e64)
"""(src0: Float32, *, out=None, force=False) -> Float32"""

V_SQRT_F32 = valu.arithmetic(m.V_SQRT_F32_e32, modified=m.V_SQRT_F32_e64)
"""(src0: Float32, *, out=None, force=False) -> Float32"""

V_SUBREV_U32 = valu.arithmetic(m.V_SUBREV_U32_e32, result=Uint32)
"""(src0: Int32, vsrc1: Int32, *, out=None, force=False) -> Uint32"""

V_SUB_F32 = valu.arithmetic(m.V_SUB_F32_e32, modified=m.V_SUB_F32_e64)
"""(src0: Float32, vsrc1: Float32, *, out=None, force=False) -> Float32"""

V_SUB_U32 = valu.arithmetic(m.V_SUB_U32_e32, result=Uint32)
"""(src0: Int32, vsrc1: Int32, *, out=None, force=False) -> Uint32"""

V_XOR_B32 = valu.arithmetic(m.V_XOR_B32_e32)
"""(src0: Int32, vsrc1: Int32, *, out=None, force=False) -> Int32"""

# Scalar operations
S_ADDC_U32 = scalar.arithmetic(m.S_ADDC_U32)
"""(ssrc0: Uint32, ssrc1: Uint32, scc: Boolean,
    *, return_scc=False, out=None, force=False) -> Uint32 | (Uint32, Boolean)"""

S_ADDK_I32 = scalar.arithmetic(m.S_ADDK_I32)
"""(sdst: Int32, simm16: Int32, *, return_scc=False, out=None, force=False) -> Int32 | (Int32, Boolean)"""

S_ADD_I32 = scalar.arithmetic(m.S_ADD_I32)
"""(ssrc0: Int32, ssrc1: Int32, *, return_scc=False, out=None, force=False) -> Int32 | (Int32, Boolean)"""

S_ADD_U32 = scalar.arithmetic(m.S_ADD_U32)
"""(ssrc0: Uint32, ssrc1: Uint32, *, return_scc=False, out=None, force=False) -> Uint32 | (Uint32, Boolean)"""

S_AND_B32 = scalar.arithmetic(m.S_AND_B32)
"""(ssrc0: Int32, ssrc1: Int32, *, return_scc=False, out=None, force=False) -> Int32 | (Int32, Boolean)"""

S_CMP_EQ_U32 = scalar.compare(m.S_CMP_EQ_U32)
"""(ssrc0: Uint32, ssrc1: Uint32, *, out=None, force=False) -> Boolean"""

S_CMP_EQ_U64 = scalar.compare(m.S_CMP_EQ_U64)
"""(ssrc0: Uint64, ssrc1: Uint64, *, out=None, force=False) -> Boolean"""

S_CMP_LE_U32 = scalar.compare(m.S_CMP_LE_U32)
"""(ssrc0: Uint32, ssrc1: Uint32, *, out=None, force=False) -> Boolean"""

S_CMP_LT_I32 = scalar.compare(m.S_CMP_LT_I32)
"""(ssrc0: Int32, ssrc1: Int32, *, out=None, force=False) -> Boolean"""

S_LOAD_DWORD = scalar.load(m.S_LOAD_DWORD)
"""(sbase: Ptr.CONSTANT, *, dtype=None, soffset: Int32 = 0, out=None, force=False) -> Int32"""

S_LOAD_DWORDX2 = scalar.load(m.S_LOAD_DWORDX2)
"""(sbase: Ptr.CONSTANT, *, dtype=None, soffset: Int32 = 0, out=None, force=False) -> Int32x2"""

S_LSHL_B32 = scalar.arithmetic(m.S_LSHL_B32)
"""(ssrc0: Int32, ssrc1: Int32, *, return_scc=False, out=None, force=False) -> Int32 | (Int32, Boolean)"""

S_LSHR_B32 = scalar.arithmetic(m.S_LSHR_B32)
"""(ssrc0: Int32, ssrc1: Int32, *, return_scc=False, out=None, force=False) -> Int32 | (Int32, Boolean)"""

S_MIN_U32 = scalar.arithmetic(m.S_MIN_U32)
"""(ssrc0: Uint32, ssrc1: Uint32, *, return_scc=False, out=None, force=False) -> Uint32 | (Uint32, Boolean)"""

S_MOV_B32 = scalar.arithmetic(m.S_MOV_B32)
"""(ssrc0: Int32, *, out=None, force=False) -> Int32"""

S_MUL_HI_U32 = scalar.arithmetic(m.S_MUL_HI_U32)
"""(ssrc0: Uint32, ssrc1: Uint32, *, out=None, force=False) -> Uint32"""

S_MUL_I32 = scalar.arithmetic(m.S_MUL_I32)
"""(ssrc0: Int32, ssrc1: Int32, *, out=None, force=False) -> Int32"""

S_SUB_I32 = scalar.arithmetic(m.S_SUB_I32)
"""(ssrc0: Int32, ssrc1: Int32, *, return_scc=False, out=None, force=False) -> Int32 | (Int32, Boolean)"""

S_SUB_U32 = scalar.arithmetic(m.S_SUB_U32)
"""(ssrc0: Uint32, ssrc1: Uint32, *, return_scc=False, out=None, force=False) -> Uint32 | (Uint32, Boolean)"""

# Lane masks and vector carry
V_ADDC_CO_U32_e64 = valu.condition(m.V_ADDC_CO_U32_e64)
"""(src0: Uint32, src1: Uint32, src2: Boolean, *, out=None, force=False) -> (Uint32, Boolean)"""

V_ADD_CO_U32_e64 = valu.condition(m.V_ADD_CO_U32_e64)
"""(src0: Uint32, src1: Uint32, *, out=None, force=False) -> (Uint32, Boolean)"""

V_CMP_EQ_F32_e64 = valu.condition(m.V_CMP_EQ_F32_e64)
"""(src0: Float32, src1: Float32, *, out=None, force=False) -> Uint64"""

V_CMP_EQ_U32_e64 = valu.condition(m.V_CMP_EQ_U32_e64)
"""(src0: Uint32, src1: Uint32, *, out=None, force=False) -> Uint64"""

V_CMP_GE_F32_e64 = valu.condition(m.V_CMP_GE_F32_e64)
"""(src0: Float32, src1: Float32, *, out=None, force=False) -> Uint64"""

V_CMP_LE_U32_e32 = valu.condition(m.V_CMP_LE_U32_e32)
"""(src0: Uint32, vsrc1: Uint32, *, out=None, force=False) -> Boolean"""

V_CMP_LE_U32_e64 = valu.condition(m.V_CMP_LE_U32_e64)
"""(src0: Uint32, src1: Uint32, *, out=None, force=False) -> Uint64"""

V_CMP_LT_F32_e32 = valu.condition(m.V_CMP_LT_F32_e32)
"""(src0: Float32, vsrc1: Float32, *, out=None, force=False) -> Boolean"""

V_CMP_LT_F32_e64 = valu.condition(m.V_CMP_LT_F32_e64)
"""(src0: Float32, src1: Float32, *, out=None, force=False) -> Uint64"""

V_CMP_LT_I32_e64 = valu.condition(m.V_CMP_LT_I32_e64)
"""(src0: Int32, src1: Int32, *, out=None, force=False) -> Uint64"""

V_CMP_LT_U32_e64 = valu.condition(m.V_CMP_LT_U32_e64)
"""(src0: Uint32, src1: Uint32, *, out=None, force=False) -> Uint64"""

V_CNDMASK_B32_e32 = valu.condition(m.V_CNDMASK_B32_e32)
"""(src0: Int32, vsrc1: Int32, vcc: Boolean, *, out=None, force=False) -> Int32"""

V_CNDMASK_B32_e64 = valu.condition(m.V_CNDMASK_B32_e64)
"""(src0: Int32, src1: Int32, src2: Uint64, *, out=None, force=False) -> Int32"""

V_CVT_PKNORM_U16_F32 = valu.pack(m.V_CVT_PKNORM_U16_F32)
"""(src0: Float32, src1: Float32, *, out=None, force=False) -> Uint16x2"""

V_NOP = Instruction("V_NOP", forced=Machine(m.V_NOP), sched="valu")
"""(*, force=False) -> None"""

V_PK_MUL_F32 = valu.packed_mul(m.V_PK_MUL_F32)
"""(src0: Float32x2, src1: Float32x2, *, out=None, force=False) -> Float32x2"""

# Wave control and async groups
ASYNCMARK = Instruction(
    "ASYNCMARK",
    forced=Machine(m.ASYNCMARK),
    normal=Ods("rocdl.asyncmark"),
    doc="Close the current group of async LDS transfers. This is a compiler marker.",
)
"""(*, force=False) -> None"""

S_BARRIER = Instruction(
    "S_BARRIER",
    forced=Machine(m.S_BARRIER),
    normal=Ods("rocdl.s.barrier"),
    doc="Synchronize the waves of a workgroup without memory fences.",
)
"""(*, force=False) -> None"""

S_NOP = Instruction(
    "S_NOP",
    forced=Machine(m.S_NOP),
    normal=Ods("rocdl.s.nop", names={"simm16": "count"}),
    imms=(Imm("simm16", Int16, values=range(8)),),
    doc="Issue a no-op for ``simm16 + 1`` cycles.",
)
"""(simm16: Int16, *, force=False) -> None"""

S_SETPRIO = Instruction(
    "S_SETPRIO",
    forced=Machine(m.S_SETPRIO),
    normal=Ods("rocdl.s.setprio", names={"simm16": "priority"}),
    imms=(Imm("simm16", Int16, values=range(4)),),
    doc="Set the wave priority. This ends the current machine scheduling region.",
)
"""(simm16: Int16, *, force=False) -> None"""

S_SLEEP = Instruction(
    "S_SLEEP",
    forced=Machine(m.S_SLEEP),
    normal=Ods("rocdl.s.sleep", names={"simm16": "count"}),
    imms=(Imm("simm16", values=range(128)),),
    doc="Suspend this wave for the duration encoded by ``simm16``.",
)
"""(simm16: Int32, *, force=False) -> None"""

S_WAITCNT = Instruction(
    "S_WAITCNT",
    forced=Machine(m.S_WAITCNT, {"simm16": lambda call: _cdna3._encode_s_waitcnt(**call.imms)}),
    normal=Ir("rocdl.s.waitcnt", lambda call: _cdna3.s_waitcnt(**call.imms)),
    imms=(Imm("vmcnt", default=None), Imm("lgkmcnt", default=None), Imm("expcnt", default=None)),
    doc="Wait for at most ``vmcnt`` (0..63) vector memory, ``lgkmcnt`` (0..15) LDS or scalar memory, and "
    "``expcnt`` (0..7) export operations. Omitted counters are unconstrained, so ``S_WAITCNT()`` waits for nothing.",
)
"""(*, vmcnt=None, lgkmcnt=None, expcnt=None, force=False) -> None"""

WAIT_ASYNCMARK = Instruction(
    "WAIT_ASYNCMARK",
    forced=Machine(m.WAIT_ASYNCMARK, {"simm16": "count"}),
    normal=Ir("rocdl.wait.asyncmark", lambda call: _cdna3.wait_asyncmark(**call.imms)),
    imms=(Imm("count", Int16, 0, values=range(1 << 16)),),
    doc="Wait for all but the last ``count`` groups closed by ``ASYNCMARK``.",
)
"""(*, count=0, force=False) -> None"""

# Buffer atomics
BUFFER_ATOMIC_ADD_F32 = mem.buffer_atomic(m.BUFFER_ATOMIC_ADD_F32, "fadd", Float32)
"""(vdata: Float32, srsrc: Ptr.BUFFER, vaddr: Int32, soffset: Int32 = 0,
    *, aux=0, offset=0, out=None, force=False) -> type(vdata) [forced: offset]"""

BUFFER_ATOMIC_ADD_F64 = mem.buffer_atomic(m.BUFFER_ATOMIC_ADD_F64, "fadd", Float64)
"""(vdata: Float64, srsrc: Ptr.BUFFER, vaddr: Int32, soffset: Int32 = 0,
    *, aux=0, offset=0, out=None, force=False) -> type(vdata) [forced: offset]"""

BUFFER_ATOMIC_CMPSWAP = mem.buffer_cmpswap(m.BUFFER_ATOMIC_CMPSWAP, Int32)
"""(src: Int32, cmp: type(src), srsrc: Ptr.BUFFER, vaddr: Int32, soffset: Int32 = 0,
    *, aux=0, offset=0, out=None, force=False) -> type(src) [forced: offset]"""

BUFFER_ATOMIC_CMPSWAP_X2 = mem.buffer_cmpswap(m.BUFFER_ATOMIC_CMPSWAP_X2, Int64)
"""(src: Int64, cmp: type(src), srsrc: Ptr.BUFFER, vaddr: Int32, soffset: Int32 = 0,
    *, aux=0, offset=0, out=None, force=False) -> type(src) [forced: offset]"""

BUFFER_ATOMIC_MAX_F64 = mem.buffer_atomic(m.BUFFER_ATOMIC_MAX_F64, "fmax", Float64)
"""(vdata: Float64, srsrc: Ptr.BUFFER, vaddr: Int32, soffset: Int32 = 0,
    *, aux=0, offset=0, out=None, force=False) -> type(vdata) [forced: offset]"""

BUFFER_ATOMIC_PK_ADD_F16 = mem.buffer_atomic(m.BUFFER_ATOMIC_PK_ADD_F16, "fadd", Float16x2)
"""(vdata: Float16x2, srsrc: Ptr.BUFFER, vaddr: Int32, soffset: Int32 = 0,
    *, aux=0, offset=0, out=None, force=False) -> type(vdata) [forced: offset]"""

BUFFER_ATOMIC_SMAX = mem.buffer_atomic(m.BUFFER_ATOMIC_SMAX, "smax", Int32)
"""(vdata: Int32, srsrc: Ptr.BUFFER, vaddr: Int32, soffset: Int32 = 0,
    *, aux=0, offset=0, out=None, force=False) -> type(vdata) [forced: offset]"""

BUFFER_ATOMIC_SMAX_X2 = mem.buffer_atomic(m.BUFFER_ATOMIC_SMAX_X2, "smax", Int64)
"""(vdata: Int64, srsrc: Ptr.BUFFER, vaddr: Int32, soffset: Int32 = 0,
    *, aux=0, offset=0, out=None, force=False) -> type(vdata) [forced: offset]"""

BUFFER_ATOMIC_UMIN = mem.buffer_atomic(m.BUFFER_ATOMIC_UMIN, "umin", Uint32)
"""(vdata: Uint32, srsrc: Ptr.BUFFER, vaddr: Int32, soffset: Int32 = 0,
    *, aux=0, offset=0, out=None, force=False) -> type(vdata) [forced: offset]"""

BUFFER_ATOMIC_UMIN_X2 = mem.buffer_atomic(m.BUFFER_ATOMIC_UMIN_X2, "umin", Uint64)
"""(vdata: Uint64, srsrc: Ptr.BUFFER, vaddr: Int32, soffset: Int32 = 0,
    *, aux=0, offset=0, out=None, force=False) -> type(vdata) [forced: offset]"""

# Memory
BUFFER_LOAD_DWORD = mem.buffer_load(m.BUFFER_LOAD_DWORD, Int32)
"""(srsrc: Ptr.BUFFER, vaddr: Int32, soffset: Int32 = 0,
    *, dtype=None, aux=0, offset=0, out=None, force=False) -> Int32 [forced: offset]"""

BUFFER_LOAD_DWORDX2 = mem.buffer_load(m.BUFFER_LOAD_DWORDX2, Int32x2)
"""(srsrc: Ptr.BUFFER, vaddr: Int32, soffset: Int32 = 0,
    *, dtype=None, aux=0, offset=0, out=None, force=False) -> Int32x2 [forced: offset]"""

BUFFER_LOAD_DWORDX3 = mem.buffer_load(m.BUFFER_LOAD_DWORDX3, Int32x3)
"""(srsrc: Ptr.BUFFER, vaddr: Int32, soffset: Int32 = 0,
    *, dtype=None, aux=0, offset=0, out=None, force=False) -> Int32x3 [forced: offset]"""

BUFFER_LOAD_DWORDX4 = mem.buffer_load(m.BUFFER_LOAD_DWORDX4, Int32x4)
"""(srsrc: Ptr.BUFFER, vaddr: Int32, soffset: Int32 = 0,
    *, dtype=None, aux=0, offset=0, out=None, force=False) -> Int32x4 [forced: offset]"""

BUFFER_LOAD_UBYTE = mem.buffer_load(m.BUFFER_LOAD_UBYTE, Uint8)
"""(srsrc: Ptr.BUFFER, vaddr: Int32, soffset: Int32 = 0,
    *, dtype=None, aux=0, offset=0, out=None, force=False) -> Uint8 [forced: offset]"""

BUFFER_LOAD_USHORT = mem.buffer_load(m.BUFFER_LOAD_USHORT, Uint16)
"""(srsrc: Ptr.BUFFER, vaddr: Int32, soffset: Int32 = 0,
    *, dtype=None, aux=0, offset=0, out=None, force=False) -> Uint16 [forced: offset]"""

BUFFER_STORE_BYTE = mem.buffer_store(m.BUFFER_STORE_BYTE, Int8)
"""(vdata: Int8, srsrc: Ptr.BUFFER, vaddr: Int32, soffset: Int32 = 0,
    *, aux=0, offset=0, force=False) -> None [forced: offset]"""

BUFFER_STORE_DWORD = mem.buffer_store(m.BUFFER_STORE_DWORD, Int32)
"""(vdata: Int32, srsrc: Ptr.BUFFER, vaddr: Int32, soffset: Int32 = 0,
    *, aux=0, offset=0, force=False) -> None [forced: offset]"""

BUFFER_STORE_DWORDX2 = mem.buffer_store(m.BUFFER_STORE_DWORDX2, Int32x2)
"""(vdata: Int32x2, srsrc: Ptr.BUFFER, vaddr: Int32, soffset: Int32 = 0,
    *, aux=0, offset=0, force=False) -> None [forced: offset]"""

BUFFER_STORE_DWORDX3 = mem.buffer_store(m.BUFFER_STORE_DWORDX3, Int32x3)
"""(vdata: Int32x3, srsrc: Ptr.BUFFER, vaddr: Int32, soffset: Int32 = 0,
    *, aux=0, offset=0, force=False) -> None [forced: offset]"""

BUFFER_STORE_DWORDX4 = mem.buffer_store(m.BUFFER_STORE_DWORDX4, Int32x4)
"""(vdata: Int32x4, srsrc: Ptr.BUFFER, vaddr: Int32, soffset: Int32 = 0,
    *, aux=0, offset=0, force=False) -> None [forced: offset]"""

BUFFER_STORE_SHORT = mem.buffer_store(m.BUFFER_STORE_SHORT, Int16)
"""(vdata: Int16, srsrc: Ptr.BUFFER, vaddr: Int32, soffset: Int32 = 0,
    *, aux=0, offset=0, force=False) -> None [forced: offset]"""

S_BUFFER_LOAD_DWORD = mem.s_buffer_load(m.S_BUFFER_LOAD_DWORD, Int32)
"""(sbase: Ptr.BUFFER, soffset: Int32, *, dtype=None, aux=0, out=None, force=False) -> Int32"""

S_BUFFER_LOAD_DWORDX2 = mem.s_buffer_load(m.S_BUFFER_LOAD_DWORDX2, Int32x2)
"""(sbase: Ptr.BUFFER, soffset: Int32, *, dtype=None, aux=0, out=None, force=False) -> Int32x2"""

S_BUFFER_LOAD_DWORDX4 = mem.s_buffer_load(m.S_BUFFER_LOAD_DWORDX4, Int32x4)
"""(sbase: Ptr.BUFFER, soffset: Int32, *, dtype=None, aux=0, out=None, force=False) -> Int32x4"""

S_BUFFER_LOAD_DWORDX8 = mem.s_buffer_load(m.S_BUFFER_LOAD_DWORDX8, Int32x8)
"""(sbase: Ptr.BUFFER, soffset: Int32, *, dtype=None, aux=0, out=None, force=False) -> Int32x8"""

S_BUFFER_LOAD_DWORDX16 = mem.s_buffer_load(m.S_BUFFER_LOAD_DWORDX16, Int32x16)
"""(sbase: Ptr.BUFFER, soffset: Int32, *, dtype=None, aux=0, out=None, force=False) -> Int32x16"""

GLOBAL_LOAD_UBYTE = mem.global_load(m.GLOBAL_LOAD_UBYTE, Uint8)
"""(addr: Ptr.GLOBAL, *, dtype=None, offset=0, out=None, force=False) -> Uint8 [forced: offset]"""

GLOBAL_STORE_BYTE = mem.global_store(m.GLOBAL_STORE_BYTE, Uint8)
"""(data: Uint8, addr: Ptr.GLOBAL, *, offset=0, force=False) -> None [forced: offset]"""

GLOBAL_LOAD_USHORT = mem.global_load(m.GLOBAL_LOAD_USHORT, Uint16)
"""(addr: Ptr.GLOBAL, *, dtype=None, offset=0, out=None, force=False) -> Uint16 [forced: offset]"""

GLOBAL_STORE_SHORT = mem.global_store(m.GLOBAL_STORE_SHORT, Uint16)
"""(data: Uint16, addr: Ptr.GLOBAL, *, offset=0, force=False) -> None [forced: offset]"""

GLOBAL_LOAD_DWORD = mem.global_load(m.GLOBAL_LOAD_DWORD, Int32)
"""(addr: Ptr.GLOBAL, *, dtype=None, offset=0, out=None, force=False) -> Int32 [forced: offset]"""

GLOBAL_STORE_DWORD = mem.global_store(m.GLOBAL_STORE_DWORD, Int32)
"""(data: Int32, addr: Ptr.GLOBAL, *, offset=0, force=False) -> None [forced: offset]"""

GLOBAL_LOAD_DWORDX2 = mem.global_load(m.GLOBAL_LOAD_DWORDX2, Int32x2)
"""(addr: Ptr.GLOBAL, *, dtype=None, offset=0, out=None, force=False) -> Int32x2 [forced: offset]"""

GLOBAL_STORE_DWORDX2 = mem.global_store(m.GLOBAL_STORE_DWORDX2, Int32x2)
"""(data: Int32x2, addr: Ptr.GLOBAL, *, offset=0, force=False) -> None [forced: offset]"""

GLOBAL_LOAD_DWORDX3 = mem.global_load(m.GLOBAL_LOAD_DWORDX3, Int32x3)
"""(addr: Ptr.GLOBAL, *, dtype=None, offset=0, out=None, force=False) -> Int32x3 [forced: offset]"""

GLOBAL_STORE_DWORDX3 = mem.global_store(m.GLOBAL_STORE_DWORDX3, Int32x3)
"""(data: Int32x3, addr: Ptr.GLOBAL, *, offset=0, force=False) -> None [forced: offset]"""

GLOBAL_LOAD_DWORDX4 = mem.global_load(m.GLOBAL_LOAD_DWORDX4, Int32x4)
"""(addr: Ptr.GLOBAL, *, dtype=None, offset=0, out=None, force=False) -> Int32x4 [forced: offset]"""

GLOBAL_STORE_DWORDX4 = mem.global_store(m.GLOBAL_STORE_DWORDX4, Int32x4)
"""(data: Int32x4, addr: Ptr.GLOBAL, *, offset=0, force=False) -> None [forced: offset]"""

# Async LDS transfers
BUFFER_LOAD_DWORD_LDS = mem.lds_dma(m.BUFFER_LOAD_DWORD_LDS)
"""(srsrc: Ptr.BUFFER, lds_ptr: Ptr.LDS, vaddr: Int32, soffset: Int32 = 0, *, offset=0, aux=0, force=False) -> None"""

BUFFER_LOAD_UBYTE_LDS = mem.lds_dma(m.BUFFER_LOAD_UBYTE_LDS)
"""(srsrc: Ptr.BUFFER, lds_ptr: Ptr.LDS, vaddr: Int32, soffset: Int32 = 0, *, offset=0, aux=0, force=False) -> None"""

BUFFER_LOAD_USHORT_LDS = mem.lds_dma(m.BUFFER_LOAD_USHORT_LDS)
"""(srsrc: Ptr.BUFFER, lds_ptr: Ptr.LDS, vaddr: Int32, soffset: Int32 = 0, *, offset=0, aux=0, force=False) -> None"""

GLOBAL_LOAD_LDS_DWORD = mem.lds_dma(m.GLOBAL_LOAD_LDS_DWORD)
"""(addr: Ptr.GLOBAL, lds_ptr: Ptr.LDS, *, offset=0, aux=0, force=False) -> None"""

GLOBAL_LOAD_LDS_UBYTE = mem.lds_dma(m.GLOBAL_LOAD_LDS_UBYTE)
"""(addr: Ptr.GLOBAL, lds_ptr: Ptr.LDS, *, offset=0, aux=0, force=False) -> None"""

GLOBAL_LOAD_LDS_USHORT = mem.lds_dma(m.GLOBAL_LOAD_LDS_USHORT)
"""(addr: Ptr.GLOBAL, lds_ptr: Ptr.LDS, *, offset=0, aux=0, force=False) -> None"""

# LDS cross-lane operations
DS_BPERMUTE_B32 = Instruction(
    "DS_BPERMUTE_B32",
    forced=Machine(m.DS_BPERMUTE_B32, {"offset": 0}),
    normal=Ods("rocdl.ds_bpermute", names={"addr": "index", "data0": "src"}),
    legacy_names=("addr", "src"),
    args=(Arg("addr", Int32), Arg("data0", Int32)),
    result="=data0",
    doc="Each lane reads ``data0`` of lane ``addr / 4`` (modulo the wave size).",
    sched="all_ds",
)
"""(addr: Int32, data0: Int32, *, out=None, force=False) -> type(data0)"""

DS_PERMUTE_B32 = Instruction(
    "DS_PERMUTE_B32",
    forced=Machine(m.DS_PERMUTE_B32, {"offset": 0}),
    normal=Ir(
        "llvm.amdgcn.ds.permute",
        lambda call: llvm.call_intrinsic(
            call.result_type, "llvm.amdgcn.ds.permute", [call.operand("addr"), call.operand("data0")], [], []
        ),
    ),
    legacy_names=("addr", "src"),
    args=(Arg("addr", Int32), Arg("data0", Int32)),
    result="=data0",
    doc="Each lane sends its ``data0`` to lane ``addr / 4`` (modulo the wave size). Lanes with no sender read 0.",
    sched="all_ds",
)
"""(addr: Int32, data0: Int32, *, out=None, force=False) -> type(data0)"""

DS_SWIZZLE_B32 = Instruction(
    "DS_SWIZZLE_B32",
    forced=Machine(m.DS_SWIZZLE_B32, {"gds": 0}),
    normal=Ods("rocdl.ds_swizzle", names={"addr": "src"}, operands=("offset",)),
    legacy_names=("src",),
    args=(Arg("addr", Int32),),
    imms=(Imm("offset", Int32, values=range(0x10000)),),
    result="=addr",
    doc="Swizzle ``addr`` across lanes by the 16-bit ``offset`` pattern: with bit 15 set, a quad permute "
    "(``offset[7:0]``); otherwise and / or / xor lane masks within 32 lanes (``offset[4:0]``, ``[9:5]``, ``[14:10]``).",
    sched="all_ds",
)
"""(addr: Int32, offset: Int32, *, out=None, force=False) -> type(addr)"""

# LDS reads and writes
DS_READ_B32 = mem.ds_read(m.DS_READ_B32, Int32)
"""(addr: Ptr.LDS, *, dtype=None, offset=0, out=None, force=False) -> Int32 [forced: offset]"""

DS_READ_B64 = mem.ds_read(m.DS_READ_B64, Int32x2)
"""(addr: Ptr.LDS, *, dtype=None, offset=0, out=None, force=False) -> Int32x2 [forced: offset]"""

DS_READ_B96 = mem.ds_read(m.DS_READ_B96, Int32x3)
"""(addr: Ptr.LDS, *, dtype=None, offset=0, out=None, force=False) -> Int32x3 [forced: offset]"""

DS_READ_B128 = mem.ds_read(m.DS_READ_B128, Int32x4)
"""(addr: Ptr.LDS, *, dtype=None, offset=0, out=None, force=False) -> Int32x4 [forced: offset]"""

DS_READ_I8 = mem.ds_read(m.DS_READ_I8, Int8, Int32)
"""(addr: Ptr.LDS, *, offset=0, out=None, force=False) -> Int32 [forced: offset]"""

DS_READ_I16 = mem.ds_read(m.DS_READ_I16, Int16, Int32)
"""(addr: Ptr.LDS, *, offset=0, out=None, force=False) -> Int32 [forced: offset]"""

DS_READ_U8 = mem.ds_read(m.DS_READ_U8, Uint8, Uint32)
"""(addr: Ptr.LDS, *, offset=0, out=None, force=False) -> Uint32 [forced: offset]"""

DS_READ_U16 = mem.ds_read(m.DS_READ_U16, Uint16, Uint32)
"""(addr: Ptr.LDS, *, offset=0, out=None, force=False) -> Uint32 [forced: offset]"""

DS_WRITE_B8 = mem.ds_write(m.DS_WRITE_B8, Int8)
"""(data0: Int8, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_WRITE_B16 = mem.ds_write(m.DS_WRITE_B16, Int16)
"""(data0: Int16, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_WRITE_B32 = mem.ds_write(m.DS_WRITE_B32, Int32)
"""(data0: Int32, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_WRITE_B64 = mem.ds_write(m.DS_WRITE_B64, Int32x2)
"""(data0: Int32x2, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_WRITE_B96 = mem.ds_write(m.DS_WRITE_B96, Int32x3)
"""(data0: Int32x3, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_WRITE_B128 = mem.ds_write(m.DS_WRITE_B128, Int32x4)
"""(data0: Int32x4, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

# LDS atomics
_B = llvm.AtomicBinOp
DS_ADD_U32 = mem.ds_atomic(m.DS_ADD_U32, _B.add, Uint32)
"""(data0: Uint32, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_ADD_RTN_U32 = mem.ds_atomic(m.DS_ADD_RTN_U32, _B.add, Uint32)
"""(data0: Uint32, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_SUB_U32 = mem.ds_atomic(m.DS_SUB_U32, _B.sub, Uint32)
"""(data0: Uint32, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_SUB_RTN_U32 = mem.ds_atomic(m.DS_SUB_RTN_U32, _B.sub, Uint32)
"""(data0: Uint32, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_INC_U32 = mem.ds_atomic(m.DS_INC_U32, _B.uinc_wrap, Uint32)
"""(data0: Uint32, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_INC_RTN_U32 = mem.ds_atomic(m.DS_INC_RTN_U32, _B.uinc_wrap, Uint32)
"""(data0: Uint32, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_DEC_U32 = mem.ds_atomic(m.DS_DEC_U32, _B.udec_wrap, Uint32)
"""(data0: Uint32, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_DEC_RTN_U32 = mem.ds_atomic(m.DS_DEC_RTN_U32, _B.udec_wrap, Uint32)
"""(data0: Uint32, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_MIN_I32 = mem.ds_atomic(m.DS_MIN_I32, _B.min, Int32)
"""(data0: Int32, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_MIN_RTN_I32 = mem.ds_atomic(m.DS_MIN_RTN_I32, _B.min, Int32)
"""(data0: Int32, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_MAX_I32 = mem.ds_atomic(m.DS_MAX_I32, _B.max, Int32)
"""(data0: Int32, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_MAX_RTN_I32 = mem.ds_atomic(m.DS_MAX_RTN_I32, _B.max, Int32)
"""(data0: Int32, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_MIN_U32 = mem.ds_atomic(m.DS_MIN_U32, _B.umin, Uint32)
"""(data0: Uint32, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_MIN_RTN_U32 = mem.ds_atomic(m.DS_MIN_RTN_U32, _B.umin, Uint32)
"""(data0: Uint32, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_MAX_U32 = mem.ds_atomic(m.DS_MAX_U32, _B.umax, Uint32)
"""(data0: Uint32, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_MAX_RTN_U32 = mem.ds_atomic(m.DS_MAX_RTN_U32, _B.umax, Uint32)
"""(data0: Uint32, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_AND_B32 = mem.ds_atomic(m.DS_AND_B32, _B._and, Int32)
"""(data0: Int32, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_AND_RTN_B32 = mem.ds_atomic(m.DS_AND_RTN_B32, _B._and, Int32)
"""(data0: Int32, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_OR_B32 = mem.ds_atomic(m.DS_OR_B32, _B._or, Int32)
"""(data0: Int32, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_OR_RTN_B32 = mem.ds_atomic(m.DS_OR_RTN_B32, _B._or, Int32)
"""(data0: Int32, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_XOR_B32 = mem.ds_atomic(m.DS_XOR_B32, _B._xor, Int32)
"""(data0: Int32, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_XOR_RTN_B32 = mem.ds_atomic(m.DS_XOR_RTN_B32, _B._xor, Int32)
"""(data0: Int32, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_ADD_F32 = mem.ds_atomic(m.DS_ADD_F32, _B.fadd, Float32)
"""(data0: Float32, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_ADD_RTN_F32 = mem.ds_atomic(m.DS_ADD_RTN_F32, _B.fadd, Float32)
"""(data0: Float32, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_MIN_F32 = mem.ds_atomic(m.DS_MIN_F32, _B.fmin, Float32)
"""(data0: Float32, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_MIN_RTN_F32 = mem.ds_atomic(m.DS_MIN_RTN_F32, _B.fmin, Float32)
"""(data0: Float32, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_MAX_F32 = mem.ds_atomic(m.DS_MAX_F32, _B.fmax, Float32)
"""(data0: Float32, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_MAX_RTN_F32 = mem.ds_atomic(m.DS_MAX_RTN_F32, _B.fmax, Float32)
"""(data0: Float32, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_ADD_U64 = mem.ds_atomic(m.DS_ADD_U64, _B.add, Uint64)
"""(data0: Uint64, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_ADD_RTN_U64 = mem.ds_atomic(m.DS_ADD_RTN_U64, _B.add, Uint64)
"""(data0: Uint64, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_SUB_U64 = mem.ds_atomic(m.DS_SUB_U64, _B.sub, Uint64)
"""(data0: Uint64, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_SUB_RTN_U64 = mem.ds_atomic(m.DS_SUB_RTN_U64, _B.sub, Uint64)
"""(data0: Uint64, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_INC_U64 = mem.ds_atomic(m.DS_INC_U64, _B.uinc_wrap, Uint64)
"""(data0: Uint64, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_INC_RTN_U64 = mem.ds_atomic(m.DS_INC_RTN_U64, _B.uinc_wrap, Uint64)
"""(data0: Uint64, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_DEC_U64 = mem.ds_atomic(m.DS_DEC_U64, _B.udec_wrap, Uint64)
"""(data0: Uint64, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_DEC_RTN_U64 = mem.ds_atomic(m.DS_DEC_RTN_U64, _B.udec_wrap, Uint64)
"""(data0: Uint64, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_MIN_I64 = mem.ds_atomic(m.DS_MIN_I64, _B.min, Int64)
"""(data0: Int64, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_MIN_RTN_I64 = mem.ds_atomic(m.DS_MIN_RTN_I64, _B.min, Int64)
"""(data0: Int64, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_MAX_I64 = mem.ds_atomic(m.DS_MAX_I64, _B.max, Int64)
"""(data0: Int64, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_MAX_RTN_I64 = mem.ds_atomic(m.DS_MAX_RTN_I64, _B.max, Int64)
"""(data0: Int64, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_MIN_U64 = mem.ds_atomic(m.DS_MIN_U64, _B.umin, Uint64)
"""(data0: Uint64, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_MIN_RTN_U64 = mem.ds_atomic(m.DS_MIN_RTN_U64, _B.umin, Uint64)
"""(data0: Uint64, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_MAX_U64 = mem.ds_atomic(m.DS_MAX_U64, _B.umax, Uint64)
"""(data0: Uint64, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_MAX_RTN_U64 = mem.ds_atomic(m.DS_MAX_RTN_U64, _B.umax, Uint64)
"""(data0: Uint64, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_AND_B64 = mem.ds_atomic(m.DS_AND_B64, _B._and, Int64)
"""(data0: Int64, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_AND_RTN_B64 = mem.ds_atomic(m.DS_AND_RTN_B64, _B._and, Int64)
"""(data0: Int64, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_OR_B64 = mem.ds_atomic(m.DS_OR_B64, _B._or, Int64)
"""(data0: Int64, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_OR_RTN_B64 = mem.ds_atomic(m.DS_OR_RTN_B64, _B._or, Int64)
"""(data0: Int64, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_XOR_B64 = mem.ds_atomic(m.DS_XOR_B64, _B._xor, Int64)
"""(data0: Int64, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_XOR_RTN_B64 = mem.ds_atomic(m.DS_XOR_RTN_B64, _B._xor, Int64)
"""(data0: Int64, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_ADD_F64 = mem.ds_atomic(m.DS_ADD_F64, _B.fadd, Float64)
"""(data0: Float64, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_ADD_RTN_F64 = mem.ds_atomic(m.DS_ADD_RTN_F64, _B.fadd, Float64)
"""(data0: Float64, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_MIN_F64 = mem.ds_atomic(m.DS_MIN_F64, _B.fmin, Float64)
"""(data0: Float64, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_MIN_RTN_F64 = mem.ds_atomic(m.DS_MIN_RTN_F64, _B.fmin, Float64)
"""(data0: Float64, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_MAX_F64 = mem.ds_atomic(m.DS_MAX_F64, _B.fmax, Float64)
"""(data0: Float64, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_MAX_RTN_F64 = mem.ds_atomic(m.DS_MAX_RTN_F64, _B.fmax, Float64)
"""(data0: Float64, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_PK_ADD_F16 = mem.ds_atomic(m.DS_PK_ADD_F16, _B.fadd, Float16x2)
"""(data0: Float16x2, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_PK_ADD_RTN_F16 = mem.ds_atomic(m.DS_PK_ADD_RTN_F16, _B.fadd, Float16x2)
"""(data0: Float16x2, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_PK_ADD_BF16 = mem.ds_atomic(m.DS_PK_ADD_BF16, _B.fadd, BFloat16x2)
"""(data0: BFloat16x2, addr: Ptr.LDS, *, offset=0, force=False) -> None [forced: offset]"""

DS_PK_ADD_RTN_BF16 = mem.ds_atomic(m.DS_PK_ADD_RTN_BF16, _B.fadd, BFloat16x2)
"""(data0: BFloat16x2, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_WRXCHG_RTN_B32 = mem.ds_atomic(m.DS_WRXCHG_RTN_B32, _B.xchg, Int32)
"""(data0: Int32, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_WRXCHG_RTN_B64 = mem.ds_atomic(m.DS_WRXCHG_RTN_B64, _B.xchg, Int64)
"""(data0: Int64, addr: Ptr.LDS, *, offset=0, out=None, force=False) -> type(data0) [forced: offset]"""

DS_CMPST_RTN_B32 = mem.ds_cmpst(m.DS_CMPST_RTN_B32, Int32)
"""(data1: Int32, data0: type(data1), addr: Ptr.LDS,
    *, offset=0, out=None, force=False) -> type(data1) [forced: offset]"""

DS_CMPST_RTN_B64 = mem.ds_cmpst(m.DS_CMPST_RTN_B64, Int64)
"""(data1: Int64, data0: type(data1), addr: Ptr.LDS,
    *, offset=0, out=None, force=False) -> type(data1) [forced: offset]"""

# Matrix operations
V_MFMA_F32_4X4X1_16B_F32 = matrix.mfma(m.V_MFMA_F32_4X4X1_16B_F32, "rocdl.mfma.f32.4x4x1f32", Float32, Float32x4)
"""(src0: Float32, src1: Float32, src2: Float32x4, *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x4"""

V_MFMA_F32_4X4X4_16B_BF16 = matrix.mfma(
    m.V_MFMA_F32_4X4X4_16B_BF16, "rocdl.mfma.f32.4x4x4bf16.1k", BFloat16x4, Float32x4, packed=Int16x4
)
"""(src0: BFloat16x4, src1: BFloat16x4, src2: Float32x4,
    *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x4"""

V_MFMA_F32_4X4X4_16B_F16 = matrix.mfma(m.V_MFMA_F32_4X4X4_16B_F16, "rocdl.mfma.f32.4x4x4f16", Float16x4, Float32x4)
"""(src0: Float16x4, src1: Float16x4, src2: Float32x4, *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x4"""

V_MFMA_F32_16X16X1_4B_F32 = matrix.mfma(m.V_MFMA_F32_16X16X1_4B_F32, "rocdl.mfma.f32.16x16x1f32", Float32, Float32x16)
"""(src0: Float32, src1: Float32, src2: Float32x16, *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x16"""

V_MFMA_F32_16X16X4_4B_BF16 = matrix.mfma(
    m.V_MFMA_F32_16X16X4_4B_BF16, "rocdl.mfma.f32.16x16x4bf16.1k", BFloat16x4, Float32x16, packed=Int16x4
)
"""(src0: BFloat16x4, src1: BFloat16x4, src2: Float32x16,
    *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x16"""

V_MFMA_F32_16X16X4_4B_F16 = matrix.mfma(m.V_MFMA_F32_16X16X4_4B_F16, "rocdl.mfma.f32.16x16x4f16", Float16x4, Float32x16)
"""(src0: Float16x4, src1: Float16x4, src2: Float32x16,
    *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x16"""

V_MFMA_F32_16X16X4_F32 = matrix.mfma(
    m.V_MFMA_F32_16X16X4_F32, "rocdl.mfma.f32.16x16x4f32", Float32, Float32x4, atom=True
)
"""(src0: Float32, src1: Float32, src2: Float32x4, *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x4"""

V_MFMA_F32_16X16X8_XF32 = matrix.mfma(m.V_MFMA_F32_16X16X8_XF32, "rocdl.mfma.f32.16x16x8.xf32", Float32x2, Float32x4)
"""(src0: Float32x2, src1: Float32x2, src2: Float32x4, *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x4"""

V_MFMA_F32_16X16X16_BF16 = matrix.mfma(
    m.V_MFMA_F32_16X16X16_BF16, "rocdl.mfma.f32.16x16x16bf16.1k", BFloat16x4, Float32x4, packed=Int16x4, atom=True
)
"""(src0: BFloat16x4, src1: BFloat16x4, src2: Float32x4,
    *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x4"""

V_MFMA_F32_16X16X16_F16 = matrix.mfma(
    m.V_MFMA_F32_16X16X16_F16, "rocdl.mfma.f32.16x16x16f16", Float16x4, Float32x4, atom=True
)
"""(src0: Float16x4, src1: Float16x4, src2: Float32x4, *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x4"""

V_MFMA_F32_32X32X1_2B_F32 = matrix.mfma(m.V_MFMA_F32_32X32X1_2B_F32, "rocdl.mfma.f32.32x32x1f32", Float32, Float32x32)
"""(src0: Float32, src1: Float32, src2: Float32x32, *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x32"""

V_MFMA_F32_32X32X2_F32 = matrix.mfma(
    m.V_MFMA_F32_32X32X2_F32, "rocdl.mfma.f32.32x32x2f32", Float32, Float32x16, atom=True
)
"""(src0: Float32, src1: Float32, src2: Float32x16, *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x16"""

V_MFMA_F32_32X32X4_2B_BF16 = matrix.mfma(
    m.V_MFMA_F32_32X32X4_2B_BF16, "rocdl.mfma.f32.32x32x4bf16.1k", BFloat16x4, Float32x32, packed=Int16x4
)
"""(src0: BFloat16x4, src1: BFloat16x4, src2: Float32x32,
    *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x32"""

V_MFMA_F32_32X32X4_2B_F16 = matrix.mfma(m.V_MFMA_F32_32X32X4_2B_F16, "rocdl.mfma.f32.32x32x4f16", Float16x4, Float32x32)
"""(src0: Float16x4, src1: Float16x4, src2: Float32x32,
    *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x32"""

V_MFMA_F32_32X32X4_XF32 = matrix.mfma(m.V_MFMA_F32_32X32X4_XF32, "rocdl.mfma.f32.32x32x4.xf32", Float32x2, Float32x16)
"""(src0: Float32x2, src1: Float32x2, src2: Float32x16,
    *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x16"""

V_MFMA_F32_32X32X8_BF16 = matrix.mfma(
    m.V_MFMA_F32_32X32X8_BF16, "rocdl.mfma.f32.32x32x8bf16.1k", BFloat16x4, Float32x16, packed=Int16x4, atom=True
)
"""(src0: BFloat16x4, src1: BFloat16x4, src2: Float32x16,
    *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x16"""

V_MFMA_F32_32X32X8_F16 = matrix.mfma(
    m.V_MFMA_F32_32X32X8_F16, "rocdl.mfma.f32.32x32x8f16", Float16x4, Float32x16, atom=True
)
"""(src0: Float16x4, src1: Float16x4, src2: Float32x16,
    *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x16"""

V_MFMA_F64_4X4X4_4B_F64 = matrix.mfma(m.V_MFMA_F64_4X4X4_4B_F64, "rocdl.mfma.f64.4x4x4f64", Float64, Float64)
"""(src0: Float64, src1: Float64, src2: Float64, *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float64"""

V_MFMA_F64_16X16X4_F64 = matrix.mfma(m.V_MFMA_F64_16X16X4_F64, "rocdl.mfma.f64.16x16x4f64", Float64, Float64x4)
"""(src0: Float64, src1: Float64, src2: Float64x4, *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float64x4"""

V_MFMA_I32_4X4X4_16B_I8 = matrix.mfma(
    m.V_MFMA_I32_4X4X4_16B_I8, "rocdl.mfma.i32.4x4x4i8", Int8x4, Int32x4, packed=Int32
)
"""(src0: Int8x4, src1: Int8x4, src2: Int32x4, *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Int32x4"""

V_MFMA_I32_16X16X4_4B_I8 = matrix.mfma(
    m.V_MFMA_I32_16X16X4_4B_I8, "rocdl.mfma.i32.16x16x4i8", Int8x4, Int32x16, packed=Int32
)
"""(src0: Int8x4, src1: Int8x4, src2: Int32x16, *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Int32x16"""

V_MFMA_I32_16X16X32_I8 = matrix.mfma(
    m.V_MFMA_I32_16X16X32_I8, "rocdl.mfma.i32.16x16x32.i8", Int8x8, Int32x4, packed=Int64, atom=True
)
"""(src0: Int8x8, src1: Int8x8, src2: Int32x4, *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Int32x4"""

V_MFMA_I32_32X32X4_2B_I8 = matrix.mfma(
    m.V_MFMA_I32_32X32X4_2B_I8, "rocdl.mfma.i32.32x32x4i8", Int8x4, Int32x32, packed=Int32
)
"""(src0: Int8x4, src1: Int8x4, src2: Int32x32, *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Int32x32"""

V_MFMA_I32_32X32X16_I8 = matrix.mfma(
    m.V_MFMA_I32_32X32X16_I8, "rocdl.mfma.i32.32x32x16.i8", Int8x8, Int32x16, packed=Int64, atom=True
)
"""(src0: Int8x8, src1: Int8x8, src2: Int32x16, *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Int32x16"""

# Sparse matrix operations
V_SMFMAC_F32_16X16X32_BF16 = matrix.smfmac(m.V_SMFMAC_F32_16X16X32_BF16, BFloat16)
"""(src0: BFloat16x4, src1: BFloat16x8, src2: Int32, vdst: Float32x4,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x4"""

V_SMFMAC_F32_16X16X32_F16 = matrix.smfmac(m.V_SMFMAC_F32_16X16X32_F16, Float16)
"""(src0: Float16x4, src1: Float16x8, src2: Int32, vdst: Float32x4,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x4"""

V_SMFMAC_F32_16X16X64_BF8_BF8 = matrix.smfmac(m.V_SMFMAC_F32_16X16X64_BF8_BF8, Float8E5M2FNUZ)
"""(src0: Float8E5M2FNUZx8, src1: Float8E5M2FNUZx16, src2: Int32, vdst: Float32x4,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x4"""

V_SMFMAC_F32_16X16X64_BF8_FP8 = matrix.smfmac(m.V_SMFMAC_F32_16X16X64_BF8_FP8, Float8E5M2FNUZ, Float8E4M3FNUZ)
"""(src0: Float8E5M2FNUZx8, src1: Float8E4M3FNUZx16, src2: Int32, vdst: Float32x4,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x4"""

V_SMFMAC_F32_16X16X64_FP8_BF8 = matrix.smfmac(m.V_SMFMAC_F32_16X16X64_FP8_BF8, Float8E4M3FNUZ, Float8E5M2FNUZ)
"""(src0: Float8E4M3FNUZx8, src1: Float8E5M2FNUZx16, src2: Int32, vdst: Float32x4,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x4"""

V_SMFMAC_F32_16X16X64_FP8_FP8 = matrix.smfmac(m.V_SMFMAC_F32_16X16X64_FP8_FP8, Float8E4M3FNUZ)
"""(src0: Float8E4M3FNUZx8, src1: Float8E4M3FNUZx16, src2: Int32, vdst: Float32x4,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x4"""

V_SMFMAC_F32_32X32X16_BF16 = matrix.smfmac(m.V_SMFMAC_F32_32X32X16_BF16, BFloat16)
"""(src0: BFloat16x4, src1: BFloat16x8, src2: Int32, vdst: Float32x16,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x16"""

V_SMFMAC_F32_32X32X16_F16 = matrix.smfmac(m.V_SMFMAC_F32_32X32X16_F16, Float16)
"""(src0: Float16x4, src1: Float16x8, src2: Int32, vdst: Float32x16,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x16"""

V_SMFMAC_F32_32X32X32_BF8_BF8 = matrix.smfmac(m.V_SMFMAC_F32_32X32X32_BF8_BF8, Float8E5M2FNUZ)
"""(src0: Float8E5M2FNUZx8, src1: Float8E5M2FNUZx16, src2: Int32, vdst: Float32x16,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x16"""

V_SMFMAC_F32_32X32X32_BF8_FP8 = matrix.smfmac(m.V_SMFMAC_F32_32X32X32_BF8_FP8, Float8E5M2FNUZ, Float8E4M3FNUZ)
"""(src0: Float8E5M2FNUZx8, src1: Float8E4M3FNUZx16, src2: Int32, vdst: Float32x16,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x16"""

V_SMFMAC_F32_32X32X32_FP8_BF8 = matrix.smfmac(m.V_SMFMAC_F32_32X32X32_FP8_BF8, Float8E4M3FNUZ, Float8E5M2FNUZ)
"""(src0: Float8E4M3FNUZx8, src1: Float8E5M2FNUZx16, src2: Int32, vdst: Float32x16,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x16"""

V_SMFMAC_F32_32X32X32_FP8_FP8 = matrix.smfmac(m.V_SMFMAC_F32_32X32X32_FP8_FP8, Float8E4M3FNUZ)
"""(src0: Float8E4M3FNUZx8, src1: Float8E4M3FNUZx16, src2: Int32, vdst: Float32x16,
    *, cbsz=0, abid=0, out=None, force=False) -> Float32x16"""

V_SMFMAC_I32_16X16X64_I8 = matrix.smfmac(m.V_SMFMAC_I32_16X16X64_I8, Int8)
"""(src0: Int8x8, src1: Int8x16, src2: Int32, vdst: Int32x4, *, cbsz=0, abid=0, out=None, force=False) -> Int32x4"""

V_SMFMAC_I32_32X32X32_I8 = matrix.smfmac(m.V_SMFMAC_I32_32X32X32_I8, Int8)
"""(src0: Int8x8, src1: Int8x16, src2: Int32, vdst: Int32x16, *, cbsz=0, abid=0, out=None, force=False) -> Int32x16"""

# FP8 and BF8 matrix operations (FNUZ)
V_MFMA_F32_16X16X32_BF8_BF8 = matrix.mfma(
    m.V_MFMA_F32_16X16X32_BF8_BF8,
    "rocdl.mfma.f32.16x16x32.bf8.bf8",
    Float8E5M2FNUZx8,
    Float32x4,
    packed=Int64,
    atom=True,
)
"""(src0: Float8E5M2FNUZx8, src1: Float8E5M2FNUZx8, src2: Float32x4,
    *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x4"""

V_MFMA_F32_16X16X32_BF8_FP8 = matrix.mfma(
    m.V_MFMA_F32_16X16X32_BF8_FP8,
    "rocdl.mfma.f32.16x16x32.bf8.fp8",
    Float8E5M2FNUZx8,
    Float32x4,
    b=Float8E4M3FNUZx8,
    packed=Int64,
    atom=True,
)
"""(src0: Float8E5M2FNUZx8, src1: Float8E4M3FNUZx8, src2: Float32x4,
    *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x4"""

V_MFMA_F32_16X16X32_FP8_BF8 = matrix.mfma(
    m.V_MFMA_F32_16X16X32_FP8_BF8,
    "rocdl.mfma.f32.16x16x32.fp8.bf8",
    Float8E4M3FNUZx8,
    Float32x4,
    b=Float8E5M2FNUZx8,
    packed=Int64,
    atom=True,
)
"""(src0: Float8E4M3FNUZx8, src1: Float8E5M2FNUZx8, src2: Float32x4,
    *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x4"""

V_MFMA_F32_16X16X32_FP8_FP8 = matrix.mfma(
    m.V_MFMA_F32_16X16X32_FP8_FP8,
    "rocdl.mfma.f32.16x16x32.fp8.fp8",
    Float8E4M3FNUZx8,
    Float32x4,
    packed=Int64,
    atom=True,
)
"""(src0: Float8E4M3FNUZx8, src1: Float8E4M3FNUZx8, src2: Float32x4,
    *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x4"""

V_MFMA_F32_32X32X16_BF8_BF8 = matrix.mfma(
    m.V_MFMA_F32_32X32X16_BF8_BF8,
    "rocdl.mfma.f32.32x32x16.bf8.bf8",
    Float8E5M2FNUZx8,
    Float32x16,
    packed=Int64,
    atom=True,
)
"""(src0: Float8E5M2FNUZx8, src1: Float8E5M2FNUZx8, src2: Float32x16,
    *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x16"""

V_MFMA_F32_32X32X16_BF8_FP8 = matrix.mfma(
    m.V_MFMA_F32_32X32X16_BF8_FP8,
    "rocdl.mfma.f32.32x32x16.bf8.fp8",
    Float8E5M2FNUZx8,
    Float32x16,
    b=Float8E4M3FNUZx8,
    packed=Int64,
    atom=True,
)
"""(src0: Float8E5M2FNUZx8, src1: Float8E4M3FNUZx8, src2: Float32x16,
    *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x16"""

V_MFMA_F32_32X32X16_FP8_BF8 = matrix.mfma(
    m.V_MFMA_F32_32X32X16_FP8_BF8,
    "rocdl.mfma.f32.32x32x16.fp8.bf8",
    Float8E4M3FNUZx8,
    Float32x16,
    b=Float8E5M2FNUZx8,
    packed=Int64,
    atom=True,
)
"""(src0: Float8E4M3FNUZx8, src1: Float8E5M2FNUZx8, src2: Float32x16,
    *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x16"""

V_MFMA_F32_32X32X16_FP8_FP8 = matrix.mfma(
    m.V_MFMA_F32_32X32X16_FP8_FP8,
    "rocdl.mfma.f32.32x32x16.fp8.fp8",
    Float8E4M3FNUZx8,
    Float32x16,
    packed=Int64,
    atom=True,
)
"""(src0: Float8E4M3FNUZx8, src1: Float8E4M3FNUZx8, src2: Float32x16,
    *, cbsz=0, abid=0, blgp=0, out=None, force=False) -> Float32x16"""

# Lane exchange
V_PERM_B32 = Instruction(
    "V_PERM_B32",
    forced=Machine(m.V_PERM_B32),
    sched="valu",
    normal=Ir(
        "llvm.amdgcn.perm",
        lambda call: llvm.call_intrinsic(
            call.result_type,
            "llvm.amdgcn.perm",
            [call.operand("src0"), call.operand("src1"), call.operand("src2")],
            [],
            [],
        ),
    ),
    legacy_names=("src0", "src1", "sel"),
    args=(Arg("src0", Int32), Arg("src1", Int32), Arg("src2", Int32)),
    result=Int32,
    doc="Byte ``k`` of the result is byte ``src2[k]`` (0-7) of the 8 bytes ``{src0, src1}`` (``src0`` the "
    "high word). Selector values 8 and above give constants or sign fills.",
)
"""(src0: Int32, src1: Int32, src2: Int32, *, out=None, force=False) -> Int32"""

V_READFIRSTLANE_B32 = Instruction(
    "V_READFIRSTLANE_B32",
    forced=Machine(m.V_READFIRSTLANE_B32),
    sched="valu",
    normal=Ods("rocdl.readfirstlane", names={"src0": "src"}),
    legacy_names=("src",),
    args=(Arg("src0", Int32),),
    result="=src0",
    doc="``src0`` of the first active lane, as a wave-uniform value.",
)
"""(src0: Int32, *, out=None, force=False) -> type(src0)"""

V_READLANE_B32 = Instruction(
    "V_READLANE_B32",
    forced=Machine(m.V_READLANE_B32),
    sched="valu",
    normal=Ods("rocdl.readlane"),
    legacy_names=("src", "lane"),
    args=(Arg("src0", Int32), Arg("src1", Int32)),
    result="=src0",
    doc="``src0`` of lane ``src1`` (wave-uniform), as a wave-uniform value.",
)
"""(src0: Int32, src1: Int32, *, out=None, force=False) -> type(src0)"""

V_MBCNT_LO_U32_B32 = Instruction(
    "V_MBCNT_LO_U32_B32",
    forced=Machine(m.V_MBCNT_LO_U32_B32),
    sched="valu",
    normal=Ods("rocdl.mbcnt.lo", names={"src0": "in0", "src1": "in1"}),
    legacy_names=("mask", "base"),
    args=(Arg("src0", Uint32), Arg("src1", Uint32)),
    result=Uint32,
    doc="``src1`` + the set bits of ``src0`` below this lane among lanes 0-31.",
)
"""(src0: Uint32, src1: Uint32, *, out=None, force=False) -> Uint32"""

V_MBCNT_HI_U32_B32 = Instruction(
    "V_MBCNT_HI_U32_B32",
    forced=Machine(m.V_MBCNT_HI_U32_B32),
    sched="valu",
    normal=Ods("rocdl.mbcnt.hi", names={"src0": "in0", "src1": "in1"}),
    legacy_names=("mask", "base"),
    args=(Arg("src0", Uint32), Arg("src1", Uint32)),
    result=Uint32,
    doc="``src1`` + the set bits of ``src0`` below this lane among lanes 32-63. "
    "``V_MBCNT_HI_U32_B32(-1, V_MBCNT_LO_U32_B32(-1, 0))`` is the lane id.",
)
"""(src0: Uint32, src1: Uint32, *, out=None, force=False) -> Uint32"""

# Median
V_MED3_F32 = valu.med3(m.V_MED3_F32, Float32)
"""(src0: Float32, src1: Float32, src2: Float32, *, out=None, force=False) -> type(src0)"""

V_MED3_F16 = valu.med3(m.V_MED3_F16, Float16)
"""(src0: Float16, src1: Float16, src2: Float16, *, out=None, force=False) -> type(src0)"""

# Packed dot products
V_DOT2_F32_F16 = valu.dot(
    m.V_DOT2_F32_F16, "rocdl.fdot2", Float16x2, Float32, "``src0[0] * src1[0] + src0[1] * src1[1] + src2``."
)
"""(src0: Float16x2, src1: Float16x2, src2: Float32, *, clamp=False, out=None, force=False) -> Float32"""

V_DOT2_I32_I16 = valu.dot(
    m.V_DOT2_I32_I16, "rocdl.sdot2", Int16x2, Int32, "Signed dot product of two i16 pairs plus ``src2``."
)
"""(src0: Int16x2, src1: Int16x2, src2: Int32, *, clamp=False, out=None, force=False) -> Int32"""

V_DOT2_U32_U16 = valu.dot(
    m.V_DOT2_U32_U16, "rocdl.udot2", Uint16x2, Uint32, "Unsigned dot product of two u16 pairs plus ``src2``."
)
"""(src0: Uint16x2, src1: Uint16x2, src2: Uint32, *, clamp=False, out=None, force=False) -> Uint32"""

V_DOT4_I32_I8 = valu.dot(
    m.V_DOT4_I32_I8, "rocdl.sdot4", Int32, Int32, "Signed dot product of four packed i8 plus ``src2``."
)
"""(src0: Int32, src1: Int32, src2: Int32, *, clamp=False, out=None, force=False) -> Int32"""

V_DOT4_U32_U8 = valu.dot(
    m.V_DOT4_U32_U8, "rocdl.udot4", Uint32, Uint32, "Unsigned dot product of four packed u8 plus ``src2``."
)
"""(src0: Uint32, src1: Uint32, src2: Uint32, *, clamp=False, out=None, force=False) -> Uint32"""

V_DOT8_I32_I4 = valu.dot(
    m.V_DOT8_I32_I4, "rocdl.sdot8", Int32, Int32, "Signed dot product of eight packed i4 plus ``src2``."
)
"""(src0: Int32, src1: Int32, src2: Int32, *, clamp=False, out=None, force=False) -> Int32"""

V_DOT8_U32_U4 = valu.dot(
    m.V_DOT8_U32_U4, "rocdl.udot8", Uint32, Uint32, "Unsigned dot product of eight packed u4 plus ``src2``."
)
"""(src0: Uint32, src1: Uint32, src2: Uint32, *, clamp=False, out=None, force=False) -> Uint32"""

# Conversions
_BYTE_SEL = Imm("byte_sel", Int32, values=range(4))
_WORD_SEL = Imm("word_sel", Boolean)

V_CVT_F32_FP8 = valu.cvt(m.V_CVT_F32_FP8, (Arg("src_a", Int32),), Float32, (_BYTE_SEL,))
"""(src0: Int32, byte_sel: Int32, *, out=None, force=False) -> Float32"""

V_CVT_F32_BF8 = valu.cvt(m.V_CVT_F32_BF8, (Arg("src_a", Int32),), Float32, (_BYTE_SEL,))
"""(src0: Int32, byte_sel: Int32, *, out=None, force=False) -> Float32"""

V_CVT_PK_FP8_F32 = valu.cvt(
    m.V_CVT_PK_FP8_F32, (Arg("src_a", Float32), Arg("src_b", Float32), Arg("old", Int32)), Int32, (_WORD_SEL,)
)
"""(src0: Float32, src1: Float32, vdst: Int32, word_sel: Boolean, *, out=None, force=False) -> Int32"""

V_CVT_PK_BF8_F32 = valu.cvt(
    m.V_CVT_PK_BF8_F32, (Arg("src_a", Float32), Arg("src_b", Float32), Arg("old", Int32)), Int32, (_WORD_SEL,)
)
"""(src0: Float32, src1: Float32, vdst: Int32, word_sel: Boolean, *, out=None, force=False) -> Int32"""

V_CVT_PK_F32_FP8 = valu.cvt(m.V_CVT_PK_F32_FP8, (Arg("src", Int32),), Float32x2, (_WORD_SEL,))
"""(src0: Int32, word_sel: Boolean, *, out=None, force=False) -> Float32x2"""

V_CVT_PK_F32_BF8 = valu.cvt(m.V_CVT_PK_F32_BF8, (Arg("src", Int32),), Float32x2, (_WORD_SEL,))
"""(src0: Int32, word_sel: Boolean, *, out=None, force=False) -> Float32x2"""

V_CVT_SR_FP8_F32 = valu.cvt(
    m.V_CVT_SR_FP8_F32, (Arg("src_a", Float32), Arg("src_b", Int32), Arg("old", Int32)), Int32, (_BYTE_SEL,)
)
"""(src0: Float32, src1: Int32, vdst: Int32, byte_sel: Int32, *, out=None, force=False) -> Int32"""

V_CVT_SR_BF8_F32 = valu.cvt(
    m.V_CVT_SR_BF8_F32, (Arg("src_a", Float32), Arg("src_b", Int32), Arg("old", Int32)), Int32, (_BYTE_SEL,)
)
"""(src0: Float32, src1: Int32, vdst: Int32, byte_sel: Int32, *, out=None, force=False) -> Int32"""

V_CVT_PKRTZ_F16_F32 = valu.cvt(
    m.V_CVT_PKRTZ_F16_F32, (Arg("src_a", Float32), Arg("src_b", Float32)), Float16x2, op="rocdl.cvt.pkrtz"
)
"""(src0: Float32, src1: Float32, *, out=None, force=False) -> Float16x2"""

_instructions = _core.instruction_table(globals())
_catalog = _core.instruction_catalog(_instructions)

__all__ = list(_instructions)


def __dir__():
    return __all__
