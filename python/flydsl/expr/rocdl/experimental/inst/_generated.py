# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

# Generated from native AMDGPU and ROCDL records.
from ....numeric import (
    BFloat16,
    Boolean,
    Float4E2M1FN,
    Float6E2M3FN,
    Float6E3M2FN,
    Float8E4M3FN,
    Float8E4M3FNUZ,
    Float8E5M2,
    Float8E5M2FNUZ,
    Float8E8M0FNU,
    Float16,
    Float32,
    Float64,
    Int8,
    Int16,
    Int32,
    Int64,
    Uint16,
)
from ....typing import Vector
from ._core import MachineForm, MachineOperand, Ptr

BFloat16x2 = Vector[BFloat16, 2]
BFloat16x4 = Vector[BFloat16, 4]
BFloat16x8 = Vector[BFloat16, 8]
BFloat16x16 = Vector[BFloat16, 16]
BFloat16x32 = Vector[BFloat16, 32]
Float4E2M1FNx32 = Vector[Float4E2M1FN, 32]
Float6E2M3FNx32 = Vector[Float6E2M3FN, 32]
Float6E3M2FNx32 = Vector[Float6E3M2FN, 32]
Float8E4M3FNUZx8 = Vector[Float8E4M3FNUZ, 8]
Float8E4M3FNx8 = Vector[Float8E4M3FN, 8]
Float8E4M3FNx32 = Vector[Float8E4M3FN, 32]
Float8E5M2FNUZx8 = Vector[Float8E5M2FNUZ, 8]
Float8E5M2x8 = Vector[Float8E5M2, 8]
Float8E5M2x32 = Vector[Float8E5M2, 32]
Float8E8M0FNUx4 = Vector[Float8E8M0FNU, 4]
Float16x2 = Vector[Float16, 2]
Float16x4 = Vector[Float16, 4]
Float16x8 = Vector[Float16, 8]
Float16x16 = Vector[Float16, 16]
Float16x32 = Vector[Float16, 32]
Float32x2 = Vector[Float32, 2]
Float32x4 = Vector[Float32, 4]
Float32x16 = Vector[Float32, 16]
Float32x32 = Vector[Float32, 32]
Float64x4 = Vector[Float64, 4]
Int8x4 = Vector[Int8, 4]
Int8x8 = Vector[Int8, 8]
Int8x16 = Vector[Int8, 16]
Int16x2 = Vector[Int16, 2]
Int16x4 = Vector[Int16, 4]
Int16x8 = Vector[Int16, 8]
Int32x2 = Vector[Int32, 2]
Int32x3 = Vector[Int32, 3]
Int32x4 = Vector[Int32, 4]
Int32x6 = Vector[Int32, 6]
Int32x8 = Vector[Int32, 8]
Int32x16 = Vector[Int32, 16]
Int32x32 = Vector[Int32, 32]
Uint16x2 = Vector[Uint16, 2]

# fmt: off
V_ADD_F16_e32 = MachineForm(
    'V_ADD_F16_e32', 'V_ADD_F16_e32_vi', ('gfx942', 'gfx950'),
    ('Has16BitInsts', 'NotHasTrue16BitInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.add.f16.e32', defs=(), api_name='V_ADD_F16_e32',
    alias='fadd',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float16, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Float16),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_f16', Float16, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Float16),
        MachineOperand('src1', 'VGPR_32', Float16, 'VGPR_32', (9, 10, 11, 12, 13, 14, 15, 16), Float16, isa_field='vsrc1'),
    ),
)
V_ADD_F32_e32 = MachineForm(
    'V_ADD_F32_e32', 'V_ADD_F32_e32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.add.f32.e32', defs=(), api_name='V_ADD_F32_e32',
    alias='fadd',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Float32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_f32', Float32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Float32),
        MachineOperand('src1', 'VGPR_32', Float32, 'VGPR_32', (9, 10, 11, 12, 13, 14, 15, 16), Float32, isa_field='vsrc1'),
    ),
)
V_ADD_F32_e64 = MachineForm(
    'V_ADD_F32_e64', 'V_ADD_F32_e64_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.add.f32.e64', defs=(), api_name='V_ADD_F32_e64',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Float32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f32', Float32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Float32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Float32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Float32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('omod', 'omod0', Int32, None, (59, 60), Int32),
    ),
)
V_ADD_F64_e64 = MachineForm(
    'V_ADD_F64_e64', 'V_ADD_F64_vi', ('gfx942', 'gfx950'),
    ('isNotGFX12Plus', 'isGFX8GFX9'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.add.f64.e64', defs=(), api_name='V_ADD_F64_e64',
    alias='fadd',
    outputs=(
        MachineOperand('vdst', 'VReg_64_AlignTarget', Float64, 'VReg_64_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Float64),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP64InputMods', Int32, None, (61, 8), Int32, modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f64', Float64, 'VS_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40), Float64),
        MachineOperand('src1_modifiers', 'FP64InputMods', Int32, None, (62, 9), Int32, modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f64', Float64, 'VS_64_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49), Float64),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('omod', 'omod0', Int32, None, (59, 60), Int32),
    ),
)
V_ADD_U32_e32 = MachineForm(
    'V_ADD_U32_e32', 'V_ADD_U32_e32_gfx9', ('gfx942', 'gfx950'),
    ('HasAddNoCarryInsts', 'isGFX9Only'), ('EXEC',), '',
    'llvm.amdgcn.inst.v.add.u32.e32', defs=(), api_name='V_ADD_U32_e32',
    alias='add',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Int32),
        MachineOperand('src1', 'VGPR_32', Int32, 'VGPR_32', (9, 10, 11, 12, 13, 14, 15, 16), Int32, isa_field='vsrc1'),
    ),
)
V_ADD_U32_e64 = MachineForm(
    'V_ADD_U32_e64', 'V_ADD_U32_e64_gfx9', ('gfx942', 'gfx950'),
    ('HasAddNoCarryInsts', 'isGFX9Only'), ('EXEC',), '',
    'llvm.amdgcn.inst.v.add.u32.e64', defs=(), api_name='V_ADD_U32_e64',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
    ),
)
V_AND_B32_e32 = MachineForm(
    'V_AND_B32_e32', 'V_AND_B32_e32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.v.and.b32.e32', defs=(), api_name='V_AND_B32_e32',
    alias='and',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Int32),
        MachineOperand('src1', 'VGPR_32', Int32, 'VGPR_32', (9, 10, 11, 12, 13, 14, 15, 16), Int32, isa_field='vsrc1'),
    ),
)
V_AND_B32_e64 = MachineForm(
    'V_AND_B32_e64', 'V_AND_B32_e64_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.v.and.b32.e64', defs=(), api_name='V_AND_B32_e64',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
    ),
)
V_ASHRREV_I32_e32 = MachineForm(
    'V_ASHRREV_I32_e32', 'V_ASHRREV_I32_e32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.v.ashrrev.i32.e32', defs=(), api_name='V_ASHRREV_I32_e32',
    alias='ashr',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Int32),
        MachineOperand('src1', 'VGPR_32', Int32, 'VGPR_32', (9, 10, 11, 12, 13, 14, 15, 16), Int32, isa_field='vsrc1'),
    ),
)
V_BFE_U32_e64 = MachineForm(
    'V_BFE_U32_e64', 'V_BFE_U32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.v.bfe.u32.e64', defs=(), api_name='V_BFE_U32_e64',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2', 'VSrc_b32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
    ),
)
V_CVT_F32_I32_e32 = MachineForm(
    'V_CVT_F32_I32_e32', 'V_CVT_F32_I32_e32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.cvt.f32.i32.e32', defs=(), api_name='V_CVT_F32_I32_e32',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Float32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Int32),
    ),
)
V_CVT_F32_U32_e32 = MachineForm(
    'V_CVT_F32_U32_e32', 'V_CVT_F32_U32_e32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.cvt.f32.u32.e32', defs=(), api_name='V_CVT_F32_U32_e32',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Float32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Int32),
    ),
)
V_CVT_I32_F32_e32 = MachineForm(
    'V_CVT_I32_F32_e32', 'V_CVT_I32_F32_e32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.cvt.i32.f32.e32', defs=(), api_name='V_CVT_I32_F32_e32',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_f32', Float32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Float32),
    ),
)
V_CVT_U32_F32_e32 = MachineForm(
    'V_CVT_U32_F32_e32', 'V_CVT_U32_F32_e32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.cvt.u32.f32.e32', defs=(), api_name='V_CVT_U32_F32_e32',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_f32', Float32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Float32),
    ),
)
V_EXP_F32_e32 = MachineForm(
    'V_EXP_F32_e32', 'V_EXP_F32_e32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.exp.f32.e32', defs=(), api_name='V_EXP_F32_e32',
    alias='exp2',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Float32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_f32', Float32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Float32),
    ),
)
V_EXP_F32_e64 = MachineForm(
    'V_EXP_F32_e64', 'V_EXP_F32_e64_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.exp.f32.e64', defs=(), api_name='V_EXP_F32_e64',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Float32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f32', Float32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Float32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('omod', 'omod0', Int32, None, (59, 60), Int32),
    ),
)
V_FMAC_F32_e32 = MachineForm(
    'V_FMAC_F32_e32', 'V_FMAC_F32_e32_vi', ('gfx942', 'gfx950'),
    ('HasDLInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.fmac.f32.e32', defs=(), api_name='V_FMAC_F32_e32',
    alias='fma',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Float32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_f32', Float32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Float32),
        MachineOperand('src1', 'VGPR_32', Float32, 'VGPR_32', (9, 10, 11, 12, 13, 14, 15, 16), Float32, isa_field='vsrc1'),
        MachineOperand('src2', 'VGPR_32', Float32, 'VGPR_32', (), Float32, isa_field='vdst'),
    ),
)
V_FMA_F16_e64 = MachineForm(
    'V_FMA_F16_gfx9_e64', 'V_FMA_F16_gfx9_gfx9', ('gfx942', 'gfx950'),
    ('isGFX9Plus', 'NotHasTrue16BitInsts', 'isGFX9Only'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.fma.f16.gfx9.e64', defs=(), api_name='V_FMA_F16_e64',
    alias='fma',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float16, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP16InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f16', Float16, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP16InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),), modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f16', Float16, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2_modifiers', 'FP16InputMods', Int32, None, (63, 10), Int32, (('op_sel', 2, 2),), modifier_for='src2'),
        MachineOperand('src2', 'VSrc_f16', Float16, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('omod', 'omod0', Int32, None, (59, 60), Int32),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 13, 14), Int32),
    ),
)
V_FMA_F32_e64 = MachineForm(
    'V_FMA_F32_e64', 'V_FMA_F32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.fma.f32.e64', defs=(), api_name='V_FMA_F32_e64',
    alias='fma',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Float32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f32', Float32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Float32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Float32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Float32),
        MachineOperand('src2_modifiers', 'FP32InputMods', Int32, None, (63, 10), Int32, modifier_for='src2'),
        MachineOperand('src2', 'VSrc_f32', Float32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Float32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('omod', 'omod0', Int32, None, (59, 60), Int32),
    ),
)
V_FMA_F64_e64 = MachineForm(
    'V_FMA_F64_e64', 'V_FMA_F64_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.fma.f64.e64', defs=(), api_name='V_FMA_F64_e64',
    alias='fma',
    outputs=(
        MachineOperand('vdst', 'VReg_64_AlignTarget', Float64, 'VReg_64_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Float64),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP64InputMods', Int32, None, (61, 8), Int32, modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f64', Float64, 'VS_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40), Float64),
        MachineOperand('src1_modifiers', 'FP64InputMods', Int32, None, (62, 9), Int32, modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f64', Float64, 'VS_64_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49), Float64),
        MachineOperand('src2_modifiers', 'FP64InputMods', Int32, None, (63, 10), Int32, modifier_for='src2'),
        MachineOperand('src2', 'VSrc_f64', Float64, 'VS_64_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Float64),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('omod', 'omod0', Int32, None, (59, 60), Int32),
    ),
)
V_LOG_F32_e32 = MachineForm(
    'V_LOG_F32_e32', 'V_LOG_F32_e32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.log.f32.e32', defs=(), api_name='V_LOG_F32_e32',
    alias='log2',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Float32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_f32', Float32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Float32),
    ),
)
V_LOG_F32_e64 = MachineForm(
    'V_LOG_F32_e64', 'V_LOG_F32_e64_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.log.f32.e64', defs=(), api_name='V_LOG_F32_e64',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Float32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f32', Float32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Float32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('omod', 'omod0', Int32, None, (59, 60), Int32),
    ),
)
V_LSHLREV_B32_e32 = MachineForm(
    'V_LSHLREV_B32_e32', 'V_LSHLREV_B32_e32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.v.lshlrev.b32.e32', defs=(), api_name='V_LSHLREV_B32_e32',
    alias='shl',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Int32),
        MachineOperand('src1', 'VGPR_32', Int32, 'VGPR_32', (9, 10, 11, 12, 13, 14, 15, 16), Int32, isa_field='vsrc1'),
    ),
)
V_LSHRREV_B32_e32 = MachineForm(
    'V_LSHRREV_B32_e32', 'V_LSHRREV_B32_e32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.v.lshrrev.b32.e32', defs=(), api_name='V_LSHRREV_B32_e32',
    alias='lshr',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Int32),
        MachineOperand('src1', 'VGPR_32', Int32, 'VGPR_32', (9, 10, 11, 12, 13, 14, 15, 16), Int32, isa_field='vsrc1'),
    ),
)
V_MAX3_F32_e64 = MachineForm(
    'V_MAX3_F32_e64', 'V_MAX3_F32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.max3.f32.e64', defs=(), api_name='V_MAX3_F32_e64',
    alias='max3',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Float32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f32', Float32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Float32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Float32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Float32),
        MachineOperand('src2_modifiers', 'FP32InputMods', Int32, None, (63, 10), Int32, modifier_for='src2'),
        MachineOperand('src2', 'VSrc_f32', Float32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Float32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('omod', 'omod0', Int32, None, (59, 60), Int32),
    ),
)
V_MAX_F32_e32 = MachineForm(
    'V_MAX_F32_e32', 'V_MAX_F32_e32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.max.f32.e32', defs=(), api_name='V_MAX_F32_e32',
    alias='maxnum',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Float32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_f32', Float32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Float32),
        MachineOperand('src1', 'VGPR_32', Float32, 'VGPR_32', (9, 10, 11, 12, 13, 14, 15, 16), Float32, isa_field='vsrc1'),
    ),
)
V_MAX_F32_e64 = MachineForm(
    'V_MAX_F32_e64', 'V_MAX_F32_e64_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.max.f32.e64', defs=(), api_name='V_MAX_F32_e64',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Float32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f32', Float32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Float32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Float32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Float32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('omod', 'omod0', Int32, None, (59, 60), Int32),
    ),
)
V_MIN_F32_e32 = MachineForm(
    'V_MIN_F32_e32', 'V_MIN_F32_e32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.min.f32.e32', defs=(), api_name='V_MIN_F32_e32',
    alias='minnum',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Float32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_f32', Float32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Float32),
        MachineOperand('src1', 'VGPR_32', Float32, 'VGPR_32', (9, 10, 11, 12, 13, 14, 15, 16), Float32, isa_field='vsrc1'),
    ),
)
V_MIN_F32_e64 = MachineForm(
    'V_MIN_F32_e64', 'V_MIN_F32_e64_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.min.f32.e64', defs=(), api_name='V_MIN_F32_e64',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Float32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f32', Float32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Float32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Float32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Float32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('omod', 'omod0', Int32, None, (59, 60), Int32),
    ),
)
V_MOV_B32_e32 = MachineForm(
    'V_MOV_B32_e32', 'V_MOV_B32_e32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.v.mov.b32.e32', defs=(), api_name='V_MOV_B32_e32',
    alias='mov',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Int32),
    ),
)
V_MOV_B64_e32 = MachineForm(
    'V_MOV_B64_e32', 'V_MOV_B64_e32_vi', ('gfx942', 'gfx950'),
    ('isGFX940orGFX1250', 'isGFX940Plus'), ('EXEC',), '',
    'llvm.amdgcn.inst.v.mov.b64.e32', defs=(), api_name='V_MOV_B64_e32',
    alias='mov',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VReg_64_AlignTarget', Int64, 'VReg_64_AlignTarget', (17, 18, 19, 20, 21, 22, 23, 24), Int64),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b64', Int64, 'VS_64_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7, 8), Int64),
    ),
)
V_MUL_F16_e32 = MachineForm(
    'V_MUL_F16_e32', 'V_MUL_F16_e32_vi', ('gfx942', 'gfx950'),
    ('Has16BitInsts', 'NotHasTrue16BitInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.mul.f16.e32', defs=(), api_name='V_MUL_F16_e32',
    alias='fmul',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float16, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Float16),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_f16', Float16, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Float16),
        MachineOperand('src1', 'VGPR_32', Float16, 'VGPR_32', (9, 10, 11, 12, 13, 14, 15, 16), Float16, isa_field='vsrc1'),
    ),
)
V_MUL_F32_e32 = MachineForm(
    'V_MUL_F32_e32', 'V_MUL_F32_e32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.mul.f32.e32', defs=(), api_name='V_MUL_F32_e32',
    alias='fmul',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Float32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_f32', Float32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Float32),
        MachineOperand('src1', 'VGPR_32', Float32, 'VGPR_32', (9, 10, 11, 12, 13, 14, 15, 16), Float32, isa_field='vsrc1'),
    ),
)
V_MUL_F32_e64 = MachineForm(
    'V_MUL_F32_e64', 'V_MUL_F32_e64_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.mul.f32.e64', defs=(), api_name='V_MUL_F32_e64',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Float32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f32', Float32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Float32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Float32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Float32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('omod', 'omod0', Int32, None, (59, 60), Int32),
    ),
)
V_MUL_F64_e64 = MachineForm(
    'V_MUL_F64_e64', 'V_MUL_F64_vi', ('gfx942', 'gfx950'),
    ('isNotGFX12Plus', 'isGFX8GFX9'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.mul.f64.e64', defs=(), api_name='V_MUL_F64_e64',
    alias='fmul',
    outputs=(
        MachineOperand('vdst', 'VReg_64_AlignTarget', Float64, 'VReg_64_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Float64),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP64InputMods', Int32, None, (61, 8), Int32, modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f64', Float64, 'VS_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40), Float64),
        MachineOperand('src1_modifiers', 'FP64InputMods', Int32, None, (62, 9), Int32, modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f64', Float64, 'VS_64_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49), Float64),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('omod', 'omod0', Int32, None, (59, 60), Int32),
    ),
)
V_MUL_HI_U32_e64 = MachineForm(
    'V_MUL_HI_U32_e64', 'V_MUL_HI_U32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.v.mul.hi.u32.e64', defs=(), api_name='V_MUL_HI_U32_e64',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
    ),
)
V_MUL_I32_I24_e32 = MachineForm(
    'V_MUL_I32_I24_e32', 'V_MUL_I32_I24_e32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.v.mul.i32.i24.e32', defs=(), api_name='V_MUL_I32_I24_e32',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Int32),
        MachineOperand('src1', 'VGPR_32', Int32, 'VGPR_32', (9, 10, 11, 12, 13, 14, 15, 16), Int32, isa_field='vsrc1'),
    ),
)
V_MUL_LO_U32_e64 = MachineForm(
    'V_MUL_LO_U32_e64', 'V_MUL_LO_U32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.v.mul.lo.u32.e64', defs=(), api_name='V_MUL_LO_U32_e64',
    alias='mul',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
    ),
)
V_OR_B32_e32 = MachineForm(
    'V_OR_B32_e32', 'V_OR_B32_e32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.v.or.b32.e32', defs=(), api_name='V_OR_B32_e32',
    alias='or',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Int32),
        MachineOperand('src1', 'VGPR_32', Int32, 'VGPR_32', (9, 10, 11, 12, 13, 14, 15, 16), Int32, isa_field='vsrc1'),
    ),
)
V_OR_B32_e64 = MachineForm(
    'V_OR_B32_e64', 'V_OR_B32_e64_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.v.or.b32.e64', defs=(), api_name='V_OR_B32_e64',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
    ),
)
V_RCP_F32_e32 = MachineForm(
    'V_RCP_F32_e32', 'V_RCP_F32_e32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.rcp.f32.e32', defs=(), api_name='V_RCP_F32_e32',
    alias='rcp',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Float32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_f32', Float32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Float32),
    ),
)
V_RCP_F32_e64 = MachineForm(
    'V_RCP_F32_e64', 'V_RCP_F32_e64_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.rcp.f32.e64', defs=(), api_name='V_RCP_F32_e64',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Float32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f32', Float32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Float32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('omod', 'omod0', Int32, None, (59, 60), Int32),
    ),
)
V_RCP_IFLAG_F32_e32 = MachineForm(
    'V_RCP_IFLAG_F32_e32', 'V_RCP_IFLAG_F32_e32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.rcp.iflag.f32.e32', defs=(), api_name='V_RCP_IFLAG_F32_e32',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Float32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_f32', Float32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Float32),
    ),
)
V_RSQ_F32_e32 = MachineForm(
    'V_RSQ_F32_e32', 'V_RSQ_F32_e32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.rsq.f32.e32', defs=(), api_name='V_RSQ_F32_e32',
    alias='rsq',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Float32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_f32', Float32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Float32),
    ),
)
V_RSQ_F32_e64 = MachineForm(
    'V_RSQ_F32_e64', 'V_RSQ_F32_e64_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.rsq.f32.e64', defs=(), api_name='V_RSQ_F32_e64',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Float32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f32', Float32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Float32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('omod', 'omod0', Int32, None, (59, 60), Int32),
    ),
)
V_SQRT_F32_e32 = MachineForm(
    'V_SQRT_F32_e32', 'V_SQRT_F32_e32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.sqrt.f32.e32', defs=(), api_name='V_SQRT_F32_e32',
    alias='sqrt',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Float32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_f32', Float32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Float32),
    ),
)
V_SQRT_F32_e64 = MachineForm(
    'V_SQRT_F32_e64', 'V_SQRT_F32_e64_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.sqrt.f32.e64', defs=(), api_name='V_SQRT_F32_e64',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Float32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f32', Float32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Float32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('omod', 'omod0', Int32, None, (59, 60), Int32),
    ),
)
V_SUBREV_U32_e32 = MachineForm(
    'V_SUBREV_U32_e32', 'V_SUBREV_U32_e32_gfx9', ('gfx942', 'gfx950'),
    ('HasAddNoCarryInsts', 'isGFX9Only'), ('EXEC',), '',
    'llvm.amdgcn.inst.v.subrev.u32.e32', defs=(), api_name='V_SUBREV_U32_e32',
    alias='subrev',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Int32),
        MachineOperand('src1', 'VGPR_32', Int32, 'VGPR_32', (9, 10, 11, 12, 13, 14, 15, 16), Int32, isa_field='vsrc1'),
    ),
)
V_SUB_F32_e32 = MachineForm(
    'V_SUB_F32_e32', 'V_SUB_F32_e32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.sub.f32.e32', defs=(), api_name='V_SUB_F32_e32',
    alias='fsub',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Float32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_f32', Float32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Float32),
        MachineOperand('src1', 'VGPR_32', Float32, 'VGPR_32', (9, 10, 11, 12, 13, 14, 15, 16), Float32, isa_field='vsrc1'),
    ),
)
V_SUB_F32_e64 = MachineForm(
    'V_SUB_F32_e64', 'V_SUB_F32_e64_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.sub.f32.e64', defs=(), api_name='V_SUB_F32_e64',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Float32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f32', Float32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Float32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Float32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Float32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('omod', 'omod0', Int32, None, (59, 60), Int32),
    ),
)
V_SUB_I32_e64 = MachineForm(
    'V_SUB_I32_e64', 'V_SUB_I32_vi', ('gfx942', 'gfx950'),
    ('isGFX9Plus', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.v.sub.i32.e64', defs=(), api_name='V_SUB_I32_e64',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
    ),
)
V_SUB_U32_e32 = MachineForm(
    'V_SUB_U32_e32', 'V_SUB_U32_e32_gfx9', ('gfx942', 'gfx950'),
    ('HasAddNoCarryInsts', 'isGFX9Only'), ('EXEC',), '',
    'llvm.amdgcn.inst.v.sub.u32.e32', defs=(), api_name='V_SUB_U32_e32',
    alias='sub',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Int32),
        MachineOperand('src1', 'VGPR_32', Int32, 'VGPR_32', (9, 10, 11, 12, 13, 14, 15, 16), Int32, isa_field='vsrc1'),
    ),
)
V_SUB_U32_e64 = MachineForm(
    'V_SUB_U32_e64', 'V_SUB_U32_e64_gfx9', ('gfx942', 'gfx950'),
    ('HasAddNoCarryInsts', 'isGFX9Only'), ('EXEC',), '',
    'llvm.amdgcn.inst.v.sub.u32.e64', defs=(), api_name='V_SUB_U32_e64',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
    ),
)
V_XOR_B32_e32 = MachineForm(
    'V_XOR_B32_e32', 'V_XOR_B32_e32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.v.xor.b32.e32', defs=(), api_name='V_XOR_B32_e32',
    alias='xor',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Int32),
        MachineOperand('src1', 'VGPR_32', Int32, 'VGPR_32', (9, 10, 11, 12, 13, 14, 15, 16), Int32, isa_field='vsrc1'),
    ),
)
V_XOR_B32_e64 = MachineForm(
    'V_XOR_B32_e64', 'V_XOR_B32_e64_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.v.xor.b32.e64', defs=(), api_name='V_XOR_B32_e64',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
    ),
)
ASYNCMARK = MachineForm(
    'ASYNCMARK', None, ('gfx942', 'gfx950'),
    ('HasAsyncMark',), (), '',
    'llvm.amdgcn.asyncmark', defs=(), api_name='ASYNCMARK',
)
BUFFER_ATOMIC_ADD_F32 = MachineForm(
    'BUFFER_ATOMIC_ADD_F32_OFFEN_RTN', 'BUFFER_ATOMIC_ADD_F32_OFFEN_RTN_gfx940', ('gfx942', 'gfx950'),
    ('HasAtomicFaddRtnInsts', 'isGFX940Plus'), ('EXEC',), '$vdata = $vdata_in',
    'llvm.amdgcn.inst.buffer.atomic.add.f32.offen.rtn', defs=(), api_name='BUFFER_ATOMIC_ADD_F32',
    load=True, store=True, access_bytes=4,
    outputs=(
        MachineOperand('vdata', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32),
    ),
    inputs=(
        MachineOperand('vdata_in', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (), Int32, isa_field='vdata'),
        MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
        MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
        MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
        MachineOperand('cpol', 'CPol_GLC_WithDefault', Int32, None, (17, 15), Int32),
    ),
)
BUFFER_ATOMIC_ADD_F64 = MachineForm(
    'BUFFER_ATOMIC_ADD_F64_OFFEN_RTN', 'BUFFER_ATOMIC_ADD_F64_OFFEN_RTN_gfx940', ('gfx942', 'gfx950'),
    ('HasFlatBufferGlobalAtomicFaddF64Inst', 'isGFX90APlus', 'isGFX940Plus'), ('EXEC',), '$vdata = $vdata_in',
    'llvm.amdgcn.inst.buffer.atomic.add.f64.offen.rtn', defs=(), api_name='BUFFER_ATOMIC_ADD_F64',
    load=True, store=True, access_bytes=8,
    outputs=(
        MachineOperand('vdata', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32x2),
    ),
    inputs=(
        MachineOperand('vdata_in', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (), Int32x2, isa_field='vdata'),
        MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
        MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
        MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
        MachineOperand('cpol', 'CPol_GLC_WithDefault', Int32, None, (17, 15), Int32),
    ),
)
BUFFER_ATOMIC_CMPSWAP = MachineForm(
    'BUFFER_ATOMIC_CMPSWAP_OFFEN_RTN', 'BUFFER_ATOMIC_CMPSWAP_OFFEN_RTN_gfx90a', ('gfx942', 'gfx950'),
    ('isGFX90APlus',), ('EXEC',), '$vdata = $vdata_in',
    'llvm.amdgcn.inst.buffer.atomic.cmpswap.offen.rtn', defs=(), api_name='BUFFER_ATOMIC_CMPSWAP',
    load=True, store=True, access_bytes=4,
    outputs=(
        MachineOperand('vdata', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32x2),
    ),
    inputs=(
        MachineOperand('vdata_in', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (), Int32x2, isa_field='vdata'),
        MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
        MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
        MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
        MachineOperand('cpol', 'CPol_GLC_WithDefault', Int32, None, (17, 15), Int32),
    ),
)
BUFFER_ATOMIC_CMPSWAP_X2 = MachineForm(
    'BUFFER_ATOMIC_CMPSWAP_X2_OFFEN_RTN', 'BUFFER_ATOMIC_CMPSWAP_X2_OFFEN_RTN_gfx90a', ('gfx942', 'gfx950'),
    ('isGFX90APlus',), ('EXEC',), '$vdata = $vdata_in',
    'llvm.amdgcn.inst.buffer.atomic.cmpswap.x2.offen.rtn', defs=(), api_name='BUFFER_ATOMIC_CMPSWAP_X2',
    load=True, store=True, access_bytes=8,
    outputs=(
        MachineOperand('vdata', 'AVLdSt_128', Int32x4, 'AV_LdSt_128_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32x4),
    ),
    inputs=(
        MachineOperand('vdata_in', 'AVLdSt_128', Int32x4, 'AV_LdSt_128_AlignTarget', (), Int32x4, isa_field='vdata'),
        MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
        MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
        MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
        MachineOperand('cpol', 'CPol_GLC_WithDefault', Int32, None, (17, 15), Int32),
    ),
)
BUFFER_ATOMIC_MAX_F64 = MachineForm(
    'BUFFER_ATOMIC_MAX_F64_OFFEN_RTN', 'BUFFER_ATOMIC_MAX_F64_OFFEN_RTN_gfx940', ('gfx942', 'gfx950'),
    ('HasAtomicFMinFMaxF64GlobalInsts', 'isGFX90APlus', 'isGFX940Plus'), ('EXEC',), '$vdata = $vdata_in',
    'llvm.amdgcn.inst.buffer.atomic.max.f64.offen.rtn', defs=(), api_name='BUFFER_ATOMIC_MAX_F64',
    load=True, store=True, access_bytes=8,
    outputs=(
        MachineOperand('vdata', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32x2),
    ),
    inputs=(
        MachineOperand('vdata_in', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (), Int32x2, isa_field='vdata'),
        MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
        MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
        MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
        MachineOperand('cpol', 'CPol_GLC_WithDefault', Int32, None, (17, 15), Int32),
    ),
)
BUFFER_ATOMIC_PK_ADD_BF16 = MachineForm(
    'BUFFER_ATOMIC_PK_ADD_BF16_OFFEN_RTN', 'BUFFER_ATOMIC_PK_ADD_BF16_OFFEN_RTN_gfx940', ('gfx950',),
    ('HasAtomicBufferPkAddBF16Inst', 'isGFX940Plus'), ('EXEC',), '$vdata = $vdata_in',
    'llvm.amdgcn.inst.buffer.atomic.pk.add.bf16.offen.rtn', defs=(), api_name='BUFFER_ATOMIC_PK_ADD_BF16',
    load=True, store=True, access_bytes=4,
    outputs=(
        MachineOperand('vdata', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32),
    ),
    inputs=(
        MachineOperand('vdata_in', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (), Int32, isa_field='vdata'),
        MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
        MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
        MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
        MachineOperand('cpol', 'CPol_GLC_WithDefault', Int32, None, (17, 15), Int32),
    ),
)
BUFFER_ATOMIC_PK_ADD_F16 = MachineForm(
    'BUFFER_ATOMIC_PK_ADD_F16_OFFEN_RTN', 'BUFFER_ATOMIC_PK_ADD_F16_OFFEN_RTN_gfx940', ('gfx942', 'gfx950'),
    ('HasAtomicBufferGlobalPkAddF16Insts', 'isGFX940Plus'), ('EXEC',), '$vdata = $vdata_in',
    'llvm.amdgcn.inst.buffer.atomic.pk.add.f16.offen.rtn', defs=(), api_name='BUFFER_ATOMIC_PK_ADD_F16',
    load=True, store=True, access_bytes=4,
    outputs=(
        MachineOperand('vdata', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32),
    ),
    inputs=(
        MachineOperand('vdata_in', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (), Int32, isa_field='vdata'),
        MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
        MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
        MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
        MachineOperand('cpol', 'CPol_GLC_WithDefault', Int32, None, (17, 15), Int32),
    ),
)
BUFFER_ATOMIC_SMAX = MachineForm(
    'BUFFER_ATOMIC_SMAX_OFFEN_RTN', 'BUFFER_ATOMIC_SMAX_OFFEN_RTN_gfx90a', ('gfx942', 'gfx950'),
    ('isGFX90APlus',), ('EXEC',), '$vdata = $vdata_in',
    'llvm.amdgcn.inst.buffer.atomic.smax.offen.rtn', defs=(), api_name='BUFFER_ATOMIC_SMAX',
    load=True, store=True, access_bytes=4,
    outputs=(
        MachineOperand('vdata', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32),
    ),
    inputs=(
        MachineOperand('vdata_in', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (), Int32, isa_field='vdata'),
        MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
        MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
        MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
        MachineOperand('cpol', 'CPol_GLC_WithDefault', Int32, None, (17, 15), Int32),
    ),
)
BUFFER_ATOMIC_SMAX_X2 = MachineForm(
    'BUFFER_ATOMIC_SMAX_X2_OFFEN_RTN', 'BUFFER_ATOMIC_SMAX_X2_OFFEN_RTN_gfx90a', ('gfx942', 'gfx950'),
    ('isGFX90APlus',), ('EXEC',), '$vdata = $vdata_in',
    'llvm.amdgcn.inst.buffer.atomic.smax.x2.offen.rtn', defs=(), api_name='BUFFER_ATOMIC_SMAX_X2',
    load=True, store=True, access_bytes=8,
    outputs=(
        MachineOperand('vdata', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32x2),
    ),
    inputs=(
        MachineOperand('vdata_in', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (), Int32x2, isa_field='vdata'),
        MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
        MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
        MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
        MachineOperand('cpol', 'CPol_GLC_WithDefault', Int32, None, (17, 15), Int32),
    ),
)
BUFFER_ATOMIC_UMIN = MachineForm(
    'BUFFER_ATOMIC_UMIN_OFFEN_RTN', 'BUFFER_ATOMIC_UMIN_OFFEN_RTN_gfx90a', ('gfx942', 'gfx950'),
    ('isGFX90APlus',), ('EXEC',), '$vdata = $vdata_in',
    'llvm.amdgcn.inst.buffer.atomic.umin.offen.rtn', defs=(), api_name='BUFFER_ATOMIC_UMIN',
    load=True, store=True, access_bytes=4,
    outputs=(
        MachineOperand('vdata', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32),
    ),
    inputs=(
        MachineOperand('vdata_in', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (), Int32, isa_field='vdata'),
        MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
        MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
        MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
        MachineOperand('cpol', 'CPol_GLC_WithDefault', Int32, None, (17, 15), Int32),
    ),
)
BUFFER_ATOMIC_UMIN_X2 = MachineForm(
    'BUFFER_ATOMIC_UMIN_X2_OFFEN_RTN', 'BUFFER_ATOMIC_UMIN_X2_OFFEN_RTN_gfx90a', ('gfx942', 'gfx950'),
    ('isGFX90APlus',), ('EXEC',), '$vdata = $vdata_in',
    'llvm.amdgcn.inst.buffer.atomic.umin.x2.offen.rtn', defs=(), api_name='BUFFER_ATOMIC_UMIN_X2',
    load=True, store=True, access_bytes=8,
    outputs=(
        MachineOperand('vdata', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32x2),
    ),
    inputs=(
        MachineOperand('vdata_in', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (), Int32x2, isa_field='vdata'),
        MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
        MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
        MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
        MachineOperand('cpol', 'CPol_GLC_WithDefault', Int32, None, (17, 15), Int32),
    ),
)
BUFFER_LOAD_DWORD = MachineForm(
    'BUFFER_LOAD_DWORD_OFFEN', 'BUFFER_LOAD_DWORD_OFFEN_gfx90a', ('gfx942', 'gfx950'),
    ('isGFX90APlus',), ('EXEC',), '',
    'llvm.amdgcn.inst.buffer.load.dword.offen', defs=(), api_name='BUFFER_LOAD_DWORD',
    load=True, store=False, access_bytes=4,
    outputs=(
        MachineOperand('vdata', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32),
    ),
    inputs=(
        MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
        MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
        MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
        MachineOperand('cpol', 'CPol_0', Int32, None, (14, 17, 15), Int32),
        MachineOperand('swz', 'i1imm_0', Int32, None, (), Int32),
    ),
)
BUFFER_LOAD_DWORDX2 = MachineForm(
    'BUFFER_LOAD_DWORDX2_OFFEN', 'BUFFER_LOAD_DWORDX2_OFFEN_gfx90a', ('gfx942', 'gfx950'),
    ('isGFX90APlus',), ('EXEC',), '',
    'llvm.amdgcn.inst.buffer.load.dwordx2.offen', defs=(), api_name='BUFFER_LOAD_DWORDX2',
    load=True, store=False, access_bytes=8,
    outputs=(
        MachineOperand('vdata', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32x2),
    ),
    inputs=(
        MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
        MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
        MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
        MachineOperand('cpol', 'CPol_0', Int32, None, (14, 17, 15), Int32),
        MachineOperand('swz', 'i1imm_0', Int32, None, (), Int32),
    ),
)
BUFFER_LOAD_DWORDX3 = MachineForm(
    'BUFFER_LOAD_DWORDX3_OFFEN', 'BUFFER_LOAD_DWORDX3_OFFEN_gfx90a', ('gfx942', 'gfx950'),
    ('isGFX90APlus',), ('EXEC',), '',
    'llvm.amdgcn.inst.buffer.load.dwordx3.offen', defs=(), api_name='BUFFER_LOAD_DWORDX3',
    load=True, store=False, access_bytes=12,
    outputs=(
        MachineOperand('vdata', 'AVLdSt_96', Int32x3, 'AV_LdSt_96_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32x3),
    ),
    inputs=(
        MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
        MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
        MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
        MachineOperand('cpol', 'CPol_0', Int32, None, (14, 17, 15), Int32),
        MachineOperand('swz', 'i1imm_0', Int32, None, (), Int32),
    ),
)
BUFFER_LOAD_DWORDX3_LDS = (
    MachineForm(
        'BUFFER_LOAD_DWORDX3_LDS_OFFEN', 'BUFFER_LOAD_DWORDX3_LDS_OFFEN_gfx90a', ('gfx950',),
        ('HasGFX950Insts', 'isGFX90APlus'), ('EXEC', 'M0'), '',
        'llvm.amdgcn.inst.raw.ptr.buffer.load.async.lds', defs=(), api_name='BUFFER_LOAD_DWORDX3_LDS',
        load=True, store=True, access_bytes=12,
        inputs=(
            MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
            MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
            MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
            MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
            MachineOperand('cpol', 'CPol_0', Int32, None, (14, 17, 15), Int32),
            MachineOperand('swz', 'i1imm_0', Int32, None, (), Int32),
            MachineOperand('IsAsync', 'i1imm_0', Int32, None, (), Int32),
        ),
    ),
    MachineForm(
        'BUFFER_LOAD_DWORDX3_LDS_OFFSET', 'BUFFER_LOAD_DWORDX3_LDS_OFFSET_gfx90a', ('gfx950',),
        ('HasGFX950Insts', 'isGFX90APlus'), ('EXEC', 'M0'), '',
        'llvm.amdgcn.inst.raw.ptr.buffer.load.async.lds', defs=(), api_name='BUFFER_LOAD_DWORDX3_LDS',
        load=True, store=True, access_bytes=12,
        inputs=(
            MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
            MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
            MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
            MachineOperand('cpol', 'CPol_0', Int32, None, (14, 17, 15), Int32),
            MachineOperand('swz', 'i1imm_0', Int32, None, (), Int32),
            MachineOperand('IsAsync', 'i1imm_0', Int32, None, (), Int32),
        ),
    ),
)
BUFFER_LOAD_DWORDX4 = MachineForm(
    'BUFFER_LOAD_DWORDX4_OFFEN', 'BUFFER_LOAD_DWORDX4_OFFEN_gfx90a', ('gfx942', 'gfx950'),
    ('isGFX90APlus',), ('EXEC',), '',
    'llvm.amdgcn.inst.buffer.load.dwordx4.offen', defs=(), api_name='BUFFER_LOAD_DWORDX4',
    load=True, store=False, access_bytes=16,
    outputs=(
        MachineOperand('vdata', 'AVLdSt_128', Int32x4, 'AV_LdSt_128_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32x4),
    ),
    inputs=(
        MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
        MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
        MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
        MachineOperand('cpol', 'CPol_0', Int32, None, (14, 17, 15), Int32),
        MachineOperand('swz', 'i1imm_0', Int32, None, (), Int32),
    ),
)
BUFFER_LOAD_DWORDX4_LDS = (
    MachineForm(
        'BUFFER_LOAD_DWORDX4_LDS_OFFEN', 'BUFFER_LOAD_DWORDX4_LDS_OFFEN_gfx90a', ('gfx950',),
        ('HasGFX950Insts', 'isGFX90APlus'), ('EXEC', 'M0'), '',
        'llvm.amdgcn.inst.raw.ptr.buffer.load.async.lds', defs=(), api_name='BUFFER_LOAD_DWORDX4_LDS',
        load=True, store=True, access_bytes=16,
        inputs=(
            MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
            MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
            MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
            MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
            MachineOperand('cpol', 'CPol_0', Int32, None, (14, 17, 15), Int32),
            MachineOperand('swz', 'i1imm_0', Int32, None, (), Int32),
            MachineOperand('IsAsync', 'i1imm_0', Int32, None, (), Int32),
        ),
    ),
    MachineForm(
        'BUFFER_LOAD_DWORDX4_LDS_OFFSET', 'BUFFER_LOAD_DWORDX4_LDS_OFFSET_gfx90a', ('gfx950',),
        ('HasGFX950Insts', 'isGFX90APlus'), ('EXEC', 'M0'), '',
        'llvm.amdgcn.inst.raw.ptr.buffer.load.async.lds', defs=(), api_name='BUFFER_LOAD_DWORDX4_LDS',
        load=True, store=True, access_bytes=16,
        inputs=(
            MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
            MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
            MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
            MachineOperand('cpol', 'CPol_0', Int32, None, (14, 17, 15), Int32),
            MachineOperand('swz', 'i1imm_0', Int32, None, (), Int32),
            MachineOperand('IsAsync', 'i1imm_0', Int32, None, (), Int32),
        ),
    ),
)
BUFFER_LOAD_DWORD_LDS = (
    MachineForm(
        'BUFFER_LOAD_DWORD_LDS_OFFEN', 'BUFFER_LOAD_DWORD_LDS_OFFEN_gfx90a', ('gfx942', 'gfx950'),
        ('isGFX90APlus',), ('EXEC', 'M0'), '',
        'llvm.amdgcn.inst.raw.ptr.buffer.load.async.lds', defs=(), api_name='BUFFER_LOAD_DWORD_LDS',
        load=True, store=True, access_bytes=4,
        inputs=(
            MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
            MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
            MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
            MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
            MachineOperand('cpol', 'CPol_0', Int32, None, (14, 17, 15), Int32),
            MachineOperand('swz', 'i1imm_0', Int32, None, (), Int32),
            MachineOperand('IsAsync', 'i1imm_0', Int32, None, (), Int32),
        ),
    ),
    MachineForm(
        'BUFFER_LOAD_DWORD_LDS_OFFSET', 'BUFFER_LOAD_DWORD_LDS_OFFSET_gfx90a', ('gfx942', 'gfx950'),
        ('isGFX90APlus',), ('EXEC', 'M0'), '',
        'llvm.amdgcn.inst.raw.ptr.buffer.load.async.lds', defs=(), api_name='BUFFER_LOAD_DWORD_LDS',
        load=True, store=True, access_bytes=4,
        inputs=(
            MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
            MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
            MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
            MachineOperand('cpol', 'CPol_0', Int32, None, (14, 17, 15), Int32),
            MachineOperand('swz', 'i1imm_0', Int32, None, (), Int32),
            MachineOperand('IsAsync', 'i1imm_0', Int32, None, (), Int32),
        ),
    ),
)
BUFFER_LOAD_UBYTE = MachineForm(
    'BUFFER_LOAD_UBYTE_OFFEN', 'BUFFER_LOAD_UBYTE_OFFEN_gfx90a', ('gfx942', 'gfx950'),
    ('isGFX90APlus',), ('EXEC',), '',
    'llvm.amdgcn.inst.buffer.load.ubyte.offen', defs=(), api_name='BUFFER_LOAD_UBYTE',
    load=True, store=False, access_bytes=1,
    outputs=(
        MachineOperand('vdata', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32),
    ),
    inputs=(
        MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
        MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
        MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
        MachineOperand('cpol', 'CPol_0', Int32, None, (14, 17, 15), Int32),
        MachineOperand('swz', 'i1imm_0', Int32, None, (), Int32),
    ),
)
BUFFER_LOAD_UBYTE_LDS = (
    MachineForm(
        'BUFFER_LOAD_UBYTE_LDS_OFFEN', 'BUFFER_LOAD_UBYTE_LDS_OFFEN_gfx90a', ('gfx942', 'gfx950'),
        ('isGFX90APlus',), ('EXEC', 'M0'), '',
        'llvm.amdgcn.inst.raw.ptr.buffer.load.async.lds', defs=(), api_name='BUFFER_LOAD_UBYTE_LDS',
        load=True, store=True, access_bytes=1,
        inputs=(
            MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
            MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
            MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
            MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
            MachineOperand('cpol', 'CPol_0', Int32, None, (14, 17, 15), Int32),
            MachineOperand('swz', 'i1imm_0', Int32, None, (), Int32),
            MachineOperand('IsAsync', 'i1imm_0', Int32, None, (), Int32),
        ),
    ),
    MachineForm(
        'BUFFER_LOAD_UBYTE_LDS_OFFSET', 'BUFFER_LOAD_UBYTE_LDS_OFFSET_gfx90a', ('gfx942', 'gfx950'),
        ('isGFX90APlus',), ('EXEC', 'M0'), '',
        'llvm.amdgcn.inst.raw.ptr.buffer.load.async.lds', defs=(), api_name='BUFFER_LOAD_UBYTE_LDS',
        load=True, store=True, access_bytes=1,
        inputs=(
            MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
            MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
            MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
            MachineOperand('cpol', 'CPol_0', Int32, None, (14, 17, 15), Int32),
            MachineOperand('swz', 'i1imm_0', Int32, None, (), Int32),
            MachineOperand('IsAsync', 'i1imm_0', Int32, None, (), Int32),
        ),
    ),
)
BUFFER_LOAD_USHORT = MachineForm(
    'BUFFER_LOAD_USHORT_OFFEN', 'BUFFER_LOAD_USHORT_OFFEN_gfx90a', ('gfx942', 'gfx950'),
    ('isGFX90APlus',), ('EXEC',), '',
    'llvm.amdgcn.inst.buffer.load.ushort.offen', defs=(), api_name='BUFFER_LOAD_USHORT',
    load=True, store=False, access_bytes=2,
    outputs=(
        MachineOperand('vdata', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32),
    ),
    inputs=(
        MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
        MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
        MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
        MachineOperand('cpol', 'CPol_0', Int32, None, (14, 17, 15), Int32),
        MachineOperand('swz', 'i1imm_0', Int32, None, (), Int32),
    ),
)
BUFFER_LOAD_USHORT_LDS = (
    MachineForm(
        'BUFFER_LOAD_USHORT_LDS_OFFEN', 'BUFFER_LOAD_USHORT_LDS_OFFEN_gfx90a', ('gfx942', 'gfx950'),
        ('isGFX90APlus',), ('EXEC', 'M0'), '',
        'llvm.amdgcn.inst.raw.ptr.buffer.load.async.lds', defs=(), api_name='BUFFER_LOAD_USHORT_LDS',
        load=True, store=True, access_bytes=2,
        inputs=(
            MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
            MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
            MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
            MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
            MachineOperand('cpol', 'CPol_0', Int32, None, (14, 17, 15), Int32),
            MachineOperand('swz', 'i1imm_0', Int32, None, (), Int32),
            MachineOperand('IsAsync', 'i1imm_0', Int32, None, (), Int32),
        ),
    ),
    MachineForm(
        'BUFFER_LOAD_USHORT_LDS_OFFSET', 'BUFFER_LOAD_USHORT_LDS_OFFSET_gfx90a', ('gfx942', 'gfx950'),
        ('isGFX90APlus',), ('EXEC', 'M0'), '',
        'llvm.amdgcn.inst.raw.ptr.buffer.load.async.lds', defs=(), api_name='BUFFER_LOAD_USHORT_LDS',
        load=True, store=True, access_bytes=2,
        inputs=(
            MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
            MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
            MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
            MachineOperand('cpol', 'CPol_0', Int32, None, (14, 17, 15), Int32),
            MachineOperand('swz', 'i1imm_0', Int32, None, (), Int32),
            MachineOperand('IsAsync', 'i1imm_0', Int32, None, (), Int32),
        ),
    ),
)
BUFFER_STORE_BYTE = MachineForm(
    'BUFFER_STORE_BYTE_OFFEN', 'BUFFER_STORE_BYTE_OFFEN_gfx90a', ('gfx942', 'gfx950'),
    ('NotUseRealTrue16Insts', 'isGFX90APlus'), ('EXEC',), '',
    'llvm.amdgcn.inst.buffer.store.byte.offen', defs=(), api_name='BUFFER_STORE_BYTE',
    load=False, store=True, access_bytes=1,
    inputs=(
        MachineOperand('vdata', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32),
        MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
        MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
        MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
        MachineOperand('cpol', 'CPol_0', Int32, None, (14, 17, 15), Int32),
        MachineOperand('swz', 'i1imm_0', Int32, None, (), Int32),
    ),
)
BUFFER_STORE_DWORD = MachineForm(
    'BUFFER_STORE_DWORD_OFFEN', 'BUFFER_STORE_DWORD_OFFEN_gfx90a', ('gfx942', 'gfx950'),
    ('isGFX90APlus',), ('EXEC',), '',
    'llvm.amdgcn.inst.buffer.store.dword.offen', defs=(), api_name='BUFFER_STORE_DWORD',
    load=False, store=True, access_bytes=4,
    inputs=(
        MachineOperand('vdata', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32),
        MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
        MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
        MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
        MachineOperand('cpol', 'CPol_0', Int32, None, (14, 17, 15), Int32),
        MachineOperand('swz', 'i1imm_0', Int32, None, (), Int32),
    ),
)
BUFFER_STORE_DWORDX2 = MachineForm(
    'BUFFER_STORE_DWORDX2_OFFEN', 'BUFFER_STORE_DWORDX2_OFFEN_gfx90a', ('gfx942', 'gfx950'),
    ('isGFX90APlus',), ('EXEC',), '',
    'llvm.amdgcn.inst.buffer.store.dwordx2.offen', defs=(), api_name='BUFFER_STORE_DWORDX2',
    load=False, store=True, access_bytes=8,
    inputs=(
        MachineOperand('vdata', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32x2),
        MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
        MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
        MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
        MachineOperand('cpol', 'CPol_0', Int32, None, (14, 17, 15), Int32),
        MachineOperand('swz', 'i1imm_0', Int32, None, (), Int32),
    ),
)
BUFFER_STORE_DWORDX3 = MachineForm(
    'BUFFER_STORE_DWORDX3_OFFEN', 'BUFFER_STORE_DWORDX3_OFFEN_gfx90a', ('gfx942', 'gfx950'),
    ('isGFX90APlus',), ('EXEC',), '',
    'llvm.amdgcn.inst.buffer.store.dwordx3.offen', defs=(), api_name='BUFFER_STORE_DWORDX3',
    load=False, store=True, access_bytes=12,
    inputs=(
        MachineOperand('vdata', 'AVLdSt_96', Int32x3, 'AV_LdSt_96_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32x3),
        MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
        MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
        MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
        MachineOperand('cpol', 'CPol_0', Int32, None, (14, 17, 15), Int32),
        MachineOperand('swz', 'i1imm_0', Int32, None, (), Int32),
    ),
)
BUFFER_STORE_DWORDX4 = MachineForm(
    'BUFFER_STORE_DWORDX4_OFFEN', 'BUFFER_STORE_DWORDX4_OFFEN_gfx90a', ('gfx942', 'gfx950'),
    ('isGFX90APlus',), ('EXEC',), '',
    'llvm.amdgcn.inst.buffer.store.dwordx4.offen', defs=(), api_name='BUFFER_STORE_DWORDX4',
    load=False, store=True, access_bytes=16,
    inputs=(
        MachineOperand('vdata', 'AVLdSt_128', Int32x4, 'AV_LdSt_128_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32x4),
        MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
        MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
        MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
        MachineOperand('cpol', 'CPol_0', Int32, None, (14, 17, 15), Int32),
        MachineOperand('swz', 'i1imm_0', Int32, None, (), Int32),
    ),
)
BUFFER_STORE_SHORT = MachineForm(
    'BUFFER_STORE_SHORT_OFFEN', 'BUFFER_STORE_SHORT_OFFEN_gfx90a', ('gfx942', 'gfx950'),
    ('NotUseRealTrue16Insts', 'isGFX90APlus'), ('EXEC',), '',
    'llvm.amdgcn.inst.buffer.store.short.offen', defs=(), api_name='BUFFER_STORE_SHORT',
    load=False, store=True, access_bytes=2,
    inputs=(
        MachineOperand('vdata', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32),
        MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
        MachineOperand('srsrc', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (48, 49, 50, 51, 52), Int32x4),
        MachineOperand('soffset', 'SCSrc_b32', Int32, 'SReg_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), Int32),
        MachineOperand('cpol', 'CPol_0', Int32, None, (14, 17, 15), Int32),
        MachineOperand('swz', 'i1imm_0', Int32, None, (), Int32),
    ),
)
DS_ADD_F32 = MachineForm(
    'DS_ADD_F32_gfx9', 'DS_ADD_F32_vi_gfx9', ('gfx942', 'gfx950'),
    ('HasLDSFPAtomicAddF32', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.add.f32.gfx9', defs=(), api_name='DS_ADD_F32',
    load=True, store=True, access_bytes=4,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_ADD_F64 = MachineForm(
    'DS_ADD_F64', 'DS_ADD_F64_vi', ('gfx942', 'gfx950'),
    ('HasLdsAtomicAddF64', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.add.f64', defs=(), api_name='DS_ADD_F64',
    load=True, store=True, access_bytes=8,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_ADD_RTN_F32 = MachineForm(
    'DS_ADD_RTN_F32_gfx9', 'DS_ADD_RTN_F32_vi_gfx9', ('gfx942', 'gfx950'),
    ('HasLDSFPAtomicAddF32', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.add.rtn.f32.gfx9', defs=(), api_name='DS_ADD_RTN_F32',
    load=True, store=True, access_bytes=4,
    outputs=(
        MachineOperand('vdst', 'VGPROp_32', Int32, 'VGPR_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_32', Int32, 'VGPR_32', (40, 41, 42, 43, 44, 45, 46, 47), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_ADD_RTN_F64 = MachineForm(
    'DS_ADD_RTN_F64', 'DS_ADD_RTN_F64_vi', ('gfx942', 'gfx950'),
    ('HasLdsAtomicAddF64', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.add.rtn.f64', defs=(), api_name='DS_ADD_RTN_F64',
    load=True, store=True, access_bytes=8,
    outputs=(
        MachineOperand('vdst', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (56, 57, 58, 59, 60, 61, 62, 63), Int32x2),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_ADD_RTN_U32 = MachineForm(
    'DS_ADD_RTN_U32_gfx9', 'DS_ADD_RTN_U32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.add.rtn.u32.gfx9', defs=(), api_name='DS_ADD_RTN_U32',
    load=True, store=True, access_bytes=4,
    outputs=(
        MachineOperand('vdst', 'VGPROp_32', Int32, 'VGPR_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_32', Int32, 'VGPR_32', (40, 41, 42, 43, 44, 45, 46, 47), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_ADD_RTN_U64 = MachineForm(
    'DS_ADD_RTN_U64_gfx9', 'DS_ADD_RTN_U64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.add.rtn.u64.gfx9', defs=(), api_name='DS_ADD_RTN_U64',
    load=True, store=True, access_bytes=8,
    outputs=(
        MachineOperand('vdst', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (56, 57, 58, 59, 60, 61, 62, 63), Int32x2),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_ADD_U32 = MachineForm(
    'DS_ADD_U32_gfx9', 'DS_ADD_U32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.add.u32.gfx9', defs=(), api_name='DS_ADD_U32',
    load=True, store=True, access_bytes=4,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_ADD_U64 = MachineForm(
    'DS_ADD_U64_gfx9', 'DS_ADD_U64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.add.u64.gfx9', defs=(), api_name='DS_ADD_U64',
    load=True, store=True, access_bytes=8,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_AND_B32 = MachineForm(
    'DS_AND_B32_gfx9', 'DS_AND_B32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.and.b32.gfx9', defs=(), api_name='DS_AND_B32',
    load=True, store=True, access_bytes=4,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_AND_B64 = MachineForm(
    'DS_AND_B64_gfx9', 'DS_AND_B64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.and.b64.gfx9', defs=(), api_name='DS_AND_B64',
    load=True, store=True, access_bytes=8,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_AND_RTN_B32 = MachineForm(
    'DS_AND_RTN_B32_gfx9', 'DS_AND_RTN_B32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.and.rtn.b32.gfx9', defs=(), api_name='DS_AND_RTN_B32',
    load=True, store=True, access_bytes=4,
    outputs=(
        MachineOperand('vdst', 'VGPROp_32', Int32, 'VGPR_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_32', Int32, 'VGPR_32', (40, 41, 42, 43, 44, 45, 46, 47), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_AND_RTN_B64 = MachineForm(
    'DS_AND_RTN_B64_gfx9', 'DS_AND_RTN_B64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.and.rtn.b64.gfx9', defs=(), api_name='DS_AND_RTN_B64',
    load=True, store=True, access_bytes=8,
    outputs=(
        MachineOperand('vdst', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (56, 57, 58, 59, 60, 61, 62, 63), Int32x2),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_BPERMUTE_B32 = MachineForm(
    'DS_BPERMUTE_B32', 'DS_BPERMUTE_B32_vi', ('gfx942', 'gfx950'),
    ('isGFX8Plus', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.bpermute.b32', defs=(), api_name='DS_BPERMUTE_B32',
    outputs=(
        MachineOperand('vdst', 'VGPROp_32', Int32, 'VGPR_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
        MachineOperand('data0', 'VGPROp_32', Int32, 'VGPR_32', (40, 41, 42, 43, 44, 45, 46, 47), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
    ),
)
DS_CMPST_RTN_B32 = MachineForm(
    'DS_CMPST_RTN_B32_gfx9', 'DS_CMPST_RTN_B32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.cmpst.rtn.b32.gfx9', defs=(), api_name='DS_CMPST_RTN_B32',
    load=True, store=True, access_bytes=4,
    outputs=(
        MachineOperand('vdst', 'VGPROp_32', Int32, 'VGPR_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_32', Int32, 'VGPR_32', (40, 41, 42, 43, 44, 45, 46, 47), Int32),
        MachineOperand('data1', 'VGPROp_32', Int32, 'VGPR_32', (48, 49, 50, 51, 52, 53, 54, 55), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_CMPST_RTN_B64 = MachineForm(
    'DS_CMPST_RTN_B64_gfx9', 'DS_CMPST_RTN_B64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.cmpst.rtn.b64.gfx9', defs=(), api_name='DS_CMPST_RTN_B64',
    load=True, store=True, access_bytes=8,
    outputs=(
        MachineOperand('vdst', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (56, 57, 58, 59, 60, 61, 62, 63), Int32x2),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47), Int32x2),
        MachineOperand('data1', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (48, 49, 50, 51, 52, 53, 54, 55), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_DEC_RTN_U32 = MachineForm(
    'DS_DEC_RTN_U32_gfx9', 'DS_DEC_RTN_U32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.dec.rtn.u32.gfx9', defs=(), api_name='DS_DEC_RTN_U32',
    load=True, store=True, access_bytes=4,
    outputs=(
        MachineOperand('vdst', 'VGPROp_32', Int32, 'VGPR_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_32', Int32, 'VGPR_32', (40, 41, 42, 43, 44, 45, 46, 47), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_DEC_RTN_U64 = MachineForm(
    'DS_DEC_RTN_U64_gfx9', 'DS_DEC_RTN_U64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.dec.rtn.u64.gfx9', defs=(), api_name='DS_DEC_RTN_U64',
    load=True, store=True, access_bytes=8,
    outputs=(
        MachineOperand('vdst', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (56, 57, 58, 59, 60, 61, 62, 63), Int32x2),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_DEC_U32 = MachineForm(
    'DS_DEC_U32_gfx9', 'DS_DEC_U32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.dec.u32.gfx9', defs=(), api_name='DS_DEC_U32',
    load=True, store=True, access_bytes=4,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_DEC_U64 = MachineForm(
    'DS_DEC_U64_gfx9', 'DS_DEC_U64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.dec.u64.gfx9', defs=(), api_name='DS_DEC_U64',
    load=True, store=True, access_bytes=8,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_INC_RTN_U32 = MachineForm(
    'DS_INC_RTN_U32_gfx9', 'DS_INC_RTN_U32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.inc.rtn.u32.gfx9', defs=(), api_name='DS_INC_RTN_U32',
    load=True, store=True, access_bytes=4,
    outputs=(
        MachineOperand('vdst', 'VGPROp_32', Int32, 'VGPR_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_32', Int32, 'VGPR_32', (40, 41, 42, 43, 44, 45, 46, 47), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_INC_RTN_U64 = MachineForm(
    'DS_INC_RTN_U64_gfx9', 'DS_INC_RTN_U64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.inc.rtn.u64.gfx9', defs=(), api_name='DS_INC_RTN_U64',
    load=True, store=True, access_bytes=8,
    outputs=(
        MachineOperand('vdst', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (56, 57, 58, 59, 60, 61, 62, 63), Int32x2),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_INC_U32 = MachineForm(
    'DS_INC_U32_gfx9', 'DS_INC_U32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.inc.u32.gfx9', defs=(), api_name='DS_INC_U32',
    load=True, store=True, access_bytes=4,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_INC_U64 = MachineForm(
    'DS_INC_U64_gfx9', 'DS_INC_U64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.inc.u64.gfx9', defs=(), api_name='DS_INC_U64',
    load=True, store=True, access_bytes=8,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_MAX_F32 = MachineForm(
    'DS_MAX_F32_gfx9', 'DS_MAX_F32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.max.f32.gfx9', defs=(), api_name='DS_MAX_F32',
    load=True, store=True, access_bytes=4,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_MAX_F64 = MachineForm(
    'DS_MAX_F64_gfx9', 'DS_MAX_F64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.max.f64.gfx9', defs=(), api_name='DS_MAX_F64',
    load=True, store=True, access_bytes=8,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_MAX_I32 = MachineForm(
    'DS_MAX_I32_gfx9', 'DS_MAX_I32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.max.i32.gfx9', defs=(), api_name='DS_MAX_I32',
    load=True, store=True, access_bytes=4,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_MAX_I64 = MachineForm(
    'DS_MAX_I64_gfx9', 'DS_MAX_I64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.max.i64.gfx9', defs=(), api_name='DS_MAX_I64',
    load=True, store=True, access_bytes=8,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_MAX_RTN_F32 = MachineForm(
    'DS_MAX_RTN_F32_gfx9', 'DS_MAX_RTN_F32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.max.rtn.f32.gfx9', defs=(), api_name='DS_MAX_RTN_F32',
    load=True, store=True, access_bytes=4,
    outputs=(
        MachineOperand('vdst', 'VGPROp_32', Int32, 'VGPR_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_32', Int32, 'VGPR_32', (40, 41, 42, 43, 44, 45, 46, 47), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_MAX_RTN_F64 = MachineForm(
    'DS_MAX_RTN_F64_gfx9', 'DS_MAX_RTN_F64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.max.rtn.f64.gfx9', defs=(), api_name='DS_MAX_RTN_F64',
    load=True, store=True, access_bytes=8,
    outputs=(
        MachineOperand('vdst', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (56, 57, 58, 59, 60, 61, 62, 63), Int32x2),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_MAX_RTN_I32 = MachineForm(
    'DS_MAX_RTN_I32_gfx9', 'DS_MAX_RTN_I32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.max.rtn.i32.gfx9', defs=(), api_name='DS_MAX_RTN_I32',
    load=True, store=True, access_bytes=4,
    outputs=(
        MachineOperand('vdst', 'VGPROp_32', Int32, 'VGPR_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_32', Int32, 'VGPR_32', (40, 41, 42, 43, 44, 45, 46, 47), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_MAX_RTN_I64 = MachineForm(
    'DS_MAX_RTN_I64_gfx9', 'DS_MAX_RTN_I64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.max.rtn.i64.gfx9', defs=(), api_name='DS_MAX_RTN_I64',
    load=True, store=True, access_bytes=8,
    outputs=(
        MachineOperand('vdst', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (56, 57, 58, 59, 60, 61, 62, 63), Int32x2),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_MAX_RTN_U32 = MachineForm(
    'DS_MAX_RTN_U32_gfx9', 'DS_MAX_RTN_U32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.max.rtn.u32.gfx9', defs=(), api_name='DS_MAX_RTN_U32',
    load=True, store=True, access_bytes=4,
    outputs=(
        MachineOperand('vdst', 'VGPROp_32', Int32, 'VGPR_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_32', Int32, 'VGPR_32', (40, 41, 42, 43, 44, 45, 46, 47), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_MAX_RTN_U64 = MachineForm(
    'DS_MAX_RTN_U64_gfx9', 'DS_MAX_RTN_U64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.max.rtn.u64.gfx9', defs=(), api_name='DS_MAX_RTN_U64',
    load=True, store=True, access_bytes=8,
    outputs=(
        MachineOperand('vdst', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (56, 57, 58, 59, 60, 61, 62, 63), Int32x2),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_MAX_U32 = MachineForm(
    'DS_MAX_U32_gfx9', 'DS_MAX_U32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.max.u32.gfx9', defs=(), api_name='DS_MAX_U32',
    load=True, store=True, access_bytes=4,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_MAX_U64 = MachineForm(
    'DS_MAX_U64_gfx9', 'DS_MAX_U64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.max.u64.gfx9', defs=(), api_name='DS_MAX_U64',
    load=True, store=True, access_bytes=8,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_MIN_F32 = MachineForm(
    'DS_MIN_F32_gfx9', 'DS_MIN_F32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.min.f32.gfx9', defs=(), api_name='DS_MIN_F32',
    load=True, store=True, access_bytes=4,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_MIN_F64 = MachineForm(
    'DS_MIN_F64_gfx9', 'DS_MIN_F64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.min.f64.gfx9', defs=(), api_name='DS_MIN_F64',
    load=True, store=True, access_bytes=8,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_MIN_I32 = MachineForm(
    'DS_MIN_I32_gfx9', 'DS_MIN_I32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.min.i32.gfx9', defs=(), api_name='DS_MIN_I32',
    load=True, store=True, access_bytes=4,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_MIN_I64 = MachineForm(
    'DS_MIN_I64_gfx9', 'DS_MIN_I64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.min.i64.gfx9', defs=(), api_name='DS_MIN_I64',
    load=True, store=True, access_bytes=8,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_MIN_RTN_F32 = MachineForm(
    'DS_MIN_RTN_F32_gfx9', 'DS_MIN_RTN_F32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.min.rtn.f32.gfx9', defs=(), api_name='DS_MIN_RTN_F32',
    load=True, store=True, access_bytes=4,
    outputs=(
        MachineOperand('vdst', 'VGPROp_32', Int32, 'VGPR_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_32', Int32, 'VGPR_32', (40, 41, 42, 43, 44, 45, 46, 47), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_MIN_RTN_F64 = MachineForm(
    'DS_MIN_RTN_F64_gfx9', 'DS_MIN_RTN_F64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.min.rtn.f64.gfx9', defs=(), api_name='DS_MIN_RTN_F64',
    load=True, store=True, access_bytes=8,
    outputs=(
        MachineOperand('vdst', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (56, 57, 58, 59, 60, 61, 62, 63), Int32x2),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_MIN_RTN_I32 = MachineForm(
    'DS_MIN_RTN_I32_gfx9', 'DS_MIN_RTN_I32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.min.rtn.i32.gfx9', defs=(), api_name='DS_MIN_RTN_I32',
    load=True, store=True, access_bytes=4,
    outputs=(
        MachineOperand('vdst', 'VGPROp_32', Int32, 'VGPR_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_32', Int32, 'VGPR_32', (40, 41, 42, 43, 44, 45, 46, 47), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_MIN_RTN_I64 = MachineForm(
    'DS_MIN_RTN_I64_gfx9', 'DS_MIN_RTN_I64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.min.rtn.i64.gfx9', defs=(), api_name='DS_MIN_RTN_I64',
    load=True, store=True, access_bytes=8,
    outputs=(
        MachineOperand('vdst', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (56, 57, 58, 59, 60, 61, 62, 63), Int32x2),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_MIN_RTN_U32 = MachineForm(
    'DS_MIN_RTN_U32_gfx9', 'DS_MIN_RTN_U32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.min.rtn.u32.gfx9', defs=(), api_name='DS_MIN_RTN_U32',
    load=True, store=True, access_bytes=4,
    outputs=(
        MachineOperand('vdst', 'VGPROp_32', Int32, 'VGPR_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_32', Int32, 'VGPR_32', (40, 41, 42, 43, 44, 45, 46, 47), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_MIN_RTN_U64 = MachineForm(
    'DS_MIN_RTN_U64_gfx9', 'DS_MIN_RTN_U64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.min.rtn.u64.gfx9', defs=(), api_name='DS_MIN_RTN_U64',
    load=True, store=True, access_bytes=8,
    outputs=(
        MachineOperand('vdst', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (56, 57, 58, 59, 60, 61, 62, 63), Int32x2),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_MIN_U32 = MachineForm(
    'DS_MIN_U32_gfx9', 'DS_MIN_U32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.min.u32.gfx9', defs=(), api_name='DS_MIN_U32',
    load=True, store=True, access_bytes=4,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_MIN_U64 = MachineForm(
    'DS_MIN_U64_gfx9', 'DS_MIN_U64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.min.u64.gfx9', defs=(), api_name='DS_MIN_U64',
    load=True, store=True, access_bytes=8,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_OR_B32 = MachineForm(
    'DS_OR_B32_gfx9', 'DS_OR_B32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.or.b32.gfx9', defs=(), api_name='DS_OR_B32',
    load=True, store=True, access_bytes=4,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_OR_B64 = MachineForm(
    'DS_OR_B64_gfx9', 'DS_OR_B64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.or.b64.gfx9', defs=(), api_name='DS_OR_B64',
    load=True, store=True, access_bytes=8,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_OR_RTN_B32 = MachineForm(
    'DS_OR_RTN_B32_gfx9', 'DS_OR_RTN_B32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.or.rtn.b32.gfx9', defs=(), api_name='DS_OR_RTN_B32',
    load=True, store=True, access_bytes=4,
    outputs=(
        MachineOperand('vdst', 'VGPROp_32', Int32, 'VGPR_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_32', Int32, 'VGPR_32', (40, 41, 42, 43, 44, 45, 46, 47), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_OR_RTN_B64 = MachineForm(
    'DS_OR_RTN_B64_gfx9', 'DS_OR_RTN_B64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.or.rtn.b64.gfx9', defs=(), api_name='DS_OR_RTN_B64',
    load=True, store=True, access_bytes=8,
    outputs=(
        MachineOperand('vdst', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (56, 57, 58, 59, 60, 61, 62, 63), Int32x2),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_PERMUTE_B32 = MachineForm(
    'DS_PERMUTE_B32', 'DS_PERMUTE_B32_vi', ('gfx942', 'gfx950'),
    ('isGFX8Plus', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.permute.b32', defs=(), api_name='DS_PERMUTE_B32',
    outputs=(
        MachineOperand('vdst', 'VGPROp_32', Int32, 'VGPR_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
        MachineOperand('data0', 'VGPROp_32', Int32, 'VGPR_32', (40, 41, 42, 43, 44, 45, 46, 47), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
    ),
)
DS_PK_ADD_BF16 = MachineForm(
    'DS_PK_ADD_BF16', 'DS_PK_ADD_BF16_vi', ('gfx942', 'gfx950'),
    ('HasAtomicDsPkAdd16Insts', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.pk.add.bf16', defs=(), api_name='DS_PK_ADD_BF16',
    load=True, store=True, access_bytes=4,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_PK_ADD_F16 = MachineForm(
    'DS_PK_ADD_F16', 'DS_PK_ADD_F16_vi', ('gfx942', 'gfx950'),
    ('HasAtomicDsPkAdd16Insts', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.pk.add.f16', defs=(), api_name='DS_PK_ADD_F16',
    load=True, store=True, access_bytes=4,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_PK_ADD_RTN_BF16 = MachineForm(
    'DS_PK_ADD_RTN_BF16', 'DS_PK_ADD_RTN_BF16_vi', ('gfx942', 'gfx950'),
    ('HasAtomicDsPkAdd16Insts', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.pk.add.rtn.bf16', defs=(), api_name='DS_PK_ADD_RTN_BF16',
    load=True, store=True, access_bytes=4,
    outputs=(
        MachineOperand('vdst', 'VGPROp_32', Int32, 'VGPR_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_32', Int32, 'VGPR_32', (40, 41, 42, 43, 44, 45, 46, 47), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_PK_ADD_RTN_F16 = MachineForm(
    'DS_PK_ADD_RTN_F16', 'DS_PK_ADD_RTN_F16_vi', ('gfx942', 'gfx950'),
    ('HasAtomicDsPkAdd16Insts', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.pk.add.rtn.f16', defs=(), api_name='DS_PK_ADD_RTN_F16',
    load=True, store=True, access_bytes=4,
    outputs=(
        MachineOperand('vdst', 'VGPROp_32', Int32, 'VGPR_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_32', Int32, 'VGPR_32', (40, 41, 42, 43, 44, 45, 46, 47), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_READ_B128 = MachineForm(
    'DS_READ_B128_gfx9', 'DS_READ_B128_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX7Plus', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.read.b128.gfx9', defs=(), api_name='DS_READ_B128',
    load=True, store=False, access_bytes=16,
    outputs=(
        MachineOperand('vdst', 'AVLdSt_128', Int32x4, 'AV_LdSt_128_AlignTarget', (56, 57, 58, 59, 60, 61, 62, 63, 25), Int32x4),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_READ_B32 = MachineForm(
    'DS_READ_B32_gfx9', 'DS_READ_B32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.read.b32.gfx9', defs=(), api_name='DS_READ_B32',
    load=True, store=False, access_bytes=4,
    outputs=(
        MachineOperand('vdst', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (56, 57, 58, 59, 60, 61, 62, 63, 25), Int32),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_READ_B64 = MachineForm(
    'DS_READ_B64_gfx9', 'DS_READ_B64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.read.b64.gfx9', defs=(), api_name='DS_READ_B64',
    load=True, store=False, access_bytes=8,
    outputs=(
        MachineOperand('vdst', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (56, 57, 58, 59, 60, 61, 62, 63, 25), Int32x2),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_READ_B64_TR_B16 = MachineForm(
    'DS_READ_B64_TR_B16', 'DS_READ_B64_TR_B16_vi', ('gfx950',),
    ('HasGFX950Insts', 'isWave64', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.read.b64.tr.b16', defs=(), api_name='DS_READ_B64_TR_B16',
    load=True, store=False, access_bytes=8,
    outputs=(
        MachineOperand('vdst', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (56, 57, 58, 59, 60, 61, 62, 63, 25), Int32x2),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_READ_B64_TR_B4 = MachineForm(
    'DS_READ_B64_TR_B4', 'DS_READ_B64_TR_B4_vi', ('gfx950',),
    ('HasGFX950Insts', 'isWave64', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.read.b64.tr.b4', defs=(), api_name='DS_READ_B64_TR_B4',
    load=True, store=False, access_bytes=8,
    outputs=(
        MachineOperand('vdst', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (56, 57, 58, 59, 60, 61, 62, 63, 25), Int32x2),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_READ_B64_TR_B8 = MachineForm(
    'DS_READ_B64_TR_B8', 'DS_READ_B64_TR_B8_vi', ('gfx950',),
    ('HasGFX950Insts', 'isWave64', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.read.b64.tr.b8', defs=(), api_name='DS_READ_B64_TR_B8',
    load=True, store=False, access_bytes=8,
    outputs=(
        MachineOperand('vdst', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (56, 57, 58, 59, 60, 61, 62, 63, 25), Int32x2),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_READ_B96 = MachineForm(
    'DS_READ_B96_gfx9', 'DS_READ_B96_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX7Plus', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.read.b96.gfx9', defs=(), api_name='DS_READ_B96',
    load=True, store=False, access_bytes=12,
    outputs=(
        MachineOperand('vdst', 'AVLdSt_96', Int32x3, 'AV_LdSt_96_AlignTarget', (56, 57, 58, 59, 60, 61, 62, 63, 25), Int32x3),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_READ_B96_TR_B6 = MachineForm(
    'DS_READ_B96_TR_B6', 'DS_READ_B96_TR_B6_vi', ('gfx950',),
    ('HasGFX950Insts', 'isWave64', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.read.b96.tr.b6', defs=(), api_name='DS_READ_B96_TR_B6',
    load=True, store=False, access_bytes=12,
    outputs=(
        MachineOperand('vdst', 'AVLdSt_96_Align1', Int32x3, 'AV_LdSt_96_Align1', (56, 57, 58, 59, 60, 61, 62, 63, 25), Int32x3),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_READ_I16 = MachineForm(
    'DS_READ_I16_gfx9', 'DS_READ_I16_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.read.i16.gfx9', defs=(), api_name='DS_READ_I16',
    load=True, store=False, access_bytes=2,
    outputs=(
        MachineOperand('vdst', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (56, 57, 58, 59, 60, 61, 62, 63, 25), Int32),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_READ_I8 = MachineForm(
    'DS_READ_I8_gfx9', 'DS_READ_I8_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.read.i8.gfx9', defs=(), api_name='DS_READ_I8',
    load=True, store=False, access_bytes=1,
    outputs=(
        MachineOperand('vdst', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (56, 57, 58, 59, 60, 61, 62, 63, 25), Int32),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_READ_U16 = MachineForm(
    'DS_READ_U16_gfx9', 'DS_READ_U16_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.read.u16.gfx9', defs=(), api_name='DS_READ_U16',
    load=True, store=False, access_bytes=2,
    outputs=(
        MachineOperand('vdst', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (56, 57, 58, 59, 60, 61, 62, 63, 25), Int32),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_READ_U8 = MachineForm(
    'DS_READ_U8_gfx9', 'DS_READ_U8_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.read.u8.gfx9', defs=(), api_name='DS_READ_U8',
    load=True, store=False, access_bytes=1,
    outputs=(
        MachineOperand('vdst', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (56, 57, 58, 59, 60, 61, 62, 63, 25), Int32),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_SUB_RTN_U32 = MachineForm(
    'DS_SUB_RTN_U32_gfx9', 'DS_SUB_RTN_U32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.sub.rtn.u32.gfx9', defs=(), api_name='DS_SUB_RTN_U32',
    load=True, store=True, access_bytes=4,
    outputs=(
        MachineOperand('vdst', 'VGPROp_32', Int32, 'VGPR_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_32', Int32, 'VGPR_32', (40, 41, 42, 43, 44, 45, 46, 47), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_SUB_RTN_U64 = MachineForm(
    'DS_SUB_RTN_U64_gfx9', 'DS_SUB_RTN_U64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.sub.rtn.u64.gfx9', defs=(), api_name='DS_SUB_RTN_U64',
    load=True, store=True, access_bytes=8,
    outputs=(
        MachineOperand('vdst', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (56, 57, 58, 59, 60, 61, 62, 63), Int32x2),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_SUB_U32 = MachineForm(
    'DS_SUB_U32_gfx9', 'DS_SUB_U32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.sub.u32.gfx9', defs=(), api_name='DS_SUB_U32',
    load=True, store=True, access_bytes=4,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_SUB_U64 = MachineForm(
    'DS_SUB_U64_gfx9', 'DS_SUB_U64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.sub.u64.gfx9', defs=(), api_name='DS_SUB_U64',
    load=True, store=True, access_bytes=8,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_SWIZZLE_B32 = MachineForm(
    'DS_SWIZZLE_B32', 'DS_SWIZZLE_B32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.swizzle.b32', defs=(), api_name='DS_SWIZZLE_B32',
    outputs=(
        MachineOperand('vdst', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (56, 57, 58, 59, 60, 61, 62, 63, 25), Int32),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32),
        MachineOperand('offset', 'Swizzle', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_WRITE_B128 = MachineForm(
    'DS_WRITE_B128_gfx9', 'DS_WRITE_B128_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX7Plus', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.write.b128.gfx9', defs=(), api_name='DS_WRITE_B128',
    load=False, store=True, access_bytes=16,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_128', Int32x4, 'AV_LdSt_128_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32x4),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_WRITE_B16 = MachineForm(
    'DS_WRITE_B16_gfx9', 'DS_WRITE_B16_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.write.b16.gfx9', defs=(), api_name='DS_WRITE_B16',
    load=False, store=True, access_bytes=2,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_WRITE_B32 = MachineForm(
    'DS_WRITE_B32_gfx9', 'DS_WRITE_B32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.write.b32.gfx9', defs=(), api_name='DS_WRITE_B32',
    load=False, store=True, access_bytes=4,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_WRITE_B64 = MachineForm(
    'DS_WRITE_B64_gfx9', 'DS_WRITE_B64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.write.b64.gfx9', defs=(), api_name='DS_WRITE_B64',
    load=False, store=True, access_bytes=8,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_WRITE_B8 = MachineForm(
    'DS_WRITE_B8_gfx9', 'DS_WRITE_B8_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.write.b8.gfx9', defs=(), api_name='DS_WRITE_B8',
    load=False, store=True, access_bytes=1,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_WRITE_B96 = MachineForm(
    'DS_WRITE_B96_gfx9', 'DS_WRITE_B96_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX7Plus', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.write.b96.gfx9', defs=(), api_name='DS_WRITE_B96',
    load=False, store=True, access_bytes=12,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_96', Int32x3, 'AV_LdSt_96_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32x3),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_WRXCHG_RTN_B32 = MachineForm(
    'DS_WRXCHG_RTN_B32_gfx9', 'DS_WRXCHG_RTN_B32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.wrxchg.rtn.b32.gfx9', defs=(), api_name='DS_WRXCHG_RTN_B32',
    load=True, store=True, access_bytes=4,
    outputs=(
        MachineOperand('vdst', 'VGPROp_32', Int32, 'VGPR_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_32', Int32, 'VGPR_32', (40, 41, 42, 43, 44, 45, 46, 47), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_WRXCHG_RTN_B64 = MachineForm(
    'DS_WRXCHG_RTN_B64_gfx9', 'DS_WRXCHG_RTN_B64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.wrxchg.rtn.b64.gfx9', defs=(), api_name='DS_WRXCHG_RTN_B64',
    load=True, store=True, access_bytes=8,
    outputs=(
        MachineOperand('vdst', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (56, 57, 58, 59, 60, 61, 62, 63), Int32x2),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_XOR_B32 = MachineForm(
    'DS_XOR_B32_gfx9', 'DS_XOR_B32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.xor.b32.gfx9', defs=(), api_name='DS_XOR_B32',
    load=True, store=True, access_bytes=4,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_XOR_B64 = MachineForm(
    'DS_XOR_B64_gfx9', 'DS_XOR_B64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.xor.b64.gfx9', defs=(), api_name='DS_XOR_B64',
    load=True, store=True, access_bytes=8,
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 25), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_XOR_RTN_B32 = MachineForm(
    'DS_XOR_RTN_B32_gfx9', 'DS_XOR_RTN_B32_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.xor.rtn.b32.gfx9', defs=(), api_name='DS_XOR_RTN_B32',
    load=True, store=True, access_bytes=4,
    outputs=(
        MachineOperand('vdst', 'VGPROp_32', Int32, 'VGPR_32', (56, 57, 58, 59, 60, 61, 62, 63), Int32),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_32', Int32, 'VGPR_32', (40, 41, 42, 43, 44, 45, 46, 47), Int32),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
DS_XOR_RTN_B64 = MachineForm(
    'DS_XOR_RTN_B64_gfx9', 'DS_XOR_RTN_B64_vi_gfx9', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.ds.xor.rtn.b64.gfx9', defs=(), api_name='DS_XOR_RTN_B64',
    load=True, store=True, access_bytes=8,
    outputs=(
        MachineOperand('vdst', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (56, 57, 58, 59, 60, 61, 62, 63), Int32x2),
    ),
    inputs=(
        MachineOperand('addr', 'VGPROp_32', Ptr.LDS, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.LDS),
        MachineOperand('data0', 'VGPROp_64', Int32x2, 'VReg_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47), Int32x2),
        MachineOperand('offset', 'Offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
        MachineOperand('gds', 'gds', Int32, None, (16,), Int32),
    ),
)
GLOBAL_LOAD_DWORD = MachineForm(
    'GLOBAL_LOAD_DWORD', 'GLOBAL_LOAD_DWORD_vi', ('gfx942', 'gfx950'),
    ('HasFlatGlobalInsts', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.global.load.dword', defs=(), api_name='GLOBAL_LOAD_DWORD',
    load=True, store=False, access_bytes=4,
    outputs=(
        MachineOperand('vdst', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (56, 57, 58, 59, 60, 61, 62, 63, 55), Int32),
    ),
    inputs=(
        MachineOperand('vaddr', 'VGPROp_64', Ptr.GLOBAL, 'VReg_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.GLOBAL, isa_field='addr'),
        MachineOperand('offset', 'flat_offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), Int32),
        MachineOperand('cpol', 'CPol_0', Int32, None, (16, 17, 25), Int32),
    ),
)
GLOBAL_LOAD_DWORDX2 = MachineForm(
    'GLOBAL_LOAD_DWORDX2', 'GLOBAL_LOAD_DWORDX2_vi', ('gfx942', 'gfx950'),
    ('HasFlatGlobalInsts', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.global.load.dwordx2', defs=(), api_name='GLOBAL_LOAD_DWORDX2',
    load=True, store=False, access_bytes=8,
    outputs=(
        MachineOperand('vdst', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (56, 57, 58, 59, 60, 61, 62, 63, 55), Int32x2),
    ),
    inputs=(
        MachineOperand('vaddr', 'VGPROp_64', Ptr.GLOBAL, 'VReg_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.GLOBAL, isa_field='addr'),
        MachineOperand('offset', 'flat_offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), Int32),
        MachineOperand('cpol', 'CPol_0', Int32, None, (16, 17, 25), Int32),
    ),
)
GLOBAL_LOAD_DWORDX3 = MachineForm(
    'GLOBAL_LOAD_DWORDX3', 'GLOBAL_LOAD_DWORDX3_vi', ('gfx942', 'gfx950'),
    ('HasFlatGlobalInsts', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.global.load.dwordx3', defs=(), api_name='GLOBAL_LOAD_DWORDX3',
    load=True, store=False, access_bytes=12,
    outputs=(
        MachineOperand('vdst', 'AVLdSt_96', Int32x3, 'AV_LdSt_96_AlignTarget', (56, 57, 58, 59, 60, 61, 62, 63, 55), Int32x3),
    ),
    inputs=(
        MachineOperand('vaddr', 'VGPROp_64', Ptr.GLOBAL, 'VReg_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.GLOBAL, isa_field='addr'),
        MachineOperand('offset', 'flat_offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), Int32),
        MachineOperand('cpol', 'CPol_0', Int32, None, (16, 17, 25), Int32),
    ),
)
GLOBAL_LOAD_DWORDX4 = MachineForm(
    'GLOBAL_LOAD_DWORDX4', 'GLOBAL_LOAD_DWORDX4_vi', ('gfx942', 'gfx950'),
    ('HasFlatGlobalInsts', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.global.load.dwordx4', defs=(), api_name='GLOBAL_LOAD_DWORDX4',
    load=True, store=False, access_bytes=16,
    outputs=(
        MachineOperand('vdst', 'AVLdSt_128', Int32x4, 'AV_LdSt_128_AlignTarget', (56, 57, 58, 59, 60, 61, 62, 63, 55), Int32x4),
    ),
    inputs=(
        MachineOperand('vaddr', 'VGPROp_64', Ptr.GLOBAL, 'VReg_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.GLOBAL, isa_field='addr'),
        MachineOperand('offset', 'flat_offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), Int32),
        MachineOperand('cpol', 'CPol_0', Int32, None, (16, 17, 25), Int32),
    ),
)
GLOBAL_LOAD_LDS_DWORD = (
    MachineForm(
        'GLOBAL_LOAD_LDS_DWORD', 'GLOBAL_LOAD_LDS_DWORD_gfx940', ('gfx942', 'gfx950'),
        ('HasFlatGlobalInsts', 'isGFX940Plus'), ('M0', 'EXEC'), '',
        'llvm.amdgcn.inst.global.load.async.lds', defs=(), api_name='GLOBAL_LOAD_LDS_DWORD',
        load=True, store=True, access_bytes=4,
        inputs=(
            MachineOperand('vaddr', 'VGPROp_64', Ptr.GLOBAL, 'VReg_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.GLOBAL, isa_field='addr'),
            MachineOperand('offset', 'flat_offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), Int32),
            MachineOperand('cpol', 'CPol_0', Int32, None, (16, 17, 25), Int32),
            MachineOperand('IsAsync', 'i1imm_0', Int32, None, (), Int32),
        ),
    ),
    MachineForm(
        'GLOBAL_LOAD_LDS_DWORD_SADDR', 'GLOBAL_LOAD_LDS_DWORD_SADDR_gfx940', ('gfx942', 'gfx950'),
        ('HasFlatGlobalInsts', 'isGFX940Plus'), ('M0', 'EXEC'), '',
        'llvm.amdgcn.inst.global.load.async.lds', defs=(), api_name='GLOBAL_LOAD_LDS_DWORD',
        load=True, store=True, access_bytes=4,
        inputs=(
            MachineOperand('saddr', 'SReg_64', Int32x2, 'SReg_64', (48, 49, 50, 51, 52, 53, 54), Int32x2),
            MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32, isa_field='addr'),
            MachineOperand('offset', 'flat_offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), Int32),
            MachineOperand('cpol', 'CPol_0', Int32, None, (16, 17, 25), Int32),
            MachineOperand('IsAsync', 'i1imm_0', Int32, None, (), Int32),
        ),
    ),
)
GLOBAL_LOAD_LDS_DWORDX3 = (
    MachineForm(
        'GLOBAL_LOAD_LDS_DWORDX3', 'GLOBAL_LOAD_LDS_DWORDX3_gfx940', ('gfx950',),
        ('HasGFX950Insts', 'isGFX940Plus'), ('M0', 'EXEC'), '',
        'llvm.amdgcn.inst.global.load.async.lds', defs=(), api_name='GLOBAL_LOAD_LDS_DWORDX3',
        load=True, store=True, access_bytes=12,
        inputs=(
            MachineOperand('vaddr', 'VGPROp_64', Ptr.GLOBAL, 'VReg_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.GLOBAL, isa_field='addr'),
            MachineOperand('offset', 'flat_offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), Int32),
            MachineOperand('cpol', 'CPol_0', Int32, None, (16, 17, 25), Int32),
            MachineOperand('IsAsync', 'i1imm_0', Int32, None, (), Int32),
        ),
    ),
    MachineForm(
        'GLOBAL_LOAD_LDS_DWORDX3_SADDR', 'GLOBAL_LOAD_LDS_DWORDX3_SADDR_gfx940', ('gfx950',),
        ('HasGFX950Insts', 'isGFX940Plus'), ('M0', 'EXEC'), '',
        'llvm.amdgcn.inst.global.load.async.lds', defs=(), api_name='GLOBAL_LOAD_LDS_DWORDX3',
        load=True, store=True, access_bytes=12,
        inputs=(
            MachineOperand('saddr', 'SReg_64', Int32x2, 'SReg_64', (48, 49, 50, 51, 52, 53, 54), Int32x2),
            MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32, isa_field='addr'),
            MachineOperand('offset', 'flat_offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), Int32),
            MachineOperand('cpol', 'CPol_0', Int32, None, (16, 17, 25), Int32),
            MachineOperand('IsAsync', 'i1imm_0', Int32, None, (), Int32),
        ),
    ),
)
GLOBAL_LOAD_LDS_DWORDX4 = (
    MachineForm(
        'GLOBAL_LOAD_LDS_DWORDX4', 'GLOBAL_LOAD_LDS_DWORDX4_gfx940', ('gfx950',),
        ('HasGFX950Insts', 'isGFX940Plus'), ('M0', 'EXEC'), '',
        'llvm.amdgcn.inst.global.load.async.lds', defs=(), api_name='GLOBAL_LOAD_LDS_DWORDX4',
        load=True, store=True, access_bytes=16,
        inputs=(
            MachineOperand('vaddr', 'VGPROp_64', Ptr.GLOBAL, 'VReg_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.GLOBAL, isa_field='addr'),
            MachineOperand('offset', 'flat_offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), Int32),
            MachineOperand('cpol', 'CPol_0', Int32, None, (16, 17, 25), Int32),
            MachineOperand('IsAsync', 'i1imm_0', Int32, None, (), Int32),
        ),
    ),
    MachineForm(
        'GLOBAL_LOAD_LDS_DWORDX4_SADDR', 'GLOBAL_LOAD_LDS_DWORDX4_SADDR_gfx940', ('gfx950',),
        ('HasGFX950Insts', 'isGFX940Plus'), ('M0', 'EXEC'), '',
        'llvm.amdgcn.inst.global.load.async.lds', defs=(), api_name='GLOBAL_LOAD_LDS_DWORDX4',
        load=True, store=True, access_bytes=16,
        inputs=(
            MachineOperand('saddr', 'SReg_64', Int32x2, 'SReg_64', (48, 49, 50, 51, 52, 53, 54), Int32x2),
            MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32, isa_field='addr'),
            MachineOperand('offset', 'flat_offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), Int32),
            MachineOperand('cpol', 'CPol_0', Int32, None, (16, 17, 25), Int32),
            MachineOperand('IsAsync', 'i1imm_0', Int32, None, (), Int32),
        ),
    ),
)
GLOBAL_LOAD_LDS_UBYTE = (
    MachineForm(
        'GLOBAL_LOAD_LDS_UBYTE', 'GLOBAL_LOAD_LDS_UBYTE_gfx940', ('gfx942', 'gfx950'),
        ('HasFlatGlobalInsts', 'isGFX940Plus'), ('M0', 'EXEC'), '',
        'llvm.amdgcn.inst.global.load.async.lds', defs=(), api_name='GLOBAL_LOAD_LDS_UBYTE',
        load=True, store=True, access_bytes=1,
        inputs=(
            MachineOperand('vaddr', 'VGPROp_64', Ptr.GLOBAL, 'VReg_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.GLOBAL, isa_field='addr'),
            MachineOperand('offset', 'flat_offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), Int32),
            MachineOperand('cpol', 'CPol_0', Int32, None, (16, 17, 25), Int32),
            MachineOperand('IsAsync', 'i1imm_0', Int32, None, (), Int32),
        ),
    ),
    MachineForm(
        'GLOBAL_LOAD_LDS_UBYTE_SADDR', 'GLOBAL_LOAD_LDS_UBYTE_SADDR_gfx940', ('gfx942', 'gfx950'),
        ('HasFlatGlobalInsts', 'isGFX940Plus'), ('M0', 'EXEC'), '',
        'llvm.amdgcn.inst.global.load.async.lds', defs=(), api_name='GLOBAL_LOAD_LDS_UBYTE',
        load=True, store=True, access_bytes=1,
        inputs=(
            MachineOperand('saddr', 'SReg_64', Int32x2, 'SReg_64', (48, 49, 50, 51, 52, 53, 54), Int32x2),
            MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32, isa_field='addr'),
            MachineOperand('offset', 'flat_offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), Int32),
            MachineOperand('cpol', 'CPol_0', Int32, None, (16, 17, 25), Int32),
            MachineOperand('IsAsync', 'i1imm_0', Int32, None, (), Int32),
        ),
    ),
)
GLOBAL_LOAD_LDS_USHORT = (
    MachineForm(
        'GLOBAL_LOAD_LDS_USHORT', 'GLOBAL_LOAD_LDS_USHORT_gfx940', ('gfx942', 'gfx950'),
        ('HasFlatGlobalInsts', 'isGFX940Plus'), ('M0', 'EXEC'), '',
        'llvm.amdgcn.inst.global.load.async.lds', defs=(), api_name='GLOBAL_LOAD_LDS_USHORT',
        load=True, store=True, access_bytes=2,
        inputs=(
            MachineOperand('vaddr', 'VGPROp_64', Ptr.GLOBAL, 'VReg_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.GLOBAL, isa_field='addr'),
            MachineOperand('offset', 'flat_offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), Int32),
            MachineOperand('cpol', 'CPol_0', Int32, None, (16, 17, 25), Int32),
            MachineOperand('IsAsync', 'i1imm_0', Int32, None, (), Int32),
        ),
    ),
    MachineForm(
        'GLOBAL_LOAD_LDS_USHORT_SADDR', 'GLOBAL_LOAD_LDS_USHORT_SADDR_gfx940', ('gfx942', 'gfx950'),
        ('HasFlatGlobalInsts', 'isGFX940Plus'), ('M0', 'EXEC'), '',
        'llvm.amdgcn.inst.global.load.async.lds', defs=(), api_name='GLOBAL_LOAD_LDS_USHORT',
        load=True, store=True, access_bytes=2,
        inputs=(
            MachineOperand('saddr', 'SReg_64', Int32x2, 'SReg_64', (48, 49, 50, 51, 52, 53, 54), Int32x2),
            MachineOperand('vaddr', 'VGPROp_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39), Int32, isa_field='addr'),
            MachineOperand('offset', 'flat_offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), Int32),
            MachineOperand('cpol', 'CPol_0', Int32, None, (16, 17, 25), Int32),
            MachineOperand('IsAsync', 'i1imm_0', Int32, None, (), Int32),
        ),
    ),
)
GLOBAL_LOAD_UBYTE = MachineForm(
    'GLOBAL_LOAD_UBYTE', 'GLOBAL_LOAD_UBYTE_vi', ('gfx942', 'gfx950'),
    ('HasFlatGlobalInsts', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.global.load.ubyte', defs=(), api_name='GLOBAL_LOAD_UBYTE',
    load=True, store=False, access_bytes=1,
    outputs=(
        MachineOperand('vdst', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (56, 57, 58, 59, 60, 61, 62, 63, 55), Int32),
    ),
    inputs=(
        MachineOperand('vaddr', 'VGPROp_64', Ptr.GLOBAL, 'VReg_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.GLOBAL, isa_field='addr'),
        MachineOperand('offset', 'flat_offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), Int32),
        MachineOperand('cpol', 'CPol_0', Int32, None, (16, 17, 25), Int32),
    ),
)
GLOBAL_LOAD_USHORT = MachineForm(
    'GLOBAL_LOAD_USHORT', 'GLOBAL_LOAD_USHORT_vi', ('gfx942', 'gfx950'),
    ('HasFlatGlobalInsts', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.global.load.ushort', defs=(), api_name='GLOBAL_LOAD_USHORT',
    load=True, store=False, access_bytes=2,
    outputs=(
        MachineOperand('vdst', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (56, 57, 58, 59, 60, 61, 62, 63, 55), Int32),
    ),
    inputs=(
        MachineOperand('vaddr', 'VGPROp_64', Ptr.GLOBAL, 'VReg_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.GLOBAL, isa_field='addr'),
        MachineOperand('offset', 'flat_offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), Int32),
        MachineOperand('cpol', 'CPol_0', Int32, None, (16, 17, 25), Int32),
    ),
)
GLOBAL_STORE_BYTE = MachineForm(
    'GLOBAL_STORE_BYTE', 'GLOBAL_STORE_BYTE_vi', ('gfx942', 'gfx950'),
    ('HasFlatGlobalInsts', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.global.store.byte', defs=(), api_name='GLOBAL_STORE_BYTE',
    load=False, store=True, access_bytes=1,
    inputs=(
        MachineOperand('vaddr', 'VGPROp_64', Ptr.GLOBAL, 'VReg_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.GLOBAL, isa_field='addr'),
        MachineOperand('vdata', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32, isa_field='data'),
        MachineOperand('offset', 'flat_offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), Int32),
        MachineOperand('cpol', 'CPol_0', Int32, None, (16, 17, 25), Int32),
    ),
)
GLOBAL_STORE_DWORD = MachineForm(
    'GLOBAL_STORE_DWORD', 'GLOBAL_STORE_DWORD_vi', ('gfx942', 'gfx950'),
    ('HasFlatGlobalInsts', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.global.store.dword', defs=(), api_name='GLOBAL_STORE_DWORD',
    load=False, store=True, access_bytes=4,
    inputs=(
        MachineOperand('vaddr', 'VGPROp_64', Ptr.GLOBAL, 'VReg_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.GLOBAL, isa_field='addr'),
        MachineOperand('vdata', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32, isa_field='data'),
        MachineOperand('offset', 'flat_offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), Int32),
        MachineOperand('cpol', 'CPol_0', Int32, None, (16, 17, 25), Int32),
    ),
)
GLOBAL_STORE_DWORDX2 = MachineForm(
    'GLOBAL_STORE_DWORDX2', 'GLOBAL_STORE_DWORDX2_vi', ('gfx942', 'gfx950'),
    ('HasFlatGlobalInsts', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.global.store.dwordx2', defs=(), api_name='GLOBAL_STORE_DWORDX2',
    load=False, store=True, access_bytes=8,
    inputs=(
        MachineOperand('vaddr', 'VGPROp_64', Ptr.GLOBAL, 'VReg_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.GLOBAL, isa_field='addr'),
        MachineOperand('vdata', 'AVLdSt_64', Int32x2, 'AV_LdSt_64_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32x2, isa_field='data'),
        MachineOperand('offset', 'flat_offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), Int32),
        MachineOperand('cpol', 'CPol_0', Int32, None, (16, 17, 25), Int32),
    ),
)
GLOBAL_STORE_DWORDX3 = MachineForm(
    'GLOBAL_STORE_DWORDX3', 'GLOBAL_STORE_DWORDX3_vi', ('gfx942', 'gfx950'),
    ('HasFlatGlobalInsts', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.global.store.dwordx3', defs=(), api_name='GLOBAL_STORE_DWORDX3',
    load=False, store=True, access_bytes=12,
    inputs=(
        MachineOperand('vaddr', 'VGPROp_64', Ptr.GLOBAL, 'VReg_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.GLOBAL, isa_field='addr'),
        MachineOperand('vdata', 'AVLdSt_96', Int32x3, 'AV_LdSt_96_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32x3, isa_field='data'),
        MachineOperand('offset', 'flat_offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), Int32),
        MachineOperand('cpol', 'CPol_0', Int32, None, (16, 17, 25), Int32),
    ),
)
GLOBAL_STORE_DWORDX4 = MachineForm(
    'GLOBAL_STORE_DWORDX4', 'GLOBAL_STORE_DWORDX4_vi', ('gfx942', 'gfx950'),
    ('HasFlatGlobalInsts', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.global.store.dwordx4', defs=(), api_name='GLOBAL_STORE_DWORDX4',
    load=False, store=True, access_bytes=16,
    inputs=(
        MachineOperand('vaddr', 'VGPROp_64', Ptr.GLOBAL, 'VReg_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.GLOBAL, isa_field='addr'),
        MachineOperand('vdata', 'AVLdSt_128', Int32x4, 'AV_LdSt_128_AlignTarget', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32x4, isa_field='data'),
        MachineOperand('offset', 'flat_offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), Int32),
        MachineOperand('cpol', 'CPol_0', Int32, None, (16, 17, 25), Int32),
    ),
)
GLOBAL_STORE_SHORT = MachineForm(
    'GLOBAL_STORE_SHORT', 'GLOBAL_STORE_SHORT_vi', ('gfx942', 'gfx950'),
    ('HasFlatGlobalInsts', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.global.store.short', defs=(), api_name='GLOBAL_STORE_SHORT',
    load=False, store=True, access_bytes=2,
    inputs=(
        MachineOperand('vaddr', 'VGPROp_64', Ptr.GLOBAL, 'VReg_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39), Ptr.GLOBAL, isa_field='addr'),
        MachineOperand('vdata', 'AVLdSt_32', Int32, 'AV_LdSt_32_Target', (40, 41, 42, 43, 44, 45, 46, 47, 55), Int32, isa_field='data'),
        MachineOperand('offset', 'flat_offset', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), Int32),
        MachineOperand('cpol', 'CPol_0', Int32, None, (16, 17, 25), Int32),
    ),
)
S_ADDC_U32 = MachineForm(
    'S_ADDC_U32', 'S_ADDC_U32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('SCC',), '',
    'llvm.amdgcn.inst.s.addc.u32', defs=('SCC',), api_name='S_ADDC_U32',
    literal_sources=('ssrc0', 'ssrc1'),
    outputs=(
        MachineOperand('sdst', 'SReg_32', Int32, 'SReg_32', (16, 17, 18, 19, 20, 21, 22), Int32),
        MachineOperand('scc', 'SCC_CLASS', Boolean, 'SReg_32', (), Int32, return_if='return_scc'),
    ),
    inputs=(
        MachineOperand('src0', 'SSrc_b32', Int32, 'SReg_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32, isa_field='ssrc0'),
        MachineOperand('src1', 'SSrc_b32', Int32, 'SReg_32', (8, 9, 10, 11, 12, 13, 14, 15), Int32, isa_field='ssrc1'),
        MachineOperand('carry', 'SCC_CLASS', Boolean, 'SReg_32', (), Int32, isa_field='scc'),
    ),
)
S_ADDK_I32 = MachineForm(
    'S_ADDK_I32', 'S_ADDK_I32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), (), '$sdst = $src0',
    'llvm.amdgcn.inst.s.addk.i32', defs=('SCC',), api_name='S_ADDK_I32',
    outputs=(
        MachineOperand('sdst', 'SReg_32', Int32, 'SReg_32', (16, 17, 18, 19, 20, 21, 22), Int32),
        MachineOperand('scc', 'SCC_CLASS', Boolean, 'SReg_32', (), Int32, return_if='return_scc'),
    ),
    inputs=(
        MachineOperand('src0', 'SReg_32', Int32, 'SReg_32', (), Int32, isa_field='sdst'),
        MachineOperand('simm16', 's16imm', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
    ),
)
S_ADD_I32 = MachineForm(
    'S_ADD_I32', 'S_ADD_I32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), (), '',
    'llvm.amdgcn.inst.s.add.i32', defs=('SCC',), api_name='S_ADD_I32',
    literal_sources=('ssrc0', 'ssrc1'),
    outputs=(
        MachineOperand('sdst', 'SReg_32', Int32, 'SReg_32', (16, 17, 18, 19, 20, 21, 22), Int32),
        MachineOperand('scc', 'SCC_CLASS', Boolean, 'SReg_32', (), Int32, return_if='return_scc'),
    ),
    inputs=(
        MachineOperand('src0', 'SSrc_b32', Int32, 'SReg_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32, isa_field='ssrc0'),
        MachineOperand('src1', 'SSrc_b32', Int32, 'SReg_32', (8, 9, 10, 11, 12, 13, 14, 15), Int32, isa_field='ssrc1'),
    ),
)
S_ADD_U32 = MachineForm(
    'S_ADD_U32', 'S_ADD_U32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), (), '',
    'llvm.amdgcn.inst.s.add.u32', defs=('SCC',), api_name='S_ADD_U32',
    literal_sources=('ssrc0', 'ssrc1'),
    outputs=(
        MachineOperand('sdst', 'SReg_32', Int32, 'SReg_32', (16, 17, 18, 19, 20, 21, 22), Int32),
        MachineOperand('scc', 'SCC_CLASS', Boolean, 'SReg_32', (), Int32, return_if='return_scc'),
    ),
    inputs=(
        MachineOperand('src0', 'SSrc_b32', Int32, 'SReg_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32, isa_field='ssrc0'),
        MachineOperand('src1', 'SSrc_b32', Int32, 'SReg_32', (8, 9, 10, 11, 12, 13, 14, 15), Int32, isa_field='ssrc1'),
    ),
)
S_AND_B32 = MachineForm(
    'S_AND_B32', 'S_AND_B32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), (), '',
    'llvm.amdgcn.inst.s.and.b32', defs=('SCC',), api_name='S_AND_B32',
    literal_sources=('ssrc0', 'ssrc1'),
    outputs=(
        MachineOperand('sdst', 'SReg_32', Int32, 'SReg_32', (16, 17, 18, 19, 20, 21, 22), Int32),
        MachineOperand('scc', 'SCC_CLASS', Boolean, 'SReg_32', (), Int32, return_if='return_scc'),
    ),
    inputs=(
        MachineOperand('src0', 'SSrc_b32', Int32, 'SReg_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32, isa_field='ssrc0'),
        MachineOperand('src1', 'SSrc_b32', Int32, 'SReg_32', (8, 9, 10, 11, 12, 13, 14, 15), Int32, isa_field='ssrc1'),
    ),
)
S_BARRIER = MachineForm(
    'S_BARRIER', 'S_BARRIER_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), (), '',
    'llvm.amdgcn.inst.s.barrier', defs=(), api_name='S_BARRIER',
)
S_BUFFER_LOAD_DWORD = MachineForm(
    'S_BUFFER_LOAD_DWORD_SGPR', 'S_BUFFER_LOAD_DWORD_SGPR_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), (), '',
    'llvm.amdgcn.inst.s.buffer.load.dword.sgpr', defs=(), api_name='S_BUFFER_LOAD_DWORD',
    load=True, store=False, access_bytes=4,
    outputs=(
        MachineOperand('sdst', 'SReg_32_XM0_XEXEC', Int32, 'SReg_32_XM0_XEXEC', (6, 7, 8, 9, 10, 11, 12), Int32, isa_field='sdata'),
    ),
    inputs=(
        MachineOperand('sbase', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (0, 1, 2, 3, 4, 5), Int32x4),
        MachineOperand('soffset', 'SReg_32', Int32, 'SReg_32', (32, 33, 34, 35, 36, 37, 38), Int32),
        MachineOperand('cpol', 'CPol', Int32, None, (16,), Int32),
    ),
)
S_BUFFER_LOAD_DWORDX16 = MachineForm(
    'S_BUFFER_LOAD_DWORDX16_SGPR', 'S_BUFFER_LOAD_DWORDX16_SGPR_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), (), '',
    'llvm.amdgcn.inst.s.buffer.load.dwordx16.sgpr', defs=(), api_name='S_BUFFER_LOAD_DWORDX16',
    load=True, store=False, access_bytes=64,
    outputs=(
        MachineOperand('sdst', 'SReg_512', Int32x16, 'SReg_512', (6, 7, 8, 9, 10, 11, 12), Int32x16, isa_field='sdata'),
    ),
    inputs=(
        MachineOperand('sbase', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (0, 1, 2, 3, 4, 5), Int32x4),
        MachineOperand('soffset', 'SReg_32', Int32, 'SReg_32', (32, 33, 34, 35, 36, 37, 38), Int32),
        MachineOperand('cpol', 'CPol', Int32, None, (16,), Int32),
    ),
)
S_BUFFER_LOAD_DWORDX2 = MachineForm(
    'S_BUFFER_LOAD_DWORDX2_SGPR', 'S_BUFFER_LOAD_DWORDX2_SGPR_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), (), '',
    'llvm.amdgcn.inst.s.buffer.load.dwordx2.sgpr', defs=(), api_name='S_BUFFER_LOAD_DWORDX2',
    load=True, store=False, access_bytes=8,
    outputs=(
        MachineOperand('sdst', 'SReg_64_XEXEC', Int32x2, 'SReg_64_XEXEC', (6, 7, 8, 9, 10, 11, 12), Int32x2, isa_field='sdata'),
    ),
    inputs=(
        MachineOperand('sbase', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (0, 1, 2, 3, 4, 5), Int32x4),
        MachineOperand('soffset', 'SReg_32', Int32, 'SReg_32', (32, 33, 34, 35, 36, 37, 38), Int32),
        MachineOperand('cpol', 'CPol', Int32, None, (16,), Int32),
    ),
)
S_BUFFER_LOAD_DWORDX4 = MachineForm(
    'S_BUFFER_LOAD_DWORDX4_SGPR', 'S_BUFFER_LOAD_DWORDX4_SGPR_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), (), '',
    'llvm.amdgcn.inst.s.buffer.load.dwordx4.sgpr', defs=(), api_name='S_BUFFER_LOAD_DWORDX4',
    load=True, store=False, access_bytes=16,
    outputs=(
        MachineOperand('sdst', 'SReg_128', Int32x4, 'SReg_128', (6, 7, 8, 9, 10, 11, 12), Int32x4, isa_field='sdata'),
    ),
    inputs=(
        MachineOperand('sbase', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (0, 1, 2, 3, 4, 5), Int32x4),
        MachineOperand('soffset', 'SReg_32', Int32, 'SReg_32', (32, 33, 34, 35, 36, 37, 38), Int32),
        MachineOperand('cpol', 'CPol', Int32, None, (16,), Int32),
    ),
)
S_BUFFER_LOAD_DWORDX8 = MachineForm(
    'S_BUFFER_LOAD_DWORDX8_SGPR', 'S_BUFFER_LOAD_DWORDX8_SGPR_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), (), '',
    'llvm.amdgcn.inst.s.buffer.load.dwordx8.sgpr', defs=(), api_name='S_BUFFER_LOAD_DWORDX8',
    load=True, store=False, access_bytes=32,
    outputs=(
        MachineOperand('sdst', 'SReg_256', Int32x8, 'SReg_256', (6, 7, 8, 9, 10, 11, 12), Int32x8, isa_field='sdata'),
    ),
    inputs=(
        MachineOperand('sbase', 'SReg_128_XNULL', Int32x4, 'SReg_128_XNULL', (0, 1, 2, 3, 4, 5), Int32x4),
        MachineOperand('soffset', 'SReg_32', Int32, 'SReg_32', (32, 33, 34, 35, 36, 37, 38), Int32),
        MachineOperand('cpol', 'CPol', Int32, None, (16,), Int32),
    ),
)
S_CMP_EQ_U32 = MachineForm(
    'S_CMP_EQ_U32', 'S_CMP_EQ_U32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), (), '',
    'llvm.amdgcn.inst.s.cmp.eq.u32', defs=('SCC',), api_name='S_CMP_EQ_U32',
    literal_sources=('ssrc0', 'ssrc1'),
    outputs=(
        MachineOperand('scc', 'SCC_CLASS', Boolean, 'SReg_32', (), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'SSrc_b32', Int32, 'SReg_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32, isa_field='ssrc0'),
        MachineOperand('src1', 'SSrc_b32', Int32, 'SReg_32', (8, 9, 10, 11, 12, 13, 14, 15), Int32, isa_field='ssrc1'),
    ),
)
S_CMP_EQ_U64 = MachineForm(
    'S_CMP_EQ_U64', 'S_CMP_EQ_U64_vi', ('gfx942', 'gfx950'),
    ('isGFX8Plus', 'isGFX8GFX9'), (), '',
    'llvm.amdgcn.inst.s.cmp.eq.u64', defs=('SCC',), api_name='S_CMP_EQ_U64',
    literal_sources=('ssrc0', 'ssrc1'),
    outputs=(
        MachineOperand('scc', 'SCC_CLASS', Boolean, 'SReg_32', (), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'SSrc_b64', Int64, 'SReg_64_Encodable', (0, 1, 2, 3, 4, 5, 6, 7), Int64, isa_field='ssrc0'),
        MachineOperand('src1', 'SSrc_b64', Int64, 'SReg_64_Encodable', (8, 9, 10, 11, 12, 13, 14, 15), Int64, isa_field='ssrc1'),
    ),
)
S_CMP_LE_U32 = MachineForm(
    'S_CMP_LE_U32', 'S_CMP_LE_U32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), (), '',
    'llvm.amdgcn.inst.s.cmp.le.u32', defs=('SCC',), api_name='S_CMP_LE_U32',
    literal_sources=('ssrc0', 'ssrc1'),
    outputs=(
        MachineOperand('scc', 'SCC_CLASS', Boolean, 'SReg_32', (), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'SSrc_b32', Int32, 'SReg_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32, isa_field='ssrc0'),
        MachineOperand('src1', 'SSrc_b32', Int32, 'SReg_32', (8, 9, 10, 11, 12, 13, 14, 15), Int32, isa_field='ssrc1'),
    ),
)
S_CMP_LT_I32 = MachineForm(
    'S_CMP_LT_I32', 'S_CMP_LT_I32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), (), '',
    'llvm.amdgcn.inst.s.cmp.lt.i32', defs=('SCC',), api_name='S_CMP_LT_I32',
    literal_sources=('ssrc0', 'ssrc1'),
    outputs=(
        MachineOperand('scc', 'SCC_CLASS', Boolean, 'SReg_32', (), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'SSrc_b32', Int32, 'SReg_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32, isa_field='ssrc0'),
        MachineOperand('src1', 'SSrc_b32', Int32, 'SReg_32', (8, 9, 10, 11, 12, 13, 14, 15), Int32, isa_field='ssrc1'),
    ),
)
S_LOAD_DWORD = (
    MachineForm(
        'S_LOAD_DWORD_IMM', 'S_LOAD_DWORD_IMM_vi', ('gfx942', 'gfx950'),
        ('isGFX8GFX9',), (), '',
        'llvm.amdgcn.inst.s.load.dword.imm', defs=(), api_name='S_LOAD_DWORD',
        load=True, store=False, access_bytes=4,
        outputs=(
            MachineOperand('sdst', 'SReg_32_XM0_XEXEC', Int32, 'SReg_32_XM0_XEXEC', (6, 7, 8, 9, 10, 11, 12), Int32, isa_field='sdata'),
        ),
        inputs=(
            MachineOperand('sbase', 'SReg_64', Ptr.CONSTANT, 'SReg_64', (0, 1, 2, 3, 4, 5), Ptr.CONSTANT),
            MachineOperand('offset', 'SMEMOffset', Int32, None, (32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52), Int32),
            MachineOperand('cpol', 'CPol', Int32, None, (16,), Int32),
        ),
    ),
    MachineForm(
        'S_LOAD_DWORD_SGPR', 'S_LOAD_DWORD_SGPR_vi', ('gfx942', 'gfx950'),
        ('isGFX8GFX9',), (), '',
        'llvm.amdgcn.inst.s.load.dword.sgpr', defs=(), api_name='S_LOAD_DWORD',
        load=True, store=False, access_bytes=4,
        outputs=(
            MachineOperand('sdst', 'SReg_32_XM0_XEXEC', Int32, 'SReg_32_XM0_XEXEC', (6, 7, 8, 9, 10, 11, 12), Int32, isa_field='sdata'),
        ),
        inputs=(
            MachineOperand('sbase', 'SReg_64', Ptr.CONSTANT, 'SReg_64', (0, 1, 2, 3, 4, 5), Ptr.CONSTANT),
            MachineOperand('soffset', 'SReg_32', Int32, 'SReg_32', (32, 33, 34, 35, 36, 37, 38), Int32),
            MachineOperand('cpol', 'CPol', Int32, None, (16,), Int32),
        ),
    ),
)
S_LOAD_DWORDX2 = (
    MachineForm(
        'S_LOAD_DWORDX2_IMM', 'S_LOAD_DWORDX2_IMM_vi', ('gfx942', 'gfx950'),
        ('isGFX8GFX9',), (), '',
        'llvm.amdgcn.inst.s.load.dwordx2.imm', defs=(), api_name='S_LOAD_DWORDX2',
        load=True, store=False, access_bytes=8,
        outputs=(
            MachineOperand('sdst', 'SReg_64_XEXEC', Int32x2, 'SReg_64_XEXEC', (6, 7, 8, 9, 10, 11, 12), Int32x2, isa_field='sdata'),
        ),
        inputs=(
            MachineOperand('sbase', 'SReg_64', Ptr.CONSTANT, 'SReg_64', (0, 1, 2, 3, 4, 5), Ptr.CONSTANT),
            MachineOperand('offset', 'SMEMOffset', Int32, None, (32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52), Int32),
            MachineOperand('cpol', 'CPol', Int32, None, (16,), Int32),
        ),
    ),
    MachineForm(
        'S_LOAD_DWORDX2_SGPR', 'S_LOAD_DWORDX2_SGPR_vi', ('gfx942', 'gfx950'),
        ('isGFX8GFX9',), (), '',
        'llvm.amdgcn.inst.s.load.dwordx2.sgpr', defs=(), api_name='S_LOAD_DWORDX2',
        load=True, store=False, access_bytes=8,
        outputs=(
            MachineOperand('sdst', 'SReg_64_XEXEC', Int32x2, 'SReg_64_XEXEC', (6, 7, 8, 9, 10, 11, 12), Int32x2, isa_field='sdata'),
        ),
        inputs=(
            MachineOperand('sbase', 'SReg_64', Ptr.CONSTANT, 'SReg_64', (0, 1, 2, 3, 4, 5), Ptr.CONSTANT),
            MachineOperand('soffset', 'SReg_32', Int32, 'SReg_32', (32, 33, 34, 35, 36, 37, 38), Int32),
            MachineOperand('cpol', 'CPol', Int32, None, (16,), Int32),
        ),
    ),
)
S_LSHL_B32 = MachineForm(
    'S_LSHL_B32', 'S_LSHL_B32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), (), '',
    'llvm.amdgcn.inst.s.lshl.b32', defs=('SCC',), api_name='S_LSHL_B32',
    literal_sources=('ssrc0', 'ssrc1'),
    outputs=(
        MachineOperand('sdst', 'SReg_32', Int32, 'SReg_32', (16, 17, 18, 19, 20, 21, 22), Int32),
        MachineOperand('scc', 'SCC_CLASS', Boolean, 'SReg_32', (), Int32, return_if='return_scc'),
    ),
    inputs=(
        MachineOperand('src0', 'SSrc_b32', Int32, 'SReg_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32, isa_field='ssrc0'),
        MachineOperand('src1', 'SSrc_b32', Int32, 'SReg_32', (8, 9, 10, 11, 12, 13, 14, 15), Int32, isa_field='ssrc1'),
    ),
)
S_LSHR_B32 = MachineForm(
    'S_LSHR_B32', 'S_LSHR_B32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), (), '',
    'llvm.amdgcn.inst.s.lshr.b32', defs=('SCC',), api_name='S_LSHR_B32',
    literal_sources=('ssrc0', 'ssrc1'),
    outputs=(
        MachineOperand('sdst', 'SReg_32', Int32, 'SReg_32', (16, 17, 18, 19, 20, 21, 22), Int32),
        MachineOperand('scc', 'SCC_CLASS', Boolean, 'SReg_32', (), Int32, return_if='return_scc'),
    ),
    inputs=(
        MachineOperand('src0', 'SSrc_b32', Int32, 'SReg_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32, isa_field='ssrc0'),
        MachineOperand('src1', 'SSrc_b32', Int32, 'SReg_32', (8, 9, 10, 11, 12, 13, 14, 15), Int32, isa_field='ssrc1'),
    ),
)
S_MIN_U32 = MachineForm(
    'S_MIN_U32', 'S_MIN_U32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), (), '',
    'llvm.amdgcn.inst.s.min.u32', defs=('SCC',), api_name='S_MIN_U32',
    literal_sources=('ssrc0', 'ssrc1'),
    outputs=(
        MachineOperand('sdst', 'SReg_32', Int32, 'SReg_32', (16, 17, 18, 19, 20, 21, 22), Int32),
        MachineOperand('scc', 'SCC_CLASS', Boolean, 'SReg_32', (), Int32, return_if='return_scc'),
    ),
    inputs=(
        MachineOperand('src0', 'SSrc_b32', Int32, 'SReg_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32, isa_field='ssrc0'),
        MachineOperand('src1', 'SSrc_b32', Int32, 'SReg_32', (8, 9, 10, 11, 12, 13, 14, 15), Int32, isa_field='ssrc1'),
    ),
)
S_MOV_B32 = MachineForm(
    'S_MOV_B32', 'S_MOV_B32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), (), '',
    'llvm.amdgcn.inst.s.mov.b32', defs=(), api_name='S_MOV_B32',
    literal_sources=('ssrc0',),
    outputs=(
        MachineOperand('sdst', 'SReg_32', Int32, 'SReg_32', (16, 17, 18, 19, 20, 21, 22), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'SSrc_b32', Int32, 'SReg_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32, isa_field='ssrc0'),
    ),
)
S_MUL_HI_U32 = MachineForm(
    'S_MUL_HI_U32', 'S_MUL_HI_U32_vi', ('gfx942', 'gfx950'),
    ('isGFX9Plus', 'isGFX8GFX9'), (), '',
    'llvm.amdgcn.inst.s.mul.hi.u32', defs=(), api_name='S_MUL_HI_U32',
    literal_sources=('ssrc0', 'ssrc1'),
    outputs=(
        MachineOperand('sdst', 'SReg_32', Int32, 'SReg_32', (16, 17, 18, 19, 20, 21, 22), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'SSrc_b32', Int32, 'SReg_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32, isa_field='ssrc0'),
        MachineOperand('src1', 'SSrc_b32', Int32, 'SReg_32', (8, 9, 10, 11, 12, 13, 14, 15), Int32, isa_field='ssrc1'),
    ),
)
S_MUL_I32 = MachineForm(
    'S_MUL_I32', 'S_MUL_I32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), (), '',
    'llvm.amdgcn.inst.s.mul.i32', defs=(), api_name='S_MUL_I32',
    literal_sources=('ssrc0', 'ssrc1'),
    outputs=(
        MachineOperand('sdst', 'SReg_32', Int32, 'SReg_32', (16, 17, 18, 19, 20, 21, 22), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'SSrc_b32', Int32, 'SReg_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32, isa_field='ssrc0'),
        MachineOperand('src1', 'SSrc_b32', Int32, 'SReg_32', (8, 9, 10, 11, 12, 13, 14, 15), Int32, isa_field='ssrc1'),
    ),
)
S_NOP = MachineForm(
    'S_NOP', 'S_NOP_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), (), '',
    'llvm.amdgcn.s.nop', defs=(), api_name='S_NOP',
    inputs=(
        MachineOperand('simm16', 'i16imm', Int16, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int16),
    ),
)
S_SETPRIO = MachineForm(
    'S_SETPRIO', 'S_SETPRIO_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), (), '',
    'llvm.amdgcn.s.setprio', defs=(), api_name='S_SETPRIO',
    inputs=(
        MachineOperand('simm16', 'i16imm', Int16, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int16),
    ),
)
S_SLEEP = MachineForm(
    'S_SLEEP', 'S_SLEEP_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), (), '',
    'llvm.amdgcn.s.sleep', defs=(), api_name='S_SLEEP',
    inputs=(
        MachineOperand('simm16', 'i32imm', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
    ),
)
S_SUB_I32 = MachineForm(
    'S_SUB_I32', 'S_SUB_I32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), (), '',
    'llvm.amdgcn.inst.s.sub.i32', defs=('SCC',), api_name='S_SUB_I32',
    literal_sources=('ssrc0', 'ssrc1'),
    outputs=(
        MachineOperand('sdst', 'SReg_32', Int32, 'SReg_32', (16, 17, 18, 19, 20, 21, 22), Int32),
        MachineOperand('scc', 'SCC_CLASS', Boolean, 'SReg_32', (), Int32, return_if='return_scc'),
    ),
    inputs=(
        MachineOperand('src0', 'SSrc_b32', Int32, 'SReg_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32, isa_field='ssrc0'),
        MachineOperand('src1', 'SSrc_b32', Int32, 'SReg_32', (8, 9, 10, 11, 12, 13, 14, 15), Int32, isa_field='ssrc1'),
    ),
)
S_SUB_U32 = MachineForm(
    'S_SUB_U32', 'S_SUB_U32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), (), '',
    'llvm.amdgcn.inst.s.sub.u32', defs=('SCC',), api_name='S_SUB_U32',
    literal_sources=('ssrc0', 'ssrc1'),
    outputs=(
        MachineOperand('sdst', 'SReg_32', Int32, 'SReg_32', (16, 17, 18, 19, 20, 21, 22), Int32),
        MachineOperand('scc', 'SCC_CLASS', Boolean, 'SReg_32', (), Int32, return_if='return_scc'),
    ),
    inputs=(
        MachineOperand('src0', 'SSrc_b32', Int32, 'SReg_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32, isa_field='ssrc0'),
        MachineOperand('src1', 'SSrc_b32', Int32, 'SReg_32', (8, 9, 10, 11, 12, 13, 14, 15), Int32, isa_field='ssrc1'),
    ),
)
S_WAITCNT = MachineForm(
    'S_WAITCNT', 'S_WAITCNT_vi', ('gfx942', 'gfx950'),
    ('isNotGFX1250Plus', 'isGFX8GFX9'), (), '',
    'llvm.amdgcn.s.waitcnt', defs=(), api_name='S_WAITCNT',
    inputs=(
        MachineOperand('simm16', 'SWaitCnt', Int32, None, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Int32),
    ),
)
V_ADDC_CO_U32_e64 = MachineForm(
    'V_ADDC_U32_e64', 'V_ADDC_CO_U32_e64_gfx9', ('gfx942', 'gfx950'),
    ('isGFX9Only',), ('EXEC',), '',
    'llvm.amdgcn.inst.v.addc.u32.e64', defs=(), api_name='V_ADDC_CO_U32_e64',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
        MachineOperand('sdst', 'VOPDstS64orS32', Boolean, 'SReg_1', (8, 9, 10, 11, 12, 13, 14), Boolean),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2', 'SSrc_i1', Boolean, 'SReg_1_XEXEC', (50, 51, 52, 53, 54, 55, 56, 57, 58), Boolean),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
    ),
)
V_ADD_CO_U32_e64 = MachineForm(
    'V_ADD_CO_U32_e64', 'V_ADD_CO_U32_e64_gfx9', ('gfx942', 'gfx950'),
    ('isGFX9Only',), ('EXEC',), '',
    'llvm.amdgcn.inst.v.add.co.u32.e64', defs=(), api_name='V_ADD_CO_U32_e64',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
        MachineOperand('sdst', 'VOPDstS64orS32', Boolean, 'SReg_1', (8, 9, 10, 11, 12, 13, 14), Boolean),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
    ),
)
V_CMP_EQ_F32_e64 = MachineForm(
    'V_CMP_EQ_F32_e64', 'V_CMP_EQ_F32_e64_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.cmp.eq.f32.e64', defs=(), api_name='V_CMP_EQ_F32_e64',
    outputs=(
        MachineOperand('sdst', 'VOPDstS64orS32', Int64, 'SReg_1', (0, 1, 2, 3, 4, 5, 6, 7), Int64, isa_field='vdst'),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
    ),
)
V_CMP_EQ_U32_e64 = MachineForm(
    'V_CMP_EQ_U32_e64', 'V_CMP_EQ_U32_e64_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.v.cmp.eq.u32.e64', defs=(), api_name='V_CMP_EQ_U32_e64',
    outputs=(
        MachineOperand('sdst', 'VOPDstS64orS32', Int64, 'SReg_1', (0, 1, 2, 3, 4, 5, 6, 7), Int64, isa_field='vdst'),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
    ),
)
V_CMP_GE_F32_e64 = MachineForm(
    'V_CMP_GE_F32_e64', 'V_CMP_GE_F32_e64_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.cmp.ge.f32.e64', defs=(), api_name='V_CMP_GE_F32_e64',
    outputs=(
        MachineOperand('sdst', 'VOPDstS64orS32', Int64, 'SReg_1', (0, 1, 2, 3, 4, 5, 6, 7), Int64, isa_field='vdst'),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
    ),
)
V_CMP_LE_U32_e32 = MachineForm(
    'V_CMP_LE_U32_e32', 'V_CMP_LE_U32_e32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.v.cmp.le.u32.e32', defs=('VCC',), api_name='V_CMP_LE_U32_e32',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('sdst', 'SReg_1', Boolean, 'SReg_1', (), Boolean, isa_field='vcc'),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Int32),
        MachineOperand('src1', 'VGPR_32', Int32, 'VGPR_32', (9, 10, 11, 12, 13, 14, 15, 16), Int32, isa_field='vsrc1'),
    ),
)
V_CMP_LE_U32_e64 = MachineForm(
    'V_CMP_LE_U32_e64', 'V_CMP_LE_U32_e64_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.v.cmp.le.u32.e64', defs=(), api_name='V_CMP_LE_U32_e64',
    outputs=(
        MachineOperand('sdst', 'VOPDstS64orS32', Int64, 'SReg_1', (0, 1, 2, 3, 4, 5, 6, 7), Int64, isa_field='vdst'),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
    ),
)
V_CMP_LT_F32_e32 = MachineForm(
    'V_CMP_LT_F32_e32', 'V_CMP_LT_F32_e32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.cmp.lt.f32.e32', defs=('VCC',), api_name='V_CMP_LT_F32_e32',
    literal_sources=('src0',),
    outputs=(
        MachineOperand('sdst', 'SReg_1', Boolean, 'SReg_1', (), Boolean, isa_field='vcc'),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_f32', Int32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Int32),
        MachineOperand('src1', 'VGPR_32', Int32, 'VGPR_32', (9, 10, 11, 12, 13, 14, 15, 16), Int32, isa_field='vsrc1'),
    ),
)
V_CMP_LT_F32_e64 = MachineForm(
    'V_CMP_LT_F32_e64', 'V_CMP_LT_F32_e64_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.cmp.lt.f32.e64', defs=(), api_name='V_CMP_LT_F32_e64',
    outputs=(
        MachineOperand('sdst', 'VOPDstS64orS32', Int64, 'SReg_1', (0, 1, 2, 3, 4, 5, 6, 7), Int64, isa_field='vdst'),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
    ),
)
V_CMP_LT_I32_e64 = MachineForm(
    'V_CMP_LT_I32_e64', 'V_CMP_LT_I32_e64_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.v.cmp.lt.i32.e64', defs=(), api_name='V_CMP_LT_I32_e64',
    outputs=(
        MachineOperand('sdst', 'VOPDstS64orS32', Int64, 'SReg_1', (0, 1, 2, 3, 4, 5, 6, 7), Int64, isa_field='vdst'),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
    ),
)
V_CMP_LT_U32_e64 = MachineForm(
    'V_CMP_LT_U32_e64', 'V_CMP_LT_U32_e64_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.v.cmp.lt.u32.e64', defs=(), api_name='V_CMP_LT_U32_e64',
    outputs=(
        MachineOperand('sdst', 'VOPDstS64orS32', Int64, 'SReg_1', (0, 1, 2, 3, 4, 5, 6, 7), Int64, isa_field='vdst'),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
    ),
)
V_CNDMASK_B32_e32 = MachineForm(
    'V_CNDMASK_B32_e32', 'V_CNDMASK_B32_e32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('VCC', 'EXEC'), '',
    'llvm.amdgcn.inst.v.cndmask.b32.e32', defs=(), api_name='V_CNDMASK_B32_e32',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_f32', Int32, 'VS_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Int32),
        MachineOperand('src1', 'VGPR_32', Int32, 'VGPR_32', (9, 10, 11, 12, 13, 14, 15, 16), Int32, isa_field='vsrc1'),
        MachineOperand('src2', 'SReg_1', Boolean, 'SReg_1', (), Boolean, isa_field='vcc'),
    ),
)
V_CNDMASK_B32_e64 = MachineForm(
    'V_CNDMASK_B32_e64', 'V_CNDMASK_B32_e64_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.v.cndmask.b32.e64', defs=(), api_name='V_CNDMASK_B32_e64',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, modifier_for='src0'),
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, modifier_for='src1'),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2', 'SSrc_i1', Int64, 'SReg_1_XEXEC', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int64),
    ),
)
V_CVT_F32_BF8 = MachineForm(
    'V_CVT_F32_BF8_sdwa', 'V_CVT_F32_BF8_sdwa_gfx9', ('gfx942', 'gfx950'),
    ('HasCvtFP8SDWASrcSel', 'HasSDWA9'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.cvt.f32.bf8.sdwa', defs=(), api_name='V_CVT_F32_BF8',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'Bin32SDWAInputMods', Int32, None, (51,), Int32),
        MachineOperand('src0', 'SDWASrc_i32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 55), Int32),
        MachineOperand('clamp', 'Clamp', Int32, None, (45,), Int32),
        MachineOperand('omod', 'omod', Int32, None, (46, 47), Int32),
        MachineOperand('src0_sel', 'src0_sel', Int32, None, (48, 49, 50), Int32),
    ),
)
V_CVT_F32_FP8 = MachineForm(
    'V_CVT_F32_FP8_sdwa', 'V_CVT_F32_FP8_sdwa_gfx9', ('gfx942', 'gfx950'),
    ('HasCvtFP8SDWASrcSel', 'HasSDWA9'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.cvt.f32.fp8.sdwa', defs=(), api_name='V_CVT_F32_FP8',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'Bin32SDWAInputMods', Int32, None, (51,), Int32),
        MachineOperand('src0', 'SDWASrc_i32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 55), Int32),
        MachineOperand('clamp', 'Clamp', Int32, None, (45,), Int32),
        MachineOperand('omod', 'omod', Int32, None, (46, 47), Int32),
        MachineOperand('src0_sel', 'src0_sel', Int32, None, (48, 49, 50), Int32),
    ),
)
V_CVT_PKNORM_U16_F32 = MachineForm(
    'V_CVT_PKNORM_U16_F32_e64', 'V_CVT_PKNORM_U16_F32_e64_vi', ('gfx942', 'gfx950'),
    ('HasCvtPkNormVOP2Insts', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.v.cvt.pknorm.u16.f32.e64', defs=(), api_name='V_CVT_PKNORM_U16_F32',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
    ),
)
V_CVT_PKRTZ_F16_F32 = MachineForm(
    'V_CVT_PKRTZ_F16_F32_e64', 'V_CVT_PKRTZ_F16_F32_e64_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.cvt.pkrtz.f16.f32.e64', defs=(), api_name='V_CVT_PKRTZ_F16_F32',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('omod', 'omod0', Int32, None, (59, 60), Int32),
    ),
)
V_CVT_PK_BF16_F32 = MachineForm(
    'V_CVT_PK_BF16_F32_e64', 'V_CVT_PK_BF16_F32_vi', ('gfx950',),
    ('HasBF16ConversionInsts', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.v.cvt.pk.bf16.f32.e64', defs=(), api_name='V_CVT_PK_BF16_F32',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8, 11, 14), Int32, modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9, 12), Int32, modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('omod', 'omod0', Int32, None, (59, 60), Int32),
    ),
)
V_CVT_PK_BF8_F32 = MachineForm(
    'V_CVT_PK_BF8_F32_e64', 'V_CVT_PK_BF8_F32_vi', ('gfx942', 'gfx950'),
    ('HasFP8ConversionInsts', 'isGFX9Plus', 'NotHasTrue16BitInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '$vdst = $vdst_in',
    'llvm.amdgcn.inst.v.cvt.pk.bf8.f32.e64', defs=(), api_name='V_CVT_PK_BF8_F32',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),), modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('vdst_in', 'VGPR_32', Int32, 'VGPR_32', (), Int32, isa_field='vdst'),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 14), Int32),
    ),
)
V_CVT_PK_F32_BF8 = MachineForm(
    'V_CVT_PK_F32_BF8_sdwa', 'V_CVT_PK_F32_BF8_sdwa_gfx9', ('gfx942', 'gfx950'),
    ('HasCvtFP8SDWASrcSel', 'HasSDWA9'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.cvt.pk.f32.bf8.sdwa', defs=(), api_name='V_CVT_PK_F32_BF8',
    outputs=(
        MachineOperand('vdst', 'VReg_64_AlignTarget', Int32x2, 'VReg_64_AlignTarget', (17, 18, 19, 20, 21, 22, 23, 24), Int32x2),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'Bin32SDWAInputMods', Int32, None, (51,), Int32),
        MachineOperand('src0', 'SDWASrc_i32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 55), Int32),
        MachineOperand('clamp', 'Clamp', Int32, None, (45,), Int32),
        MachineOperand('omod', 'omod', Int32, None, (46, 47), Int32),
        MachineOperand('src0_sel', 'src0_sel', Int32, None, (48, 49, 50), Int32),
    ),
)
V_CVT_PK_F32_FP8 = MachineForm(
    'V_CVT_PK_F32_FP8_sdwa', 'V_CVT_PK_F32_FP8_sdwa_gfx9', ('gfx942', 'gfx950'),
    ('HasCvtFP8SDWASrcSel', 'HasSDWA9'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.cvt.pk.f32.fp8.sdwa', defs=(), api_name='V_CVT_PK_F32_FP8',
    outputs=(
        MachineOperand('vdst', 'VReg_64_AlignTarget', Int32x2, 'VReg_64_AlignTarget', (17, 18, 19, 20, 21, 22, 23, 24), Int32x2),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'Bin32SDWAInputMods', Int32, None, (51,), Int32),
        MachineOperand('src0', 'SDWASrc_i32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 55), Int32),
        MachineOperand('clamp', 'Clamp', Int32, None, (45,), Int32),
        MachineOperand('omod', 'omod', Int32, None, (46, 47), Int32),
        MachineOperand('src0_sel', 'src0_sel', Int32, None, (48, 49, 50), Int32),
    ),
)
V_CVT_PK_FP8_F32 = MachineForm(
    'V_CVT_PK_FP8_F32_e64', 'V_CVT_PK_FP8_F32_vi', ('gfx942', 'gfx950'),
    ('HasFP8ConversionInsts', 'NotHasFP8E5M3Insts', 'isGFX9Plus', 'NotHasTrue16BitInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '$vdst = $vdst_in',
    'llvm.amdgcn.inst.v.cvt.pk.fp8.f32.e64', defs=(), api_name='V_CVT_PK_FP8_F32',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),), modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('vdst_in', 'VGPR_32', Int32, 'VGPR_32', (), Int32, isa_field='vdst'),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 14), Int32),
    ),
)
V_CVT_SCALEF32_2XPK16_BF6_F32 = MachineForm(
    'V_CVT_SCALEF32_2XPK16_BF6_F32_e64', 'V_CVT_SCALEF32_2XPK16_BF6_F32_gfx9', ('gfx950',),
    ('HasGFX950Insts', 'isGFX9Only'), ('MODE', 'EXEC'), '@earlyclobber $vdst',
    'llvm.amdgcn.inst.v.cvt.scalef32.2xpk16.bf6.f32.e64', defs=(), api_name='V_CVT_SCALEF32_2XPK16_BF6_F32',
    outputs=(
        MachineOperand('vdst', 'VReg_192_AlignTarget', Int32x6, 'VReg_192_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x6),
    ),
    inputs=(
        MachineOperand('src0', 'VRegSrc_512', Int32x16, 'VReg_512_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32x16),
        MachineOperand('src1', 'VRegSrc_512', Int32x16, 'VReg_512_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32x16),
        MachineOperand('src2', 'VSrc_f32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
    ),
)
V_CVT_SCALEF32_2XPK16_FP6_F32 = MachineForm(
    'V_CVT_SCALEF32_2XPK16_FP6_F32_e64', 'V_CVT_SCALEF32_2XPK16_FP6_F32_gfx9', ('gfx950',),
    ('HasGFX950Insts', 'isGFX9Only'), ('MODE', 'EXEC'), '@earlyclobber $vdst',
    'llvm.amdgcn.inst.v.cvt.scalef32.2xpk16.fp6.f32.e64', defs=(), api_name='V_CVT_SCALEF32_2XPK16_FP6_F32',
    outputs=(
        MachineOperand('vdst', 'VReg_192_AlignTarget', Int32x6, 'VReg_192_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x6),
    ),
    inputs=(
        MachineOperand('src0', 'VRegSrc_512', Int32x16, 'VReg_512_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32x16),
        MachineOperand('src1', 'VRegSrc_512', Int32x16, 'VReg_512_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32x16),
        MachineOperand('src2', 'VSrc_f32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
    ),
)
V_CVT_SCALEF32_F16_BF8 = MachineForm(
    'V_CVT_SCALEF32_F16_BF8_e64', 'V_CVT_SCALEF32_F16_BF8_vi', ('gfx950',),
    ('HasBF8ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '$vdst = $vdst_in',
    'llvm.amdgcn.inst.v.cvt.scalef32.f16.bf8.e64', defs=(), api_name='V_CVT_SCALEF32_F16_BF8',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),), modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('vdst_in', 'VGPR_32', Int32, 'VGPR_32', (), Int32, isa_field='vdst'),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 14), Int32),
    ),
)
V_CVT_SCALEF32_F16_FP8 = MachineForm(
    'V_CVT_SCALEF32_F16_FP8_e64', 'V_CVT_SCALEF32_F16_FP8_vi', ('gfx950',),
    ('HasFP8ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '$vdst = $vdst_in',
    'llvm.amdgcn.inst.v.cvt.scalef32.f16.fp8.e64', defs=(), api_name='V_CVT_SCALEF32_F16_FP8',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),), modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('vdst_in', 'VGPR_32', Int32, 'VGPR_32', (), Int32, isa_field='vdst'),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 14), Int32),
    ),
)
V_CVT_SCALEF32_F32_BF8 = MachineForm(
    'V_CVT_SCALEF32_F32_BF8_e64', 'V_CVT_SCALEF32_F32_BF8_vi', ('gfx950',),
    ('HasBF8ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.cvt.scalef32.f32.bf8.e64', defs=(), api_name='V_CVT_SCALEF32_F32_BF8',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),), modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 14), Int32),
    ),
)
V_CVT_SCALEF32_F32_FP8 = MachineForm(
    'V_CVT_SCALEF32_F32_FP8_e64', 'V_CVT_SCALEF32_F32_FP8_vi', ('gfx950',),
    ('HasFP8ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.cvt.scalef32.f32.fp8.e64', defs=(), api_name='V_CVT_SCALEF32_F32_FP8',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),), modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 14), Int32),
    ),
)
V_CVT_SCALEF32_PK32_BF16_BF6 = MachineForm(
    'V_CVT_SCALEF32_PK32_BF16_BF6_e64', 'V_CVT_SCALEF32_PK32_BF16_BF6_gfx9', ('gfx950',),
    ('HasFP6BF6ConversionScaleInsts', 'isGFX9Only'), ('MODE', 'EXEC'), '@earlyclobber $vdst',
    'llvm.amdgcn.inst.v.cvt.scalef32.pk32.bf16.bf6.e64', defs=(), api_name='V_CVT_SCALEF32_PK32_BF16_BF6',
    outputs=(
        MachineOperand('vdst', 'VReg_512_AlignTarget', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'VRegSrc_192', Int32x6, 'VReg_192_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32x6),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
    ),
)
V_CVT_SCALEF32_PK32_BF16_FP6 = MachineForm(
    'V_CVT_SCALEF32_PK32_BF16_FP6_e64', 'V_CVT_SCALEF32_PK32_BF16_FP6_gfx9', ('gfx950',),
    ('HasFP6BF6ConversionScaleInsts', 'isGFX9Only'), ('MODE', 'EXEC'), '@earlyclobber $vdst',
    'llvm.amdgcn.inst.v.cvt.scalef32.pk32.bf16.fp6.e64', defs=(), api_name='V_CVT_SCALEF32_PK32_BF16_FP6',
    outputs=(
        MachineOperand('vdst', 'VReg_512_AlignTarget', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'VRegSrc_192', Int32x6, 'VReg_192_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32x6),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
    ),
)
V_CVT_SCALEF32_PK32_BF6_BF16 = MachineForm(
    'V_CVT_SCALEF32_PK32_BF6_BF16_e64', 'V_CVT_SCALEF32_PK32_BF6_BF16_gfx9', ('gfx950',),
    ('HasF16BF16ToFP6BF6ConversionScaleInsts', 'isGFX9Only'), ('MODE', 'EXEC'), '@earlyclobber $vdst',
    'llvm.amdgcn.inst.v.cvt.scalef32.pk32.bf6.bf16.e64', defs=(), api_name='V_CVT_SCALEF32_PK32_BF6_BF16',
    outputs=(
        MachineOperand('vdst', 'VReg_192_AlignTarget', Int32x6, 'VReg_192_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x6),
    ),
    inputs=(
        MachineOperand('src0', 'VRegSrc_512', Int32x16, 'VReg_512_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32x16),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
    ),
)
V_CVT_SCALEF32_PK32_BF6_F16 = MachineForm(
    'V_CVT_SCALEF32_PK32_BF6_F16_e64', 'V_CVT_SCALEF32_PK32_BF6_F16_gfx9', ('gfx950',),
    ('HasF16BF16ToFP6BF6ConversionScaleInsts', 'isGFX9Only'), ('MODE', 'EXEC'), '@earlyclobber $vdst',
    'llvm.amdgcn.inst.v.cvt.scalef32.pk32.bf6.f16.e64', defs=(), api_name='V_CVT_SCALEF32_PK32_BF6_F16',
    outputs=(
        MachineOperand('vdst', 'VReg_192_AlignTarget', Int32x6, 'VReg_192_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x6),
    ),
    inputs=(
        MachineOperand('src0', 'VRegSrc_512', Int32x16, 'VReg_512_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32x16),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
    ),
)
V_CVT_SCALEF32_PK32_F16_BF6 = MachineForm(
    'V_CVT_SCALEF32_PK32_F16_BF6_e64', 'V_CVT_SCALEF32_PK32_F16_BF6_gfx9', ('gfx950',),
    ('HasFP6BF6ConversionScaleInsts', 'isGFX9Only'), ('MODE', 'EXEC'), '@earlyclobber $vdst',
    'llvm.amdgcn.inst.v.cvt.scalef32.pk32.f16.bf6.e64', defs=(), api_name='V_CVT_SCALEF32_PK32_F16_BF6',
    outputs=(
        MachineOperand('vdst', 'VReg_512_AlignTarget', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'VRegSrc_192', Int32x6, 'VReg_192_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32x6),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
    ),
)
V_CVT_SCALEF32_PK32_F16_FP6 = MachineForm(
    'V_CVT_SCALEF32_PK32_F16_FP6_e64', 'V_CVT_SCALEF32_PK32_F16_FP6_gfx9', ('gfx950',),
    ('HasFP6BF6ConversionScaleInsts', 'isGFX9Only'), ('MODE', 'EXEC'), '@earlyclobber $vdst',
    'llvm.amdgcn.inst.v.cvt.scalef32.pk32.f16.fp6.e64', defs=(), api_name='V_CVT_SCALEF32_PK32_F16_FP6',
    outputs=(
        MachineOperand('vdst', 'VReg_512_AlignTarget', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'VRegSrc_192', Int32x6, 'VReg_192_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32x6),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
    ),
)
V_CVT_SCALEF32_PK32_F32_BF6 = MachineForm(
    'V_CVT_SCALEF32_PK32_F32_BF6_e64', 'V_CVT_SCALEF32_PK32_F32_BF6_gfx9', ('gfx950',),
    ('HasFP6BF6ConversionScaleInsts', 'isGFX9Only'), ('MODE', 'EXEC'), '@earlyclobber $vdst',
    'llvm.amdgcn.inst.v.cvt.scalef32.pk32.f32.bf6.e64', defs=(), api_name='V_CVT_SCALEF32_PK32_F32_BF6',
    outputs=(
        MachineOperand('vdst', 'VReg_1024_AlignTarget', Int32x32, 'VReg_1024_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x32),
    ),
    inputs=(
        MachineOperand('src0', 'VRegSrc_192', Int32x6, 'VReg_192_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32x6),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
    ),
)
V_CVT_SCALEF32_PK32_F32_FP6 = MachineForm(
    'V_CVT_SCALEF32_PK32_F32_FP6_e64', 'V_CVT_SCALEF32_PK32_F32_FP6_gfx9', ('gfx950',),
    ('HasFP6BF6ConversionScaleInsts', 'isGFX9Only'), ('MODE', 'EXEC'), '@earlyclobber $vdst',
    'llvm.amdgcn.inst.v.cvt.scalef32.pk32.f32.fp6.e64', defs=(), api_name='V_CVT_SCALEF32_PK32_F32_FP6',
    outputs=(
        MachineOperand('vdst', 'VReg_1024_AlignTarget', Int32x32, 'VReg_1024_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x32),
    ),
    inputs=(
        MachineOperand('src0', 'VRegSrc_192', Int32x6, 'VReg_192_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32x6),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
    ),
)
V_CVT_SCALEF32_PK32_FP6_BF16 = MachineForm(
    'V_CVT_SCALEF32_PK32_FP6_BF16_e64', 'V_CVT_SCALEF32_PK32_FP6_BF16_gfx9', ('gfx950',),
    ('HasF16BF16ToFP6BF6ConversionScaleInsts', 'isGFX9Only'), ('MODE', 'EXEC'), '@earlyclobber $vdst',
    'llvm.amdgcn.inst.v.cvt.scalef32.pk32.fp6.bf16.e64', defs=(), api_name='V_CVT_SCALEF32_PK32_FP6_BF16',
    outputs=(
        MachineOperand('vdst', 'VReg_192_AlignTarget', Int32x6, 'VReg_192_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x6),
    ),
    inputs=(
        MachineOperand('src0', 'VRegSrc_512', Int32x16, 'VReg_512_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32x16),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
    ),
)
V_CVT_SCALEF32_PK32_FP6_F16 = MachineForm(
    'V_CVT_SCALEF32_PK32_FP6_F16_e64', 'V_CVT_SCALEF32_PK32_FP6_F16_gfx9', ('gfx950',),
    ('HasF16BF16ToFP6BF6ConversionScaleInsts', 'isGFX9Only'), ('MODE', 'EXEC'), '@earlyclobber $vdst',
    'llvm.amdgcn.inst.v.cvt.scalef32.pk32.fp6.f16.e64', defs=(), api_name='V_CVT_SCALEF32_PK32_FP6_F16',
    outputs=(
        MachineOperand('vdst', 'VReg_192_AlignTarget', Int32x6, 'VReg_192_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x6),
    ),
    inputs=(
        MachineOperand('src0', 'VRegSrc_512', Int32x16, 'VReg_512_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32x16),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
    ),
)
V_CVT_SCALEF32_PK_BF16_BF8 = MachineForm(
    'V_CVT_SCALEF32_PK_BF16_BF8_e64', 'V_CVT_SCALEF32_PK_BF16_BF8_vi', ('gfx950',),
    ('HasBF8ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.cvt.scalef32.pk.bf16.bf8.e64', defs=(), api_name='V_CVT_SCALEF32_PK_BF16_BF8',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),), modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 14), Int32),
    ),
)
V_CVT_SCALEF32_PK_BF16_FP4 = MachineForm(
    'V_CVT_SCALEF32_PK_BF16_FP4_e64', 'V_CVT_SCALEF32_PK_BF16_FP4_vi', ('gfx950',),
    ('HasFP4ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.cvt.scalef32.pk.bf16.fp4.e64', defs=(), api_name='V_CVT_SCALEF32_PK_BF16_FP4',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),), modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 14), Int32),
    ),
)
V_CVT_SCALEF32_PK_BF16_FP8 = MachineForm(
    'V_CVT_SCALEF32_PK_BF16_FP8_e64', 'V_CVT_SCALEF32_PK_BF16_FP8_vi', ('gfx950',),
    ('HasFP8ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.cvt.scalef32.pk.bf16.fp8.e64', defs=(), api_name='V_CVT_SCALEF32_PK_BF16_FP8',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),), modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 14), Int32),
    ),
)
V_CVT_SCALEF32_PK_BF8_BF16 = MachineForm(
    'V_CVT_SCALEF32_PK_BF8_BF16_e64', 'V_CVT_SCALEF32_PK_BF8_BF16_vi', ('gfx950',),
    ('HasBF8ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '$vdst = $vdst_in',
    'llvm.amdgcn.inst.v.cvt.scalef32.pk.bf8.bf16.e64', defs=(), api_name='V_CVT_SCALEF32_PK_BF8_BF16',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_v2bf16', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),), modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('vdst_in', 'VGPR_32', Int32, 'VGPR_32', (), Int32, isa_field='vdst'),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 14), Int32),
    ),
)
V_CVT_SCALEF32_PK_BF8_F16 = MachineForm(
    'V_CVT_SCALEF32_PK_BF8_F16_e64', 'V_CVT_SCALEF32_PK_BF8_F16_vi', ('gfx950',),
    ('HasBF8ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '$vdst = $vdst_in',
    'llvm.amdgcn.inst.v.cvt.scalef32.pk.bf8.f16.e64', defs=(), api_name='V_CVT_SCALEF32_PK_BF8_F16',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_v2f16', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),), modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('vdst_in', 'VGPR_32', Int32, 'VGPR_32', (), Int32, isa_field='vdst'),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 14), Int32),
    ),
)
V_CVT_SCALEF32_PK_BF8_F32 = MachineForm(
    'V_CVT_SCALEF32_PK_BF8_F32_e64', 'V_CVT_SCALEF32_PK_BF8_F32_vi', ('gfx950',),
    ('HasBF8ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '$vdst = $vdst_in',
    'llvm.amdgcn.inst.v.cvt.scalef32.pk.bf8.f32.e64', defs=(), api_name='V_CVT_SCALEF32_PK_BF8_F32',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),), modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2_modifiers', 'FP32InputMods', Int32, None, (63, 10), Int32, (('op_sel', 2, 2),), modifier_for='src2'),
        MachineOperand('src2', 'VSrc_f32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
        MachineOperand('vdst_in', 'VGPR_32', Int32, 'VGPR_32', (), Int32, isa_field='vdst'),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 13, 14), Int32),
    ),
)
V_CVT_SCALEF32_PK_F16_BF8 = MachineForm(
    'V_CVT_SCALEF32_PK_F16_BF8_e64', 'V_CVT_SCALEF32_PK_F16_BF8_vi', ('gfx950',),
    ('HasBF8ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.cvt.scalef32.pk.f16.bf8.e64', defs=(), api_name='V_CVT_SCALEF32_PK_F16_BF8',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),), modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 14), Int32),
    ),
)
V_CVT_SCALEF32_PK_F16_FP4 = MachineForm(
    'V_CVT_SCALEF32_PK_F16_FP4_e64', 'V_CVT_SCALEF32_PK_F16_FP4_vi', ('gfx950',),
    ('HasFP4ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.cvt.scalef32.pk.f16.fp4.e64', defs=(), api_name='V_CVT_SCALEF32_PK_F16_FP4',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),), modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 14), Int32),
    ),
)
V_CVT_SCALEF32_PK_F16_FP8 = MachineForm(
    'V_CVT_SCALEF32_PK_F16_FP8_e64', 'V_CVT_SCALEF32_PK_F16_FP8_vi', ('gfx950',),
    ('HasFP8ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.cvt.scalef32.pk.f16.fp8.e64', defs=(), api_name='V_CVT_SCALEF32_PK_F16_FP8',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),), modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 14), Int32),
    ),
)
V_CVT_SCALEF32_PK_F32_BF8 = MachineForm(
    'V_CVT_SCALEF32_PK_F32_BF8_e64', 'V_CVT_SCALEF32_PK_F32_BF8_vi', ('gfx950',),
    ('HasBF8ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.cvt.scalef32.pk.f32.bf8.e64', defs=(), api_name='V_CVT_SCALEF32_PK_F32_BF8',
    outputs=(
        MachineOperand('vdst', 'VReg_64_AlignTarget', Int32x2, 'VReg_64_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x2),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),), modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 14), Int32),
    ),
)
V_CVT_SCALEF32_PK_F32_FP4 = MachineForm(
    'V_CVT_SCALEF32_PK_F32_FP4_e64', 'V_CVT_SCALEF32_PK_F32_FP4_vi', ('gfx950',),
    ('HasFP4ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.cvt.scalef32.pk.f32.fp4.e64', defs=(), api_name='V_CVT_SCALEF32_PK_F32_FP4',
    outputs=(
        MachineOperand('vdst', 'VReg_64_AlignTarget', Int32x2, 'VReg_64_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x2),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),), modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 14), Int32),
    ),
)
V_CVT_SCALEF32_PK_F32_FP8 = MachineForm(
    'V_CVT_SCALEF32_PK_F32_FP8_e64', 'V_CVT_SCALEF32_PK_F32_FP8_vi', ('gfx950',),
    ('HasFP8ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.cvt.scalef32.pk.f32.fp8.e64', defs=(), api_name='V_CVT_SCALEF32_PK_F32_FP8',
    outputs=(
        MachineOperand('vdst', 'VReg_64_AlignTarget', Int32x2, 'VReg_64_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x2),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),), modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 14), Int32),
    ),
)
V_CVT_SCALEF32_PK_FP4_BF16 = MachineForm(
    'V_CVT_SCALEF32_PK_FP4_BF16_e64', 'V_CVT_SCALEF32_PK_FP4_BF16_vi', ('gfx950',),
    ('HasFP4ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.cvt.scalef32.pk.fp4.bf16.e64', defs=(), api_name='V_CVT_SCALEF32_PK_FP4_BF16',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_v2bf16', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),), modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2_modifiers', 'FP32InputMods', Int32, None, (63, 10), Int32, (('op_sel', 2, 2),), modifier_for='vdst'),
        MachineOperand('src2', 'VGPR_32', Int32, 'VGPR_32', (), Int32, isa_field='vdst'),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 13, 14), Int32),
    ),
)
V_CVT_SCALEF32_PK_FP4_F16 = MachineForm(
    'V_CVT_SCALEF32_PK_FP4_F16_e64', 'V_CVT_SCALEF32_PK_FP4_F16_vi', ('gfx950',),
    ('HasFP4ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.cvt.scalef32.pk.fp4.f16.e64', defs=(), api_name='V_CVT_SCALEF32_PK_FP4_F16',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_v2f16', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),), modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2_modifiers', 'FP32InputMods', Int32, None, (63, 10), Int32, (('op_sel', 2, 2),), modifier_for='vdst'),
        MachineOperand('src2', 'VGPR_32', Int32, 'VGPR_32', (), Int32, isa_field='vdst'),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 13, 14), Int32),
    ),
)
V_CVT_SCALEF32_PK_FP4_F32 = MachineForm(
    'V_CVT_SCALEF32_PK_FP4_F32_e64', 'V_CVT_SCALEF32_PK_FP4_F32_vi', ('gfx950',),
    ('HasFP4ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '$vdst = $vdst_in',
    'llvm.amdgcn.inst.v.cvt.scalef32.pk.fp4.f32.e64', defs=(), api_name='V_CVT_SCALEF32_PK_FP4_F32',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),), modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2_modifiers', 'FP32InputMods', Int32, None, (63, 10), Int32, (('op_sel', 2, 2),), modifier_for='src2'),
        MachineOperand('src2', 'VSrc_f32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
        MachineOperand('vdst_in', 'VGPR_32', Int32, 'VGPR_32', (), Int32, isa_field='vdst'),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 13, 14), Int32),
    ),
)
V_CVT_SCALEF32_PK_FP8_BF16 = MachineForm(
    'V_CVT_SCALEF32_PK_FP8_BF16_e64', 'V_CVT_SCALEF32_PK_FP8_BF16_vi', ('gfx950',),
    ('HasFP8ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '$vdst = $vdst_in',
    'llvm.amdgcn.inst.v.cvt.scalef32.pk.fp8.bf16.e64', defs=(), api_name='V_CVT_SCALEF32_PK_FP8_BF16',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_v2bf16', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),), modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('vdst_in', 'VGPR_32', Int32, 'VGPR_32', (), Int32, isa_field='vdst'),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 14), Int32),
    ),
)
V_CVT_SCALEF32_PK_FP8_F16 = MachineForm(
    'V_CVT_SCALEF32_PK_FP8_F16_e64', 'V_CVT_SCALEF32_PK_FP8_F16_vi', ('gfx950',),
    ('HasFP8ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '$vdst = $vdst_in',
    'llvm.amdgcn.inst.v.cvt.scalef32.pk.fp8.f16.e64', defs=(), api_name='V_CVT_SCALEF32_PK_FP8_F16',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_v2f16', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),), modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('vdst_in', 'VGPR_32', Int32, 'VGPR_32', (), Int32, isa_field='vdst'),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 14), Int32),
    ),
)
V_CVT_SCALEF32_PK_FP8_F32 = MachineForm(
    'V_CVT_SCALEF32_PK_FP8_F32_e64', 'V_CVT_SCALEF32_PK_FP8_F32_vi', ('gfx950',),
    ('HasFP8ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '$vdst = $vdst_in',
    'llvm.amdgcn.inst.v.cvt.scalef32.pk.fp8.f32.e64', defs=(), api_name='V_CVT_SCALEF32_PK_FP8_F32',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),), modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2_modifiers', 'FP32InputMods', Int32, None, (63, 10), Int32, (('op_sel', 2, 2),), modifier_for='src2'),
        MachineOperand('src2', 'VSrc_f32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
        MachineOperand('vdst_in', 'VGPR_32', Int32, 'VGPR_32', (), Int32, isa_field='vdst'),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 13, 14), Int32),
    ),
)
V_CVT_SCALEF32_SR_BF8_BF16 = MachineForm(
    'V_CVT_SCALEF32_SR_BF8_BF16_e64', 'V_CVT_SCALEF32_SR_BF8_BF16_vi', ('gfx950',),
    ('HasBF8ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '$vdst = $vdst_in',
    'llvm.amdgcn.inst.v.cvt.scalef32.sr.bf8.bf16.e64', defs=(), api_name='V_CVT_SCALEF32_SR_BF8_BF16',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_bf16', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'Int32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),)),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2_modifiers', 'FP32InputMods', Int32, None, (63, 10), Int32, (('op_sel', 2, 2),), modifier_for='src2'),
        MachineOperand('src2', 'VSrc_f32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
        MachineOperand('vdst_in', 'VGPR_32', Int32, 'VGPR_32', (), Int32, isa_field='vdst'),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 13, 14), Int32),
    ),
)
V_CVT_SCALEF32_SR_BF8_F16 = MachineForm(
    'V_CVT_SCALEF32_SR_BF8_F16_e64', 'V_CVT_SCALEF32_SR_BF8_F16_vi', ('gfx950',),
    ('HasBF8ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '$vdst = $vdst_in',
    'llvm.amdgcn.inst.v.cvt.scalef32.sr.bf8.f16.e64', defs=(), api_name='V_CVT_SCALEF32_SR_BF8_F16',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f16', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'Int32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),)),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2_modifiers', 'FP32InputMods', Int32, None, (63, 10), Int32, (('op_sel', 2, 2),), modifier_for='src2'),
        MachineOperand('src2', 'VSrc_f32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
        MachineOperand('vdst_in', 'VGPR_32', Int32, 'VGPR_32', (), Int32, isa_field='vdst'),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 13, 14), Int32),
    ),
)
V_CVT_SCALEF32_SR_BF8_F32 = MachineForm(
    'V_CVT_SCALEF32_SR_BF8_F32_e64', 'V_CVT_SCALEF32_SR_BF8_F32_vi', ('gfx950',),
    ('HasBF8ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '$vdst = $vdst_in',
    'llvm.amdgcn.inst.v.cvt.scalef32.sr.bf8.f32.e64', defs=(), api_name='V_CVT_SCALEF32_SR_BF8_F32',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'Int32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),)),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2_modifiers', 'FP32InputMods', Int32, None, (63, 10), Int32, (('op_sel', 2, 2),), modifier_for='src2'),
        MachineOperand('src2', 'VSrc_f32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
        MachineOperand('vdst_in', 'VGPR_32', Int32, 'VGPR_32', (), Int32, isa_field='vdst'),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 13, 14), Int32),
    ),
)
V_CVT_SCALEF32_SR_FP8_BF16 = MachineForm(
    'V_CVT_SCALEF32_SR_FP8_BF16_e64', 'V_CVT_SCALEF32_SR_FP8_BF16_vi', ('gfx950',),
    ('HasFP8ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '$vdst = $vdst_in',
    'llvm.amdgcn.inst.v.cvt.scalef32.sr.fp8.bf16.e64', defs=(), api_name='V_CVT_SCALEF32_SR_FP8_BF16',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_bf16', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'Int32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),)),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2_modifiers', 'FP32InputMods', Int32, None, (63, 10), Int32, (('op_sel', 2, 2),), modifier_for='src2'),
        MachineOperand('src2', 'VSrc_f32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
        MachineOperand('vdst_in', 'VGPR_32', Int32, 'VGPR_32', (), Int32, isa_field='vdst'),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 13, 14), Int32),
    ),
)
V_CVT_SCALEF32_SR_FP8_F16 = MachineForm(
    'V_CVT_SCALEF32_SR_FP8_F16_e64', 'V_CVT_SCALEF32_SR_FP8_F16_vi', ('gfx950',),
    ('HasFP8ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '$vdst = $vdst_in',
    'llvm.amdgcn.inst.v.cvt.scalef32.sr.fp8.f16.e64', defs=(), api_name='V_CVT_SCALEF32_SR_FP8_F16',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f16', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'Int32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),)),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2_modifiers', 'FP32InputMods', Int32, None, (63, 10), Int32, (('op_sel', 2, 2),), modifier_for='src2'),
        MachineOperand('src2', 'VSrc_f32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
        MachineOperand('vdst_in', 'VGPR_32', Int32, 'VGPR_32', (), Int32, isa_field='vdst'),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 13, 14), Int32),
    ),
)
V_CVT_SCALEF32_SR_FP8_F32 = MachineForm(
    'V_CVT_SCALEF32_SR_FP8_F32_e64', 'V_CVT_SCALEF32_SR_FP8_F32_vi', ('gfx950',),
    ('HasFP8ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '$vdst = $vdst_in',
    'llvm.amdgcn.inst.v.cvt.scalef32.sr.fp8.f32.e64', defs=(), api_name='V_CVT_SCALEF32_SR_FP8_F32',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'Int32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),)),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2_modifiers', 'FP32InputMods', Int32, None, (63, 10), Int32, (('op_sel', 2, 2),), modifier_for='src2'),
        MachineOperand('src2', 'VSrc_f32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
        MachineOperand('vdst_in', 'VGPR_32', Int32, 'VGPR_32', (), Int32, isa_field='vdst'),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 13, 14), Int32),
    ),
)
V_CVT_SCALEF32_SR_PK32_BF6_BF16 = MachineForm(
    'V_CVT_SCALEF32_SR_PK32_BF6_BF16_e64', 'V_CVT_SCALEF32_SR_PK32_BF6_BF16_gfx9', ('gfx950',),
    ('HasF16BF16ToFP6BF6ConversionScaleInsts', 'isGFX9Only'), ('MODE', 'EXEC'), '@earlyclobber $vdst',
    'llvm.amdgcn.inst.v.cvt.scalef32.sr.pk32.bf6.bf16.e64', defs=(), api_name='V_CVT_SCALEF32_SR_PK32_BF6_BF16',
    outputs=(
        MachineOperand('vdst', 'VReg_192_AlignTarget', Int32x6, 'VReg_192_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x6),
    ),
    inputs=(
        MachineOperand('src0', 'VRegSrc_512', Int32x16, 'VReg_512_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32x16),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2', 'VSrc_f32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
    ),
)
V_CVT_SCALEF32_SR_PK32_BF6_F16 = MachineForm(
    'V_CVT_SCALEF32_SR_PK32_BF6_F16_e64', 'V_CVT_SCALEF32_SR_PK32_BF6_F16_gfx9', ('gfx950',),
    ('HasF16BF16ToFP6BF6ConversionScaleInsts', 'isGFX9Only'), ('MODE', 'EXEC'), '@earlyclobber $vdst',
    'llvm.amdgcn.inst.v.cvt.scalef32.sr.pk32.bf6.f16.e64', defs=(), api_name='V_CVT_SCALEF32_SR_PK32_BF6_F16',
    outputs=(
        MachineOperand('vdst', 'VReg_192_AlignTarget', Int32x6, 'VReg_192_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x6),
    ),
    inputs=(
        MachineOperand('src0', 'VRegSrc_512', Int32x16, 'VReg_512_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32x16),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2', 'VSrc_f32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
    ),
)
V_CVT_SCALEF32_SR_PK32_BF6_F32 = MachineForm(
    'V_CVT_SCALEF32_SR_PK32_BF6_F32_e64', 'V_CVT_SCALEF32_SR_PK32_BF6_F32_gfx9', ('gfx950',),
    ('HasF16BF16ToFP6BF6ConversionScaleInsts', 'isGFX9Only'), ('MODE', 'EXEC'), '@earlyclobber $vdst',
    'llvm.amdgcn.inst.v.cvt.scalef32.sr.pk32.bf6.f32.e64', defs=(), api_name='V_CVT_SCALEF32_SR_PK32_BF6_F32',
    outputs=(
        MachineOperand('vdst', 'VReg_192_AlignTarget', Int32x6, 'VReg_192_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x6),
    ),
    inputs=(
        MachineOperand('src0', 'VRegSrc_1024', Int32x32, 'VReg_1024_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32x32),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2', 'VSrc_f32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
    ),
)
V_CVT_SCALEF32_SR_PK32_FP6_BF16 = MachineForm(
    'V_CVT_SCALEF32_SR_PK32_FP6_BF16_e64', 'V_CVT_SCALEF32_SR_PK32_FP6_BF16_gfx9', ('gfx950',),
    ('HasF16BF16ToFP6BF6ConversionScaleInsts', 'isGFX9Only'), ('MODE', 'EXEC'), '@earlyclobber $vdst',
    'llvm.amdgcn.inst.v.cvt.scalef32.sr.pk32.fp6.bf16.e64', defs=(), api_name='V_CVT_SCALEF32_SR_PK32_FP6_BF16',
    outputs=(
        MachineOperand('vdst', 'VReg_192_AlignTarget', Int32x6, 'VReg_192_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x6),
    ),
    inputs=(
        MachineOperand('src0', 'VRegSrc_512', Int32x16, 'VReg_512_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32x16),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2', 'VSrc_f32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
    ),
)
V_CVT_SCALEF32_SR_PK32_FP6_F16 = MachineForm(
    'V_CVT_SCALEF32_SR_PK32_FP6_F16_e64', 'V_CVT_SCALEF32_SR_PK32_FP6_F16_gfx9', ('gfx950',),
    ('HasF16BF16ToFP6BF6ConversionScaleInsts', 'isGFX9Only'), ('MODE', 'EXEC'), '@earlyclobber $vdst',
    'llvm.amdgcn.inst.v.cvt.scalef32.sr.pk32.fp6.f16.e64', defs=(), api_name='V_CVT_SCALEF32_SR_PK32_FP6_F16',
    outputs=(
        MachineOperand('vdst', 'VReg_192_AlignTarget', Int32x6, 'VReg_192_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x6),
    ),
    inputs=(
        MachineOperand('src0', 'VRegSrc_512', Int32x16, 'VReg_512_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32x16),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2', 'VSrc_f32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
    ),
)
V_CVT_SCALEF32_SR_PK32_FP6_F32 = MachineForm(
    'V_CVT_SCALEF32_SR_PK32_FP6_F32_e64', 'V_CVT_SCALEF32_SR_PK32_FP6_F32_gfx9', ('gfx950',),
    ('HasF16BF16ToFP6BF6ConversionScaleInsts', 'isGFX9Only'), ('MODE', 'EXEC'), '@earlyclobber $vdst',
    'llvm.amdgcn.inst.v.cvt.scalef32.sr.pk32.fp6.f32.e64', defs=(), api_name='V_CVT_SCALEF32_SR_PK32_FP6_F32',
    outputs=(
        MachineOperand('vdst', 'VReg_192_AlignTarget', Int32x6, 'VReg_192_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x6),
    ),
    inputs=(
        MachineOperand('src0', 'VRegSrc_1024', Int32x32, 'VReg_1024_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32x32),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2', 'VSrc_f32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
    ),
)
V_CVT_SCALEF32_SR_PK_FP4_BF16 = MachineForm(
    'V_CVT_SCALEF32_SR_PK_FP4_BF16_e64', 'V_CVT_SCALEF32_SR_PK_FP4_BF16_vi', ('gfx950',),
    ('HasFP4ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '@earlyclobber $vdst, $vdst = $vdst_in',
    'llvm.amdgcn.inst.v.cvt.scalef32.sr.pk.fp4.bf16.e64', defs=(), api_name='V_CVT_SCALEF32_SR_PK_FP4_BF16',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'PackedF16InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3))),
        MachineOperand('src0', 'VSrc_v2bf16', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'Int32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),)),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2_modifiers', 'FP32InputMods', Int32, None, (63, 10), Int32, (('op_sel', 2, 2),), modifier_for='src2'),
        MachineOperand('src2', 'VSrc_f32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
        MachineOperand('vdst_in', 'VGPR_32', Int32, 'VGPR_32', (), Int32, isa_field='vdst'),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 13, 14), Int32),
    ),
)
V_CVT_SCALEF32_SR_PK_FP4_F16 = MachineForm(
    'V_CVT_SCALEF32_SR_PK_FP4_F16_e64', 'V_CVT_SCALEF32_SR_PK_FP4_F16_vi', ('gfx950',),
    ('HasFP4ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '@earlyclobber $vdst, $vdst = $vdst_in',
    'llvm.amdgcn.inst.v.cvt.scalef32.sr.pk.fp4.f16.e64', defs=(), api_name='V_CVT_SCALEF32_SR_PK_FP4_F16',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'PackedF16InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3))),
        MachineOperand('src0', 'VSrc_v2f16', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'Int32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),)),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2_modifiers', 'FP32InputMods', Int32, None, (63, 10), Int32, (('op_sel', 2, 2),), modifier_for='src2'),
        MachineOperand('src2', 'VSrc_f32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
        MachineOperand('vdst_in', 'VGPR_32', Int32, 'VGPR_32', (), Int32, isa_field='vdst'),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 13, 14), Int32),
    ),
)
V_CVT_SCALEF32_SR_PK_FP4_F32 = MachineForm(
    'V_CVT_SCALEF32_SR_PK_FP4_F32_e64', 'V_CVT_SCALEF32_SR_PK_FP4_F32_vi', ('gfx950',),
    ('HasFP4ConversionScaleInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '@earlyclobber $vdst, $vdst = $vdst_in',
    'llvm.amdgcn.inst.v.cvt.scalef32.sr.pk.fp4.f32.e64', defs=(), api_name='V_CVT_SCALEF32_SR_PK_FP4_F32',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'PackedVGPRF32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3))),
        MachineOperand('src0', 'VRegSrc_64', Int32x2, 'VReg_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32x2),
        MachineOperand('src1_modifiers', 'Int32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),)),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2_modifiers', 'FP32InputMods', Int32, None, (63, 10), Int32, (('op_sel', 2, 2),), modifier_for='src2'),
        MachineOperand('src2', 'VSrc_f32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
        MachineOperand('vdst_in', 'VGPR_32', Int32, 'VGPR_32', (), Int32, isa_field='vdst'),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 13, 14), Int32),
    ),
)
V_CVT_SR_BF8_F32 = MachineForm(
    'V_CVT_SR_BF8_F32_e64', 'V_CVT_SR_BF8_F32_vi', ('gfx942', 'gfx950'),
    ('HasFP8ConversionInsts', 'HasCvtFP8SDWASrcSel', 'isGFX8GFX9'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.cvt.sr.bf8.f32.e64', defs=(), api_name='V_CVT_SR_BF8_F32',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),), modifier_for='src1'),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2_modifiers', 'FP32InputMods', Int32, None, (63, 10), Int32, (('op_sel', 2, 2),), modifier_for='vdst'),
        MachineOperand('src2', 'VGPR_32', Int32, 'VGPR_32', (), Int32, isa_field='vdst'),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 13, 14), Int32),
    ),
)
V_CVT_SR_FP8_F32 = MachineForm(
    'V_CVT_SR_FP8_F32_e64', 'V_CVT_SR_FP8_F32_vi', ('gfx942', 'gfx950'),
    ('HasFP8ConversionInsts', 'HasCvtFP8SDWASrcSel', 'isGFX8GFX9'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.cvt.sr.fp8.f32.e64', defs=(), api_name='V_CVT_SR_FP8_F32',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),), modifier_for='src1'),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2_modifiers', 'FP32InputMods', Int32, None, (63, 10), Int32, (('op_sel', 2, 2),), modifier_for='vdst'),
        MachineOperand('src2', 'VGPR_32', Int32, 'VGPR_32', (), Int32, isa_field='vdst'),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 13, 14), Int32),
    ),
)
V_DOT2_F32_BF16 = MachineForm(
    'V_DOT2_F32_BF16', 'V_DOT2_F32_BF16_vi', ('gfx950',),
    ('HasDot12Insts', 'HasVOP3PInsts'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.dot2.f32.bf16', defs=(), api_name='V_DOT2_F32_BF16',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'PackedF16InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel_hi', 0, 3))),
        MachineOperand('src0', 'VSrc_v2bf16', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'PackedF16InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2), ('op_sel_hi', 1, 3))),
        MachineOperand('src1', 'VSrc_v2bf16', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2_modifiers', 'PackedF16InputMods', Int32, None, (63, 10), Int32, (('op_sel', 2, 2), ('op_sel_hi', 2, 3))),
        MachineOperand('src2', 'VSrc_f32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 13), Int32),
        MachineOperand('op_sel_hi', 'op_sel_hi0', Int32, None, (59, 60, 14), Int32),
        MachineOperand('neg_lo', 'neg_lo0', Int32, None, (), Int32),
        MachineOperand('neg_hi', 'neg_hi0', Int32, None, (), Int32),
    ),
)
V_DOT2_F32_F16 = MachineForm(
    'V_DOT2_F32_F16', 'V_DOT2_F32_F16_vi', ('gfx942', 'gfx950'),
    ('HasDot10Insts', 'HasVOP3PInsts'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.dot2.f32.f16', defs=(), api_name='V_DOT2_F32_F16',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'PackedF16InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel_hi', 0, 3))),
        MachineOperand('src0', 'VSrc_v2f16', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'PackedF16InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2), ('op_sel_hi', 1, 3))),
        MachineOperand('src1', 'VSrc_v2f16', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2_modifiers', 'PackedF16InputMods', Int32, None, (63, 10), Int32, (('op_sel', 2, 2), ('op_sel_hi', 2, 3))),
        MachineOperand('src2', 'VSrc_f32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 13), Int32),
        MachineOperand('op_sel_hi', 'op_sel_hi0', Int32, None, (59, 60, 14), Int32),
        MachineOperand('neg_lo', 'neg_lo0', Int32, None, (), Int32),
        MachineOperand('neg_hi', 'neg_hi0', Int32, None, (), Int32),
    ),
)
V_DOT2_I32_I16 = MachineForm(
    'V_DOT2_I32_I16', 'V_DOT2_I32_I16_vi', ('gfx942', 'gfx950'),
    ('HasDot2Insts', 'HasVOP3PInsts'), ('EXEC',), '',
    'llvm.amdgcn.inst.v.dot2.i32.i16', defs=(), api_name='V_DOT2_I32_I16',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'PackedI16InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel_hi', 0, 3))),
        MachineOperand('src0', 'VSrc_v2b16', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'PackedI16InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2), ('op_sel_hi', 1, 3))),
        MachineOperand('src1', 'VSrc_v2b16', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2_modifiers', 'PackedI16InputMods', Int32, None, (63, 10), Int32, (('op_sel', 2, 2), ('op_sel_hi', 2, 3))),
        MachineOperand('src2', 'VSrc_b32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 13), Int32),
        MachineOperand('op_sel_hi', 'op_sel_hi0', Int32, None, (59, 60, 14), Int32),
        MachineOperand('neg_lo', 'neg_lo0', Int32, None, (), Int32),
        MachineOperand('neg_hi', 'neg_hi0', Int32, None, (), Int32),
    ),
)
V_DOT2_U32_U16 = MachineForm(
    'V_DOT2_U32_U16', 'V_DOT2_U32_U16_vi', ('gfx942', 'gfx950'),
    ('HasDot2Insts', 'HasVOP3PInsts'), ('EXEC',), '',
    'llvm.amdgcn.inst.v.dot2.u32.u16', defs=(), api_name='V_DOT2_U32_U16',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'PackedI16InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel_hi', 0, 3))),
        MachineOperand('src0', 'VSrc_v2b16', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'PackedI16InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2), ('op_sel_hi', 1, 3))),
        MachineOperand('src1', 'VSrc_v2b16', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2_modifiers', 'PackedI16InputMods', Int32, None, (63, 10), Int32, (('op_sel', 2, 2), ('op_sel_hi', 2, 3))),
        MachineOperand('src2', 'VSrc_b32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 13), Int32),
        MachineOperand('op_sel_hi', 'op_sel_hi0', Int32, None, (59, 60, 14), Int32),
        MachineOperand('neg_lo', 'neg_lo0', Int32, None, (), Int32),
        MachineOperand('neg_hi', 'neg_hi0', Int32, None, (), Int32),
    ),
)
V_DOT4_I32_I8 = MachineForm(
    'V_DOT4_I32_I8', 'V_DOT4_I32_I8_vi', ('gfx942', 'gfx950'),
    ('HasSignedDotInsts', 'HasVOP3PInsts'), ('EXEC',), '',
    'llvm.amdgcn.inst.v.dot4.i32.i8', defs=(), api_name='V_DOT4_I32_I8',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'PackedI16InputMods', Int32, None, (61, 8), Int32),
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'PackedI16InputMods', Int32, None, (62, 9), Int32),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2_modifiers', 'PackedI16InputMods', Int32, None, (63, 10), Int32),
        MachineOperand('src2', 'VSrc_b32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('neg_lo', 'neg_lo0', Int32, None, (), Int32),
        MachineOperand('neg_hi', 'neg_hi0', Int32, None, (), Int32),
    ),
)
V_DOT4_U32_U8 = MachineForm(
    'V_DOT4_U32_U8', 'V_DOT4_U32_U8_vi', ('gfx942', 'gfx950'),
    ('HasDot7Insts', 'HasVOP3PInsts'), ('EXEC',), '',
    'llvm.amdgcn.inst.v.dot4.u32.u8', defs=(), api_name='V_DOT4_U32_U8',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'PackedI16InputMods', Int32, None, (61, 8), Int32),
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'PackedI16InputMods', Int32, None, (62, 9), Int32),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2_modifiers', 'PackedI16InputMods', Int32, None, (63, 10), Int32),
        MachineOperand('src2', 'VSrc_b32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('neg_lo', 'neg_lo0', Int32, None, (), Int32),
        MachineOperand('neg_hi', 'neg_hi0', Int32, None, (), Int32),
    ),
)
V_DOT8_I32_I4 = MachineForm(
    'V_DOT8_I32_I4', 'V_DOT8_I32_I4_vi', ('gfx942', 'gfx950'),
    ('HasSignedDotInsts', 'HasVOP3PInsts'), ('EXEC',), '',
    'llvm.amdgcn.inst.v.dot8.i32.i4', defs=(), api_name='V_DOT8_I32_I4',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'PackedI16InputMods', Int32, None, (61, 8), Int32),
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'PackedI16InputMods', Int32, None, (62, 9), Int32),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2_modifiers', 'PackedI16InputMods', Int32, None, (63, 10), Int32),
        MachineOperand('src2', 'VSrc_b32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('neg_lo', 'neg_lo0', Int32, None, (), Int32),
        MachineOperand('neg_hi', 'neg_hi0', Int32, None, (), Int32),
    ),
)
V_DOT8_U32_U4 = MachineForm(
    'V_DOT8_U32_U4', 'V_DOT8_U32_U4_vi', ('gfx942', 'gfx950'),
    ('HasDot7Insts', 'HasVOP3PInsts'), ('EXEC',), '',
    'llvm.amdgcn.inst.v.dot8.u32.u4', defs=(), api_name='V_DOT8_U32_U4',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'PackedI16InputMods', Int32, None, (61, 8), Int32),
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'PackedI16InputMods', Int32, None, (62, 9), Int32),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2_modifiers', 'PackedI16InputMods', Int32, None, (63, 10), Int32),
        MachineOperand('src2', 'VSrc_b32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('neg_lo', 'neg_lo0', Int32, None, (), Int32),
        MachineOperand('neg_hi', 'neg_hi0', Int32, None, (), Int32),
    ),
)
V_MBCNT_HI_U32_B32 = MachineForm(
    'V_MBCNT_HI_U32_B32_e64', 'V_MBCNT_HI_U32_B32_e64_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.v.mbcnt.hi.u32.b32.e64', defs=(), api_name='V_MBCNT_HI_U32_B32',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
    ),
)
V_MBCNT_LO_U32_B32 = MachineForm(
    'V_MBCNT_LO_U32_B32_e64', 'V_MBCNT_LO_U32_B32_e64_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.v.mbcnt.lo.u32.b32.e64', defs=(), api_name='V_MBCNT_LO_U32_B32',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
    ),
)
V_MED3_F16 = MachineForm(
    'V_MED3_F16_e64', 'V_MED3_F16_vi', ('gfx942', 'gfx950'),
    ('isGFX9Plus', 'NotHasTrue16BitInsts', 'isGFX8GFX9'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.med3.f16.e64', defs=(), api_name='V_MED3_F16',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float16, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP16InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel', 3, 3)), modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f16', Float16, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1_modifiers', 'FP16InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2),), modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f16', Float16, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2_modifiers', 'FP16InputMods', Int32, None, (63, 10), Int32, (('op_sel', 2, 2),), modifier_for='src2'),
        MachineOperand('src2', 'VSrc_f16', Float16, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('omod', 'omod0', Int32, None, (59, 60), Int32),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12, 13, 14), Int32),
    ),
)
V_MED3_F32 = MachineForm(
    'V_MED3_F32_e64', 'V_MED3_F32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.med3.f32.e64', defs=(), api_name='V_MED3_F32',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Float32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Float32),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'FP32InputMods', Int32, None, (61, 8), Int32, modifier_for='src0'),
        MachineOperand('src0', 'VSrc_f32', Float32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Float32),
        MachineOperand('src1_modifiers', 'FP32InputMods', Int32, None, (62, 9), Int32, modifier_for='src1'),
        MachineOperand('src1', 'VSrc_f32', Float32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Float32),
        MachineOperand('src2_modifiers', 'FP32InputMods', Int32, None, (63, 10), Int32, modifier_for='src2'),
        MachineOperand('src2', 'VSrc_f32', Float32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Float32),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('omod', 'omod0', Int32, None, (59, 60), Int32),
    ),
)
V_MFMA_F32_16X16X128_F8F6F4 = (
    MachineForm(
        'V_MFMA_F32_16X16X128_F8F6F4_f8_f8_vgprcd_e64', 'V_MFMA_F32_16X16X128_F8F6F4_f8_f8_gfx940_vcd', ('gfx950',),
        ('isGFX90APlus', 'HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '',
        'llvm.amdgcn.inst.v.mfma.f32.16x16x128.f8f6f4.f8.f8.vgprcd.e64', defs=(), api_name='V_MFMA_F32_16X16X128_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x4),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_256', Int32x8, 'AV_256_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x8),
            MachineOperand('src1', 'AVSrc_256', Int32x8, 'AV_256_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x8),
            MachineOperand('src2', 'VISrc_128_f32', Int32x4, 'VReg_128_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x4),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_F32_16X16X128_F8F6F4_f8_f6_vgprcd_e64', 'V_MFMA_F32_16X16X128_F8F6F4_f8_f6_gfx940_vcd', ('gfx950',),
        ('isGFX90APlus', 'HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '',
        'llvm.amdgcn.inst.v.mfma.f32.16x16x128.f8f6f4.f8.f6.vgprcd.e64', defs=(), api_name='V_MFMA_F32_16X16X128_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x4),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_256', Int32x8, 'AV_256_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x8),
            MachineOperand('src1', 'AVSrc_192', Int32x6, 'AV_192_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x6),
            MachineOperand('src2', 'VISrc_128_f32', Int32x4, 'VReg_128_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x4),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_F32_16X16X128_F8F6F4_f8_f4_vgprcd_e64', 'V_MFMA_F32_16X16X128_F8F6F4_f8_f4_gfx940_vcd', ('gfx950',),
        ('isGFX90APlus', 'HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '',
        'llvm.amdgcn.inst.v.mfma.f32.16x16x128.f8f6f4.f8.f4.vgprcd.e64', defs=(), api_name='V_MFMA_F32_16X16X128_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x4),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_256', Int32x8, 'AV_256_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x8),
            MachineOperand('src1', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x4),
            MachineOperand('src2', 'VISrc_128_f32', Int32x4, 'VReg_128_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x4),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_F32_16X16X128_F8F6F4_f6_f8_vgprcd_e64', 'V_MFMA_F32_16X16X128_F8F6F4_f6_f8_gfx940_vcd', ('gfx950',),
        ('isGFX90APlus', 'HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '',
        'llvm.amdgcn.inst.v.mfma.f32.16x16x128.f8f6f4.f6.f8.vgprcd.e64', defs=(), api_name='V_MFMA_F32_16X16X128_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x4),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_192', Int32x6, 'AV_192_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x6),
            MachineOperand('src1', 'AVSrc_256', Int32x8, 'AV_256_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x8),
            MachineOperand('src2', 'VISrc_128_f32', Int32x4, 'VReg_128_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x4),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_F32_16X16X128_F8F6F4_f6_f6_vgprcd_e64', 'V_MFMA_F32_16X16X128_F8F6F4_f6_f6_gfx940_vcd', ('gfx950',),
        ('isGFX90APlus', 'HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '',
        'llvm.amdgcn.inst.v.mfma.f32.16x16x128.f8f6f4.f6.f6.vgprcd.e64', defs=(), api_name='V_MFMA_F32_16X16X128_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x4),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_192', Int32x6, 'AV_192_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x6),
            MachineOperand('src1', 'AVSrc_192', Int32x6, 'AV_192_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x6),
            MachineOperand('src2', 'VISrc_128_f32', Int32x4, 'VReg_128_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x4),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_F32_16X16X128_F8F6F4_f6_f4_vgprcd_e64', 'V_MFMA_F32_16X16X128_F8F6F4_f6_f4_gfx940_vcd', ('gfx950',),
        ('isGFX90APlus', 'HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '',
        'llvm.amdgcn.inst.v.mfma.f32.16x16x128.f8f6f4.f6.f4.vgprcd.e64', defs=(), api_name='V_MFMA_F32_16X16X128_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x4),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_192', Int32x6, 'AV_192_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x6),
            MachineOperand('src1', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x4),
            MachineOperand('src2', 'VISrc_128_f32', Int32x4, 'VReg_128_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x4),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_F32_16X16X128_F8F6F4_f4_f8_vgprcd_e64', 'V_MFMA_F32_16X16X128_F8F6F4_f4_f8_gfx940_vcd', ('gfx950',),
        ('isGFX90APlus', 'HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '',
        'llvm.amdgcn.inst.v.mfma.f32.16x16x128.f8f6f4.f4.f8.vgprcd.e64', defs=(), api_name='V_MFMA_F32_16X16X128_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x4),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x4),
            MachineOperand('src1', 'AVSrc_256', Int32x8, 'AV_256_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x8),
            MachineOperand('src2', 'VISrc_128_f32', Int32x4, 'VReg_128_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x4),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_F32_16X16X128_F8F6F4_f4_f6_vgprcd_e64', 'V_MFMA_F32_16X16X128_F8F6F4_f4_f6_gfx940_vcd', ('gfx950',),
        ('isGFX90APlus', 'HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '',
        'llvm.amdgcn.inst.v.mfma.f32.16x16x128.f8f6f4.f4.f6.vgprcd.e64', defs=(), api_name='V_MFMA_F32_16X16X128_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x4),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x4),
            MachineOperand('src1', 'AVSrc_192', Int32x6, 'AV_192_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x6),
            MachineOperand('src2', 'VISrc_128_f32', Int32x4, 'VReg_128_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x4),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_F32_16X16X128_F8F6F4_f4_f4_vgprcd_e64', 'V_MFMA_F32_16X16X128_F8F6F4_f4_f4_gfx940_vcd', ('gfx950',),
        ('isGFX90APlus', 'HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '',
        'llvm.amdgcn.inst.v.mfma.f32.16x16x128.f8f6f4.f4.f4.vgprcd.e64', defs=(), api_name='V_MFMA_F32_16X16X128_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x4),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x4),
            MachineOperand('src1', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x4),
            MachineOperand('src2', 'VISrc_128_f32', Int32x4, 'VReg_128_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x4),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
        ),
    ),
)
V_MFMA_F32_16X16X16_BF16 = MachineForm(
    'V_MFMA_F32_16X16X16BF16_1K_vgprcd_e64', 'V_MFMA_F32_16X16X16BF16_1K_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'isGFX940Plus'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.mfma.f32.16x16x16bf16.1k.vgprcd.e64', defs=(), api_name='V_MFMA_F32_16X16X16_BF16',
    outputs=(
        MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x2),
        MachineOperand('src2', 'VISrc_128_b32', Int32x4, 'VReg_128_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x4),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F32_16X16X16_F16 = MachineForm(
    'V_MFMA_F32_16X16X16F16_vgprcd_e64', 'V_MFMA_F32_16X16X16F16_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'HasMAIInsts', 'isGFX940Plus'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.mfma.f32.16x16x16f16.vgprcd.e64', defs=(), api_name='V_MFMA_F32_16X16X16_F16',
    outputs=(
        MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x2),
        MachineOperand('src2', 'VISrc_128_b32', Int32x4, 'VReg_128_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x4),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F32_16X16X1_4B_F32 = MachineForm(
    'V_MFMA_F32_16X16X1F32_mac_vgprcd_e64', 'V_MFMA_F32_16X16X1F32_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'HasMAIInsts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.mfma.f32.16x16x1f32.vgprcd.e64', defs=(), api_name='V_MFMA_F32_16X16X1_4B_F32',
    outputs=(
        MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_32', Int32, 'AV_32', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32),
        MachineOperand('src1', 'AVSrc_32', Int32, 'AV_32', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32),
        MachineOperand('src2', 'VISrc_512_f32', Int32x16, 'VReg_512_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x16),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F32_16X16X32_BF16 = MachineForm(
    'V_MFMA_F32_16X16X32_BF16_vgprcd_e64', 'V_MFMA_F32_16X16X32_BF16_gfx940_vcd', ('gfx950',),
    ('isGFX90APlus', 'HasGFX950Insts'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.mfma.f32.16x16x32.bf16.vgprcd.e64', defs=(), api_name='V_MFMA_F32_16X16X32_BF16',
    outputs=(
        MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x4),
        MachineOperand('src1', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x4),
        MachineOperand('src2', 'VISrc_128_f32', Int32x4, 'VReg_128_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x4),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F32_16X16X32_BF8_BF8 = MachineForm(
    'V_MFMA_F32_16X16X32_BF8_BF8_vgprcd_e64', 'V_MFMA_F32_16X16X32_BF8_BF8_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'HasFP8Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.mfma.f32.16x16x32.bf8.bf8.vgprcd.e64', defs=(), api_name='V_MFMA_F32_16X16X32_BF8_BF8',
    outputs=(
        MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x2),
        MachineOperand('src2', 'VISrc_128_b32', Int32x4, 'VReg_128_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x4),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F32_16X16X32_BF8_FP8 = MachineForm(
    'V_MFMA_F32_16X16X32_BF8_FP8_vgprcd_e64', 'V_MFMA_F32_16X16X32_BF8_FP8_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'HasFP8Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.mfma.f32.16x16x32.bf8.fp8.vgprcd.e64', defs=(), api_name='V_MFMA_F32_16X16X32_BF8_FP8',
    outputs=(
        MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x2),
        MachineOperand('src2', 'VISrc_128_b32', Int32x4, 'VReg_128_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x4),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F32_16X16X32_F16 = MachineForm(
    'V_MFMA_F32_16X16X32_F16_vgprcd_e64', 'V_MFMA_F32_16X16X32_F16_gfx940_vcd', ('gfx950',),
    ('isGFX90APlus', 'HasGFX950Insts'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.mfma.f32.16x16x32.f16.vgprcd.e64', defs=(), api_name='V_MFMA_F32_16X16X32_F16',
    outputs=(
        MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x4),
        MachineOperand('src1', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x4),
        MachineOperand('src2', 'VISrc_128_f32', Int32x4, 'VReg_128_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x4),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F32_16X16X32_FP8_BF8 = MachineForm(
    'V_MFMA_F32_16X16X32_FP8_BF8_vgprcd_e64', 'V_MFMA_F32_16X16X32_FP8_BF8_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'HasFP8Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.mfma.f32.16x16x32.fp8.bf8.vgprcd.e64', defs=(), api_name='V_MFMA_F32_16X16X32_FP8_BF8',
    outputs=(
        MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x2),
        MachineOperand('src2', 'VISrc_128_b32', Int32x4, 'VReg_128_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x4),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F32_16X16X32_FP8_FP8 = MachineForm(
    'V_MFMA_F32_16X16X32_FP8_FP8_vgprcd_e64', 'V_MFMA_F32_16X16X32_FP8_FP8_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'HasFP8Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.mfma.f32.16x16x32.fp8.fp8.vgprcd.e64', defs=(), api_name='V_MFMA_F32_16X16X32_FP8_FP8',
    outputs=(
        MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x2),
        MachineOperand('src2', 'VISrc_128_b32', Int32x4, 'VReg_128_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x4),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F32_16X16X4_4B_BF16 = MachineForm(
    'V_MFMA_F32_16X16X4BF16_1K_mac_vgprcd_e64', 'V_MFMA_F32_16X16X4BF16_1K_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.mfma.f32.16x16x4bf16.1k.vgprcd.e64', defs=(), api_name='V_MFMA_F32_16X16X4_4B_BF16',
    outputs=(
        MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x2),
        MachineOperand('src2', 'VISrc_512_b32', Int32x16, 'VReg_512_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x16),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F32_16X16X4_4B_F16 = MachineForm(
    'V_MFMA_F32_16X16X4F16_mac_vgprcd_e64', 'V_MFMA_F32_16X16X4F16_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'HasMAIInsts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.mfma.f32.16x16x4f16.vgprcd.e64', defs=(), api_name='V_MFMA_F32_16X16X4_4B_F16',
    outputs=(
        MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x2),
        MachineOperand('src2', 'VISrc_512_b32', Int32x16, 'VReg_512_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x16),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F32_16X16X4_F32 = MachineForm(
    'V_MFMA_F32_16X16X4F32_vgprcd_e64', 'V_MFMA_F32_16X16X4F32_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'HasMAIInsts', 'isGFX940Plus'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.mfma.f32.16x16x4f32.vgprcd.e64', defs=(), api_name='V_MFMA_F32_16X16X4_F32',
    outputs=(
        MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_32', Int32, 'AV_32', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32),
        MachineOperand('src1', 'AVSrc_32', Int32, 'AV_32', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32),
        MachineOperand('src2', 'VISrc_128_f32', Int32x4, 'VReg_128_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x4),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F32_16X16X8_XF32 = MachineForm(
    'V_MFMA_F32_16X16X8XF32_vgprcd_e64', 'V_MFMA_F32_16X16X8XF32_gfx940_vcd', ('gfx942',),
    ('isGFX90APlus', 'HasXF32Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.mfma.f32.16x16x8xf32.vgprcd.e64', defs=(), api_name='V_MFMA_F32_16X16X8_XF32',
    outputs=(
        MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x2),
        MachineOperand('src2', 'VISrc_128_b32', Int32x4, 'VReg_128_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x4),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F32_32X32X16_BF16 = MachineForm(
    'V_MFMA_F32_32X32X16_BF16_mac_vgprcd_e64', 'V_MFMA_F32_32X32X16_BF16_gfx940_vcd', ('gfx950',),
    ('isGFX90APlus', 'HasGFX950Insts'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.mfma.f32.32x32x16.bf16.vgprcd.e64', defs=(), api_name='V_MFMA_F32_32X32X16_BF16',
    outputs=(
        MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x4),
        MachineOperand('src1', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x4),
        MachineOperand('src2', 'VISrc_512_f32', Int32x16, 'VReg_512_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x16),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F32_32X32X16_BF8_BF8 = MachineForm(
    'V_MFMA_F32_32X32X16_BF8_BF8_mac_vgprcd_e64', 'V_MFMA_F32_32X32X16_BF8_BF8_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'HasFP8Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.mfma.f32.32x32x16.bf8.bf8.vgprcd.e64', defs=(), api_name='V_MFMA_F32_32X32X16_BF8_BF8',
    outputs=(
        MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x2),
        MachineOperand('src2', 'VISrc_512_b32', Int32x16, 'VReg_512_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x16),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F32_32X32X16_BF8_FP8 = MachineForm(
    'V_MFMA_F32_32X32X16_BF8_FP8_mac_vgprcd_e64', 'V_MFMA_F32_32X32X16_BF8_FP8_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'HasFP8Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.mfma.f32.32x32x16.bf8.fp8.vgprcd.e64', defs=(), api_name='V_MFMA_F32_32X32X16_BF8_FP8',
    outputs=(
        MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x2),
        MachineOperand('src2', 'VISrc_512_b32', Int32x16, 'VReg_512_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x16),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F32_32X32X16_F16 = MachineForm(
    'V_MFMA_F32_32X32X16_F16_mac_vgprcd_e64', 'V_MFMA_F32_32X32X16_F16_gfx940_vcd', ('gfx950',),
    ('isGFX90APlus', 'HasGFX950Insts'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.mfma.f32.32x32x16.f16.vgprcd.e64', defs=(), api_name='V_MFMA_F32_32X32X16_F16',
    outputs=(
        MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x4),
        MachineOperand('src1', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x4),
        MachineOperand('src2', 'VISrc_512_f32', Int32x16, 'VReg_512_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x16),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F32_32X32X16_FP8_BF8 = MachineForm(
    'V_MFMA_F32_32X32X16_FP8_BF8_mac_vgprcd_e64', 'V_MFMA_F32_32X32X16_FP8_BF8_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'HasFP8Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.mfma.f32.32x32x16.fp8.bf8.vgprcd.e64', defs=(), api_name='V_MFMA_F32_32X32X16_FP8_BF8',
    outputs=(
        MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x2),
        MachineOperand('src2', 'VISrc_512_b32', Int32x16, 'VReg_512_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x16),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F32_32X32X16_FP8_FP8 = MachineForm(
    'V_MFMA_F32_32X32X16_FP8_FP8_mac_vgprcd_e64', 'V_MFMA_F32_32X32X16_FP8_FP8_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'HasFP8Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.mfma.f32.32x32x16.fp8.fp8.vgprcd.e64', defs=(), api_name='V_MFMA_F32_32X32X16_FP8_FP8',
    outputs=(
        MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x2),
        MachineOperand('src2', 'VISrc_512_b32', Int32x16, 'VReg_512_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x16),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F32_32X32X1_2B_F32 = MachineForm(
    'V_MFMA_F32_32X32X1F32_mac_vgprcd_e64', 'V_MFMA_F32_32X32X1F32_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'HasMAIInsts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.mfma.f32.32x32x1f32.vgprcd.e64', defs=(), api_name='V_MFMA_F32_32X32X1_2B_F32',
    outputs=(
        MachineOperand('vdst', 'VDst_1024', Int32x32, 'VReg_1024_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x32),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_32', Int32, 'AV_32', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32),
        MachineOperand('src1', 'AVSrc_32', Int32, 'AV_32', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32),
        MachineOperand('src2', 'VISrc_1024_f32', Int32x32, 'VReg_1024_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x32),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F32_32X32X2_F32 = MachineForm(
    'V_MFMA_F32_32X32X2F32_mac_vgprcd_e64', 'V_MFMA_F32_32X32X2F32_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'HasMAIInsts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.mfma.f32.32x32x2f32.vgprcd.e64', defs=(), api_name='V_MFMA_F32_32X32X2_F32',
    outputs=(
        MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_32', Int32, 'AV_32', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32),
        MachineOperand('src1', 'AVSrc_32', Int32, 'AV_32', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32),
        MachineOperand('src2', 'VISrc_512_f32', Int32x16, 'VReg_512_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x16),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F32_32X32X4_2B_BF16 = MachineForm(
    'V_MFMA_F32_32X32X4BF16_1K_mac_vgprcd_e64', 'V_MFMA_F32_32X32X4BF16_1K_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.mfma.f32.32x32x4bf16.1k.vgprcd.e64', defs=(), api_name='V_MFMA_F32_32X32X4_2B_BF16',
    outputs=(
        MachineOperand('vdst', 'VDst_1024', Int32x32, 'VReg_1024_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x32),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x2),
        MachineOperand('src2', 'VISrc_1024_b32', Int32x32, 'VReg_1024_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x32),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F32_32X32X4_2B_F16 = MachineForm(
    'V_MFMA_F32_32X32X4F16_mac_vgprcd_e64', 'V_MFMA_F32_32X32X4F16_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'HasMAIInsts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.mfma.f32.32x32x4f16.vgprcd.e64', defs=(), api_name='V_MFMA_F32_32X32X4_2B_F16',
    outputs=(
        MachineOperand('vdst', 'VDst_1024', Int32x32, 'VReg_1024_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x32),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x2),
        MachineOperand('src2', 'VISrc_1024_b32', Int32x32, 'VReg_1024_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x32),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F32_32X32X4_XF32 = MachineForm(
    'V_MFMA_F32_32X32X4XF32_mac_vgprcd_e64', 'V_MFMA_F32_32X32X4XF32_gfx940_vcd', ('gfx942',),
    ('isGFX90APlus', 'HasXF32Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.mfma.f32.32x32x4xf32.vgprcd.e64', defs=(), api_name='V_MFMA_F32_32X32X4_XF32',
    outputs=(
        MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x2),
        MachineOperand('src2', 'VISrc_512_b32', Int32x16, 'VReg_512_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x16),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F32_32X32X64_F8F6F4 = (
    MachineForm(
        'V_MFMA_F32_32X32X64_F8F6F4_f8_f8_mac_vgprcd_e64', 'V_MFMA_F32_32X32X64_F8F6F4_f8_f8_gfx940_vcd', ('gfx950',),
        ('isGFX90APlus', 'HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
        'llvm.amdgcn.inst.v.mfma.f32.32x32x64.f8f6f4.f8.f8.vgprcd.e64', defs=(), api_name='V_MFMA_F32_32X32X64_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_256', Int32x8, 'AV_256_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x8),
            MachineOperand('src1', 'AVSrc_256', Int32x8, 'AV_256_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x8),
            MachineOperand('src2', 'VISrc_512_f32', Int32x16, 'VReg_512_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x16),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_F32_32X32X64_F8F6F4_f8_f6_mac_vgprcd_e64', 'V_MFMA_F32_32X32X64_F8F6F4_f8_f6_gfx940_vcd', ('gfx950',),
        ('isGFX90APlus', 'HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
        'llvm.amdgcn.inst.v.mfma.f32.32x32x64.f8f6f4.f8.f6.vgprcd.e64', defs=(), api_name='V_MFMA_F32_32X32X64_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_256', Int32x8, 'AV_256_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x8),
            MachineOperand('src1', 'AVSrc_192', Int32x6, 'AV_192_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x6),
            MachineOperand('src2', 'VISrc_512_f32', Int32x16, 'VReg_512_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x16),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_F32_32X32X64_F8F6F4_f8_f4_mac_vgprcd_e64', 'V_MFMA_F32_32X32X64_F8F6F4_f8_f4_gfx940_vcd', ('gfx950',),
        ('isGFX90APlus', 'HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
        'llvm.amdgcn.inst.v.mfma.f32.32x32x64.f8f6f4.f8.f4.vgprcd.e64', defs=(), api_name='V_MFMA_F32_32X32X64_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_256', Int32x8, 'AV_256_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x8),
            MachineOperand('src1', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x4),
            MachineOperand('src2', 'VISrc_512_f32', Int32x16, 'VReg_512_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x16),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_F32_32X32X64_F8F6F4_f6_f8_mac_vgprcd_e64', 'V_MFMA_F32_32X32X64_F8F6F4_f6_f8_gfx940_vcd', ('gfx950',),
        ('isGFX90APlus', 'HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
        'llvm.amdgcn.inst.v.mfma.f32.32x32x64.f8f6f4.f6.f8.vgprcd.e64', defs=(), api_name='V_MFMA_F32_32X32X64_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_192', Int32x6, 'AV_192_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x6),
            MachineOperand('src1', 'AVSrc_256', Int32x8, 'AV_256_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x8),
            MachineOperand('src2', 'VISrc_512_f32', Int32x16, 'VReg_512_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x16),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_F32_32X32X64_F8F6F4_f6_f6_mac_vgprcd_e64', 'V_MFMA_F32_32X32X64_F8F6F4_f6_f6_gfx940_vcd', ('gfx950',),
        ('isGFX90APlus', 'HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
        'llvm.amdgcn.inst.v.mfma.f32.32x32x64.f8f6f4.f6.f6.vgprcd.e64', defs=(), api_name='V_MFMA_F32_32X32X64_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_192', Int32x6, 'AV_192_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x6),
            MachineOperand('src1', 'AVSrc_192', Int32x6, 'AV_192_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x6),
            MachineOperand('src2', 'VISrc_512_f32', Int32x16, 'VReg_512_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x16),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_F32_32X32X64_F8F6F4_f6_f4_mac_vgprcd_e64', 'V_MFMA_F32_32X32X64_F8F6F4_f6_f4_gfx940_vcd', ('gfx950',),
        ('isGFX90APlus', 'HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
        'llvm.amdgcn.inst.v.mfma.f32.32x32x64.f8f6f4.f6.f4.vgprcd.e64', defs=(), api_name='V_MFMA_F32_32X32X64_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_192', Int32x6, 'AV_192_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x6),
            MachineOperand('src1', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x4),
            MachineOperand('src2', 'VISrc_512_f32', Int32x16, 'VReg_512_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x16),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_F32_32X32X64_F8F6F4_f4_f8_mac_vgprcd_e64', 'V_MFMA_F32_32X32X64_F8F6F4_f4_f8_gfx940_vcd', ('gfx950',),
        ('isGFX90APlus', 'HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
        'llvm.amdgcn.inst.v.mfma.f32.32x32x64.f8f6f4.f4.f8.vgprcd.e64', defs=(), api_name='V_MFMA_F32_32X32X64_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x4),
            MachineOperand('src1', 'AVSrc_256', Int32x8, 'AV_256_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x8),
            MachineOperand('src2', 'VISrc_512_f32', Int32x16, 'VReg_512_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x16),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_F32_32X32X64_F8F6F4_f4_f6_mac_vgprcd_e64', 'V_MFMA_F32_32X32X64_F8F6F4_f4_f6_gfx940_vcd', ('gfx950',),
        ('isGFX90APlus', 'HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
        'llvm.amdgcn.inst.v.mfma.f32.32x32x64.f8f6f4.f4.f6.vgprcd.e64', defs=(), api_name='V_MFMA_F32_32X32X64_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x4),
            MachineOperand('src1', 'AVSrc_192', Int32x6, 'AV_192_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x6),
            MachineOperand('src2', 'VISrc_512_f32', Int32x16, 'VReg_512_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x16),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_F32_32X32X64_F8F6F4_f4_f4_mac_vgprcd_e64', 'V_MFMA_F32_32X32X64_F8F6F4_f4_f4_gfx940_vcd', ('gfx950',),
        ('isGFX90APlus', 'HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
        'llvm.amdgcn.inst.v.mfma.f32.32x32x64.f8f6f4.f4.f4.vgprcd.e64', defs=(), api_name='V_MFMA_F32_32X32X64_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x4),
            MachineOperand('src1', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x4),
            MachineOperand('src2', 'VISrc_512_f32', Int32x16, 'VReg_512_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x16),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
        ),
    ),
)
V_MFMA_F32_32X32X8_BF16 = MachineForm(
    'V_MFMA_F32_32X32X8BF16_1K_mac_vgprcd_e64', 'V_MFMA_F32_32X32X8BF16_1K_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.mfma.f32.32x32x8bf16.1k.vgprcd.e64', defs=(), api_name='V_MFMA_F32_32X32X8_BF16',
    outputs=(
        MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x2),
        MachineOperand('src2', 'VISrc_512_b32', Int32x16, 'VReg_512_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x16),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F32_32X32X8_F16 = MachineForm(
    'V_MFMA_F32_32X32X8F16_mac_vgprcd_e64', 'V_MFMA_F32_32X32X8F16_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'HasMAIInsts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.mfma.f32.32x32x8f16.vgprcd.e64', defs=(), api_name='V_MFMA_F32_32X32X8_F16',
    outputs=(
        MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x2),
        MachineOperand('src2', 'VISrc_512_b32', Int32x16, 'VReg_512_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x16),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F32_4X4X1_16B_F32 = MachineForm(
    'V_MFMA_F32_4X4X1F32_vgprcd_e64', 'V_MFMA_F32_4X4X1F32_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'HasMAIInsts', 'isGFX940Plus'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.mfma.f32.4x4x1f32.vgprcd.e64', defs=(), api_name='V_MFMA_F32_4X4X1_16B_F32',
    outputs=(
        MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_32', Int32, 'AV_32', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32),
        MachineOperand('src1', 'AVSrc_32', Int32, 'AV_32', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32),
        MachineOperand('src2', 'VISrc_128_f32', Int32x4, 'VReg_128_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x4),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F32_4X4X4_16B_BF16 = MachineForm(
    'V_MFMA_F32_4X4X4BF16_1K_vgprcd_e64', 'V_MFMA_F32_4X4X4BF16_1K_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'isGFX940Plus'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.mfma.f32.4x4x4bf16.1k.vgprcd.e64', defs=(), api_name='V_MFMA_F32_4X4X4_16B_BF16',
    outputs=(
        MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x2),
        MachineOperand('src2', 'VISrc_128_b32', Int32x4, 'VReg_128_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x4),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F32_4X4X4_16B_F16 = MachineForm(
    'V_MFMA_F32_4X4X4F16_vgprcd_e64', 'V_MFMA_F32_4X4X4F16_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'HasMAIInsts', 'isGFX940Plus'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.mfma.f32.4x4x4f16.vgprcd.e64', defs=(), api_name='V_MFMA_F32_4X4X4_16B_F16',
    outputs=(
        MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x2),
        MachineOperand('src2', 'VISrc_128_b32', Int32x4, 'VReg_128_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x4),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F64_16X16X4_F64 = MachineForm(
    'V_MFMA_F64_16X16X4F64_mac_vgprcd_e64', 'V_MFMA_F64_16X16X4F64_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.mfma.f64.16x16x4f64.vgprcd.e64', defs=(), api_name='V_MFMA_F64_16X16X4_F64',
    outputs=(
        MachineOperand('vdst', 'VDst_256', Int32x8, 'VReg_256_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x8),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x2),
        MachineOperand('src2', 'VISrc_256_f64', Int32x8, 'VReg_256_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x8),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_F64_4X4X4_4B_F64 = MachineForm(
    'V_MFMA_F64_4X4X4F64_vgprcd_e64', 'V_MFMA_F64_4X4X4F64_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'isGFX940Plus'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.mfma.f64.4x4x4f64.vgprcd.e64', defs=(), api_name='V_MFMA_F64_4X4X4_4B_F64',
    outputs=(
        MachineOperand('vdst', 'VDst_64', Int32x2, 'VReg_64_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x2),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x2),
        MachineOperand('src2', 'VISrc_64_f64', Int32x2, 'VReg_64_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x2),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_I32_16X16X32_I8 = MachineForm(
    'V_MFMA_I32_16X16X32I8_vgprcd_e64', 'V_MFMA_I32_16X16X32I8_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'isGFX940Plus'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.mfma.i32.16x16x32i8.vgprcd.e64', defs=(), api_name='V_MFMA_I32_16X16X32_I8',
    outputs=(
        MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x2),
        MachineOperand('src2', 'VISrc_128_b32', Int32x4, 'VReg_128_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x4),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_I32_16X16X4_4B_I8 = MachineForm(
    'V_MFMA_I32_16X16X4I8_mac_vgprcd_e64', 'V_MFMA_I32_16X16X4I8_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'HasMAIInsts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.mfma.i32.16x16x4i8.vgprcd.e64', defs=(), api_name='V_MFMA_I32_16X16X4_4B_I8',
    outputs=(
        MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_32', Int32, 'AV_32', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32),
        MachineOperand('src1', 'AVSrc_32', Int32, 'AV_32', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32),
        MachineOperand('src2', 'VISrc_512_b32', Int32x16, 'VReg_512_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x16),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_I32_16X16X64_I8 = MachineForm(
    'V_MFMA_I32_16X16X64_I8_vgprcd_e64', 'V_MFMA_I32_16X16X64_I8_gfx940_vcd', ('gfx950',),
    ('isGFX90APlus', 'HasGFX950Insts'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.mfma.i32.16x16x64.i8.vgprcd.e64', defs=(), api_name='V_MFMA_I32_16X16X64_I8',
    outputs=(
        MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x4),
        MachineOperand('src1', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x4),
        MachineOperand('src2', 'VISrc_128_f32', Int32x4, 'VReg_128_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x4),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_I32_32X32X16_I8 = MachineForm(
    'V_MFMA_I32_32X32X16I8_mac_vgprcd_e64', 'V_MFMA_I32_32X32X16I8_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.mfma.i32.32x32x16i8.vgprcd.e64', defs=(), api_name='V_MFMA_I32_32X32X16_I8',
    outputs=(
        MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_64', Int32x2, 'AV_64_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x2),
        MachineOperand('src2', 'VISrc_512_b32', Int32x16, 'VReg_512_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x16),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_I32_32X32X32_I8 = MachineForm(
    'V_MFMA_I32_32X32X32_I8_mac_vgprcd_e64', 'V_MFMA_I32_32X32X32_I8_gfx940_vcd', ('gfx950',),
    ('isGFX90APlus', 'HasGFX950Insts'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.mfma.i32.32x32x32.i8.vgprcd.e64', defs=(), api_name='V_MFMA_I32_32X32X32_I8',
    outputs=(
        MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x4),
        MachineOperand('src1', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x4),
        MachineOperand('src2', 'VISrc_512_b32', Int32x16, 'VReg_512_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x16),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_I32_32X32X4_2B_I8 = MachineForm(
    'V_MFMA_I32_32X32X4I8_mac_vgprcd_e64', 'V_MFMA_I32_32X32X4I8_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'HasMAIInsts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.mfma.i32.32x32x4i8.vgprcd.e64', defs=(), api_name='V_MFMA_I32_32X32X4_2B_I8',
    outputs=(
        MachineOperand('vdst', 'VDst_1024', Int32x32, 'VReg_1024_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x32),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_32', Int32, 'AV_32', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32),
        MachineOperand('src1', 'AVSrc_32', Int32, 'AV_32', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32),
        MachineOperand('src2', 'VISrc_1024_b32', Int32x32, 'VReg_1024_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x32),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_I32_4X4X4_16B_I8 = MachineForm(
    'V_MFMA_I32_4X4X4I8_vgprcd_e64', 'V_MFMA_I32_4X4X4I8_gfx940_vcd', ('gfx942', 'gfx950'),
    ('isGFX90APlus', 'HasMAIInsts', 'isGFX940Plus'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.mfma.i32.4x4x4i8.vgprcd.e64', defs=(), api_name='V_MFMA_I32_4X4X4_16B_I8',
    outputs=(
        MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_32', Int32, 'AV_32', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32),
        MachineOperand('src1', 'AVSrc_32', Int32, 'AV_32', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32),
        MachineOperand('src2', 'VISrc_128_b32', Int32x4, 'VReg_128_AlignTarget', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32x4),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('blgp', 'blgp', Int32, None, (61, 62, 63), Int32),
    ),
)
V_MFMA_SCALE_F32_16X16X128_F8F6F4 = (
    MachineForm(
        'V_MFMA_SCALE_F32_16X16X128_F8F6F4_f8_f8_vgprcd_e64', 'V_MFMA_SCALE_F32_16X16X128_F8F6F4_f8_f8_gfx940_vcd', ('gfx950',),
        ('HasGFX950Insts',), ('MODE', 'EXEC'), '',
        'llvm.amdgcn.inst.v.mfma.scale.f32.16x16x128.f8f6f4.f8.f8.vgprcd.e64', defs=(), api_name='V_MFMA_SCALE_F32_16X16X128_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (64, 65, 66, 67, 68, 69, 70, 71), Int32x4),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_256', Int32x8, 'AV_256_AlignTarget', (96, 97, 98, 99, 100, 101, 102, 103, 104, 123), Int32x8),
            MachineOperand('src1', 'AVSrc_256', Int32x8, 'AV_256_AlignTarget', (105, 106, 107, 108, 109, 110, 111, 112, 113, 124), Int32x8),
            MachineOperand('src2', 'VISrc_128_f32', Int32x4, 'VReg_128_AlignTarget', (114, 115, 116, 117, 118, 119, 120, 121, 122), Int32x4),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (72, 73, 74), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (125, 126, 127), Int32),
            MachineOperand('scale_src0', 'VRegSrc_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
            MachineOperand('scale_src1', 'VRegSrc_32', Int32, 'VGPR_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
            MachineOperand('src0_modifiers', 'op_sel0', Int32, None, (11, 59), Int32),
            MachineOperand('src1_modifiers', 'op_sel_hi0', Int32, None, (12, 60), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_SCALE_F32_16X16X128_F8F6F4_f8_f6_vgprcd_e64', 'V_MFMA_SCALE_F32_16X16X128_F8F6F4_f8_f6_gfx940_vcd', ('gfx950',),
        ('HasGFX950Insts',), ('MODE', 'EXEC'), '',
        'llvm.amdgcn.inst.v.mfma.scale.f32.16x16x128.f8f6f4.f8.f6.vgprcd.e64', defs=(), api_name='V_MFMA_SCALE_F32_16X16X128_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (64, 65, 66, 67, 68, 69, 70, 71), Int32x4),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_256', Int32x8, 'AV_256_AlignTarget', (96, 97, 98, 99, 100, 101, 102, 103, 104, 123), Int32x8),
            MachineOperand('src1', 'AVSrc_192', Int32x6, 'AV_192_AlignTarget', (105, 106, 107, 108, 109, 110, 111, 112, 113, 124), Int32x6),
            MachineOperand('src2', 'VISrc_128_f32', Int32x4, 'VReg_128_AlignTarget', (114, 115, 116, 117, 118, 119, 120, 121, 122), Int32x4),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (72, 73, 74), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (125, 126, 127), Int32),
            MachineOperand('scale_src0', 'VRegSrc_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
            MachineOperand('scale_src1', 'VRegSrc_32', Int32, 'VGPR_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
            MachineOperand('src0_modifiers', 'op_sel0', Int32, None, (11, 59), Int32),
            MachineOperand('src1_modifiers', 'op_sel_hi0', Int32, None, (12, 60), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_SCALE_F32_16X16X128_F8F6F4_f8_f4_vgprcd_e64', 'V_MFMA_SCALE_F32_16X16X128_F8F6F4_f8_f4_gfx940_vcd', ('gfx950',),
        ('HasGFX950Insts',), ('MODE', 'EXEC'), '',
        'llvm.amdgcn.inst.v.mfma.scale.f32.16x16x128.f8f6f4.f8.f4.vgprcd.e64', defs=(), api_name='V_MFMA_SCALE_F32_16X16X128_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (64, 65, 66, 67, 68, 69, 70, 71), Int32x4),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_256', Int32x8, 'AV_256_AlignTarget', (96, 97, 98, 99, 100, 101, 102, 103, 104, 123), Int32x8),
            MachineOperand('src1', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (105, 106, 107, 108, 109, 110, 111, 112, 113, 124), Int32x4),
            MachineOperand('src2', 'VISrc_128_f32', Int32x4, 'VReg_128_AlignTarget', (114, 115, 116, 117, 118, 119, 120, 121, 122), Int32x4),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (72, 73, 74), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (125, 126, 127), Int32),
            MachineOperand('scale_src0', 'VRegSrc_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
            MachineOperand('scale_src1', 'VRegSrc_32', Int32, 'VGPR_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
            MachineOperand('src0_modifiers', 'op_sel0', Int32, None, (11, 59), Int32),
            MachineOperand('src1_modifiers', 'op_sel_hi0', Int32, None, (12, 60), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_SCALE_F32_16X16X128_F8F6F4_f6_f8_vgprcd_e64', 'V_MFMA_SCALE_F32_16X16X128_F8F6F4_f6_f8_gfx940_vcd', ('gfx950',),
        ('HasGFX950Insts',), ('MODE', 'EXEC'), '',
        'llvm.amdgcn.inst.v.mfma.scale.f32.16x16x128.f8f6f4.f6.f8.vgprcd.e64', defs=(), api_name='V_MFMA_SCALE_F32_16X16X128_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (64, 65, 66, 67, 68, 69, 70, 71), Int32x4),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_192', Int32x6, 'AV_192_AlignTarget', (96, 97, 98, 99, 100, 101, 102, 103, 104, 123), Int32x6),
            MachineOperand('src1', 'AVSrc_256', Int32x8, 'AV_256_AlignTarget', (105, 106, 107, 108, 109, 110, 111, 112, 113, 124), Int32x8),
            MachineOperand('src2', 'VISrc_128_f32', Int32x4, 'VReg_128_AlignTarget', (114, 115, 116, 117, 118, 119, 120, 121, 122), Int32x4),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (72, 73, 74), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (125, 126, 127), Int32),
            MachineOperand('scale_src0', 'VRegSrc_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
            MachineOperand('scale_src1', 'VRegSrc_32', Int32, 'VGPR_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
            MachineOperand('src0_modifiers', 'op_sel0', Int32, None, (11, 59), Int32),
            MachineOperand('src1_modifiers', 'op_sel_hi0', Int32, None, (12, 60), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_SCALE_F32_16X16X128_F8F6F4_f6_f6_vgprcd_e64', 'V_MFMA_SCALE_F32_16X16X128_F8F6F4_f6_f6_gfx940_vcd', ('gfx950',),
        ('HasGFX950Insts',), ('MODE', 'EXEC'), '',
        'llvm.amdgcn.inst.v.mfma.scale.f32.16x16x128.f8f6f4.f6.f6.vgprcd.e64', defs=(), api_name='V_MFMA_SCALE_F32_16X16X128_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (64, 65, 66, 67, 68, 69, 70, 71), Int32x4),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_192', Int32x6, 'AV_192_AlignTarget', (96, 97, 98, 99, 100, 101, 102, 103, 104, 123), Int32x6),
            MachineOperand('src1', 'AVSrc_192', Int32x6, 'AV_192_AlignTarget', (105, 106, 107, 108, 109, 110, 111, 112, 113, 124), Int32x6),
            MachineOperand('src2', 'VISrc_128_f32', Int32x4, 'VReg_128_AlignTarget', (114, 115, 116, 117, 118, 119, 120, 121, 122), Int32x4),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (72, 73, 74), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (125, 126, 127), Int32),
            MachineOperand('scale_src0', 'VRegSrc_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
            MachineOperand('scale_src1', 'VRegSrc_32', Int32, 'VGPR_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
            MachineOperand('src0_modifiers', 'op_sel0', Int32, None, (11, 59), Int32),
            MachineOperand('src1_modifiers', 'op_sel_hi0', Int32, None, (12, 60), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_SCALE_F32_16X16X128_F8F6F4_f6_f4_vgprcd_e64', 'V_MFMA_SCALE_F32_16X16X128_F8F6F4_f6_f4_gfx940_vcd', ('gfx950',),
        ('HasGFX950Insts',), ('MODE', 'EXEC'), '',
        'llvm.amdgcn.inst.v.mfma.scale.f32.16x16x128.f8f6f4.f6.f4.vgprcd.e64', defs=(), api_name='V_MFMA_SCALE_F32_16X16X128_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (64, 65, 66, 67, 68, 69, 70, 71), Int32x4),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_192', Int32x6, 'AV_192_AlignTarget', (96, 97, 98, 99, 100, 101, 102, 103, 104, 123), Int32x6),
            MachineOperand('src1', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (105, 106, 107, 108, 109, 110, 111, 112, 113, 124), Int32x4),
            MachineOperand('src2', 'VISrc_128_f32', Int32x4, 'VReg_128_AlignTarget', (114, 115, 116, 117, 118, 119, 120, 121, 122), Int32x4),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (72, 73, 74), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (125, 126, 127), Int32),
            MachineOperand('scale_src0', 'VRegSrc_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
            MachineOperand('scale_src1', 'VRegSrc_32', Int32, 'VGPR_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
            MachineOperand('src0_modifiers', 'op_sel0', Int32, None, (11, 59), Int32),
            MachineOperand('src1_modifiers', 'op_sel_hi0', Int32, None, (12, 60), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_SCALE_F32_16X16X128_F8F6F4_f4_f8_vgprcd_e64', 'V_MFMA_SCALE_F32_16X16X128_F8F6F4_f4_f8_gfx940_vcd', ('gfx950',),
        ('HasGFX950Insts',), ('MODE', 'EXEC'), '',
        'llvm.amdgcn.inst.v.mfma.scale.f32.16x16x128.f8f6f4.f4.f8.vgprcd.e64', defs=(), api_name='V_MFMA_SCALE_F32_16X16X128_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (64, 65, 66, 67, 68, 69, 70, 71), Int32x4),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (96, 97, 98, 99, 100, 101, 102, 103, 104, 123), Int32x4),
            MachineOperand('src1', 'AVSrc_256', Int32x8, 'AV_256_AlignTarget', (105, 106, 107, 108, 109, 110, 111, 112, 113, 124), Int32x8),
            MachineOperand('src2', 'VISrc_128_f32', Int32x4, 'VReg_128_AlignTarget', (114, 115, 116, 117, 118, 119, 120, 121, 122), Int32x4),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (72, 73, 74), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (125, 126, 127), Int32),
            MachineOperand('scale_src0', 'VRegSrc_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
            MachineOperand('scale_src1', 'VRegSrc_32', Int32, 'VGPR_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
            MachineOperand('src0_modifiers', 'op_sel0', Int32, None, (11, 59), Int32),
            MachineOperand('src1_modifiers', 'op_sel_hi0', Int32, None, (12, 60), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_SCALE_F32_16X16X128_F8F6F4_f4_f6_vgprcd_e64', 'V_MFMA_SCALE_F32_16X16X128_F8F6F4_f4_f6_gfx940_vcd', ('gfx950',),
        ('HasGFX950Insts',), ('MODE', 'EXEC'), '',
        'llvm.amdgcn.inst.v.mfma.scale.f32.16x16x128.f8f6f4.f4.f6.vgprcd.e64', defs=(), api_name='V_MFMA_SCALE_F32_16X16X128_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (64, 65, 66, 67, 68, 69, 70, 71), Int32x4),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (96, 97, 98, 99, 100, 101, 102, 103, 104, 123), Int32x4),
            MachineOperand('src1', 'AVSrc_192', Int32x6, 'AV_192_AlignTarget', (105, 106, 107, 108, 109, 110, 111, 112, 113, 124), Int32x6),
            MachineOperand('src2', 'VISrc_128_f32', Int32x4, 'VReg_128_AlignTarget', (114, 115, 116, 117, 118, 119, 120, 121, 122), Int32x4),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (72, 73, 74), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (125, 126, 127), Int32),
            MachineOperand('scale_src0', 'VRegSrc_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
            MachineOperand('scale_src1', 'VRegSrc_32', Int32, 'VGPR_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
            MachineOperand('src0_modifiers', 'op_sel0', Int32, None, (11, 59), Int32),
            MachineOperand('src1_modifiers', 'op_sel_hi0', Int32, None, (12, 60), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_SCALE_F32_16X16X128_F8F6F4_f4_f4_vgprcd_e64', 'V_MFMA_SCALE_F32_16X16X128_F8F6F4_f4_f4_gfx940_vcd', ('gfx950',),
        ('HasGFX950Insts',), ('MODE', 'EXEC'), '',
        'llvm.amdgcn.inst.v.mfma.scale.f32.16x16x128.f8f6f4.f4.f4.vgprcd.e64', defs=(), api_name='V_MFMA_SCALE_F32_16X16X128_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_128', Int32x4, 'VReg_128_AlignTarget', (64, 65, 66, 67, 68, 69, 70, 71), Int32x4),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (96, 97, 98, 99, 100, 101, 102, 103, 104, 123), Int32x4),
            MachineOperand('src1', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (105, 106, 107, 108, 109, 110, 111, 112, 113, 124), Int32x4),
            MachineOperand('src2', 'VISrc_128_f32', Int32x4, 'VReg_128_AlignTarget', (114, 115, 116, 117, 118, 119, 120, 121, 122), Int32x4),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (72, 73, 74), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (125, 126, 127), Int32),
            MachineOperand('scale_src0', 'VRegSrc_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
            MachineOperand('scale_src1', 'VRegSrc_32', Int32, 'VGPR_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
            MachineOperand('src0_modifiers', 'op_sel0', Int32, None, (11, 59), Int32),
            MachineOperand('src1_modifiers', 'op_sel_hi0', Int32, None, (12, 60), Int32),
        ),
    ),
)
V_MFMA_SCALE_F32_32X32X64_F8F6F4 = (
    MachineForm(
        'V_MFMA_SCALE_F32_32X32X64_F8F6F4_f8_f8_vgprcd_e64', 'V_MFMA_SCALE_F32_32X32X64_F8F6F4_f8_f8_gfx940_vcd', ('gfx950',),
        ('HasGFX950Insts',), ('MODE', 'EXEC'), '$vdst = $src2',
        'llvm.amdgcn.inst.v.mfma.scale.f32.32x32x64.f8f6f4.f8.f8.vgprcd.e64', defs=(), api_name='V_MFMA_SCALE_F32_32X32X64_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (64, 65, 66, 67, 68, 69, 70, 71), Int32x16),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_256', Int32x8, 'AV_256_AlignTarget', (96, 97, 98, 99, 100, 101, 102, 103, 104, 123), Int32x8),
            MachineOperand('src1', 'AVSrc_256', Int32x8, 'AV_256_AlignTarget', (105, 106, 107, 108, 109, 110, 111, 112, 113, 124), Int32x8),
            MachineOperand('src2', 'VISrc_512_f32', Int32x16, 'VReg_512_AlignTarget', (114, 115, 116, 117, 118, 119, 120, 121, 122), Int32x16),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (72, 73, 74), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (125, 126, 127), Int32),
            MachineOperand('scale_src0', 'VRegSrc_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
            MachineOperand('scale_src1', 'VRegSrc_32', Int32, 'VGPR_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
            MachineOperand('src0_modifiers', 'op_sel0', Int32, None, (11, 59), Int32),
            MachineOperand('src1_modifiers', 'op_sel_hi0', Int32, None, (12, 60), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_SCALE_F32_32X32X64_F8F6F4_f8_f6_vgprcd_e64', 'V_MFMA_SCALE_F32_32X32X64_F8F6F4_f8_f6_gfx940_vcd', ('gfx950',),
        ('HasGFX950Insts',), ('MODE', 'EXEC'), '$vdst = $src2',
        'llvm.amdgcn.inst.v.mfma.scale.f32.32x32x64.f8f6f4.f8.f6.vgprcd.e64', defs=(), api_name='V_MFMA_SCALE_F32_32X32X64_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (64, 65, 66, 67, 68, 69, 70, 71), Int32x16),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_256', Int32x8, 'AV_256_AlignTarget', (96, 97, 98, 99, 100, 101, 102, 103, 104, 123), Int32x8),
            MachineOperand('src1', 'AVSrc_192', Int32x6, 'AV_192_AlignTarget', (105, 106, 107, 108, 109, 110, 111, 112, 113, 124), Int32x6),
            MachineOperand('src2', 'VISrc_512_f32', Int32x16, 'VReg_512_AlignTarget', (114, 115, 116, 117, 118, 119, 120, 121, 122), Int32x16),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (72, 73, 74), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (125, 126, 127), Int32),
            MachineOperand('scale_src0', 'VRegSrc_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
            MachineOperand('scale_src1', 'VRegSrc_32', Int32, 'VGPR_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
            MachineOperand('src0_modifiers', 'op_sel0', Int32, None, (11, 59), Int32),
            MachineOperand('src1_modifiers', 'op_sel_hi0', Int32, None, (12, 60), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_SCALE_F32_32X32X64_F8F6F4_f8_f4_vgprcd_e64', 'V_MFMA_SCALE_F32_32X32X64_F8F6F4_f8_f4_gfx940_vcd', ('gfx950',),
        ('HasGFX950Insts',), ('MODE', 'EXEC'), '$vdst = $src2',
        'llvm.amdgcn.inst.v.mfma.scale.f32.32x32x64.f8f6f4.f8.f4.vgprcd.e64', defs=(), api_name='V_MFMA_SCALE_F32_32X32X64_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (64, 65, 66, 67, 68, 69, 70, 71), Int32x16),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_256', Int32x8, 'AV_256_AlignTarget', (96, 97, 98, 99, 100, 101, 102, 103, 104, 123), Int32x8),
            MachineOperand('src1', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (105, 106, 107, 108, 109, 110, 111, 112, 113, 124), Int32x4),
            MachineOperand('src2', 'VISrc_512_f32', Int32x16, 'VReg_512_AlignTarget', (114, 115, 116, 117, 118, 119, 120, 121, 122), Int32x16),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (72, 73, 74), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (125, 126, 127), Int32),
            MachineOperand('scale_src0', 'VRegSrc_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
            MachineOperand('scale_src1', 'VRegSrc_32', Int32, 'VGPR_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
            MachineOperand('src0_modifiers', 'op_sel0', Int32, None, (11, 59), Int32),
            MachineOperand('src1_modifiers', 'op_sel_hi0', Int32, None, (12, 60), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_SCALE_F32_32X32X64_F8F6F4_f6_f8_vgprcd_e64', 'V_MFMA_SCALE_F32_32X32X64_F8F6F4_f6_f8_gfx940_vcd', ('gfx950',),
        ('HasGFX950Insts',), ('MODE', 'EXEC'), '$vdst = $src2',
        'llvm.amdgcn.inst.v.mfma.scale.f32.32x32x64.f8f6f4.f6.f8.vgprcd.e64', defs=(), api_name='V_MFMA_SCALE_F32_32X32X64_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (64, 65, 66, 67, 68, 69, 70, 71), Int32x16),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_192', Int32x6, 'AV_192_AlignTarget', (96, 97, 98, 99, 100, 101, 102, 103, 104, 123), Int32x6),
            MachineOperand('src1', 'AVSrc_256', Int32x8, 'AV_256_AlignTarget', (105, 106, 107, 108, 109, 110, 111, 112, 113, 124), Int32x8),
            MachineOperand('src2', 'VISrc_512_f32', Int32x16, 'VReg_512_AlignTarget', (114, 115, 116, 117, 118, 119, 120, 121, 122), Int32x16),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (72, 73, 74), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (125, 126, 127), Int32),
            MachineOperand('scale_src0', 'VRegSrc_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
            MachineOperand('scale_src1', 'VRegSrc_32', Int32, 'VGPR_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
            MachineOperand('src0_modifiers', 'op_sel0', Int32, None, (11, 59), Int32),
            MachineOperand('src1_modifiers', 'op_sel_hi0', Int32, None, (12, 60), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_SCALE_F32_32X32X64_F8F6F4_f6_f6_vgprcd_e64', 'V_MFMA_SCALE_F32_32X32X64_F8F6F4_f6_f6_gfx940_vcd', ('gfx950',),
        ('HasGFX950Insts',), ('MODE', 'EXEC'), '$vdst = $src2',
        'llvm.amdgcn.inst.v.mfma.scale.f32.32x32x64.f8f6f4.f6.f6.vgprcd.e64', defs=(), api_name='V_MFMA_SCALE_F32_32X32X64_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (64, 65, 66, 67, 68, 69, 70, 71), Int32x16),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_192', Int32x6, 'AV_192_AlignTarget', (96, 97, 98, 99, 100, 101, 102, 103, 104, 123), Int32x6),
            MachineOperand('src1', 'AVSrc_192', Int32x6, 'AV_192_AlignTarget', (105, 106, 107, 108, 109, 110, 111, 112, 113, 124), Int32x6),
            MachineOperand('src2', 'VISrc_512_f32', Int32x16, 'VReg_512_AlignTarget', (114, 115, 116, 117, 118, 119, 120, 121, 122), Int32x16),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (72, 73, 74), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (125, 126, 127), Int32),
            MachineOperand('scale_src0', 'VRegSrc_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
            MachineOperand('scale_src1', 'VRegSrc_32', Int32, 'VGPR_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
            MachineOperand('src0_modifiers', 'op_sel0', Int32, None, (11, 59), Int32),
            MachineOperand('src1_modifiers', 'op_sel_hi0', Int32, None, (12, 60), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_SCALE_F32_32X32X64_F8F6F4_f6_f4_vgprcd_e64', 'V_MFMA_SCALE_F32_32X32X64_F8F6F4_f6_f4_gfx940_vcd', ('gfx950',),
        ('HasGFX950Insts',), ('MODE', 'EXEC'), '$vdst = $src2',
        'llvm.amdgcn.inst.v.mfma.scale.f32.32x32x64.f8f6f4.f6.f4.vgprcd.e64', defs=(), api_name='V_MFMA_SCALE_F32_32X32X64_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (64, 65, 66, 67, 68, 69, 70, 71), Int32x16),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_192', Int32x6, 'AV_192_AlignTarget', (96, 97, 98, 99, 100, 101, 102, 103, 104, 123), Int32x6),
            MachineOperand('src1', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (105, 106, 107, 108, 109, 110, 111, 112, 113, 124), Int32x4),
            MachineOperand('src2', 'VISrc_512_f32', Int32x16, 'VReg_512_AlignTarget', (114, 115, 116, 117, 118, 119, 120, 121, 122), Int32x16),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (72, 73, 74), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (125, 126, 127), Int32),
            MachineOperand('scale_src0', 'VRegSrc_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
            MachineOperand('scale_src1', 'VRegSrc_32', Int32, 'VGPR_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
            MachineOperand('src0_modifiers', 'op_sel0', Int32, None, (11, 59), Int32),
            MachineOperand('src1_modifiers', 'op_sel_hi0', Int32, None, (12, 60), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_SCALE_F32_32X32X64_F8F6F4_f4_f8_vgprcd_e64', 'V_MFMA_SCALE_F32_32X32X64_F8F6F4_f4_f8_gfx940_vcd', ('gfx950',),
        ('HasGFX950Insts',), ('MODE', 'EXEC'), '$vdst = $src2',
        'llvm.amdgcn.inst.v.mfma.scale.f32.32x32x64.f8f6f4.f4.f8.vgprcd.e64', defs=(), api_name='V_MFMA_SCALE_F32_32X32X64_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (64, 65, 66, 67, 68, 69, 70, 71), Int32x16),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (96, 97, 98, 99, 100, 101, 102, 103, 104, 123), Int32x4),
            MachineOperand('src1', 'AVSrc_256', Int32x8, 'AV_256_AlignTarget', (105, 106, 107, 108, 109, 110, 111, 112, 113, 124), Int32x8),
            MachineOperand('src2', 'VISrc_512_f32', Int32x16, 'VReg_512_AlignTarget', (114, 115, 116, 117, 118, 119, 120, 121, 122), Int32x16),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (72, 73, 74), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (125, 126, 127), Int32),
            MachineOperand('scale_src0', 'VRegSrc_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
            MachineOperand('scale_src1', 'VRegSrc_32', Int32, 'VGPR_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
            MachineOperand('src0_modifiers', 'op_sel0', Int32, None, (11, 59), Int32),
            MachineOperand('src1_modifiers', 'op_sel_hi0', Int32, None, (12, 60), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_SCALE_F32_32X32X64_F8F6F4_f4_f6_vgprcd_e64', 'V_MFMA_SCALE_F32_32X32X64_F8F6F4_f4_f6_gfx940_vcd', ('gfx950',),
        ('HasGFX950Insts',), ('MODE', 'EXEC'), '$vdst = $src2',
        'llvm.amdgcn.inst.v.mfma.scale.f32.32x32x64.f8f6f4.f4.f6.vgprcd.e64', defs=(), api_name='V_MFMA_SCALE_F32_32X32X64_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (64, 65, 66, 67, 68, 69, 70, 71), Int32x16),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (96, 97, 98, 99, 100, 101, 102, 103, 104, 123), Int32x4),
            MachineOperand('src1', 'AVSrc_192', Int32x6, 'AV_192_AlignTarget', (105, 106, 107, 108, 109, 110, 111, 112, 113, 124), Int32x6),
            MachineOperand('src2', 'VISrc_512_f32', Int32x16, 'VReg_512_AlignTarget', (114, 115, 116, 117, 118, 119, 120, 121, 122), Int32x16),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (72, 73, 74), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (125, 126, 127), Int32),
            MachineOperand('scale_src0', 'VRegSrc_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
            MachineOperand('scale_src1', 'VRegSrc_32', Int32, 'VGPR_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
            MachineOperand('src0_modifiers', 'op_sel0', Int32, None, (11, 59), Int32),
            MachineOperand('src1_modifiers', 'op_sel_hi0', Int32, None, (12, 60), Int32),
        ),
    ),
    MachineForm(
        'V_MFMA_SCALE_F32_32X32X64_F8F6F4_f4_f4_vgprcd_e64', 'V_MFMA_SCALE_F32_32X32X64_F8F6F4_f4_f4_gfx940_vcd', ('gfx950',),
        ('HasGFX950Insts',), ('MODE', 'EXEC'), '$vdst = $src2',
        'llvm.amdgcn.inst.v.mfma.scale.f32.32x32x64.f8f6f4.f4.f4.vgprcd.e64', defs=(), api_name='V_MFMA_SCALE_F32_32X32X64_F8F6F4',
        outputs=(
            MachineOperand('vdst', 'VDst_512', Int32x16, 'VReg_512_AlignTarget', (64, 65, 66, 67, 68, 69, 70, 71), Int32x16),
        ),
        inputs=(
            MachineOperand('src0', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (96, 97, 98, 99, 100, 101, 102, 103, 104, 123), Int32x4),
            MachineOperand('src1', 'AVSrc_128', Int32x4, 'AV_128_AlignTarget', (105, 106, 107, 108, 109, 110, 111, 112, 113, 124), Int32x4),
            MachineOperand('src2', 'VISrc_512_f32', Int32x16, 'VReg_512_AlignTarget', (114, 115, 116, 117, 118, 119, 120, 121, 122), Int32x16),
            MachineOperand('cbsz', 'CBSZ', Int32, None, (72, 73, 74), Int32),
            MachineOperand('blgp', 'blgp', Int32, None, (125, 126, 127), Int32),
            MachineOperand('scale_src0', 'VRegSrc_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
            MachineOperand('scale_src1', 'VRegSrc_32', Int32, 'VGPR_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
            MachineOperand('src0_modifiers', 'op_sel0', Int32, None, (11, 59), Int32),
            MachineOperand('src1_modifiers', 'op_sel_hi0', Int32, None, (12, 60), Int32),
        ),
    ),
)
V_NOP = MachineForm(
    'V_NOP_e32', 'V_NOP_e32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.v.nop.e32', defs=(), api_name='V_NOP',
)
V_PERMLANE16_SWAP_B32_e32 = MachineForm(
    'V_PERMLANE16_SWAP_B32_e32', 'V_PERMLANE16_SWAP_B32_e32_gfx9', ('gfx950',),
    ('HasPermlane16Swap', 'isGFX9Only'), ('EXEC',), '$vdst = $vdst_in, $src0_out = $src0',
    'llvm.amdgcn.inst.v.permlane16.swap.b32.e32', defs=(), api_name='V_PERMLANE16_SWAP_B32_e32',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Int32),
        MachineOperand('src0_out', 'VRegSrc_32', Int32, 'VGPR_32', (), Int32, isa_field='src0'),
    ),
    inputs=(
        MachineOperand('vdst_in', 'VGPR_32', Int32, 'VGPR_32', (), Int32, isa_field='vdst'),
        MachineOperand('src0', 'VRegSrc_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Int32),
    ),
)
V_PERMLANE16_SWAP_B32_e64 = MachineForm(
    'V_PERMLANE16_SWAP_B32_e64', 'V_PERMLANE16_SWAP_B32_e64_gfx9', ('gfx950',),
    ('HasPermlane16Swap', 'isGFX9Only'), ('EXEC',), '$vdst = $vdst_in, $src0_out = $src0',
    'llvm.amdgcn.inst.v.permlane16.swap.b32.e64', defs=(), api_name='V_PERMLANE16_SWAP_B32_e64',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
        MachineOperand('src0_out', 'VRegSrc_32', Int32, 'VGPR_32', (), Int32, isa_field='src0'),
    ),
    inputs=(
        MachineOperand('vdst_in', 'VGPR_32', Int32, 'VGPR_32', (), Int32, isa_field='vdst'),
        MachineOperand('src0', 'VRegSrc_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('fi', 'Dpp16FI', Int32, None, (11,), Int32),
        MachineOperand('bound_ctrl', 'DppBoundCtrl', Int32, None, (12,), Int32),
    ),
)
V_PERMLANE32_SWAP_B32_e32 = MachineForm(
    'V_PERMLANE32_SWAP_B32_e32', 'V_PERMLANE32_SWAP_B32_e32_gfx9', ('gfx950',),
    ('HasPermlane32Swap', 'isGFX9Only'), ('EXEC',), '$vdst = $vdst_in, $src0_out = $src0',
    'llvm.amdgcn.inst.v.permlane32.swap.b32.e32', defs=(), api_name='V_PERMLANE32_SWAP_B32_e32',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (17, 18, 19, 20, 21, 22, 23, 24), Int32),
        MachineOperand('src0_out', 'VRegSrc_32', Int32, 'VGPR_32', (), Int32, isa_field='src0'),
    ),
    inputs=(
        MachineOperand('vdst_in', 'VGPR_32', Int32, 'VGPR_32', (), Int32, isa_field='vdst'),
        MachineOperand('src0', 'VRegSrc_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Int32),
    ),
)
V_PERMLANE32_SWAP_B32_e64 = MachineForm(
    'V_PERMLANE32_SWAP_B32_e64', 'V_PERMLANE32_SWAP_B32_e64_gfx9', ('gfx950',),
    ('HasPermlane32Swap', 'isGFX9Only'), ('EXEC',), '$vdst = $vdst_in, $src0_out = $src0',
    'llvm.amdgcn.inst.v.permlane32.swap.b32.e64', defs=(), api_name='V_PERMLANE32_SWAP_B32_e64',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
        MachineOperand('src0_out', 'VRegSrc_32', Int32, 'VGPR_32', (), Int32, isa_field='src0'),
    ),
    inputs=(
        MachineOperand('vdst_in', 'VGPR_32', Int32, 'VGPR_32', (), Int32, isa_field='vdst'),
        MachineOperand('src0', 'VRegSrc_32', Int32, 'VGPR_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('fi', 'Dpp16FI', Int32, None, (11,), Int32),
        MachineOperand('bound_ctrl', 'DppBoundCtrl', Int32, None, (12,), Int32),
    ),
)
V_PERM_B32 = MachineForm(
    'V_PERM_B32_e64', 'V_PERM_B32_vi', ('gfx942', 'gfx950'),
    ('isGFX8Plus', 'isGFX8GFX9'), ('EXEC',), '',
    'llvm.amdgcn.inst.v.perm.b32.e64', defs=(), api_name='V_PERM_B32',
    outputs=(
        MachineOperand('vdst', 'VGPR_32', Int32, 'VGPR_32', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'VSrc_b32', Int32, 'VS_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1', 'VSrc_b32', Int32, 'VS_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
        MachineOperand('src2', 'VSrc_b32', Int32, 'VS_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32),
    ),
)
V_PK_MUL_F32 = MachineForm(
    'V_PK_MUL_F32', 'V_PK_MUL_F32_vi', ('gfx942', 'gfx950'),
    ('HasPackedFP32Ops', 'HasVOP3PInsts'), ('MODE', 'EXEC'), '',
    'llvm.amdgcn.inst.v.pk.mul.f32', defs=(), api_name='V_PK_MUL_F32',
    outputs=(
        MachineOperand('vdst', 'VReg_64_AlignTarget', Int32x2, 'VReg_64_AlignTarget', (0, 1, 2, 3, 4, 5, 6, 7), Int32x2),
    ),
    inputs=(
        MachineOperand('src0_modifiers', 'PackedF16InputMods', Int32, None, (61, 8), Int32, (('op_sel', 0, 2), ('op_sel_hi', 0, 3))),
        MachineOperand('src0', 'VSrc_v2f32', Int32x2, 'VS_64_AlignTarget', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32x2),
        MachineOperand('src1_modifiers', 'PackedF16InputMods', Int32, None, (62, 9), Int32, (('op_sel', 1, 2), ('op_sel_hi', 1, 3))),
        MachineOperand('src1', 'VSrc_v2f32', Int32x2, 'VS_64_AlignTarget', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32x2),
        MachineOperand('clamp', 'Clamp0', Int32, None, (15,), Int32),
        MachineOperand('op_sel', 'op_sel0', Int32, None, (11, 12), Int32),
        MachineOperand('op_sel_hi', 'op_sel_hi0', Int32, None, (59, 60), Int32),
        MachineOperand('neg_lo', 'neg_lo0', Int32, None, (), Int32),
        MachineOperand('neg_hi', 'neg_hi0', Int32, None, (), Int32),
    ),
)
V_READFIRSTLANE_B32 = MachineForm(
    'V_READFIRSTLANE_B32', 'V_READFIRSTLANE_B32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), ('EXEC',), '',
    'llvm.amdgcn.inst.v.readfirstlane.b32', defs=(), api_name='V_READFIRSTLANE_B32',
    outputs=(
        MachineOperand('vdst', 'SReg_32_XM0', Int32, 'SReg_32_XM0', (17, 18, 19, 20, 21, 22, 23, 24), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'VRegOrLdsSrc_32', Int32, 'VRegOrLds_32', (0, 1, 2, 3, 4, 5, 6, 7, 8), Int32),
    ),
)
V_READLANE_B32 = MachineForm(
    'V_READLANE_B32', 'V_READLANE_B32_vi', ('gfx942', 'gfx950'),
    ('isGFX8GFX9',), (), '',
    'llvm.amdgcn.inst.v.readlane.b32', defs=(), api_name='V_READLANE_B32',
    outputs=(
        MachineOperand('vdst', 'SReg_32_XM0', Int32, 'SReg_32_XM0', (0, 1, 2, 3, 4, 5, 6, 7), Int32),
    ),
    inputs=(
        MachineOperand('src0', 'VRegOrLdsSrc_32', Int32, 'VRegOrLds_32', (32, 33, 34, 35, 36, 37, 38, 39, 40), Int32),
        MachineOperand('src1', 'SCSrc_b32', Int32, 'SReg_32', (41, 42, 43, 44, 45, 46, 47, 48, 49), Int32),
    ),
)
V_SMFMAC_F32_16X16X128_BF8_BF8 = ('rocdl.smfmac.f32.16x16x128.bf8.bf8', Int32x4, Int32x8, Float32x4, MachineForm(
    'V_SMFMAC_F32_16X16X128_BF8_BF8_e64', 'V_SMFMAC_F32_16X16X128_BF8_BF8_gfx940', ('gfx950',),
    ('HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.smfmac.f32.16x16x128.bf8.bf8.e64', defs=(), api_name='V_SMFMAC_F32_16X16X128_BF8_BF8',
    outputs=(
        MachineOperand('vdst', 'AVDst_128_Align2', Int32x4, 'AV_128_Align2', (0, 1, 2, 3, 4, 5, 6, 7, 15), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_128_Align2', Int32x4, 'AV_128_Align2', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x4),
        MachineOperand('src1', 'AVSrc_256_Align2', Int32x8, 'AV_256_Align2', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x8),
        MachineOperand('idx', 'VRegSrc_32', Int32, 'VGPR_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32, isa_field='src2'),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('src2', 'AVDst_128_Align2', Int32x4, 'AV_128_Align2', (), Int32x4, isa_field='vdst'),
    ),
))
V_SMFMAC_F32_16X16X128_BF8_FP8 = ('rocdl.smfmac.f32.16x16x128.bf8.fp8', Int32x4, Int32x8, Float32x4, MachineForm(
    'V_SMFMAC_F32_16X16X128_BF8_FP8_e64', 'V_SMFMAC_F32_16X16X128_BF8_FP8_gfx940', ('gfx950',),
    ('HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.smfmac.f32.16x16x128.bf8.fp8.e64', defs=(), api_name='V_SMFMAC_F32_16X16X128_BF8_FP8',
    outputs=(
        MachineOperand('vdst', 'AVDst_128_Align2', Int32x4, 'AV_128_Align2', (0, 1, 2, 3, 4, 5, 6, 7, 15), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_128_Align2', Int32x4, 'AV_128_Align2', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x4),
        MachineOperand('src1', 'AVSrc_256_Align2', Int32x8, 'AV_256_Align2', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x8),
        MachineOperand('idx', 'VRegSrc_32', Int32, 'VGPR_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32, isa_field='src2'),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('src2', 'AVDst_128_Align2', Int32x4, 'AV_128_Align2', (), Int32x4, isa_field='vdst'),
    ),
))
V_SMFMAC_F32_16X16X128_FP8_BF8 = ('rocdl.smfmac.f32.16x16x128.fp8.bf8', Int32x4, Int32x8, Float32x4, MachineForm(
    'V_SMFMAC_F32_16X16X128_FP8_BF8_e64', 'V_SMFMAC_F32_16X16X128_FP8_BF8_gfx940', ('gfx950',),
    ('HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.smfmac.f32.16x16x128.fp8.bf8.e64', defs=(), api_name='V_SMFMAC_F32_16X16X128_FP8_BF8',
    outputs=(
        MachineOperand('vdst', 'AVDst_128_Align2', Int32x4, 'AV_128_Align2', (0, 1, 2, 3, 4, 5, 6, 7, 15), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_128_Align2', Int32x4, 'AV_128_Align2', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x4),
        MachineOperand('src1', 'AVSrc_256_Align2', Int32x8, 'AV_256_Align2', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x8),
        MachineOperand('idx', 'VRegSrc_32', Int32, 'VGPR_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32, isa_field='src2'),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('src2', 'AVDst_128_Align2', Int32x4, 'AV_128_Align2', (), Int32x4, isa_field='vdst'),
    ),
))
V_SMFMAC_F32_16X16X128_FP8_FP8 = ('rocdl.smfmac.f32.16x16x128.fp8.fp8', Int32x4, Int32x8, Float32x4, MachineForm(
    'V_SMFMAC_F32_16X16X128_FP8_FP8_e64', 'V_SMFMAC_F32_16X16X128_FP8_FP8_gfx940', ('gfx950',),
    ('HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.smfmac.f32.16x16x128.fp8.fp8.e64', defs=(), api_name='V_SMFMAC_F32_16X16X128_FP8_FP8',
    outputs=(
        MachineOperand('vdst', 'AVDst_128_Align2', Int32x4, 'AV_128_Align2', (0, 1, 2, 3, 4, 5, 6, 7, 15), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_128_Align2', Int32x4, 'AV_128_Align2', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x4),
        MachineOperand('src1', 'AVSrc_256_Align2', Int32x8, 'AV_256_Align2', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x8),
        MachineOperand('idx', 'VRegSrc_32', Int32, 'VGPR_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32, isa_field='src2'),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('src2', 'AVDst_128_Align2', Int32x4, 'AV_128_Align2', (), Int32x4, isa_field='vdst'),
    ),
))
V_SMFMAC_F32_16X16X32_BF16 = ('rocdl.smfmac.f32.16x16x32.bf16', Int16x4, Int16x8, Float32x4, MachineForm(
    'V_SMFMAC_F32_16X16X32_BF16_e64', 'V_SMFMAC_F32_16X16X32_BF16_gfx940', ('gfx942', 'gfx950'),
    ('isGFX940Plus',), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.smfmac.f32.16x16x32.bf16.e64', defs=(), api_name='V_SMFMAC_F32_16X16X32_BF16',
    outputs=(
        MachineOperand('vdst', 'AVDst_128_Align2', Int32x4, 'AV_128_Align2', (0, 1, 2, 3, 4, 5, 6, 7, 15), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64_Align2', Int32x2, 'AV_64_Align2', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_128_Align2', Int32x4, 'AV_128_Align2', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x4),
        MachineOperand('idx', 'VRegSrc_32', Int32, 'VGPR_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32, isa_field='src2'),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('src2', 'AVDst_128_Align2', Int32x4, 'AV_128_Align2', (), Int32x4, isa_field='vdst'),
    ),
))
V_SMFMAC_F32_16X16X32_F16 = ('rocdl.smfmac.f32.16x16x32.f16', Float16x4, Float16x8, Float32x4, MachineForm(
    'V_SMFMAC_F32_16X16X32_F16_e64', 'V_SMFMAC_F32_16X16X32_F16_gfx940', ('gfx942', 'gfx950'),
    ('isGFX940Plus',), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.smfmac.f32.16x16x32.f16.e64', defs=(), api_name='V_SMFMAC_F32_16X16X32_F16',
    outputs=(
        MachineOperand('vdst', 'AVDst_128_Align2', Int32x4, 'AV_128_Align2', (0, 1, 2, 3, 4, 5, 6, 7, 15), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64_Align2', Int32x2, 'AV_64_Align2', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_128_Align2', Int32x4, 'AV_128_Align2', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x4),
        MachineOperand('idx', 'VRegSrc_32', Int32, 'VGPR_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32, isa_field='src2'),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('src2', 'AVDst_128_Align2', Int32x4, 'AV_128_Align2', (), Int32x4, isa_field='vdst'),
    ),
))
V_SMFMAC_F32_16X16X64_BF16 = ('rocdl.smfmac.f32.16x16x64.bf16', BFloat16x8, BFloat16x16, Float32x4, MachineForm(
    'V_SMFMAC_F32_16X16X64_BF16_e64', 'V_SMFMAC_F32_16X16X64_BF16_gfx940', ('gfx950',),
    ('HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.smfmac.f32.16x16x64.bf16.e64', defs=(), api_name='V_SMFMAC_F32_16X16X64_BF16',
    outputs=(
        MachineOperand('vdst', 'AVDst_128_Align2', Int32x4, 'AV_128_Align2', (0, 1, 2, 3, 4, 5, 6, 7, 15), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_128_Align2', Int32x4, 'AV_128_Align2', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x4),
        MachineOperand('src1', 'AVSrc_256_Align2', Int32x8, 'AV_256_Align2', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x8),
        MachineOperand('idx', 'VRegSrc_32', Int32, 'VGPR_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32, isa_field='src2'),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('src2', 'AVDst_128_Align2', Int32x4, 'AV_128_Align2', (), Int32x4, isa_field='vdst'),
    ),
))
V_SMFMAC_F32_16X16X64_BF8_BF8 = ('rocdl.smfmac.f32.16x16x64.bf8.bf8', Int32x2, Int32x4, Float32x4, MachineForm(
    'V_SMFMAC_F32_16X16X64_BF8_BF8_e64', 'V_SMFMAC_F32_16X16X64_BF8_BF8_gfx940', ('gfx942', 'gfx950'),
    ('HasFP8Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.smfmac.f32.16x16x64.bf8.bf8.e64', defs=(), api_name='V_SMFMAC_F32_16X16X64_BF8_BF8',
    outputs=(
        MachineOperand('vdst', 'AVDst_128_Align2', Int32x4, 'AV_128_Align2', (0, 1, 2, 3, 4, 5, 6, 7, 15), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64_Align2', Int32x2, 'AV_64_Align2', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_128_Align2', Int32x4, 'AV_128_Align2', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x4),
        MachineOperand('idx', 'VRegSrc_32', Int32, 'VGPR_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32, isa_field='src2'),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('src2', 'AVDst_128_Align2', Int32x4, 'AV_128_Align2', (), Int32x4, isa_field='vdst'),
    ),
))
V_SMFMAC_F32_16X16X64_BF8_FP8 = ('rocdl.smfmac.f32.16x16x64.bf8.fp8', Int32x2, Int32x4, Float32x4, MachineForm(
    'V_SMFMAC_F32_16X16X64_BF8_FP8_e64', 'V_SMFMAC_F32_16X16X64_BF8_FP8_gfx940', ('gfx942', 'gfx950'),
    ('HasFP8Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.smfmac.f32.16x16x64.bf8.fp8.e64', defs=(), api_name='V_SMFMAC_F32_16X16X64_BF8_FP8',
    outputs=(
        MachineOperand('vdst', 'AVDst_128_Align2', Int32x4, 'AV_128_Align2', (0, 1, 2, 3, 4, 5, 6, 7, 15), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64_Align2', Int32x2, 'AV_64_Align2', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_128_Align2', Int32x4, 'AV_128_Align2', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x4),
        MachineOperand('idx', 'VRegSrc_32', Int32, 'VGPR_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32, isa_field='src2'),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('src2', 'AVDst_128_Align2', Int32x4, 'AV_128_Align2', (), Int32x4, isa_field='vdst'),
    ),
))
V_SMFMAC_F32_16X16X64_F16 = ('rocdl.smfmac.f32.16x16x64.f16', Float16x8, Float16x16, Float32x4, MachineForm(
    'V_SMFMAC_F32_16X16X64_F16_e64', 'V_SMFMAC_F32_16X16X64_F16_gfx940', ('gfx950',),
    ('HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.smfmac.f32.16x16x64.f16.e64', defs=(), api_name='V_SMFMAC_F32_16X16X64_F16',
    outputs=(
        MachineOperand('vdst', 'AVDst_128_Align2', Int32x4, 'AV_128_Align2', (0, 1, 2, 3, 4, 5, 6, 7, 15), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_128_Align2', Int32x4, 'AV_128_Align2', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x4),
        MachineOperand('src1', 'AVSrc_256_Align2', Int32x8, 'AV_256_Align2', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x8),
        MachineOperand('idx', 'VRegSrc_32', Int32, 'VGPR_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32, isa_field='src2'),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('src2', 'AVDst_128_Align2', Int32x4, 'AV_128_Align2', (), Int32x4, isa_field='vdst'),
    ),
))
V_SMFMAC_F32_16X16X64_FP8_BF8 = ('rocdl.smfmac.f32.16x16x64.fp8.bf8', Int32x2, Int32x4, Float32x4, MachineForm(
    'V_SMFMAC_F32_16X16X64_FP8_BF8_e64', 'V_SMFMAC_F32_16X16X64_FP8_BF8_gfx940', ('gfx942', 'gfx950'),
    ('HasFP8Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.smfmac.f32.16x16x64.fp8.bf8.e64', defs=(), api_name='V_SMFMAC_F32_16X16X64_FP8_BF8',
    outputs=(
        MachineOperand('vdst', 'AVDst_128_Align2', Int32x4, 'AV_128_Align2', (0, 1, 2, 3, 4, 5, 6, 7, 15), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64_Align2', Int32x2, 'AV_64_Align2', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_128_Align2', Int32x4, 'AV_128_Align2', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x4),
        MachineOperand('idx', 'VRegSrc_32', Int32, 'VGPR_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32, isa_field='src2'),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('src2', 'AVDst_128_Align2', Int32x4, 'AV_128_Align2', (), Int32x4, isa_field='vdst'),
    ),
))
V_SMFMAC_F32_16X16X64_FP8_FP8 = ('rocdl.smfmac.f32.16x16x64.fp8.fp8', Int32x2, Int32x4, Float32x4, MachineForm(
    'V_SMFMAC_F32_16X16X64_FP8_FP8_e64', 'V_SMFMAC_F32_16X16X64_FP8_FP8_gfx940', ('gfx942', 'gfx950'),
    ('HasFP8Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.smfmac.f32.16x16x64.fp8.fp8.e64', defs=(), api_name='V_SMFMAC_F32_16X16X64_FP8_FP8',
    outputs=(
        MachineOperand('vdst', 'AVDst_128_Align2', Int32x4, 'AV_128_Align2', (0, 1, 2, 3, 4, 5, 6, 7, 15), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64_Align2', Int32x2, 'AV_64_Align2', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_128_Align2', Int32x4, 'AV_128_Align2', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x4),
        MachineOperand('idx', 'VRegSrc_32', Int32, 'VGPR_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32, isa_field='src2'),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('src2', 'AVDst_128_Align2', Int32x4, 'AV_128_Align2', (), Int32x4, isa_field='vdst'),
    ),
))
V_SMFMAC_F32_32X32X16_BF16 = ('rocdl.smfmac.f32.32x32x16.bf16', Int16x4, Int16x8, Float32x16, MachineForm(
    'V_SMFMAC_F32_32X32X16_BF16_e64', 'V_SMFMAC_F32_32X32X16_BF16_gfx940', ('gfx942', 'gfx950'),
    ('isGFX940Plus',), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.smfmac.f32.32x32x16.bf16.e64', defs=(), api_name='V_SMFMAC_F32_32X32X16_BF16',
    outputs=(
        MachineOperand('vdst', 'AVDst_512_Align2', Int32x16, 'AV_512_Align2', (0, 1, 2, 3, 4, 5, 6, 7, 15), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64_Align2', Int32x2, 'AV_64_Align2', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_128_Align2', Int32x4, 'AV_128_Align2', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x4),
        MachineOperand('idx', 'VRegSrc_32', Int32, 'VGPR_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32, isa_field='src2'),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('src2', 'AVDst_512_Align2', Int32x16, 'AV_512_Align2', (), Int32x16, isa_field='vdst'),
    ),
))
V_SMFMAC_F32_32X32X16_F16 = ('rocdl.smfmac.f32.32x32x16.f16', Float16x4, Float16x8, Float32x16, MachineForm(
    'V_SMFMAC_F32_32X32X16_F16_e64', 'V_SMFMAC_F32_32X32X16_F16_gfx940', ('gfx942', 'gfx950'),
    ('isGFX940Plus',), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.smfmac.f32.32x32x16.f16.e64', defs=(), api_name='V_SMFMAC_F32_32X32X16_F16',
    outputs=(
        MachineOperand('vdst', 'AVDst_512_Align2', Int32x16, 'AV_512_Align2', (0, 1, 2, 3, 4, 5, 6, 7, 15), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64_Align2', Int32x2, 'AV_64_Align2', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_128_Align2', Int32x4, 'AV_128_Align2', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x4),
        MachineOperand('idx', 'VRegSrc_32', Int32, 'VGPR_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32, isa_field='src2'),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('src2', 'AVDst_512_Align2', Int32x16, 'AV_512_Align2', (), Int32x16, isa_field='vdst'),
    ),
))
V_SMFMAC_F32_32X32X32_BF16 = ('rocdl.smfmac.f32.32x32x32.bf16', BFloat16x8, BFloat16x16, Float32x16, MachineForm(
    'V_SMFMAC_F32_32X32X32_BF16_e64', 'V_SMFMAC_F32_32X32X32_BF16_gfx940', ('gfx950',),
    ('HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.smfmac.f32.32x32x32.bf16.e64', defs=(), api_name='V_SMFMAC_F32_32X32X32_BF16',
    outputs=(
        MachineOperand('vdst', 'AVDst_512_Align2', Int32x16, 'AV_512_Align2', (0, 1, 2, 3, 4, 5, 6, 7, 15), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_128_Align2', Int32x4, 'AV_128_Align2', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x4),
        MachineOperand('src1', 'AVSrc_256_Align2', Int32x8, 'AV_256_Align2', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x8),
        MachineOperand('idx', 'VRegSrc_32', Int32, 'VGPR_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32, isa_field='src2'),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('src2', 'AVDst_512_Align2', Int32x16, 'AV_512_Align2', (), Int32x16, isa_field='vdst'),
    ),
))
V_SMFMAC_F32_32X32X32_BF8_BF8 = ('rocdl.smfmac.f32.32x32x32.bf8.bf8', Int32x2, Int32x4, Float32x16, MachineForm(
    'V_SMFMAC_F32_32X32X32_BF8_BF8_e64', 'V_SMFMAC_F32_32X32X32_BF8_BF8_gfx940', ('gfx942', 'gfx950'),
    ('HasFP8Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.smfmac.f32.32x32x32.bf8.bf8.e64', defs=(), api_name='V_SMFMAC_F32_32X32X32_BF8_BF8',
    outputs=(
        MachineOperand('vdst', 'AVDst_512_Align2', Int32x16, 'AV_512_Align2', (0, 1, 2, 3, 4, 5, 6, 7, 15), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64_Align2', Int32x2, 'AV_64_Align2', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_128_Align2', Int32x4, 'AV_128_Align2', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x4),
        MachineOperand('idx', 'VRegSrc_32', Int32, 'VGPR_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32, isa_field='src2'),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('src2', 'AVDst_512_Align2', Int32x16, 'AV_512_Align2', (), Int32x16, isa_field='vdst'),
    ),
))
V_SMFMAC_F32_32X32X32_BF8_FP8 = ('rocdl.smfmac.f32.32x32x32.bf8.fp8', Int32x2, Int32x4, Float32x16, MachineForm(
    'V_SMFMAC_F32_32X32X32_BF8_FP8_e64', 'V_SMFMAC_F32_32X32X32_BF8_FP8_gfx940', ('gfx942', 'gfx950'),
    ('HasFP8Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.smfmac.f32.32x32x32.bf8.fp8.e64', defs=(), api_name='V_SMFMAC_F32_32X32X32_BF8_FP8',
    outputs=(
        MachineOperand('vdst', 'AVDst_512_Align2', Int32x16, 'AV_512_Align2', (0, 1, 2, 3, 4, 5, 6, 7, 15), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64_Align2', Int32x2, 'AV_64_Align2', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_128_Align2', Int32x4, 'AV_128_Align2', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x4),
        MachineOperand('idx', 'VRegSrc_32', Int32, 'VGPR_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32, isa_field='src2'),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('src2', 'AVDst_512_Align2', Int32x16, 'AV_512_Align2', (), Int32x16, isa_field='vdst'),
    ),
))
V_SMFMAC_F32_32X32X32_F16 = ('rocdl.smfmac.f32.32x32x32.f16', Float16x8, Float16x16, Float32x16, MachineForm(
    'V_SMFMAC_F32_32X32X32_F16_e64', 'V_SMFMAC_F32_32X32X32_F16_gfx940', ('gfx950',),
    ('HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.smfmac.f32.32x32x32.f16.e64', defs=(), api_name='V_SMFMAC_F32_32X32X32_F16',
    outputs=(
        MachineOperand('vdst', 'AVDst_512_Align2', Int32x16, 'AV_512_Align2', (0, 1, 2, 3, 4, 5, 6, 7, 15), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_128_Align2', Int32x4, 'AV_128_Align2', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x4),
        MachineOperand('src1', 'AVSrc_256_Align2', Int32x8, 'AV_256_Align2', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x8),
        MachineOperand('idx', 'VRegSrc_32', Int32, 'VGPR_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32, isa_field='src2'),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('src2', 'AVDst_512_Align2', Int32x16, 'AV_512_Align2', (), Int32x16, isa_field='vdst'),
    ),
))
V_SMFMAC_F32_32X32X32_FP8_BF8 = ('rocdl.smfmac.f32.32x32x32.fp8.bf8', Int32x2, Int32x4, Float32x16, MachineForm(
    'V_SMFMAC_F32_32X32X32_FP8_BF8_e64', 'V_SMFMAC_F32_32X32X32_FP8_BF8_gfx940', ('gfx942', 'gfx950'),
    ('HasFP8Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.smfmac.f32.32x32x32.fp8.bf8.e64', defs=(), api_name='V_SMFMAC_F32_32X32X32_FP8_BF8',
    outputs=(
        MachineOperand('vdst', 'AVDst_512_Align2', Int32x16, 'AV_512_Align2', (0, 1, 2, 3, 4, 5, 6, 7, 15), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64_Align2', Int32x2, 'AV_64_Align2', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_128_Align2', Int32x4, 'AV_128_Align2', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x4),
        MachineOperand('idx', 'VRegSrc_32', Int32, 'VGPR_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32, isa_field='src2'),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('src2', 'AVDst_512_Align2', Int32x16, 'AV_512_Align2', (), Int32x16, isa_field='vdst'),
    ),
))
V_SMFMAC_F32_32X32X32_FP8_FP8 = ('rocdl.smfmac.f32.32x32x32.fp8.fp8', Int32x2, Int32x4, Float32x16, MachineForm(
    'V_SMFMAC_F32_32X32X32_FP8_FP8_e64', 'V_SMFMAC_F32_32X32X32_FP8_FP8_gfx940', ('gfx942', 'gfx950'),
    ('HasFP8Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.smfmac.f32.32x32x32.fp8.fp8.e64', defs=(), api_name='V_SMFMAC_F32_32X32X32_FP8_FP8',
    outputs=(
        MachineOperand('vdst', 'AVDst_512_Align2', Int32x16, 'AV_512_Align2', (0, 1, 2, 3, 4, 5, 6, 7, 15), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64_Align2', Int32x2, 'AV_64_Align2', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_128_Align2', Int32x4, 'AV_128_Align2', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x4),
        MachineOperand('idx', 'VRegSrc_32', Int32, 'VGPR_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32, isa_field='src2'),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('src2', 'AVDst_512_Align2', Int32x16, 'AV_512_Align2', (), Int32x16, isa_field='vdst'),
    ),
))
V_SMFMAC_F32_32X32X64_BF8_BF8 = ('rocdl.smfmac.f32.32x32x64.bf8.bf8', Int32x4, Int32x8, Float32x16, MachineForm(
    'V_SMFMAC_F32_32X32X64_BF8_BF8_e64', 'V_SMFMAC_F32_32X32X64_BF8_BF8_gfx940', ('gfx950',),
    ('HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.smfmac.f32.32x32x64.bf8.bf8.e64', defs=(), api_name='V_SMFMAC_F32_32X32X64_BF8_BF8',
    outputs=(
        MachineOperand('vdst', 'AVDst_512_Align2', Int32x16, 'AV_512_Align2', (0, 1, 2, 3, 4, 5, 6, 7, 15), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_128_Align2', Int32x4, 'AV_128_Align2', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x4),
        MachineOperand('src1', 'AVSrc_256_Align2', Int32x8, 'AV_256_Align2', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x8),
        MachineOperand('idx', 'VRegSrc_32', Int32, 'VGPR_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32, isa_field='src2'),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('src2', 'AVDst_512_Align2', Int32x16, 'AV_512_Align2', (), Int32x16, isa_field='vdst'),
    ),
))
V_SMFMAC_F32_32X32X64_BF8_FP8 = ('rocdl.smfmac.f32.32x32x64.bf8.fp8', Int32x4, Int32x8, Float32x16, MachineForm(
    'V_SMFMAC_F32_32X32X64_BF8_FP8_e64', 'V_SMFMAC_F32_32X32X64_BF8_FP8_gfx940', ('gfx950',),
    ('HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.smfmac.f32.32x32x64.bf8.fp8.e64', defs=(), api_name='V_SMFMAC_F32_32X32X64_BF8_FP8',
    outputs=(
        MachineOperand('vdst', 'AVDst_512_Align2', Int32x16, 'AV_512_Align2', (0, 1, 2, 3, 4, 5, 6, 7, 15), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_128_Align2', Int32x4, 'AV_128_Align2', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x4),
        MachineOperand('src1', 'AVSrc_256_Align2', Int32x8, 'AV_256_Align2', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x8),
        MachineOperand('idx', 'VRegSrc_32', Int32, 'VGPR_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32, isa_field='src2'),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('src2', 'AVDst_512_Align2', Int32x16, 'AV_512_Align2', (), Int32x16, isa_field='vdst'),
    ),
))
V_SMFMAC_F32_32X32X64_FP8_BF8 = ('rocdl.smfmac.f32.32x32x64.fp8.bf8', Int32x4, Int32x8, Float32x16, MachineForm(
    'V_SMFMAC_F32_32X32X64_FP8_BF8_e64', 'V_SMFMAC_F32_32X32X64_FP8_BF8_gfx940', ('gfx950',),
    ('HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.smfmac.f32.32x32x64.fp8.bf8.e64', defs=(), api_name='V_SMFMAC_F32_32X32X64_FP8_BF8',
    outputs=(
        MachineOperand('vdst', 'AVDst_512_Align2', Int32x16, 'AV_512_Align2', (0, 1, 2, 3, 4, 5, 6, 7, 15), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_128_Align2', Int32x4, 'AV_128_Align2', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x4),
        MachineOperand('src1', 'AVSrc_256_Align2', Int32x8, 'AV_256_Align2', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x8),
        MachineOperand('idx', 'VRegSrc_32', Int32, 'VGPR_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32, isa_field='src2'),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('src2', 'AVDst_512_Align2', Int32x16, 'AV_512_Align2', (), Int32x16, isa_field='vdst'),
    ),
))
V_SMFMAC_F32_32X32X64_FP8_FP8 = ('rocdl.smfmac.f32.32x32x64.fp8.fp8', Int32x4, Int32x8, Float32x16, MachineForm(
    'V_SMFMAC_F32_32X32X64_FP8_FP8_e64', 'V_SMFMAC_F32_32X32X64_FP8_FP8_gfx940', ('gfx950',),
    ('HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.smfmac.f32.32x32x64.fp8.fp8.e64', defs=(), api_name='V_SMFMAC_F32_32X32X64_FP8_FP8',
    outputs=(
        MachineOperand('vdst', 'AVDst_512_Align2', Int32x16, 'AV_512_Align2', (0, 1, 2, 3, 4, 5, 6, 7, 15), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_128_Align2', Int32x4, 'AV_128_Align2', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x4),
        MachineOperand('src1', 'AVSrc_256_Align2', Int32x8, 'AV_256_Align2', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x8),
        MachineOperand('idx', 'VRegSrc_32', Int32, 'VGPR_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32, isa_field='src2'),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('src2', 'AVDst_512_Align2', Int32x16, 'AV_512_Align2', (), Int32x16, isa_field='vdst'),
    ),
))
V_SMFMAC_I32_16X16X128_I8 = ('rocdl.smfmac.i32.16x16x128.i8', Int32x4, Int32x8, Int32x4, MachineForm(
    'V_SMFMAC_I32_16X16X128_I8_e64', 'V_SMFMAC_I32_16X16X128_I8_gfx940', ('gfx950',),
    ('HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.smfmac.i32.16x16x128.i8.e64', defs=(), api_name='V_SMFMAC_I32_16X16X128_I8',
    outputs=(
        MachineOperand('vdst', 'AVDst_128_Align2', Int32x4, 'AV_128_Align2', (0, 1, 2, 3, 4, 5, 6, 7, 15), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_128_Align2', Int32x4, 'AV_128_Align2', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x4),
        MachineOperand('src1', 'AVSrc_256_Align2', Int32x8, 'AV_256_Align2', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x8),
        MachineOperand('idx', 'VRegSrc_32', Int32, 'VGPR_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32, isa_field='src2'),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('src2', 'AVDst_128_Align2', Int32x4, 'AV_128_Align2', (), Int32x4, isa_field='vdst'),
    ),
))
V_SMFMAC_I32_16X16X64_I8 = ('rocdl.smfmac.i32.16x16x64.i8', Int32x2, Int32x4, Int32x4, MachineForm(
    'V_SMFMAC_I32_16X16X64_I8_e64', 'V_SMFMAC_I32_16X16X64_I8_gfx940', ('gfx942', 'gfx950'),
    ('isGFX940Plus',), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.smfmac.i32.16x16x64.i8.e64', defs=(), api_name='V_SMFMAC_I32_16X16X64_I8',
    outputs=(
        MachineOperand('vdst', 'AVDst_128_Align2', Int32x4, 'AV_128_Align2', (0, 1, 2, 3, 4, 5, 6, 7, 15), Int32x4),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64_Align2', Int32x2, 'AV_64_Align2', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_128_Align2', Int32x4, 'AV_128_Align2', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x4),
        MachineOperand('idx', 'VRegSrc_32', Int32, 'VGPR_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32, isa_field='src2'),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('src2', 'AVDst_128_Align2', Int32x4, 'AV_128_Align2', (), Int32x4, isa_field='vdst'),
    ),
))
V_SMFMAC_I32_32X32X32_I8 = ('rocdl.smfmac.i32.32x32x32.i8', Int32x2, Int32x4, Int32x16, MachineForm(
    'V_SMFMAC_I32_32X32X32_I8_e64', 'V_SMFMAC_I32_32X32X32_I8_gfx940', ('gfx942', 'gfx950'),
    ('isGFX940Plus',), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.smfmac.i32.32x32x32.i8.e64', defs=(), api_name='V_SMFMAC_I32_32X32X32_I8',
    outputs=(
        MachineOperand('vdst', 'AVDst_512_Align2', Int32x16, 'AV_512_Align2', (0, 1, 2, 3, 4, 5, 6, 7, 15), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_64_Align2', Int32x2, 'AV_64_Align2', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x2),
        MachineOperand('src1', 'AVSrc_128_Align2', Int32x4, 'AV_128_Align2', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x4),
        MachineOperand('idx', 'VRegSrc_32', Int32, 'VGPR_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32, isa_field='src2'),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('src2', 'AVDst_512_Align2', Int32x16, 'AV_512_Align2', (), Int32x16, isa_field='vdst'),
    ),
))
V_SMFMAC_I32_32X32X64_I8 = ('rocdl.smfmac.i32.32x32x64.i8', Int32x4, Int32x8, Int32x16, MachineForm(
    'V_SMFMAC_I32_32X32X64_I8_e64', 'V_SMFMAC_I32_32X32X64_I8_gfx940', ('gfx950',),
    ('HasGFX950Insts', 'isGFX940Plus'), ('MODE', 'EXEC'), '$vdst = $src2',
    'llvm.amdgcn.inst.v.smfmac.i32.32x32x64.i8.e64', defs=(), api_name='V_SMFMAC_I32_32X32X64_I8',
    outputs=(
        MachineOperand('vdst', 'AVDst_512_Align2', Int32x16, 'AV_512_Align2', (0, 1, 2, 3, 4, 5, 6, 7, 15), Int32x16),
    ),
    inputs=(
        MachineOperand('src0', 'AVSrc_128_Align2', Int32x4, 'AV_128_Align2', (32, 33, 34, 35, 36, 37, 38, 39, 40, 59), Int32x4),
        MachineOperand('src1', 'AVSrc_256_Align2', Int32x8, 'AV_256_Align2', (41, 42, 43, 44, 45, 46, 47, 48, 49, 60), Int32x8),
        MachineOperand('idx', 'VRegSrc_32', Int32, 'VGPR_32', (50, 51, 52, 53, 54, 55, 56, 57, 58), Int32, isa_field='src2'),
        MachineOperand('cbsz', 'CBSZ', Int32, None, (8, 9, 10), Int32),
        MachineOperand('abid', 'ABID', Int32, None, (11, 12, 13, 14), Int32),
        MachineOperand('src2', 'AVDst_512_Align2', Int32x16, 'AV_512_Align2', (), Int32x16, isa_field='vdst'),
    ),
))
WAIT_ASYNCMARK = MachineForm(
    'WAIT_ASYNCMARK', None, ('gfx942', 'gfx950'),
    ('HasAsyncMark',), (), '',
    'llvm.amdgcn.wait.asyncmark', defs=(), api_name='WAIT_ASYNCMARK',
    inputs=(
        MachineOperand('simm16', 's16imm', Int16, None, (), Int16),
    ),
)
