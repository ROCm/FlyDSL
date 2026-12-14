"""CDNA3 matrix instruction timing shared with later CDNA targets."""

from ..formulas import HardwareProfile

COMMON_MATRIX_CYCLES = {
    # --- F16 / BF16 / I8, one block
    "v_mfma_f32_16x16x16_f16": 16,
    "v_mfma_f32_32x32x8_f16": 32,
    "v_mfma_f32_16x16x16_bf16": 16,
    "v_mfma_f32_32x32x8_bf16": 32,
    "v_mfma_i32_16x16x32_i8": 16,
    "v_mfma_i32_32x32x16_i8": 32,
    # --- multi-block shapes
    "v_mfma_f32_4x4x4_16b_f16": 8,
    "v_mfma_f32_16x16x4_4b_f16": 32,
    "v_mfma_f32_32x32x4_2b_f16": 64,
    "v_mfma_f32_4x4x4_16b_bf16": 8,
    "v_mfma_f32_16x16x4_4b_bf16": 32,
    "v_mfma_f32_32x32x4_2b_bf16": 64,
    "v_mfma_f32_4x4x1_16b_f32": 8,
    "v_mfma_f32_16x16x1_4b_f32": 32,
    "v_mfma_f32_32x32x1_2b_f32": 64,
    "v_mfma_i32_4x4x4_16b_i8": 8,
    "v_mfma_i32_16x16x4_4b_i8": 32,
    "v_mfma_i32_32x32x4_2b_i8": 64,
    # --- F32 / F64 / XF32
    "v_mfma_f32_16x16x4_f32": 32,
    "v_mfma_f32_32x32x2_f32": 64,
    "v_mfma_f64_4x4x4_4b_f64": 16,
    "v_mfma_f64_16x16x4_f64": 32,
    "v_mfma_f32_16x16x8_xf32": 16,
    "v_mfma_f32_32x32x4_xf32": 32,
    # --- sparse
    "v_smfmac_f32_16x16x32_f16": 16,
    "v_smfmac_f32_32x32x16_f16": 32,
    "v_smfmac_f32_16x16x32_bf16": 16,
    "v_smfmac_f32_32x32x16_bf16": 32,
    "v_smfmac_i32_16x16x64_i8": 16,
    "v_smfmac_i32_32x32x32_i8": 32,
}

PROFILE = HardwareProfile(name="gfx942", matrix_cycles=COMMON_MATRIX_CYCLES, fp8=True)
