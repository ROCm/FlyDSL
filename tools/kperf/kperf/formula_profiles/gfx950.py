"""gfx950 reuses CDNA3 timings and adds CDNA4 matrix shapes."""

from ..formulas import HardwareProfile
from .gfx942 import COMMON_MATRIX_CYCLES

PROFILE = HardwareProfile(
    name="gfx950",
    matrix_cycles={
        **COMMON_MATRIX_CYCLES,
        # --- gfx950: twice the K at the same rate
        "v_mfma_f32_16x16x32_f16": 16,
        "v_mfma_f32_32x32x16_f16": 32,
        "v_mfma_f32_16x16x32_bf16": 16,
        "v_mfma_f32_32x32x16_bf16": 32,
        "v_mfma_i32_16x16x64_i8": 16,
        "v_mfma_i32_32x32x32_i8": 32,
    },
    fp8=True,
    f8f6f4=True,
)
