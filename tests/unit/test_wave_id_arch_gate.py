# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""``fx.rocdl.wave_id()`` reads TTMP8 through ``llvm.amdgcn.wave.id``.

LLVM lowers that intrinsic only for targets with architected SGPRs (gfx12 and
later); on gfx9, gfx10 and gfx11 instruction selection aborts the whole process
with "Cannot select: intrinsic %llvm.amdgcn.wave.id", so those targets must be
rejected while tracing. The gate keys off ``FLYDSL_GPU_ARCH``, so these run
without a device.
"""

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.jit_function import _create_mlir_context

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]

NO_WAVE_ID = ["gfx90a", "gfx942", "gfx950", "gfx1030", "gfx1100"]
HAS_WAVE_ID = ["gfx1201", "gfx1250"]


@pytest.mark.parametrize("arch", NO_WAVE_ID)
def test_wave_id_rejected(monkeypatch, arch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    with _create_mlir_context():
        with pytest.raises(ValueError, match=f"not supported on target arch '{arch}'"):
            fx.rocdl.wave_id()


@pytest.mark.parametrize("arch", HAS_WAVE_ID)
def test_wave_id_compiles(monkeypatch, arch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)

    @flyc.kernel
    def wave_id_kernel(dst: fx.Pointer):
        (dst + fx.thread_idx.x).store(fx.Int32(fx.rocdl.wave_id()))

    @flyc.jit
    def launch(dst: fx.Pointer):
        wave_id_kernel(dst).launch(grid=(1, 1, 1), block=(64, 1, 1))

    assert flyc.compile(launch, flyc.from_c_void_p(fx.Int32, 0), compile_only=True) is not None
