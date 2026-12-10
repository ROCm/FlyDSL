# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""The region forms under ``examples/experimental/region_kernels/`` compile and stay within ``numbers.json``.

``compile_all.py --check`` compiles the small case of each form for the target, without a device. It fails when
a region does not keep its written order (the compile raises) or when a count leaves its recorded bound.
"""

import subprocess
import sys
from pathlib import Path

import pytest

from flydsl._mlir.dialects import rocdl as mlir_rocdl

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPILE_ALL = REPO_ROOT / "examples" / "experimental" / "region_kernels" / "compile_all.py"
SMALL = {
    "gfx950": ["fp8_gemm_8wave/small512", "preshuffle_gemm/fp8_m33", "flash_attn_generic/s256"],
    "gfx942": ["flash_attn_generic/s256"],
}

pytestmark = [
    pytest.mark.l1b_target_dialect,
    pytest.mark.rocm_lower,
    pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir"), reason="LLVM without the machine instruction op"),
]


@pytest.mark.parametrize("arch", sorted(SMALL))
def test_small_cases_compile_within_their_numbers(arch):
    cases = [arg for name in SMALL[arch] for arg in ("--case", name)]
    # A process of its own: compile_all sets the target before flydsl is imported.
    run = subprocess.run(
        [sys.executable, str(COMPILE_ALL), "--arch", arch, "--check", *cases],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
