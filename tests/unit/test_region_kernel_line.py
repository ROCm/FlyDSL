# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""The kernel line of the region report names the kernel's mode as the kernel's.

A kernel in mode auto can hold manual regions; a bare ``mode auto`` on the kernel line was read as the mode of
its only region. Each region's line names the region's own mode.
"""

from flydsl.compiler import region_report as rr


def test_the_kernel_line_names_the_kernel_mode_as_the_kernel_s():
    report = {"kernel": "k_0", "arch": "gfx942", "llvm": "24.0.0git+fly", "kernel_mode": "auto", "vgpr_budget": 256}
    assert rr._kernel_line(report) == "kernel k_0  arch gfx942  llvm 24.0.0git+fly  kernel mode auto  VGPR budget 256"
