# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""What the region-mode tests share: whether the linked LLVM can compile a region, and a compile of a test's own."""

import pytest

from flydsl._mlir._mlir_libs import _mlirDialectsFly
from flydsl.compiler.backends.rocm import REGION_MODES_LLVM_SWITCH


def _has_region_modes() -> bool:
    try:
        # The setter returns the previous value, so this restores what it read.
        previous = _mlirDialectsFly.set_llvm_option_bool(REGION_MODES_LLVM_SWITCH, False)
        _mlirDialectsFly.set_llvm_option_bool(REGION_MODES_LLVM_SWITCH, previous)
        return True
    except RuntimeError:
        return False


#: True when the linked LLVM carries the region-modes extension.
HAS_REGION_MODES = _has_region_modes()
needs_region_modes = pytest.mark.skipif(
    not HAS_REGION_MODES, reason="LLVM built without the fly-region-modes extension"
)


def compile_alone(monkeypatch, tmp_path, arch="gfx942", also=()):
    """Compile for ``arch`` into a JIT cache of the test's own, with no region switch (or ``also``) from outside."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_REPORT", *also):
        monkeypatch.delenv(name, raising=False)


def compile_pointers(kernel, threads=64):
    """Compile ``kernel(A, C)`` on two pointers in one work-group of ``threads`` lanes, without a device."""
    import torch

    import flydsl.compiler as flyc
    import flydsl.expr as fx

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(threads, 1, 1), stream=stream)

    buf = torch.zeros(512, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    return flyc.compile(launch, ptr, ptr, compile_only=True)


def only_report(compiled) -> dict:
    """The region report of the one kernel of ``compiled``."""
    (report,) = compiled.region_reports().values()
    return report


def mnemonics(region: dict) -> list:
    """The mnemonic of each instruction of a region's listing."""
    return [rec["asm"].split()[0] for rec in region["listing"]]
