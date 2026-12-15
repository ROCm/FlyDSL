# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""``fx.rocdl.s_setprio_inc_wg`` is the ``s_setprio_inc_wg`` instruction, not inline asm."""

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]


def test_emits_the_instruction(monkeypatch, tmp_path):
    @flyc.kernel
    def rotate(dst: fx.Pointer):
        fx.rocdl.s_setprio_inc_wg(1)
        (dst + fx.thread_idx.x).store(fx.Int32(0))
        fx.rocdl.s_setprio_inc_wg(3)

    @flyc.jit
    def launch(dst: fx.Pointer):
        rotate(dst).launch(grid=(1, 1, 1), block=(64, 1, 1))

    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx1250")
    monkeypatch.setenv("FLYDSL_DEBUG_DUMP_ASM", "1")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path))
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    flyc.compile(launch, flyc.from_c_void_p(fx.Int32, 0), compile_only=True)
    (path,) = tmp_path.rglob("*_final_isa.s")
    text = path.read_text()
    assert ";;#ASMSTART" not in text
    lines = [line.split(";")[0].strip() for line in text.splitlines()]
    setprios = [line for line in lines if line.startswith("s_setprio_inc_wg")]
    assert setprios == ["s_setprio_inc_wg 1", "s_setprio_inc_wg 3"], setprios
    # Neither crosses the store: the instruction is a scheduling boundary.
    store = next(i for i, line in enumerate(lines) if line.startswith("global_store"))
    assert lines.index("s_setprio_inc_wg 1") < store < lines.index("s_setprio_inc_wg 3")


def test_amount_must_be_an_immediate():
    with ir.Context(), ir.Location.unknown(), pytest.raises(TypeError, match="Python int immediate"):
        fx.rocdl.s_setprio_inc_wg(fx.Int32(1))
