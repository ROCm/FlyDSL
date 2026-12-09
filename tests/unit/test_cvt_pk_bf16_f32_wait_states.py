# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""``fx.rocdl.cvt_pk_bf16_f32`` next to an MFMA gets the wait states of the hazard.

As inline asm the conversion got none in either direction (#1545): LLVM checks the
hazards of an MFMA result read by a VALU instruction, and of a VALU result read by
an MFMA, only for real instructions. These compile for gfx950 without a device and
count the wait states in the final ISA: one per instruction in between, N + 1 per
``s_nop N``.
"""

import re

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import rocdl
from flydsl.expr.typing import T

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]


def _final_isa(monkeypatch, tmp_path, launch, *args):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_DEBUG_DUMP_ASM", "1")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path))
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    flyc.compile(launch, *args, compile_only=True)
    (path,) = tmp_path.rglob("*_final_isa.s")
    lines = [line.split(";")[0].split("//")[0].strip() for line in path.read_text().splitlines()]
    return path.read_text(), [line for line in lines if line and not line.startswith((".", "s_endpgm"))]


def _wait_states(lines, first, last):
    """Wait states between lines[first] and lines[last]."""
    between = lines[first + 1 : last]
    return sum(int(m.group(1)) + 1 if (m := re.match(r"s_nop\s+(\d+)", line)) else 1 for line in between)


def _index(lines, prefix, start=0):
    return next(i for i in range(start, len(lines)) if lines[i].startswith(prefix))


def test_conversion_of_an_mfma_result_waits(monkeypatch, tmp_path):
    @flyc.kernel
    def mfma_then_cvt(src: fx.Pointer, dst: fx.Pointer):
        tid = fx.thread_idx.x
        a = fx.Vector((src + tid * 8).load(fx.Vector.make_type(8, fx.BFloat16)), (8,), fx.BFloat16)
        acc = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [a, a, fx.full(4, 0.0, fx.Float32)]))
        (dst + tid).store(fx.Int32(rocdl.cvt_pk_bf16_f32(acc[0], acc[1])))

    @flyc.jit
    def launch(src: fx.Pointer, dst: fx.Pointer):
        mfma_then_cvt(src, dst).launch(grid=(1, 1, 1), block=(64, 1, 1))

    text, lines = _final_isa(
        monkeypatch, tmp_path, launch, flyc.from_c_void_p(fx.BFloat16, 0), flyc.from_c_void_p(fx.Int32, 0)
    )
    assert ";;#ASMSTART" not in text
    mfma = _index(lines, "v_mfma_f32_16x16x32_bf16")
    cvt = _index(lines, "v_cvt_pk_bf16_f32", mfma)
    assert _wait_states(lines, mfma, cvt) >= 8, lines[mfma : cvt + 1]


def test_mfma_operand_from_a_conversion_waits(monkeypatch, tmp_path):
    @flyc.kernel
    def cvt_then_mfma(src: fx.Pointer, dst: fx.Pointer):
        tid = fx.thread_idx.x
        x = fx.Vector((src + tid * 8).load(fx.Vector.make_type(8, fx.Float32)), (8,), fx.Float32)
        pairs = [rocdl.cvt_pk_bf16_f32(x[2 * j], x[2 * j + 1]) for j in range(4)]
        pack = fx.Vector.from_elements(pairs, fx.Int32).bitcast(fx.BFloat16)
        acc = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [pack, pack, fx.full(4, 0.0, fx.Float32)]))
        (dst + tid * 4).store(acc)

    @flyc.jit
    def launch(src: fx.Pointer, dst: fx.Pointer):
        cvt_then_mfma(src, dst).launch(grid=(1, 1, 1), block=(64, 1, 1))

    text, lines = _final_isa(
        monkeypatch, tmp_path, launch, flyc.from_c_void_p(fx.Float32, 0), flyc.from_c_void_p(fx.Float32, 0)
    )
    assert ";;#ASMSTART" not in text
    mfma = _index(lines, "v_mfma_f32_16x16x32_bf16")
    last_cvt = max(i for i in range(mfma) if lines[i].startswith("v_cvt_pk_bf16_f32"))
    assert _wait_states(lines, last_cvt, mfma) >= 2, lines[last_cvt : mfma + 1]
