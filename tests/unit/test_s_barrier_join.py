# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""``fx.rocdl.s_barrier_join`` joins a named barrier by its handle; LLVM fills in the id."""

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import gpu

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]


def test_joins_by_handle(monkeypatch, tmp_path):
    @flyc.kernel
    def join_second(dst: fx.Pointer):
        gpu.initialize_named_barrier(fx.Int32(4).ir_value())
        second = gpu.initialize_named_barrier(fx.Int32(4).ir_value())
        fx.rocdl.s_barrier_join(second)
        (dst + fx.thread_idx.x).store(fx.Int32(0))

    @flyc.jit
    def launch(dst: fx.Pointer):
        join_second(dst).launch(grid=(1, 1, 1), block=(128, 1, 1))

    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx1250")
    monkeypatch.setenv("FLYDSL_DEBUG_DUMP_ASM", "1")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path))
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    flyc.compile(launch, flyc.from_c_void_p(fx.Int32, 0), compile_only=True)
    (path,) = tmp_path.rglob("*_final_isa.s")
    text = path.read_text()
    assert ";;#ASMSTART" not in text
    lines = [line.split(";")[0].strip() for line in text.splitlines()]
    # The second barrier declared gets id 2. SelectionDAG passes it through M0, not as the immediate.
    join = next(i for i, line in enumerate(lines) if line.startswith("s_barrier_join"))
    assert lines[join - 1 : join + 1] == ["s_mov_b32 m0, 2", "s_barrier_join m0"], lines[join - 1 : join + 1]
    assert ".set .Ljoin_second_0.num_named_barrier, 2" in lines
