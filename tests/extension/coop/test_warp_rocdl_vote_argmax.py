#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""ROCm override registration and cross-architecture ISA checks for vote and argmax/argmin.

``coop/warp/rocdl/vote.py`` and ``coop/warp/rocdl/reduce.py`` provide wave32 and
wave64 ROCDL overrides for the ``WarpVote`` family (``warp_any``, ``warp_all``,
``warp_ballot``, ``warp_count``, ``warp_ballot_rank``) and ``warp_argmax`` /
``warp_argmin`` via wave-native ``ballot`` + ``mbcnt`` + ``ctpop``/``cttz`` +
``readlane``.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx

try:
    import torch
except ImportError:
    torch = None

portable = fx.coop.universal

CROSS_ARCH_TARGETS = ("gfx942", "gfx950", "gfx1100", "gfx1201", "gfx1250")
CROSS_LANE_LDS = ("ds_swizzle_b32", "ds_bpermute_b32", "ds_permute_b32")
CTTZ_OPS = ("s_ff1_i32_b32", "s_ff1_i32_b64", "v_ffbl_b32", "s_ctz_i32_b32", "s_ctz_i32_b64", "v_ctz_i32_b32")


def _isa_compile_only(call, torch_dtype, *, tmp_path):
    """Compile a single-wave kernel for the active ``FLYDSL_GPU_ARCH`` and return its final ISA."""
    warp_threads = fx.num_warp_threads()

    @flyc.kernel(known_block_size=[warp_threads, 1, 1])
    def kernel(A: fx.Tensor, Out: fx.Tensor):
        tid = fx.thread_idx.x
        Out[tid] = call(A[tid])

    @flyc.jit
    def launch(A: fx.Tensor, Out: fx.Tensor):
        kernel(A, Out).launch(grid=(1, 1, 1), block=(warp_threads, 1, 1))

    values = torch.ones(warp_threads, dtype=torch_dtype, device="cpu")
    out = torch.zeros_like(values)

    keys = ("COMPILE_ONLY", "FLYDSL_DUMP_IR", "FLYDSL_DUMP_DIR", "FLYDSL_RUNTIME_ENABLE_CACHE")
    previous = {k: os.environ.get(k) for k in keys}
    os.environ.update(
        COMPILE_ONLY="1",
        FLYDSL_DUMP_IR="1",
        FLYDSL_DUMP_DIR=str(tmp_path),
        FLYDSL_RUNTIME_ENABLE_CACHE="0",
    )
    try:
        launch(values, out)
    finally:
        for key, value in previous.items():
            os.environ.pop(key, None) if value is None else os.environ.update({key: value})

    dumped = list(Path(tmp_path).glob("*/*_final_isa.s"))
    assert dumped, f"no ISA dumped under {tmp_path}"
    return dumped[0].read_text()


def _count(isa: str, *needles: str) -> int:
    return sum(line.count(needle) for line in isa.splitlines() for needle in needles)


@pytest.mark.l1b_target_dialect
@pytest.mark.rocm_lower
def test_rocdl_registers_vote_and_argmax_overrides():
    """Vote and argmax/argmin overrides are distinct from ``fx.coop.universal``."""
    from flydsl.extension.coop import warp
    from flydsl.extension.coop.warp import rocdl

    expected = (
        "warp_any",
        "warp_all",
        "warp_ballot",
        "warp_count",
        "warp_ballot_rank",
        "warp_argmax",
        "warp_argmin",
    )
    for name in expected:
        assert name in rocdl.__all__
        assert name in warp.__all__
        assert getattr(portable, name) is not getattr(rocdl, name), name
    assert portable.WarpVote._dispatcher is None
    assert fx.coop.WarpVote._dispatcher is not None


@pytest.mark.l1b_target_dialect
@pytest.mark.rocm_lower
@pytest.mark.skipif(torch is None, reason="requires torch for tensor signatures")
@pytest.mark.parametrize("arch", CROSS_ARCH_TARGETS)
def test_cross_arch_vote_and_ballot_rank_isa(monkeypatch, tmp_path, arch):
    """Vote and ``warp_ballot_rank`` stay completely out of LDS with native ``mbcnt`` on wave32 and wave64."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    is_wave64 = arch.startswith("gfx9")

    def vote_call(v):
        pred = v > fx.Int32(0)
        any_v = fx.coop.warp_any(pred)
        all_v = fx.coop.warp_all(pred)
        mask = fx.coop.warp_ballot(pred, width=8)
        cnt = fx.coop.warp_count(pred, width=8)
        rank_full, total_full = fx.coop.warp_ballot_rank(pred)
        rank_sub, total_sub = fx.coop.warp_ballot_rank(pred, width=8)
        return (
            any_v.select(fx.Int32(1), fx.Int32(0))
            + all_v.select(fx.Int32(2), fx.Int32(0))
            + fx.Uint32(mask).bitcast(fx.Int32)
            + cnt
            + rank_full
            + total_full
            + rank_sub
            + total_sub
        )

    isa = _isa_compile_only(vote_call, torch.int32, tmp_path=tmp_path / "vote")
    assert "_fake16" not in isa
    assert _count(isa, *CROSS_LANE_LDS) == 0
    assert "v_mbcnt_lo_u32_b32" in isa
    if is_wave64:
        assert "v_mbcnt_hi_u32_b32" in isa
    else:
        assert "v_mbcnt_hi_u32_b32" not in isa


@pytest.mark.l1b_target_dialect
@pytest.mark.rocm_lower
@pytest.mark.skipif(torch is None, reason="requires torch for tensor signatures")
@pytest.mark.parametrize("arch", CROSS_ARCH_TARGETS)
def test_cross_arch_argmax_argmin_isa_and_true16(monkeypatch, tmp_path, arch):
    """``warp_argmax``/``warp_argmin`` lower via ``ballot`` + ``cttz`` + ``readlane`` with zero ``_fake16``."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)

    # Multi-item full-wave argmax exercises extremum reduce + ballot + cttz + readlane on all 5 arches.
    def argmax_multi_f32(v):
        max_v, max_i = fx.coop.warp_argmax((v, v + fx.Float32(1.0)))
        min_v, min_i = fx.coop.warp_argmin((v, v - fx.Float32(1.0)))
        return max_v + min_v + fx.Float32(max_i + min_i)

    isa_f32 = _isa_compile_only(argmax_multi_f32, torch.float32, tmp_path=tmp_path / "argmax_f32")
    assert "_fake16" not in isa_f32
    assert "v_readlane_b32" in isa_f32
    assert _count(isa_f32, *CTTZ_OPS) > 0

    # Narrow Float16 argmax/argmin must promote cleanly without True16 ``_fake16`` pseudos.
    def argmax_f16_sub(v):
        max_v, max_i = fx.coop.warp_argmax(v, width=8)
        min_v, min_i = fx.coop.warp_argmin(v, width=8)
        return fx.Float16(fx.Float32(max_v) + fx.Float32(min_v) + fx.Float32(max_i + min_i))

    isa_f16 = _isa_compile_only(argmax_f16_sub, torch.float16, tmp_path=tmp_path / "argmax_f16")
    assert "_fake16" not in isa_f16
    assert _count(isa_f16, *CTTZ_OPS) > 0

    # 64-bit scalar argmax also uses the ballot + cttz fast path (avoiding index shuffles).
    def argmax_i64(v):
        max_v, max_i = fx.coop.warp_argmax(v)
        return max_v + fx.Int64(max_i)

    isa_i64 = _isa_compile_only(argmax_i64, torch.int64, tmp_path=tmp_path / "argmax_i64")
    assert "_fake16" not in isa_i64
    assert _count(isa_i64, *CTTZ_OPS) > 0


# FIXME(ROCm/FlyDSL#1376): Re-enable alongside packed FP8 collectives once llvm/llvm-project#231721 lands.
@pytest.mark.skip(
    reason=(
        "FIXME(ROCm/FlyDSL#1376): warp_reduce_e4m3x4, warp_reduce_e5m2x4, warp_argmax_e4m3x4, "
        "and warp_argmin_e4m3x4 are commented out until upstream llvm/llvm-project#231721 lands: "
        "unmodified LLVM VOP1Instructions.td maps HasCvtFP8ByteSel v_cvt_pk_f32_{fp8,bf8} "
        "only to _fake16 pseudos on +real-true16 targets."
    )
)
def test_packed_fp8_reduce_and_argmax_disabled_until_llvm_true16_fix(monkeypatch, tmp_path):
    """Uncomment alongside packed FP8 warp collectives once llvm/llvm-project#231721 lands (ROCm/FlyDSL#1376)."""
    # for arch in ("gfx950", "gfx1201", "gfx1250"):
    #     monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    #
    #     def fp8_call(w):
    #         red_fp8 = fx.coop.warp_reduce_e4m3x4(w, fx.ReductionOp.ADD, width=16)
    #         red_bf8 = fx.coop.warp_reduce_e5m2x4(w, fx.ReductionOp.MAX, width=16)
    #         max_v, max_i = fx.coop.warp_argmax_e4m3x4(w, width=16)
    #         min_v, min_i = fx.coop.warp_argmin_e4m3x4(w, width=16)
    #         return (red_fp8 + red_bf8 + max_v + min_v).bitcast(fx.Int32) + max_i + min_i
    #
    #     isa = _isa_compile_only(fp8_call, torch.int32, tmp_path=tmp_path / arch)
    #     assert "_fake16" not in isa
    #     assert "v_cvt_pk_f32_fp8" in isa
    #     assert "v_cvt_pk_f32_bf8" in isa
