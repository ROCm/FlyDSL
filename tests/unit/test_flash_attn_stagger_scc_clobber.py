# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Verify _stagger_extra_barrier_if_zero declares ~{scc} so scalar branches are not corrupted (#1684)."""

from pathlib import Path

import pytest
import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from kernels.attention.flash_attn_gfx950 import build_flash_attn_dualwave_swp_module
from kernels.attention.flash_attn_utils import _stagger_extra_barrier_if_zero

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]


def _make_stagger_probe():
    @flyc.kernel(known_block_size=[64, 1, 1])
    def probe_stagger_scc(out: fx.Pointer, a: fx.Int32, b: fx.Int32, x: fx.Int32, y: fx.Int32):
        pred = a < b
        stagger = pred.select(x, y)
        _stagger_extra_barrier_if_zero(stagger.ir_value())
        if pred:
            (out + fx.thread_idx.x).store(fx.Int32(1))

    @flyc.jit
    def launch_probe(out: fx.Pointer, a: fx.Int32, b: fx.Int32, x: fx.Int32, y: fx.Int32):
        probe_stagger_scc(out, a, b, x, y).launch(grid=(1, 1, 1), block=(64, 1, 1))

    return launch_probe


def test_stagger_barrier_preserves_live_scalar_predicate_isa(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """LLVM must not keep a live SCC comparison across _stagger_extra_barrier_if_zero (#1684)."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path))
    monkeypatch.setenv("FLYDSL_DEBUG_DUMP_ASM", "1")
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")

    launch_probe = _make_stagger_probe()
    flyc.compile(
        launch_probe,
        flyc.from_c_void_p(fx.Int32, 0),
        0,
        1,
        0,
        1,
        compile_only=True,
    )
    (isa_file,) = tmp_path.rglob("*_final_isa.s")
    lines = [
        cleaned
        for raw in isa_file.read_text(encoding="utf-8").splitlines()
        if (cleaned := raw.split(";")[0].split("//")[0].strip()) and not cleaned.startswith(".")
    ]

    stagger_cmp = next(i for i, line in enumerate(lines) if line.startswith("s_cmp_eq_u32") and line.endswith(", 0"))
    barrier_idx = next(i for i in range(stagger_cmp, len(lines)) if lines[i].startswith("s_barrier"))
    post_barrier = lines[barrier_idx + 1 :]
    outer_branch = next(i for i, line in enumerate(post_barrier) if line.startswith("s_cbranch_scc"))
    between = post_barrier[:outer_branch]
    assert any(
        line.startswith(("s_cmp_", "s_and_", "s_bitcmp")) for line in between
    ), f"Outer scalar branch reads SCC clobbered by _stagger_extra_barrier_if_zero: {post_barrier[: outer_branch + 3]}"


def test_dualwave_stagger_barrier_declares_scc_clobber_in_llvm_ir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """The compiled gfx950 DUALWAVE_SWP FlashAttention LLVM IR must attach ~{scc} to the stagger barrier."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path))
    monkeypatch.setenv("FLYDSL_DUMP_IR", "1")
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")

    mod = build_flash_attn_dualwave_swp_module(
        num_heads=8,
        num_kv_heads=8,
        head_dim=128,
        causal=True,
        dtype_str="f16",
        cross_seqlen=True,
        dualwave_swp_enable_stagger=True,
        return_lse=True,
    )
    q = torch.empty((1, 512, 8, 128), dtype=torch.float16, device="cpu")
    o = torch.empty_like(q)
    lse = torch.empty((1, 8, 512), dtype=torch.float32, device="cpu")
    mod.compile(q, q, q, o, 1, 512, lse=lse)

    ll_files = list(tmp_path.rglob("*_llvm_ir.ll"))
    assert ll_files, f"Expected dumped *_llvm_ir.ll under {tmp_path}"
    stagger_lines = [
        line
        for ll in ll_files
        for line in ll.read_text(encoding="utf-8").splitlines()
        if "s_cmp_eq_u32" in line and "s_barrier" in line
    ]
    assert stagger_lines, "Did not find _stagger_extra_barrier_if_zero inline asm in dumped LLVM IR"
    for line in stagger_lines:
        assert '"s,~{scc}"' in line, f"Missing ~{{scc}} clobber on stagger barrier inline asm: {line}"
