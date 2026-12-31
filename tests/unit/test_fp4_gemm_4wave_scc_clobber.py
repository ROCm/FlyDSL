# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Verify fp4_gemm_4wave's inline M0 increment declares ~{scc} (#1682)."""

from pathlib import Path

import pytest
import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from kernels.gemm.fp4_gemm_4wave import G2SLoaderAsm, _Buf, compile_fp4_gemm_4w

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]


def _make_g2s_m0_probe():
    @fx.struct
    class ProbeLDS:
        buf: fx.Array[fx.Int8, 8192, 16]

    @flyc.kernel(known_block_size=[64, 1, 1])
    def probe_g2s_scc(src: fx.Pointer, out: fx.Pointer, soff: fx.Int32, cut: fx.Int32):
        lds = fx.SharedAllocator().allocate(ProbeLDS).peek()
        rsrc = fx.rocdl.cdna4.make_buffer_rsrc(src, max_size=False, num_records_bytes=fx.Int64(8192))
        g2s = G2SLoaderAsm(rsrc, [fx.Int32(0), fx.Int32(16)], 2, fx.thread_idx.x // 64)
        g2s.set_wave_base(lds.buf.ptr)
        dst = _Buf(lds.buf.ptr, 0)

        pred = soff < cut
        step1_soff = pred.select(soff, fx.Int32(0))
        g2s.load_one(dst, soff, 0)
        g2s.load_one(dst, step1_soff, 1)
        fx.rocdl.s_waitcnt(vmcnt=0)
        if pred:
            (out + fx.thread_idx.x).store(fx.Int32(1))

    @flyc.jit
    def launch_probe(src: fx.Pointer, out: fx.Pointer, soff: fx.Int32, cut: fx.Int32):
        probe_g2s_scc(src, out, soff, cut).launch(grid=(1, 1, 1), block=(64, 1, 1))

    return launch_probe


def test_g2s_loader_m0_increment_preserves_live_scalar_predicate_isa(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """LLVM must not keep a live SCC predicate across G2SLoaderAsm's s_add_u32 m0 (#1682)."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path))
    monkeypatch.setenv("FLYDSL_DEBUG_DUMP_ASM", "1")
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")

    launch_probe = _make_g2s_m0_probe()
    flyc.compile(
        launch_probe,
        flyc.from_c_void_p(fx.Int8, 0),
        flyc.from_c_void_p(fx.Int32, 0),
        16,
        16,
        compile_only=True,
    )
    (isa_file,) = tmp_path.rglob("*_final_isa.s")
    lines = [
        cleaned
        for raw in isa_file.read_text(encoding="utf-8").splitlines()
        if (cleaned := raw.split(";")[0].split("//")[0].strip()) and not cleaned.startswith(".")
    ]

    add_m0_idx = next(i for i, line in enumerate(lines) if line.startswith("s_add_u32 m0,"))
    post_add = lines[add_m0_idx + 1 :]
    branch_idx = next(i for i, line in enumerate(post_add) if line.startswith("s_cbranch_scc"))
    between = post_add[:branch_idx]
    assert any(
        line.startswith(("s_cmp_", "s_and_", "s_bitcmp")) for line in between
    ), f"Scalar branch reads SCC carry from s_add_u32 m0: {post_add[: branch_idx + 3]}"


def test_fp4_gemm_4wave_m0_increment_declares_scc_clobber_in_llvm_ir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Every s_add_u32 m0 inline asm emitted by compile_fp4_gemm_4w must declare ~{scc}."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path))
    monkeypatch.setenv("FLYDSL_DUMP_IR", "1")
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")

    M = N = 256
    K = 1536
    launch_fn = compile_fp4_gemm_4w(K=K, MN=(M, N))
    a = torch.empty(M * K // 2, dtype=torch.uint8, device="cpu")
    b = torch.empty(N * K // 2, dtype=torch.uint8, device="cpu")
    c = torch.empty(M * N, dtype=torch.bfloat16, device="cpu")
    sa = torch.empty(M * K // 32, dtype=torch.uint8, device="cpu")
    sb = torch.empty(N * K // 32, dtype=torch.uint8, device="cpu")
    flyc.compile(launch_fn, a, b, c, sa, sb, M, N, fx.Stream(None), compile_only=True)

    ll_files = list(tmp_path.rglob("*_llvm_ir.ll"))
    assert ll_files, f"Expected dumped *_llvm_ir.ll under {tmp_path}"
    m0_add_lines = [
        line for ll in ll_files for line in ll.read_text(encoding="utf-8").splitlines() if "s_add_u32 m0," in line
    ]
    assert m0_add_lines, "Did not find s_add_u32 m0 inline asm in compile_fp4_gemm_4w LLVM IR"
    for line in m0_add_lines:
        assert '"v,s,s,~{scc}"' in line, f"Missing ~{{scc}} clobber on s_add_u32 m0 inline asm: {line}"
