#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""L2 device correctness tests for the gfx1250 2:4 structured-sparse SWMMAC MMA atom.

Covers all 13 wave32 ``gfx1250.swmmac`` hardware instructions end-to-end through
``fx.rocdl.SWMMAC``, ``fx.SparseElem(2, elemA)`` (interleaved ``ALayout`` via
``make_fragment_A`` / ``make_tiled_copy_A``), ``fx.SparseElem(8, fx.Int8)``
(contiguous half-wave ``ELayout`` via ``make_fragment_E`` / ``make_tiled_copy_E``),
``fx.rocdl.BufferCopy``, ``fx.rocdl.make_buffer_tensor``, and variadic ``fx.gemm``,
plus multi-wave / multi-K-tile tiling, ``reuse_a`` / ``reuse_b``, and explicit
per-lane ``Int32`` (``K=64``) / ``Int64`` (``K=128``) selector words.
"""

from __future__ import annotations

import sys

import pytest

import flydsl  # noqa: F401
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.runtime.device import get_rocm_arch

try:
    import torch
except ImportError:
    torch = None

pytestmark = [pytest.mark.l2_device, pytest.mark.rocm_lower]


def _get_arch() -> str:
    try:
        return str(get_rocm_arch() or "")
    except RuntimeError:
        return ""


_ARCH = _get_arch()


@pytest.fixture(autouse=True)
def _require_gfx1250_device() -> None:
    if torch is None or not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm not available. Skipping GPU tests.")
    arch = _get_arch() or _ARCH
    if "gfx1250" not in arch:
        pytest.skip(f"gfx1250 SWMMAC atoms require gfx1250, got {arch}")


WAVE_SIZE = 32
ALL_2TO4_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (1, 3),
    (2, 3),
)


def _torch_dtype(name: str) -> torch.dtype:
    assert torch is not None
    return getattr(torch, name)


def make_varied_pair_ids(m: int, num_groups: int, *, seed: int = 0, force_upper_distinct: bool = False) -> torch.Tensor:
    """Build ``(m, num_groups)`` 2:4 pair indices in ``[0, 6)`` covering all 6 ``(idx0, idx1)`` pairs."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    rows = torch.arange(m, dtype=torch.int64).unsqueeze(1)
    cols = torch.arange(num_groups, dtype=torch.int64).unsqueeze(0)
    jitter = torch.randint(0, len(ALL_2TO4_PAIRS), (m, num_groups), generator=gen, dtype=torch.int64)
    pair_ids = (rows * 5 + cols * 3 + jitter) % len(ALL_2TO4_PAIRS)
    if num_groups >= len(ALL_2TO4_PAIRS):
        pair_ids[0, : len(ALL_2TO4_PAIRS)] = torch.arange(len(ALL_2TO4_PAIRS), dtype=torch.int64)
    if force_upper_distinct and num_groups >= 32:
        for base in range(0, num_groups, 32):
            pair_ids[:, base : base + 8] = (rows + cols[:, :8]) % 3
            pair_ids[:, base + 8 : base + 16] = 3 + ((rows + cols[:, :8]) % 3)
            pair_ids[:, base + 16 : base + 24] = (rows * 2 + cols[:, :8] + 1) % 3
            pair_ids[:, base + 24 : base + 32] = 3 + ((rows * 2 + cols[:, :8] + 2) % 3)
    return pair_ids


def pack_2to4_sparse_operands(
    a_comp: torch.Tensor,
    pair_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack ``(M, K//2)`` compressed A and ``(M, K//4)`` pair ids into ``(a_comp, e_meta, a_dense)``.

    ``e_meta`` has physical shape ``(M, K//8)`` ``uint8`` (1 bit per logical K element,
    two 4-bit ``idx0 | (idx1 << 2)`` nibbles per byte, little-endian along K), matching
    logical ``(M, K)`` ``fx.SparseElem(8, fx.Int8)``.
    """
    m, k_half = a_comp.shape
    if k_half % 4 != 0:
        raise ValueError(f"a_comp K//2 dimension ({k_half}) must be divisible by 4")
    k = k_half * 2
    num_groups = k // 4
    if pair_ids.shape != (m, num_groups):
        raise ValueError(f"pair_ids shape {tuple(pair_ids.shape)} does not match ({m}, {num_groups})")

    pairs_lut = torch.tensor(ALL_2TO4_PAIRS, dtype=torch.int64, device=pair_ids.device)
    chosen = pairs_lut[pair_ids]
    idx0 = chosen[..., 0]
    idx1 = chosen[..., 1]

    nibbles = ((idx0 & 0x3) | ((idx1 & 0x3) << 2)).to(torch.uint8)
    e_meta = (nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)).contiguous()

    is_fp8 = a_comp.dtype in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e5m2", None),
    )
    work_dtype = torch.float32 if is_fp8 else a_comp.dtype
    a_work = a_comp.to(work_dtype).reshape(m, num_groups, 2)
    dense_groups = torch.zeros((m, num_groups, 4), dtype=work_dtype, device=a_comp.device)
    dense_groups.scatter_(2, idx0.unsqueeze(-1), a_work[..., 0:1])
    dense_groups.scatter_(2, idx1.unsqueeze(-1), a_work[..., 1:2])
    a_dense = dense_groups.reshape(m, k).to(a_comp.dtype).contiguous()
    return a_comp.contiguous(), e_meta, a_dense


def pack_explicit_lane_selectors(e_meta: torch.Tensor, k_atom: int) -> torch.Tensor:
    """Pack ``(M, K//8)`` ``uint8`` metadata into ``(M//16, K//k_atom, 32)`` per-lane ``int32``/``int64`` words.

    Follows GFX1250's contiguous half-wave ``ELayout``: lane ``16 * g + m_local`` holds
    all selector bits for logical ``K`` slice ``[g * (k_atom // 2), (g + 1) * (k_atom // 2))``.
    """
    m, meta_bytes = e_meta.shape
    if k_atom not in (64, 128):
        raise ValueError(f"SWMMAC k_atom must be 64 or 128, got {k_atom}")
    bytes_per_half = k_atom // 16
    if m % 16 != 0 or meta_bytes % (2 * bytes_per_half) != 0:
        raise ValueError(f"e_meta shape {(m, meta_bytes)} is not tiled by (16, {2 * bytes_per_half})")
    m_tiles = m // 16
    k_tiles = meta_bytes // (2 * bytes_per_half)
    tiled = e_meta.to(torch.int64).reshape(m_tiles, 16, k_tiles, 2, bytes_per_half).permute(0, 2, 3, 1, 4)
    shifts = (torch.arange(bytes_per_half, dtype=torch.int64, device=e_meta.device) * 8).reshape(1, 1, 1, 1, -1)
    words = (tiled << shifts).sum(dim=-1).reshape(m_tiles, k_tiles, WAVE_SIZE)
    target_dtype = torch.int64 if k_atom == 128 else torch.int32
    return words.to(target_dtype).contiguous()


def _make_fp_test_tensors(
    m: int,
    n: int,
    k: int,
    dtype_a_name: str,
    dtype_b_name: str,
    dtype_acc_name: str,
    *,
    seed: int,
    device: str = "cuda",
    force_upper_distinct: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate small integer-valued floating-point sparse GEMM inputs so results are exact in bf16/f16/f32."""
    dtype_a = _torch_dtype(dtype_a_name)
    dtype_b = _torch_dtype(dtype_b_name)
    dtype_acc = _torch_dtype(dtype_acc_name)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    nonzero_choices = torch.tensor([-2.0, -1.0, 1.0, 2.0], dtype=torch.float32)
    a_vals = nonzero_choices[torch.randint(0, 4, (m, k // 2), generator=gen)].to(dtype_a)
    b_max = 1 if dtype_acc == torch.bfloat16 and k > 64 else 2
    b_vals = torch.randint(-b_max, b_max + 1, (n, k), generator=gen, dtype=torch.int32).to(torch.float32).to(dtype_b)
    c_vals = torch.randint(-5, 6, (m, n), generator=gen, dtype=torch.int32).to(torch.float32)
    c_vals[0, 0] = 3.0
    c_vals[-1, -1] = -4.0
    c_init = c_vals.to(dtype_acc)

    pair_ids = make_varied_pair_ids(m, k // 4, seed=seed + 17, force_upper_distinct=force_upper_distinct)
    a_comp_cpu, e_meta_cpu, a_dense_cpu = pack_2to4_sparse_operands(a_vals, pair_ids)

    a_comp = a_comp_cpu.to(device)
    e_meta = e_meta_cpu.to(device)
    b = b_vals.contiguous().to(device)
    c = c_init.contiguous().to(device)
    d = torch.full((m, n), -127.0, dtype=torch.float32, device=device).to(dtype_acc)
    a_dense = a_dense_cpu.to(device)
    return a_comp, e_meta, b, c, d, a_dense


def _compile_swmmac_gemm(
    m: int,
    n: int,
    k: int,
    k_atom: int,
    elem_a,
    elem_b,
    elem_acc,
    *,
    waves_mn: tuple[int, int] = (1, 1),
    sign_a: bool | None = None,
    sign_b: bool | None = None,
    clamp: bool = False,
    reuse_mode: str | None = None,
):
    sa = fx.SparseElem(2, elem_a)
    se = fx.SparseElem(8, fx.Int8)
    wm, wn = waves_mn
    if k_atom not in (64, 128) or m % (16 * wm) != 0 or n % (16 * wn) != 0 or k % k_atom != 0:
        raise ValueError(f"shape ({m}, {n}, {k}) is not divisible by tile ({16 * wm}, {16 * wn}, {k_atom})")
    copy_e_bits = k_atom // 2
    num_threads = wm * wn * WAVE_SIZE

    def _make_swmmac(*, reuse_a: bool = False, reuse_b: bool = False):
        return fx.make_mma_atom(
            fx.rocdl.SWMMAC(
                16,
                16,
                k_atom,
                elem_a,
                elem_acc,
                elem_ty_b=elem_b,
                sign_a=sign_a,
                sign_b=sign_b,
                clamp=clamp,
                reuse_a=reuse_a,
                reuse_b=reuse_b,
            )
        )

    @flyc.kernel
    def swmmac_gemm_kernel(A: fx.Tensor, E: fx.Tensor, B: fx.Tensor, C: fx.Tensor, D: fx.Tensor):
        tid = fx.thread_idx.x

        gA = fx.make_view(fx.recast_iter(sa, fx.get_iter(A)), fx.make_layout((m, k), (k, 1)))
        gE = fx.make_view(fx.make_sparse_ptr(8, fx.get_iter(E)), fx.make_layout((m, k), (k, 1)))
        gB = fx.make_view(fx.get_iter(B), fx.make_layout((n, k), (k, 1)))
        gC = fx.make_view(fx.get_iter(C), fx.make_layout((m, n), (n, 1)))
        gD = fx.make_view(fx.get_iter(D), fx.make_layout((m, n), (n, 1)))

        bA = fx.rocdl.make_buffer_tensor(gA, max_size=False)
        bE = fx.rocdl.make_buffer_tensor(gE, max_size=False)
        bB = fx.rocdl.make_buffer_tensor(gB, max_size=False)
        bC = fx.rocdl.make_buffer_tensor(gC, max_size=False)
        bD = fx.rocdl.make_buffer_tensor(gD, max_size=False)

        mma_atom = _make_swmmac()
        tiled_mma = fx.make_tiled_mma(mma_atom, fx.make_layout((wm, wn, 1), (1, wm, 0)))
        thr_mma = tiled_mma.thr_slice(tid)

        frag_A = thr_mma.make_fragment_A(bA)
        frag_E = thr_mma.make_fragment_E(bE)
        frag_B = thr_mma.make_fragment_B(bB)
        frag_C = thr_mma.make_fragment_C(bC)

        copy_a = fx.make_copy_atom(fx.rocdl.BufferCopy(128), sa)
        copy_e = fx.make_copy_atom(fx.rocdl.BufferCopy(copy_e_bits), se)
        copy_b = fx.make_copy_atom(fx.rocdl.BufferCopy(128), elem_b)
        copy_c = fx.make_copy_atom(fx.rocdl.BufferCopy(elem_acc.width), elem_acc)

        tc_A = fx.make_tiled_copy_A(copy_a, tiled_mma).get_slice(tid)
        tc_E = fx.make_tiled_copy_E(copy_e, tiled_mma).get_slice(tid)
        tc_B = fx.make_tiled_copy_B(copy_b, tiled_mma).get_slice(tid)
        tc_C = fx.make_tiled_copy_C(copy_c, tiled_mma).get_slice(tid)

        fx.copy(copy_a, tc_A.partition_S(bA), tc_A.retile(frag_A))
        fx.copy(copy_e, tc_E.partition_S(bE), tc_E.retile(frag_E))
        fx.copy(copy_b, tc_B.partition_S(bB), tc_B.retile(frag_B))
        fx.copy(copy_c, tc_C.partition_S(bC), tc_C.retile(frag_C))

        if fx.const_expr(reuse_mode is None):
            fx.gemm(tiled_mma, frag_C, [frag_A, frag_E], frag_B, frag_C)
        elif fx.const_expr(reuse_mode == "reuse_a"):
            fx.gemm(
                tiled_mma,
                frag_C,
                [frag_A, frag_E],
                frag_B,
                frag_C,
                traversal_order=fx.GemmTraversalOrder.NMK,
                atom_callback=lambda _atom, mnk: _make_swmmac(reuse_a=mnk[1] > 0),
            )
        elif fx.const_expr(reuse_mode == "reuse_b"):
            fx.gemm(
                tiled_mma,
                frag_C,
                [frag_A, frag_E],
                frag_B,
                frag_C,
                traversal_order=fx.GemmTraversalOrder.MNK,
                atom_callback=lambda _atom, mnk: _make_swmmac(reuse_b=mnk[0] > 0),
            )
        else:
            fx.gemm(tiled_mma, frag_C, [frag_A, frag_E], frag_B, frag_C)
            mma_reuse_ab = _make_swmmac(reuse_a=True, reuse_b=True)
            tiled_reuse_ab = fx.make_tiled_mma(mma_reuse_ab, fx.make_layout((wm, wn, 1), (1, wm, 0)))
            fx.gemm(tiled_reuse_ab, frag_C, [frag_A, frag_E], frag_B, frag_C)

        fx.copy(copy_c, tc_C.retile(frag_C), tc_C.partition_D(bD))

    @flyc.jit
    def launch(
        A: fx.Tensor,
        E: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        D: fx.Tensor,
        stream: fx.Stream = fx.Stream(None),
    ):
        swmmac_gemm_kernel(A, E, B, C, D).launch(grid=(1, 1, 1), block=(num_threads, 1, 1), stream=stream)

    return launch


def _compile_swmmac_explicit_selector(
    m: int,
    n: int,
    k: int,
    k_atom: int,
    elem_a,
    elem_b,
    elem_acc,
    *,
    sign_a: bool = False,
    sign_b: bool = False,
):
    sa = fx.SparseElem(2, elem_a)
    if k_atom not in (64, 128) or m % 16 != 0 or n != 16 or k % k_atom != 0:
        raise ValueError(f"shape ({m}, {n}, {k}) is invalid for single-wave explicit-selector SWMMAC (k_atom={k_atom})")
    idx_cls = fx.Int64 if k_atom == 128 else fx.Int32
    mma_m = m // 16
    mma_k = k // k_atom

    @flyc.kernel
    def swmmac_explicit_idx_kernel(A: fx.Tensor, Idx: fx.Tensor, B: fx.Tensor, C: fx.Tensor, D: fx.Tensor):
        tid = fx.thread_idx.x

        gA = fx.make_view(fx.recast_iter(sa, fx.get_iter(A)), fx.make_layout((m, k), (k, 1)))
        gIdx = fx.make_view(
            fx.get_iter(Idx),
            fx.make_layout((mma_m, mma_k, WAVE_SIZE), (mma_k * WAVE_SIZE, WAVE_SIZE, 1)),
        )
        gB = fx.make_view(fx.get_iter(B), fx.make_layout((n, k), (k, 1)))
        gC = fx.make_view(fx.get_iter(C), fx.make_layout((m, n), (n, 1)))
        gD = fx.make_view(fx.get_iter(D), fx.make_layout((m, n), (n, 1)))

        bA = fx.rocdl.make_buffer_tensor(gA, max_size=False)
        bB = fx.rocdl.make_buffer_tensor(gB, max_size=False)
        bC = fx.rocdl.make_buffer_tensor(gC, max_size=False)
        bD = fx.rocdl.make_buffer_tensor(gD, max_size=False)

        mma_atom = fx.make_mma_atom(
            fx.rocdl.SWMMAC(
                16,
                16,
                k_atom,
                elem_a,
                elem_acc,
                elem_ty_b=elem_b,
                sign_a=sign_a,
                sign_b=sign_b,
            )
        )
        tiled_mma = fx.make_tiled_mma(mma_atom, fx.make_layout((1, 1, 1), (0, 0, 0)))
        thr_mma = tiled_mma.thr_slice(tid)

        frag_A = thr_mma.make_fragment_A(bA)
        frag_B = thr_mma.make_fragment_B(bB)
        frag_C = thr_mma.make_fragment_C(bC)
        frag_idx = fx.make_rmem_tensor((1, mma_m, mma_k), idx_cls)

        copy_a = fx.make_copy_atom(fx.rocdl.BufferCopy(128), sa)
        copy_b = fx.make_copy_atom(fx.rocdl.BufferCopy(128), elem_b)
        copy_c = fx.make_copy_atom(fx.rocdl.BufferCopy(elem_acc.width), elem_acc)

        tc_A = fx.make_tiled_copy_A(copy_a, tiled_mma).get_slice(tid)
        tc_B = fx.make_tiled_copy_B(copy_b, tiled_mma).get_slice(tid)
        tc_C = fx.make_tiled_copy_C(copy_c, tiled_mma).get_slice(tid)

        fx.copy(copy_a, tc_A.partition_S(bA), tc_A.retile(frag_A))
        fx.copy(copy_b, tc_B.partition_S(bB), tc_B.retile(frag_B))
        fx.copy(copy_c, tc_C.partition_S(bC), tc_C.retile(frag_C))

        for mi in fx.range_constexpr(mma_m):
            for ki in fx.range_constexpr(mma_k):
                frag_idx[0, mi, ki] = gIdx[mi, ki, tid]

        fx.gemm(tiled_mma, frag_C, [frag_A, frag_idx], frag_B, frag_C)
        fx.copy(copy_c, tc_C.retile(frag_C), tc_C.partition_D(bD))

    @flyc.jit
    def launch(
        A: fx.Tensor,
        Idx: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        D: fx.Tensor,
        stream: fx.Stream = fx.Stream(None),
    ):
        swmmac_explicit_idx_kernel(A, Idx, B, C, D).launch(grid=(1, 1, 1), block=(WAVE_SIZE, 1, 1), stream=stream)

    return launch


# =============================================================================
# 1. 16x16x64 f16 / bf16 (32-bit sparse index per lane) — 4 instructions
# =============================================================================

K64_FP16_BF16_CASES = [
    (fx.Float16, fx.Float16, fx.Float32, "float16", "float16", "float32", "f16_to_f32"),
    (fx.Float16, fx.Float16, fx.Float16, "float16", "float16", "float16", "f16_to_f16"),
    (fx.BFloat16, fx.BFloat16, fx.Float32, "bfloat16", "bfloat16", "float32", "bf16_to_f32"),
    (fx.BFloat16, fx.BFloat16, fx.BFloat16, "bfloat16", "bfloat16", "bfloat16", "bf16_to_bf16"),
]


@pytest.mark.parametrize(
    "elem_a,elem_b,elem_acc,dt_a,dt_b,dt_acc",
    [c[:6] for c in K64_FP16_BF16_CASES],
    ids=[c[6] for c in K64_FP16_BF16_CASES],
)
def test_swmmac_16x16x64_f16_bf16(elem_a, elem_b, elem_acc, dt_a, dt_b, dt_acc):
    """Single-wave 16x16x64 f16/bf16 SWMMAC with non-zero C matches A_dense @ B.T + C."""
    m, n, k = 16, 16, 64
    a_comp, e_meta, b, c, d, a_dense = _make_fp_test_tensors(m, n, k, dt_a, dt_b, dt_acc, seed=101)

    launch = _compile_swmmac_gemm(m, n, k, 64, elem_a, elem_b, elem_acc)
    launch(a_comp, e_meta, b, c, d, stream=torch.cuda.current_stream())
    torch.cuda.synchronize()

    ref = (a_dense.to(torch.float32) @ b.to(torch.float32).T + c.to(torch.float32)).to(d.dtype)
    torch.testing.assert_close(d, ref, atol=0, rtol=0)


# =============================================================================
# 2. 16x16x128 OCP FP8 / BF8 (64-bit sparse index per lane) — 8 instructions
# =============================================================================

K128_FP8_BF8_CASES = [
    (fx.Float8E4M3FN, fx.Float8E4M3FN, fx.Float32, "float8_e4m3fn", "float8_e4m3fn", "float32", "fp8_fp8_to_f32"),
    (fx.Float8E4M3FN, fx.Float8E5M2, fx.Float32, "float8_e4m3fn", "float8_e5m2", "float32", "fp8_bf8_to_f32"),
    (fx.Float8E5M2, fx.Float8E4M3FN, fx.Float32, "float8_e5m2", "float8_e4m3fn", "float32", "bf8_fp8_to_f32"),
    (fx.Float8E5M2, fx.Float8E5M2, fx.Float32, "float8_e5m2", "float8_e5m2", "float32", "bf8_bf8_to_f32"),
    (fx.Float8E4M3FN, fx.Float8E4M3FN, fx.Float16, "float8_e4m3fn", "float8_e4m3fn", "float16", "fp8_fp8_to_f16"),
    (fx.Float8E4M3FN, fx.Float8E5M2, fx.Float16, "float8_e4m3fn", "float8_e5m2", "float16", "fp8_bf8_to_f16"),
    (fx.Float8E5M2, fx.Float8E4M3FN, fx.Float16, "float8_e5m2", "float8_e4m3fn", "float16", "bf8_fp8_to_f16"),
    (fx.Float8E5M2, fx.Float8E5M2, fx.Float16, "float8_e5m2", "float8_e5m2", "float16", "bf8_bf8_to_f16"),
]


@pytest.mark.parametrize(
    "elem_a,elem_b,elem_acc,dt_a,dt_b,dt_acc",
    [c[:6] for c in K128_FP8_BF8_CASES],
    ids=[c[6] for c in K128_FP8_BF8_CASES],
)
def test_swmmac_16x16x128_fp8_bf8(elem_a, elem_b, elem_acc, dt_a, dt_b, dt_acc):
    """Single-wave 16x16x128 OCP fp8/bf8 SWMMAC with 64-bit metadata and non-zero C matches A_dense @ B.T + C."""
    m, n, k = 16, 16, 128
    a_comp, e_meta, b, c, d, a_dense = _make_fp_test_tensors(
        m,
        n,
        k,
        dt_a,
        dt_b,
        dt_acc,
        seed=202,
        force_upper_distinct=True,
    )

    launch = _compile_swmmac_gemm(m, n, k, 128, elem_a, elem_b, elem_acc)
    launch(a_comp, e_meta, b, c, d, stream=torch.cuda.current_stream())
    torch.cuda.synchronize()

    ref = (a_dense.to(torch.float32) @ b.to(torch.float32).T + c.to(torch.float32)).to(d.dtype)
    torch.testing.assert_close(d, ref, atol=0, rtol=0)


# =============================================================================
# 3. 16x16x128 iu8 -> i32 (signed/unsigned combinations + saturating clamp)
# =============================================================================

K128_IU8_SIGN_CASES = [
    (fx.Int8, fx.Int8, "int8", "int8", -128, 128, -128, 128, True, True, "s8_s8"),
    (fx.Uint8, fx.Uint8, "uint8", "uint8", 0, 256, 0, 256, False, False, "u8_u8"),
    (fx.Int8, fx.Uint8, "int8", "uint8", -128, 128, 0, 256, True, False, "s8_u8"),
    (fx.Uint8, fx.Int8, "uint8", "int8", 0, 256, -128, 128, False, True, "u8_s8"),
]


@pytest.mark.parametrize(
    "elem_a,elem_b,dt_a,dt_b,low_a,high_a,low_b,high_b,sign_a,sign_b",
    [c[:10] for c in K128_IU8_SIGN_CASES],
    ids=[c[10] for c in K128_IU8_SIGN_CASES],
)
def test_swmmac_16x16x128_iu8_signs(elem_a, elem_b, dt_a, dt_b, low_a, high_a, low_b, high_b, sign_a, sign_b):
    """Single-wave 16x16x128 iu8 SWMMAC across all 4 signed/unsigned A/B combinations."""
    m, n, k = 16, 16, 128
    torch_dt_a = _torch_dtype(dt_a)
    torch_dt_b = _torch_dtype(dt_b)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(303)
    a_vals = torch.randint(low_a, high_a, (m, k // 2), generator=gen, dtype=torch_dt_a)
    b_vals = torch.randint(low_b, high_b, (n, k), generator=gen, dtype=torch_dt_b)
    a_vals[0].fill_(low_a)
    a_vals[1].fill_(high_a - 1)
    b_vals[0].fill_(high_b - 1)
    b_vals[1].fill_(low_b)

    c_vals = torch.randint(-1000, 1001, (m, n), generator=gen, dtype=torch.int32)
    pair_ids = make_varied_pair_ids(m, k // 4, seed=307, force_upper_distinct=True)
    a_comp_cpu, e_meta_cpu, a_dense_cpu = pack_2to4_sparse_operands(a_vals, pair_ids)

    a_comp = a_comp_cpu.to("cuda")
    e_meta = e_meta_cpu.to("cuda")
    b = b_vals.contiguous().to("cuda")
    c = c_vals.contiguous().to("cuda")
    d = torch.full((m, n), -1, dtype=torch.int32, device="cuda")

    launch = _compile_swmmac_gemm(
        m,
        n,
        k,
        128,
        elem_a,
        elem_b,
        fx.Int32,
        sign_a=sign_a,
        sign_b=sign_b,
        clamp=False,
    )
    launch(a_comp, e_meta, b, c, d, stream=torch.cuda.current_stream())
    torch.cuda.synchronize()

    ref = (a_dense_cpu.to(torch.int64) @ b_vals.to(torch.int64).T + c_vals.to(torch.int64)).to(torch.int32)
    torch.testing.assert_close(d.cpu(), ref, atol=0, rtol=0)


def test_swmmac_16x16x128_iu8_clamp_saturation():
    """16x16x128 signed iu8 SWMMAC with clamp=True saturates i32 positive and negative overflow."""
    m, n, k = 16, 16, 128
    i32_min = -(2**31)
    i32_max = 2**31 - 1

    gen = torch.Generator(device="cpu")
    gen.manual_seed(404)
    a_vals = torch.randint(-64, 64, (m, k // 2), generator=gen, dtype=torch.int8)
    b_vals = torch.randint(-64, 64, (n, k), generator=gen, dtype=torch.int8)
    a_vals[0].fill_(127)
    a_vals[1].fill_(-128)
    a_vals[8].fill_(127)
    a_vals[9].fill_(-128)
    b_vals[0].fill_(127)
    b_vals[1].fill_(127)

    c_vals = torch.randint(-500, 501, (m, n), generator=gen, dtype=torch.int32)
    c_vals[0, 0] = i32_max - 100
    c_vals[1, 0] = i32_min + 100
    c_vals[8, 1] = i32_max - 50
    c_vals[9, 1] = i32_min + 50

    pair_ids = make_varied_pair_ids(m, k // 4, seed=409, force_upper_distinct=True)
    a_comp_cpu, e_meta_cpu, a_dense_cpu = pack_2to4_sparse_operands(a_vals, pair_ids)

    a_comp = a_comp_cpu.to("cuda")
    e_meta = e_meta_cpu.to("cuda")
    b = b_vals.contiguous().to("cuda")
    c = c_vals.contiguous().to("cuda")
    d = torch.zeros((m, n), dtype=torch.int32, device="cuda")

    launch = _compile_swmmac_gemm(
        m,
        n,
        k,
        128,
        fx.Int8,
        fx.Int8,
        fx.Int32,
        clamp=True,
    )
    launch(a_comp, e_meta, b, c, d, stream=torch.cuda.current_stream())
    torch.cuda.synchronize()

    ref_i64 = a_dense_cpu.to(torch.int64) @ b_vals.to(torch.int64).T + c_vals.to(torch.int64)
    assert bool((ref_i64 > i32_max).any()), "positive overflow case must exceed INT32_MAX"
    assert bool((ref_i64 < i32_min).any()), "negative overflow case must fall below INT32_MIN"
    ref = ref_i64.clamp(i32_min, i32_max).to(torch.int32)
    torch.testing.assert_close(d.cpu(), ref, atol=0, rtol=0)


# =============================================================================
# 4. Multi-wave (2x2 = 128 threads) / multi-K-tile tiled sparse GEMM
# =============================================================================

MULTIWAVE_CASES = [
    (
        32,
        32,
        128,
        64,
        (2, 2),
        fx.Float16,
        fx.Float16,
        fx.Float32,
        "float16",
        "float16",
        "float32",
        False,
        "f16_32x32x128",
    ),
    (
        32,
        32,
        128,
        64,
        (2, 2),
        fx.BFloat16,
        fx.BFloat16,
        fx.BFloat16,
        "bfloat16",
        "bfloat16",
        "bfloat16",
        False,
        "bf16_32x32x128",
    ),
    (
        32,
        32,
        256,
        128,
        (2, 2),
        fx.Float8E4M3FN,
        fx.Float8E5M2,
        fx.Float32,
        "float8_e4m3fn",
        "float8_e5m2",
        "float32",
        False,
        "fp8_bf8_32x32x256",
    ),
    (64, 64, 256, 128, (2, 2), fx.Int8, fx.Int8, fx.Int32, "int8", "int8", "int32", True, "iu8_64x64x256"),
]


@pytest.mark.parametrize(
    "m,n,k,k_atom,waves_mn,elem_a,elem_b,elem_acc,dt_a,dt_b,dt_acc,is_int",
    [c[:12] for c in MULTIWAVE_CASES],
    ids=[c[12] for c in MULTIWAVE_CASES],
)
def test_swmmac_multiwave_multiktile_gemm(
    m,
    n,
    k,
    k_atom,
    waves_mn,
    elem_a,
    elem_b,
    elem_acc,
    dt_a,
    dt_b,
    dt_acc,
    is_int,
):
    """Multi-wave (2x2 = 128 threads) and multi-K-tile sparse GEMM with distinct A vs E TiledCopy."""
    if is_int:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(505)
        a_vals = torch.randint(-32, 32, (m, k // 2), generator=gen, dtype=torch.int8)
        b_vals = torch.randint(-32, 32, (n, k), generator=gen, dtype=torch.int8)
        c_vals = torch.randint(-200, 201, (m, n), generator=gen, dtype=torch.int32)
        pair_ids = make_varied_pair_ids(m, k // 4, seed=509, force_upper_distinct=True)
        a_comp_cpu, e_meta_cpu, a_dense_cpu = pack_2to4_sparse_operands(a_vals, pair_ids)

        a_comp = a_comp_cpu.to("cuda")
        e_meta = e_meta_cpu.to("cuda")
        b = b_vals.contiguous().to("cuda")
        c = c_vals.contiguous().to("cuda")
        d = torch.full((m, n), -99, dtype=torch.int32, device="cuda")

        launch = _compile_swmmac_gemm(
            m,
            n,
            k,
            k_atom,
            elem_a,
            elem_b,
            elem_acc,
            waves_mn=waves_mn,
            sign_a=True,
            sign_b=True,
        )
        launch(a_comp, e_meta, b, c, d, stream=torch.cuda.current_stream())
        torch.cuda.synchronize()

        ref = (a_dense_cpu.to(torch.int64) @ b_vals.to(torch.int64).T + c_vals.to(torch.int64)).to(torch.int32)
        torch.testing.assert_close(d.cpu(), ref, atol=0, rtol=0)
    else:
        a_comp, e_meta, b, c, d, a_dense = _make_fp_test_tensors(
            m,
            n,
            k,
            dt_a,
            dt_b,
            dt_acc,
            seed=515,
            force_upper_distinct=(k_atom == 128),
        )
        launch = _compile_swmmac_gemm(m, n, k, k_atom, elem_a, elem_b, elem_acc, waves_mn=waves_mn)
        launch(a_comp, e_meta, b, c, d, stream=torch.cuda.current_stream())
        torch.cuda.synchronize()

        ref = (a_dense.to(torch.float32) @ b.to(torch.float32).T + c.to(torch.float32)).to(d.dtype)
        torch.testing.assert_close(d, ref, atol=0, rtol=0)


# =============================================================================
# 5. Operand reuse flags: reuse_a=True, reuse_b=True, and reuse_a=reuse_b=True
# =============================================================================

REUSE_CASES = [
    (16, 32, 64, 64, fx.Float16, fx.Float16, fx.Float32, "float16", "float16", "float32", "reuse_a", "reuse_a_f16_k64"),
    (
        16,
        32,
        128,
        128,
        fx.Float8E4M3FN,
        fx.Float8E4M3FN,
        fx.Float32,
        "float8_e4m3fn",
        "float8_e4m3fn",
        "float32",
        "reuse_a",
        "reuse_a_fp8_k128",
    ),
    (
        32,
        16,
        64,
        64,
        fx.BFloat16,
        fx.BFloat16,
        fx.Float32,
        "bfloat16",
        "bfloat16",
        "float32",
        "reuse_b",
        "reuse_b_bf16_k64",
    ),
    (
        16,
        16,
        128,
        128,
        fx.Float8E4M3FN,
        fx.Float8E5M2,
        fx.Float32,
        "float8_e4m3fn",
        "float8_e5m2",
        "float32",
        "reuse_ab",
        "reuse_ab_fp8_bf8_k128",
    ),
]


@pytest.mark.parametrize(
    "m,n,k,k_atom,elem_a,elem_b,elem_acc,dt_a,dt_b,dt_acc,reuse_mode",
    [c[:11] for c in REUSE_CASES],
    ids=[c[11] for c in REUSE_CASES],
)
def test_swmmac_operand_reuse(m, n, k, k_atom, elem_a, elem_b, elem_acc, dt_a, dt_b, dt_acc, reuse_mode):
    """Consecutive SWMMAC instructions exercising matrix_a_reuse and matrix_b_reuse."""
    a_comp, e_meta, b, c, d, a_dense = _make_fp_test_tensors(
        m,
        n,
        k,
        dt_a,
        dt_b,
        dt_acc,
        seed=606,
        force_upper_distinct=(k_atom == 128),
    )

    launch = _compile_swmmac_gemm(m, n, k, k_atom, elem_a, elem_b, elem_acc, reuse_mode=reuse_mode)
    launch(a_comp, e_meta, b, c, d, stream=torch.cuda.current_stream())
    torch.cuda.synchronize()

    ab = a_dense.to(torch.float32) @ b.to(torch.float32).T
    scale = 2.0 if reuse_mode == "reuse_ab" else 1.0
    ref = (scale * ab + c.to(torch.float32)).to(d.dtype)
    torch.testing.assert_close(d, ref, atol=0, rtol=0)


# =============================================================================
# 6. Explicit per-lane Int32 (K=64) and Int64 (K=128, upper bits[63:32]) words
# =============================================================================

EXPLICIT_SELECTOR_CASES = [
    (16, 16, 64, 64, fx.Float16, fx.Float16, fx.Float32, "float16", "float16", "float32", False, "int32_f16_k64"),
    (
        16,
        16,
        128,
        128,
        fx.Float8E4M3FN,
        fx.Float8E5M2,
        fx.Float32,
        "float8_e4m3fn",
        "float8_e5m2",
        "float32",
        False,
        "int64_fp8_bf8_k128_upper32",
    ),
    (16, 16, 256, 128, fx.Int8, fx.Int8, fx.Int32, "int8", "int8", "int32", True, "int64_iu8_k256_multik"),
]


@pytest.mark.parametrize(
    "m,n,k,k_atom,elem_a,elem_b,elem_acc,dt_a,dt_b,dt_acc,is_int",
    [c[:11] for c in EXPLICIT_SELECTOR_CASES],
    ids=[c[11] for c in EXPLICIT_SELECTOR_CASES],
)
def test_swmmac_explicit_per_lane_selectors(
    m,
    n,
    k,
    k_atom,
    elem_a,
    elem_b,
    elem_acc,
    dt_a,
    dt_b,
    dt_acc,
    is_int,
):
    """Explicit per-lane Int32 (K=64) / Int64 (K=128, exercising upper bits[63:32]) selector fragments."""
    if is_int:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(707)
        a_vals = torch.randint(-32, 32, (m, k // 2), generator=gen, dtype=torch.int8)
        b_vals = torch.randint(-32, 32, (n, k), generator=gen, dtype=torch.int8)
        c_vals = torch.randint(-100, 101, (m, n), generator=gen, dtype=torch.int32)
        pair_ids = make_varied_pair_ids(m, k // 4, seed=711, force_upper_distinct=True)
        a_comp_cpu, e_meta_cpu, a_dense_cpu = pack_2to4_sparse_operands(a_vals, pair_ids)
        idx_words_cpu = pack_explicit_lane_selectors(e_meta_cpu, k_atom)
        assert bool(((idx_words_cpu >> 32) != 0).all()), "Int64 selector upper 32 bits must be non-zero"

        a_comp = a_comp_cpu.to("cuda")
        idx_words = idx_words_cpu.to("cuda")
        b = b_vals.contiguous().to("cuda")
        c = c_vals.contiguous().to("cuda")
        d = torch.full((m, n), -77, dtype=torch.int32, device="cuda")

        launch = _compile_swmmac_explicit_selector(
            m,
            n,
            k,
            k_atom,
            elem_a,
            elem_b,
            elem_acc,
            sign_a=True,
            sign_b=True,
        )
        launch(a_comp, idx_words, b, c, d, stream=torch.cuda.current_stream())
        torch.cuda.synchronize()

        ref = (a_dense_cpu.to(torch.int64) @ b_vals.to(torch.int64).T + c_vals.to(torch.int64)).to(torch.int32)
        torch.testing.assert_close(d.cpu(), ref, atol=0, rtol=0)
    else:
        a_comp, e_meta, b, c, d, a_dense = _make_fp_test_tensors(
            m,
            n,
            k,
            dt_a,
            dt_b,
            dt_acc,
            seed=719,
            force_upper_distinct=(k_atom == 128),
        )
        idx_words = pack_explicit_lane_selectors(e_meta.cpu(), k_atom).to("cuda")
        if k_atom == 128:
            assert bool(((idx_words.cpu() >> 32) != 0).all()), "Int64 selector upper 32 bits must be non-zero"

        launch = _compile_swmmac_explicit_selector(m, n, k, k_atom, elem_a, elem_b, elem_acc)
        launch(a_comp, idx_words, b, c, d, stream=torch.cuda.current_stream())
        torch.cuda.synchronize()

        ref = (a_dense.to(torch.float32) @ b.to(torch.float32).T + c.to(torch.float32)).to(d.dtype)
        torch.testing.assert_close(d, ref, atol=0, rtol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
