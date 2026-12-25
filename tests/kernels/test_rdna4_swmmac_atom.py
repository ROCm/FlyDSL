# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Device correctness tests for the RDNA4 (gfx120x) 2:4 sparse SWMMAC MMA atom.

Covers all 11 ``gfx120x.swmmac`` hardware instructions on wave32:
  * 16x16x32 floating-point (f16 -> f32/f16, bf16 -> f32/bf16, and all 4
    fp8/bf8 -> f32 combinations) across single-wave and multi-wave / multi-K
    tiles via ``fx.make_tiled_mma``, ``make_fragment_{A,E,B,C}``, and
    ``make_tiled_copy_{A,E,B,C}``.
  * 16x16x32 iu8 and 16x16x32 / 16x16x64 iu4 (-> i32): signed, unsigned, and
    mixed-sign tiled GEMM, saturating clamp, and explicit per-lane ``i32``
    selector words (including shifting an upper-16-bit half via ``idx >> 16``
    on ``K=32``).
"""

import numpy as np
import pytest

import flydsl  # noqa: F401 -- preload comgr before torch/HIP loads LLVM
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.runtime.device import get_rocm_arch
from tests.kernels.int4_pack import pack_int4

try:
    import torch
except ImportError:
    torch = None

pytestmark = [pytest.mark.l2_device, pytest.mark.rocm_lower]

if torch is None:
    pytest.skip("PyTorch not available. Skipping GPU tests.", allow_module_level=True)

WAVE_SIZE = 32
M = N = 16
_VALID_2TO4_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))

_FP_TORCH_DTYPE = {
    fx.Float16: torch.float16,
    fx.BFloat16: torch.bfloat16,
    fx.Float32: torch.float32,
    fx.Float8E4M3FN: torch.float8_e4m3fn,
    fx.Float8E5M2: torch.float8_e5m2,
}


@pytest.fixture(autouse=True)
def _require_rdna4_device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm not available. Skipping GPU tests.")
    arch = str(get_rocm_arch() or "")
    if not arch.startswith("gfx120"):
        pytest.skip(f"RDNA4 SWMMAC atom requires gfx120x, got {arch}")


def _expand_2to4_and_pack_meta(a_compressed_cpu: torch.Tensor, k: int, *, pair_choice: int | None = None):
    """Expand compressed (m, k//2) A into dense (m, k) and row-major (m, k//8) byte metadata."""
    m, k_comp = a_compressed_cpu.shape
    assert k_comp == k // 2
    num_groups = k // 4

    if pair_choice is not None:
        pair_choices = np.full((m, num_groups), pair_choice, dtype=np.int64)
    else:
        rng = np.random.default_rng(1201 + m * 31 + k * 7)
        pair_choices = rng.integers(0, len(_VALID_2TO4_PAIRS), size=(m, num_groups))
        flat_choices = pair_choices.reshape(-1)
        for pair_idx in range(min(len(_VALID_2TO4_PAIRS), flat_choices.size)):
            flat_choices[pair_idx] = pair_idx

    a_dense = torch.zeros((m, k), dtype=a_compressed_cpu.dtype)
    meta_bytes = np.zeros((m, k // 8), dtype=np.uint8)

    for row in range(m):
        for grp in range(num_groups):
            idx0, idx1 = _VALID_2TO4_PAIRS[int(pair_choices[row, grp])]
            a_dense[row, 4 * grp + idx0] = a_compressed_cpu[row, 2 * grp + 0]
            a_dense[row, 4 * grp + idx1] = a_compressed_cpu[row, 2 * grp + 1]
            nibble = np.uint8((idx0 & 0x3) | ((idx1 & 0x3) << 2))
            meta_bytes[row, grp // 2] |= nibble << np.uint8(4 * (grp % 2))

    return a_dense, torch.from_numpy(meta_bytes.view(np.int8)).contiguous()


def _expand_2to4_and_pack_lane_i32(a_compressed_cpu: torch.Tensor, k: int, *, pair_choice: int | None = None):
    """Expand compressed (16, k//2) A for contiguous 8/4-bit SWMMAC into per-lane i32 words."""
    a_dense, meta_bytes = _expand_2to4_and_pack_meta(a_compressed_cpu, k, pair_choice=pair_choice)
    bytes_per_half = k // 16
    raw = meta_bytes.numpy().view(np.uint8)
    lane_indices = np.zeros((WAVE_SIZE,), dtype=np.uint32)
    for row in range(M):
        for half in range(2):
            word = np.uint32(0)
            for b_i in range(bytes_per_half):
                word |= np.uint32(raw[row, half * bytes_per_half + b_i]) << np.uint32(8 * b_i)
            lane_indices[16 * half + row] = word
    return a_dense, torch.from_numpy(lane_indices.view(np.int32)).contiguous()


def _compile_tiled_swmmac_gemm(
    elem_cls_a,
    elem_cls_b,
    elem_cls_acc,
    k_atom: int = 32,
    *,
    sign_a: bool | None = None,
    sign_b: bool | None = None,
    clamp: bool = False,
    m_tile: int = 16,
    n_tile: int = 16,
    k_tile: int | None = None,
    waves_mn: tuple[int, int] = (1, 1),
):
    """Tiled sparse GEMM using TiledMma + make_fragment_{A,E,B,C} + make_tiled_copy_{A,E,B,C}."""
    k_tile = k_atom if k_tile is None else k_tile
    sa = fx.SparseElem(2, elem_cls_a)
    se = fx.SparseElem(8, fx.Int8)
    wm, wn = waves_mn
    block_threads = WAVE_SIZE * wm * wn
    # 16-bit RDNA4 SWMMAC interleaves 8-element K blocks across half-waves; 8/4-bit uses contiguous K/2 slices.
    contig_k_a = 8 if elem_cls_a.width == 16 else k_atom // 2
    contig_k_b = 8 if elem_cls_b.width == 16 else k_atom // 2
    copy_a_bits = (contig_k_a // 2) * elem_cls_a.width
    copy_e_bits = contig_k_a
    copy_b_bits = contig_k_b * elem_cls_b.width

    @flyc.kernel
    def swmmac_tiled_kernel(A_comp: fx.Tensor, E_meta: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        tid = fx.thread_idx.x

        a_ptr = fx.recast_iter(sa, fx.get_iter(fx.rocdl.make_buffer_tensor(A_comp, max_size=False)))
        e_ptr = fx.recast_iter(se, fx.get_iter(fx.rocdl.make_buffer_tensor(E_meta, max_size=False)))
        b_ptr = fx.recast_iter(elem_cls_b, fx.get_iter(fx.rocdl.make_buffer_tensor(B, max_size=False)))
        bA = fx.make_view(a_ptr, fx.make_layout((m_tile, k_tile), (k_tile, 1)))
        bE = fx.make_view(e_ptr, fx.make_layout((m_tile, k_tile), (k_tile, 1)))
        bB = fx.make_view(b_ptr, fx.make_layout((n_tile, k_tile), (k_tile, 1)))
        bC = fx.make_view(
            fx.get_iter(fx.rocdl.make_buffer_tensor(C, max_size=False)), fx.make_layout((m_tile, n_tile), (n_tile, 1))
        )

        mma_atom = fx.make_mma_atom(
            fx.rocdl.SWMMAC(
                M,
                N,
                k_atom,
                elem_cls_a,
                elem_cls_acc,
                elem_ty_b=elem_cls_b,
                sign_a=sign_a,
                sign_b=sign_b,
                clamp=clamp,
            )
        )
        tiled_mma = fx.make_tiled_mma(mma_atom, fx.make_layout((wm, wn, 1), (1, wm, 0)))
        thr_mma = tiled_mma.thr_slice(tid)

        frag_A = thr_mma.make_fragment_A(bA)
        frag_E = thr_mma.make_fragment_E(bE)
        frag_B = thr_mma.make_fragment_B(bB)
        frag_C = thr_mma.make_fragment_C(bC)

        copy_a = fx.make_copy_atom(fx.rocdl.BufferCopy(copy_a_bits), sa)
        copy_e = fx.make_copy_atom(fx.rocdl.BufferCopy(copy_e_bits), se)
        copy_b = fx.make_copy_atom(fx.rocdl.BufferCopy(copy_b_bits), elem_cls_b)
        copy_c = fx.make_copy_atom(fx.rocdl.BufferCopy(elem_cls_acc.width), elem_cls_acc)

        thr_copy_A = fx.make_tiled_copy_A(copy_a, tiled_mma).get_slice(tid)
        thr_copy_E = fx.make_tiled_copy_E(copy_e, tiled_mma).get_slice(tid)
        thr_copy_B = fx.make_tiled_copy_B(copy_b, tiled_mma).get_slice(tid)
        thr_copy_C = fx.make_tiled_copy_C(copy_c, tiled_mma).get_slice(tid)

        fx.copy(copy_a, thr_copy_A.partition_S(bA), thr_copy_A.retile(frag_A))
        fx.copy(copy_e, thr_copy_E.partition_S(bE), thr_copy_E.retile(frag_E))
        fx.copy(copy_b, thr_copy_B.partition_S(bB), thr_copy_B.retile(frag_B))
        fx.copy(copy_c, thr_copy_C.partition_S(bC), thr_copy_C.retile(frag_C))
        fx.gemm(tiled_mma, frag_C, [frag_A, frag_E], frag_B, frag_C)
        fx.copy(copy_c, thr_copy_C.retile(frag_C), thr_copy_C.partition_D(bC))

    @flyc.jit
    def launch(A_comp: fx.Tensor, E_meta: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        swmmac_tiled_kernel(A_comp, E_meta, B, C).launch(grid=(1, 1, 1), block=(block_threads, 1, 1), stream=stream)

    return launch


@pytest.mark.parametrize(
    "elem_cls_a, elem_cls_b, elem_cls_acc, m_tile, n_tile, k_tile, waves_mn",
    [
        (fx.BFloat16, fx.BFloat16, fx.Float32, 16, 16, 32, (1, 1)),
        (fx.BFloat16, fx.BFloat16, fx.BFloat16, 16, 16, 32, (1, 1)),
        (fx.Float16, fx.Float16, fx.Float32, 16, 16, 32, (1, 1)),
        (fx.Float16, fx.Float16, fx.Float16, 16, 16, 32, (1, 1)),
        (fx.Float8E4M3FN, fx.Float8E4M3FN, fx.Float32, 16, 16, 32, (1, 1)),
        (fx.Float8E4M3FN, fx.Float8E5M2, fx.Float32, 16, 16, 32, (1, 1)),
        (fx.Float8E5M2, fx.Float8E4M3FN, fx.Float32, 16, 16, 32, (1, 1)),
        (fx.Float8E5M2, fx.Float8E5M2, fx.Float32, 16, 16, 32, (1, 1)),
        (fx.Float16, fx.Float16, fx.Float32, 32, 32, 64, (2, 2)),
        (fx.Float8E4M3FN, fx.Float8E5M2, fx.Float32, 32, 32, 64, (2, 2)),
    ],
    ids=[
        "bf16_f32",
        "bf16_bf16",
        "f16_f32",
        "f16_f16",
        "fp8_fp8_f32",
        "fp8_bf8_f32",
        "bf8_fp8_f32",
        "bf8_bf8_f32",
        "f16_f32_multi",
        "fp8_bf8_f32_multi",
    ],
)
def test_rdna4_swmmac_fp_tiled_gemm(elem_cls_a, elem_cls_b, elem_cls_acc, m_tile, n_tile, k_tile, waves_mn):
    torch.manual_seed(1201 + k_tile)
    dt_a, dt_b, dt_acc = _FP_TORCH_DTYPE[elem_cls_a], _FP_TORCH_DTYPE[elem_cls_b], _FP_TORCH_DTYPE[elem_cls_acc]
    # Small integer/half-integer values keep partial sums + C_init exact across bf16, f16, and f32.
    a_comp_cpu = (torch.randn(m_tile, k_tile // 2) * 1.5).round().clamp(-2, 2).to(dt_a)
    b_cpu = (torch.randn(n_tile, k_tile) * 1.5).round().clamp(-2, 2).to(dt_b)
    c_scale = 1.0 if k_tile > 32 else 0.5
    c_init_cpu = (torch.randint(-8, 9, (m_tile, n_tile), dtype=torch.float32) * c_scale).to(dt_acc)
    a_dense_cpu, meta_cpu = _expand_2to4_and_pack_meta(a_comp_cpu, k_tile)

    stream = torch.cuda.current_stream()
    c = c_init_cpu.contiguous().to("cuda")
    launch = _compile_tiled_swmmac_gemm(
        elem_cls_a, elem_cls_b, elem_cls_acc, m_tile=m_tile, n_tile=n_tile, k_tile=k_tile, waves_mn=waves_mn
    )
    launch(
        a_comp_cpu.contiguous().to("cuda"),
        meta_cpu.contiguous().to("cuda"),
        b_cpu.contiguous().to("cuda"),
        c,
        stream=stream,
    )
    stream.synchronize()

    ref = (a_dense_cpu.float() @ b_cpu.float().T + c_init_cpu.float()).to(dt_acc)
    torch.testing.assert_close(c.cpu(), ref, atol=0, rtol=0)


@pytest.mark.parametrize(
    "elem_cls_a, elem_cls_b, dtype_a, low_a, high_a, dtype_b, low_b, high_b, sign_a, sign_b, k_atom, m_tile, n_tile, k_tile, waves_mn",
    [
        (fx.Int8, fx.Int8, torch.int8, -64, 64, torch.int8, -64, 64, None, None, 32, 16, 16, 32, (1, 1)),
        (fx.Int8, fx.Uint8, torch.int8, -64, 64, torch.uint8, 0, 128, True, False, 32, 16, 16, 32, (1, 1)),
        (fx.Uint4, fx.Uint4, torch.uint8, 0, 16, torch.uint8, 0, 16, None, None, 32, 16, 16, 32, (1, 1)),
        (fx.Int4, fx.Int4, torch.int8, -8, 8, torch.int8, -8, 8, True, True, 64, 16, 16, 64, (1, 1)),
        (fx.Uint4, fx.Int4, torch.uint8, 0, 16, torch.int8, -8, 8, None, None, 64, 16, 16, 64, (1, 1)),
        (fx.Int4, fx.Int4, torch.int8, -8, 8, torch.int8, -8, 8, True, True, 64, 32, 32, 128, (2, 2)),
    ],
    ids=[
        "iu8_k32_signed",
        "iu8_k32_mixed",
        "iu4_k32_unsigned",
        "iu4_k64_signed",
        "iu4_k64_mixed",
        "iu4_k64_multiwave_multik",
    ],
)
def test_rdna4_swmmac_integer_tiled_gemm(
    elem_cls_a,
    elem_cls_b,
    dtype_a,
    low_a,
    high_a,
    dtype_b,
    low_b,
    high_b,
    sign_a,
    sign_b,
    k_atom,
    m_tile,
    n_tile,
    k_tile,
    waves_mn,
):
    torch.manual_seed(3000 + k_atom + k_tile + int(low_a < 0) * 3 + int(low_b < 0))
    a_comp_logical = torch.randint(low_a, high_a, (m_tile, k_tile // 2), dtype=dtype_a)
    b_logical = torch.randint(low_b, high_b, (n_tile, k_tile), dtype=dtype_b)
    c_init_cpu = torch.randint(-100, 100, (m_tile, n_tile), dtype=torch.int32)
    a_dense_cpu, meta_cpu = _expand_2to4_and_pack_meta(a_comp_logical, k_tile)

    if elem_cls_a in (fx.Int4, fx.Uint4):
        a_dev = torch.from_numpy(pack_int4(a_comp_logical.numpy())).contiguous().to("cuda")
        b_dev = torch.from_numpy(pack_int4(b_logical.numpy())).contiguous().to("cuda")
    else:
        a_dev = a_comp_logical.contiguous().to("cuda")
        b_dev = b_logical.contiguous().to("cuda")

    stream = torch.cuda.current_stream()
    c_dev = c_init_cpu.contiguous().to("cuda")
    launch = _compile_tiled_swmmac_gemm(
        elem_cls_a,
        elem_cls_b,
        fx.Int32,
        k_atom,
        sign_a=sign_a,
        sign_b=sign_b,
        m_tile=m_tile,
        n_tile=n_tile,
        k_tile=k_tile,
        waves_mn=waves_mn,
    )
    launch(a_dev, meta_cpu.contiguous().to("cuda"), b_dev, c_dev, stream=stream)
    stream.synchronize()

    ref = (a_dense_cpu.to(torch.int64) @ b_logical.to(torch.int64).T + c_init_cpu.to(torch.int64)).to(torch.int32)
    torch.testing.assert_close(c_dev.cpu(), ref, atol=0, rtol=0)


def _compile_integer_swmmac(
    elem_cls_a,
    k: int,
    *,
    elem_cls_b=None,
    sign_a: bool | None = None,
    sign_b: bool | None = None,
    use_upper_half: bool = False,
):
    """Single-wave integer SWMMAC using explicit per-lane i32 sparse selector words."""
    elem_cls_b = elem_cls_a if elem_cls_b is None else elem_cls_b
    k_packed_a = k // 2
    k_per_lane_b = k // 2
    packed_a_words = k_packed_a // 8
    packed_b_words = k // 8

    @flyc.kernel
    def swmmac_int_kernel(A_comp: fx.Tensor, Idx: fx.Tensor, B: fx.Tensor, C_init: fx.Tensor, D: fx.Tensor):
        lane = fx.thread_idx.x
        lane16 = lane % 16
        g = lane // 16
        idx_view = fx.make_view(fx.get_iter(Idx), fx.make_layout((WAVE_SIZE,), (1,)))
        c2d = fx.make_view(fx.get_iter(C_init), fx.make_layout((M, N), (N, 1)))
        d2d = fx.make_view(fx.get_iter(D), fx.make_layout((M, N), (N, 1)))

        if fx.const_expr(elem_cls_a in (fx.Int4, fx.Uint4)):
            a2d = fx.make_view(fx.get_iter(A_comp), fx.make_layout((M, packed_a_words), (packed_a_words, 1)))
            b2d = fx.make_view(fx.get_iter(B), fx.make_layout((N, packed_b_words), (packed_b_words, 1)))
            a_words = 1 if k == 32 else 2
            b_words = 2 if k == 32 else 4
            a_vec = fx.Vector.from_elements(
                [a2d[lane16, a_words * g + w] for w in fx.range_constexpr(a_words)], fx.Int32
            ).bitcast(elem_cls_a)
            b_vec = fx.Vector.from_elements(
                [b2d[lane16, b_words * g + w] for w in fx.range_constexpr(b_words)], fx.Int32
            ).bitcast(elem_cls_b)
        else:
            a2d = fx.make_view(fx.get_iter(A_comp), fx.make_layout((M, k_packed_a), (k_packed_a, 1)))
            b2d = fx.make_view(fx.get_iter(B), fx.make_layout((N, k), (k, 1)))
            a_vec = fx.Vector.from_elements(
                [a2d[lane16, 8 * g + kk].to(elem_cls_a) for kk in fx.range_constexpr(8)], elem_cls_a
            )
            b_vec = fx.Vector.from_elements(
                [b2d[lane16, 16 * g + kk].to(elem_cls_b) for kk in fx.range_constexpr(16)], elem_cls_b
            )

        acc = fx.Vector.from_elements([c2d[8 * g + v, lane16] for v in fx.range_constexpr(8)], fx.Int32)
        # On K=32, shifting (idx >> 16) places the upper 16-bit selector half into bits [15:0].
        idx_val = (fx.Uint32(idx_view[lane]) >> 16).to(fx.Int32) if fx.const_expr(use_upper_half) else idx_view[lane]
        mma_atom = fx.make_mma_atom(
            fx.rocdl.SWMMAC(M, N, k, elem_cls_a, fx.Int32, elem_ty_b=elem_cls_b, sign_a=sign_a, sign_b=sign_b)
        )
        sw_a = fx.make_rmem_tensor(k_packed_a, fx.SparseElem(2, elem_cls_a))
        sw_ix = fx.make_rmem_tensor(1, fx.Int32)
        sw_b = fx.make_rmem_tensor(k_per_lane_b, elem_cls_b)
        sw_c = fx.make_rmem_tensor(8, fx.Int32)

        sw_a.store(a_vec)
        sw_ix.store(fx.Vector.from_elements([idx_val], fx.Int32))
        sw_b.store(b_vec)
        sw_c.store(acc)
        fx.gemm(mma_atom, sw_c, [sw_a, sw_ix], [sw_b], sw_c)

        result = fx.Vector(sw_c.load())
        for v in fx.range_constexpr(8):
            d2d[8 * g + v, lane16] = result[v]

    @flyc.jit
    def launch(
        A_comp: fx.Tensor,
        Idx: fx.Tensor,
        B: fx.Tensor,
        C_init: fx.Tensor,
        D: fx.Tensor,
        stream: fx.Stream = fx.Stream(None),
    ):
        swmmac_int_kernel(A_comp, Idx, B, C_init, D).launch(grid=(1, 1, 1), block=(WAVE_SIZE, 1, 1), stream=stream)

    return launch


@pytest.mark.parametrize(
    "elem_cls_a, elem_cls_b, dtype_a, low_a, high_a, dtype_b, low_b, high_b, k, use_upper_half",
    [
        pytest.param(fx.Int8, fx.Uint8, torch.int8, -128, 128, torch.uint8, 0, 256, 32, True),
        pytest.param(fx.Uint4, fx.Int4, torch.uint8, 0, 16, torch.int8, -8, 8, 64, False),
    ],
    ids=["iu8-k32-upper16", "iu4-k64-explicit"],
)
def test_rdna4_swmmac_integer_explicit_selector_atom(
    elem_cls_a, elem_cls_b, dtype_a, low_a, high_a, dtype_b, low_b, high_b, k, use_upper_half
):
    torch.manual_seed(2026 + k + int(use_upper_half))
    a_comp_logical = torch.randint(low_a, high_a, (M, k // 2), dtype=dtype_a)
    b_logical = torch.randint(low_b, high_b, (N, k), dtype=dtype_b)
    a_comp_logical[0].fill_(low_a)
    a_comp_logical[1].fill_(high_a - 1)
    b_logical[0].fill_(high_b - 1)
    b_logical[1].fill_(low_b)

    a_dense_logical, sparse_idx_cpu = _expand_2to4_and_pack_lane_i32(a_comp_logical, k)
    if use_upper_half:
        u = sparse_idx_cpu.numpy().view(np.uint32) & np.uint32(0xFFFF)
        sparse_idx_cpu = torch.from_numpy(((u << 16) | (u ^ 0x5555)).astype(np.uint32).view(np.int32))

    if elem_cls_a in (fx.Int4, fx.Uint4):
        a_dev = torch.from_numpy(pack_int4(a_comp_logical.numpy())).contiguous().to("cuda")
        b_dev = torch.from_numpy(pack_int4(b_logical.numpy())).contiguous().to("cuda")
    else:
        a_dev = a_comp_logical.contiguous().to("cuda")
        b_dev = b_logical.contiguous().to("cuda")

    stream = torch.cuda.current_stream()
    c_init = torch.randint(-100, 100, (M, N), dtype=torch.int32, device="cuda")
    d = torch.full((M, N), -1, dtype=torch.int32, device="cuda")

    launch = _compile_integer_swmmac(elem_cls_a, k, elem_cls_b=elem_cls_b, use_upper_half=use_upper_half)
    launch(a_dev, sparse_idx_cpu.to("cuda"), b_dev, c_init, d, stream=stream)
    stream.synchronize()

    ref = a_dense_logical.to(torch.int64) @ b_logical.to(torch.int64).T + c_init.cpu().to(torch.int64)
    torch.testing.assert_close(d.cpu(), ref.to(torch.int32), atol=0, rtol=0)


@pytest.mark.parametrize(
    "elem_cls, k",
    [(fx.Int8, 32), (fx.Int4, 64)],
    ids=["iu8_k32_clamp", "iu4_k64_clamp"],
)
def test_rdna4_swmmac_integer_clamp_saturation(elem_cls, k: int):
    """Signed integer SWMMAC with clamp=True saturates both INT32_MAX and INT32_MIN while preserving in-range outputs."""
    torch.manual_seed(77 + k)
    i32_min = -(1 << 31)
    i32_max = (1 << 31) - 1
    pos_max = 7 if elem_cls is fx.Int4 else 127
    neg_min = -8 if elem_cls is fx.Int4 else -128
    rand_bound = 4 if elem_cls is fx.Int4 else 32

    a_comp_logical = torch.randint(-rand_bound, rand_bound, (M, k // 2), dtype=torch.int8)
    b_logical = torch.randint(-rand_bound, rand_bound, (N, k), dtype=torch.int8)
    a_comp_logical[0].fill_(pos_max)
    a_comp_logical[1].fill_(neg_min)
    a_comp_logical[8].fill_(pos_max)
    a_comp_logical[9].fill_(neg_min)
    b_logical[0].fill_(pos_max)
    b_logical[1].fill_(pos_max)

    a_dense_logical, meta_cpu = _expand_2to4_and_pack_meta(a_comp_logical, k)

    c_init_cpu = torch.randint(-500, 501, (M, N), dtype=torch.int32)
    c_init_cpu[0, 0] = i32_max - 100
    c_init_cpu[1, 0] = i32_min + 100
    c_init_cpu[8, 1] = i32_max - 50
    c_init_cpu[9, 1] = i32_min + 50

    if elem_cls is fx.Int4:
        a_dev = torch.from_numpy(pack_int4(a_comp_logical.numpy())).contiguous().to("cuda")
        b_dev = torch.from_numpy(pack_int4(b_logical.numpy())).contiguous().to("cuda")
    else:
        a_dev = a_comp_logical.contiguous().to("cuda")
        b_dev = b_logical.contiguous().to("cuda")

    stream = torch.cuda.current_stream()
    c_dev = c_init_cpu.contiguous().to("cuda")
    launch = _compile_tiled_swmmac_gemm(elem_cls, elem_cls, fx.Int32, k, clamp=True)
    launch(a_dev, meta_cpu.contiguous().to("cuda"), b_dev, c_dev, stream=stream)
    stream.synchronize()

    ref_i64 = a_dense_logical.to(torch.int64) @ b_logical.to(torch.int64).T + c_init_cpu.to(torch.int64)
    assert bool((ref_i64 > i32_max).any()), "positive overflow case must exceed INT32_MAX"
    assert bool((ref_i64 < i32_min).any()), "negative overflow case must fall below INT32_MIN"
    assert bool(((ref_i64 >= i32_min) & (ref_i64 <= i32_max)).any()), "must also include non-saturated outputs"
    ref = ref_i64.clamp(i32_min, i32_max).to(torch.int32)
    torch.testing.assert_close(c_dev.cpu(), ref, atol=0, rtol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
