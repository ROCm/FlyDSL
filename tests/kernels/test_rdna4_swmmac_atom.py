# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Device correctness tests for the RDNA4 (gfx120x) 2:4 sparse SWMMAC MMA atom.

Covers all 11 ``gfx120x.swmmac`` hardware instructions on wave32:
  * 16x16x32 floating-point: f16 -> f32/f16, bf16 -> f32/bf16, and
    fp8_fp8 / fp8_bf8 / bf8_fp8 / bf8_bf8 -> f32 via ``fx.make_tiled_mma``,
    logical ``fx.SparseElem(2, elem)`` ``make_fragment_A`` / ``make_tiled_copy_A``,
    ``fx.SparseElem(8, fx.Int8)`` ``make_fragment_E`` / ``make_tiled_copy_E``,
    non-zero initial accumulator ``C``, and variadic ``fx.gemm``.
  * Multi-wave / multi-K-tile tiled sparse GEMM across 16-bit interleaved and
    8/4-bit contiguous half-wave layouts and 16-bit / 32-bit accumulators.
  * 16x16x32 iu8 and 16x16x32 / 16x16x64 iu4 (-> i32): signed, unsigned, mixed-sign,
    saturating clamp, CuTe ``make_fragment_A`` + ``make_fragment_E`` + ``BufferCopy``,
    and explicit per-lane ``i32`` selector words via ``fx.gemm``.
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


@pytest.fixture(autouse=True)
def _require_rdna4_device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm not available. Skipping GPU tests.")
    arch = str(get_rocm_arch() or "")
    if not arch.startswith("gfx120"):
        pytest.skip(f"RDNA4 SWMMAC atom requires gfx120x, got {arch}")


def _expand_2to4_and_pack_meta(a_compressed_cpu: torch.Tensor, k: int):
    """Expand compressed (m, k//2) A into dense (m, k) and row-major (m, k//8) byte metadata."""
    m, k_comp = a_compressed_cpu.shape
    assert k_comp == k // 2
    num_groups = k // 4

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

    meta_tensor = torch.from_numpy(meta_bytes.view(np.int8)).contiguous()
    return a_dense, meta_tensor


def _expand_2to4_and_pack_lane_i32(a_compressed_cpu: torch.Tensor, k: int):
    """Expand compressed (16, k//2) A for contiguous 8/4-bit SWMMAC into per-lane i32 words."""
    a_dense, meta_bytes = _expand_2to4_and_pack_meta(a_compressed_cpu, k)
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


def _compile_fp_swmmac_gemm(elem_cls_a, elem_cls_b, elem_cls_acc, m_tile=16, n_tile=16, k_tile=32, waves_mn=(1, 1)):
    """Tiled sparse GEMM using CuTe logical SparseElem A + SparseElem(8, Int8) E + make_tiled_copy_E."""
    sa = fx.SparseElem(2, elem_cls_a)
    se = fx.SparseElem(8, fx.Int8)
    wm, wn = waves_mn
    block_threads = WAVE_SIZE * wm * wn
    # 16-bit RDNA4 SWMMAC interleaves 8-element K blocks across half-waves (4 physical f16 = 64b, 8b meta);
    # 8-bit RDNA4 SWMMAC uses contiguous 16-element half-waves (8 physical fp8 = 64b, 16b meta).
    copy_a_bits = 64
    copy_e_bits = 8 if elem_cls_a.width == 16 else 16

    @flyc.kernel
    def swmmac_fp_kernel(A_comp: fx.Tensor, E_meta: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        tid = fx.thread_idx.x

        a_ptr = fx.recast_iter(sa, fx.get_iter(fx.rocdl.make_buffer_tensor(A_comp, max_size=False)))
        e_ptr = fx.recast_iter(se, fx.get_iter(fx.rocdl.make_buffer_tensor(E_meta, max_size=False)))
        bA = fx.make_view(a_ptr, fx.make_layout((m_tile, k_tile), (k_tile, 1)))
        bE = fx.make_view(e_ptr, fx.make_layout((m_tile, k_tile), (k_tile, 1)))
        bB = fx.make_view(
            fx.get_iter(fx.rocdl.make_buffer_tensor(B, max_size=False)), fx.make_layout((n_tile, k_tile), (k_tile, 1))
        )
        bC = fx.make_view(
            fx.get_iter(fx.rocdl.make_buffer_tensor(C, max_size=False)), fx.make_layout((m_tile, n_tile), (n_tile, 1))
        )

        mma_atom = fx.make_mma_atom(fx.rocdl.SWMMAC(M, N, 32, elem_cls_a, elem_cls_acc, elem_ty_b=elem_cls_b))
        tiled_mma = fx.make_tiled_mma(mma_atom, fx.make_layout((wm, wn, 1), (1, wm, 0)))
        thr_mma = tiled_mma.thr_slice(tid)

        frag_A = thr_mma.make_fragment_A(bA)
        frag_E = thr_mma.make_fragment_E(bE)
        frag_B = thr_mma.make_fragment_B(bB)
        frag_C = thr_mma.make_fragment_C(bC)

        copy_a = fx.make_copy_atom(fx.rocdl.BufferCopy(copy_a_bits), sa)
        copy_e = fx.make_copy_atom(fx.rocdl.BufferCopy(copy_e_bits), se)
        copy_b = fx.make_copy_atom(fx.rocdl.BufferCopy(128), elem_cls_b)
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
        swmmac_fp_kernel(A_comp, E_meta, B, C).launch(grid=(1, 1, 1), block=(block_threads, 1, 1), stream=stream)

    return launch


@pytest.mark.parametrize(
    "elem_cls_a, elem_cls_b, elem_cls_acc, torch_dtype_a, torch_dtype_b, torch_dtype_acc",
    [
        (fx.BFloat16, fx.BFloat16, fx.Float32, torch.bfloat16, torch.bfloat16, torch.float32),
        (fx.BFloat16, fx.BFloat16, fx.BFloat16, torch.bfloat16, torch.bfloat16, torch.bfloat16),
        (fx.Float16, fx.Float16, fx.Float32, torch.float16, torch.float16, torch.float32),
        (fx.Float16, fx.Float16, fx.Float16, torch.float16, torch.float16, torch.float16),
        (fx.Float8E4M3FN, fx.Float8E4M3FN, fx.Float32, torch.float8_e4m3fn, torch.float8_e4m3fn, torch.float32),
        (fx.Float8E4M3FN, fx.Float8E5M2, fx.Float32, torch.float8_e4m3fn, torch.float8_e5m2, torch.float32),
        (fx.Float8E5M2, fx.Float8E4M3FN, fx.Float32, torch.float8_e5m2, torch.float8_e4m3fn, torch.float32),
        (fx.Float8E5M2, fx.Float8E5M2, fx.Float32, torch.float8_e5m2, torch.float8_e5m2, torch.float32),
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
    ],
)
def test_rdna4_swmmac_fp_atom(elem_cls_a, elem_cls_b, elem_cls_acc, torch_dtype_a, torch_dtype_b, torch_dtype_acc):
    torch.manual_seed(1201)
    k = 32
    # Keep magnitudes small so 16-term partial sums + C_init stay exact in bf16/f16/f32.
    a_comp_cpu = (torch.randn(M, k // 2) * 1.5).round().clamp(-2, 2).to(torch_dtype_a)
    b_cpu = (torch.randn(N, k) * 1.5).round().clamp(-2, 2).to(torch_dtype_b)
    c_init_cpu = (torch.randint(-8, 9, (M, N), dtype=torch.float32) * 0.5).to(torch_dtype_acc)
    a_dense_cpu, meta_cpu = _expand_2to4_and_pack_meta(a_comp_cpu, k)

    stream = torch.cuda.current_stream()
    a_comp = a_comp_cpu.contiguous().to("cuda")
    meta = meta_cpu.contiguous().to("cuda")
    b = b_cpu.contiguous().to("cuda")
    c = c_init_cpu.contiguous().to("cuda")

    launch = _compile_fp_swmmac_gemm(elem_cls_a, elem_cls_b, elem_cls_acc)
    launch(a_comp, meta, b, c, stream=stream)
    stream.synchronize()

    ref = (a_dense_cpu.float() @ b_cpu.float().T + c_init_cpu.float()).to(torch_dtype_acc)
    torch.testing.assert_close(c.cpu(), ref, atol=0, rtol=0)


@pytest.mark.parametrize(
    "elem_cls_a, elem_cls_b, elem_cls_acc, torch_dtype_a, torch_dtype_b, torch_dtype_acc",
    [
        (fx.Float16, fx.Float16, fx.Float32, torch.float16, torch.float16, torch.float32),
        (fx.Float16, fx.Float16, fx.Float16, torch.float16, torch.float16, torch.float16),
        (fx.BFloat16, fx.BFloat16, fx.BFloat16, torch.bfloat16, torch.bfloat16, torch.bfloat16),
        (fx.Float8E4M3FN, fx.Float8E5M2, fx.Float32, torch.float8_e4m3fn, torch.float8_e5m2, torch.float32),
    ],
    ids=["f16_f32_multi", "f16_f16_multi", "bf16_bf16_multi", "fp8_bf8_f32_multi"],
)
def test_rdna4_swmmac_multiwave_multik_fp_gemm(
    elem_cls_a, elem_cls_b, elem_cls_acc, torch_dtype_a, torch_dtype_b, torch_dtype_acc
):
    """2x2 waves (32x32 output) across 2 K-tiles (K=64) via make_fragment_{A,E,B,C} + make_tiled_copy_{A,E,B,C}."""
    torch.manual_seed(1377)
    m_tile, n_tile, k_tile = 32, 32, 64
    # Integer inputs in [-2, 2] and integer C_init in [-16, 16] keep intermediate K-tile sums in [-144, 144],
    # which are exact in bf16 (up to +-256), f16 (up to +-2048), and f32.
    a_comp_cpu = (torch.randn(m_tile, k_tile // 2) * 1.5).round().clamp(-2, 2).to(torch_dtype_a)
    b_cpu = (torch.randn(n_tile, k_tile) * 1.5).round().clamp(-2, 2).to(torch_dtype_b)
    c_init_cpu = torch.randint(-16, 17, (m_tile, n_tile), dtype=torch.float32).to(torch_dtype_acc)
    a_dense_cpu, meta_cpu = _expand_2to4_and_pack_meta(a_comp_cpu, k_tile)

    stream = torch.cuda.current_stream()
    a_comp = a_comp_cpu.contiguous().to("cuda")
    meta = meta_cpu.contiguous().to("cuda")
    b = b_cpu.contiguous().to("cuda")
    c = c_init_cpu.contiguous().to("cuda")

    launch = _compile_fp_swmmac_gemm(
        elem_cls_a, elem_cls_b, elem_cls_acc, m_tile=m_tile, n_tile=n_tile, k_tile=k_tile, waves_mn=(2, 2)
    )
    launch(a_comp, meta, b, c, stream=stream)
    stream.synchronize()

    ref = (a_dense_cpu.float() @ b_cpu.float().T + c_init_cpu.float()).to(torch_dtype_acc)
    torch.testing.assert_close(c.cpu(), ref, atol=0, rtol=0)


def _compile_integer_swmmac(
    elem_cls_a,
    k: int,
    *,
    elem_cls_b=None,
    sign_a: bool | None = None,
    sign_b: bool | None = None,
    clamp: bool = False,
):
    """Single-wave integer SWMMAC using explicit per-lane i32 sparse selector words."""
    elem_cls_b = elem_cls_a if elem_cls_b is None else elem_cls_b
    k_comp = k // 2
    packed_a_words = k_comp // 8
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
            if fx.const_expr(k == 32):
                a_vec = fx.Vector.from_elements([a2d[lane16, g]], fx.Int32).bitcast(elem_cls_a)
                b_vec = fx.Vector.from_elements(
                    [b2d[lane16, 2 * g + w] for w in fx.range_constexpr(2)], fx.Int32
                ).bitcast(elem_cls_b)
            else:
                a_vec = fx.Vector.from_elements(
                    [a2d[lane16, 2 * g + w] for w in fx.range_constexpr(2)], fx.Int32
                ).bitcast(elem_cls_a)
                b_vec = fx.Vector.from_elements(
                    [b2d[lane16, 4 * g + w] for w in fx.range_constexpr(4)], fx.Int32
                ).bitcast(elem_cls_b)
        else:
            a2d = fx.make_view(fx.get_iter(A_comp), fx.make_layout((M, k_comp), (k_comp, 1)))
            b2d = fx.make_view(fx.get_iter(B), fx.make_layout((N, k), (k, 1)))
            a_vec = fx.Vector.from_elements(
                [a2d[lane16, 8 * g + kk].to(elem_cls_a) for kk in fx.range_constexpr(8)], elem_cls_a
            )
            b_vec = fx.Vector.from_elements(
                [b2d[lane16, 16 * g + kk].to(elem_cls_b) for kk in fx.range_constexpr(16)], elem_cls_b
            )

        acc = fx.Vector.from_elements([c2d[8 * g + v, lane16] for v in fx.range_constexpr(8)], fx.Int32)
        idx_val = idx_view[lane]
        mma_atom = fx.make_mma_atom(
            fx.rocdl.SWMMAC(
                M, N, k, elem_cls_a, fx.Int32, elem_ty_b=elem_cls_b, sign_a=sign_a, sign_b=sign_b, clamp=clamp
            )
        )
        sw_a = fx.make_rmem_tensor(k_comp, fx.SparseElem(2, elem_cls_a))
        sw_ix = fx.make_rmem_tensor(1, fx.Int32)
        sw_b = fx.make_rmem_tensor(k_comp, elem_cls_b)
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
    "elem_cls_a, elem_cls_b, dtype_a, low_a, high_a, dtype_b, low_b, high_b, sign_a, sign_b, k",
    [
        pytest.param(fx.Int8, fx.Int8, torch.int8, -128, 128, torch.int8, -128, 128, None, None, 32),
        pytest.param(fx.Uint8, fx.Uint8, torch.uint8, 0, 256, torch.uint8, 0, 256, None, None, 32),
        pytest.param(fx.Int8, fx.Uint8, torch.int8, -128, 128, torch.uint8, 0, 256, True, False, 32),
        pytest.param(fx.Int4, fx.Int4, torch.int8, -8, 8, torch.int8, -8, 8, None, None, 32),
        pytest.param(fx.Uint4, fx.Uint4, torch.uint8, 0, 16, torch.uint8, 0, 16, None, None, 32),
        pytest.param(fx.Int4, fx.Uint4, torch.int8, -8, 8, torch.uint8, 0, 16, True, False, 32),
        pytest.param(fx.Int4, fx.Int4, torch.int8, -8, 8, torch.int8, -8, 8, True, True, 64),
        pytest.param(fx.Uint4, fx.Uint4, torch.uint8, 0, 16, torch.uint8, 0, 16, False, False, 64),
        pytest.param(fx.Uint4, fx.Int4, torch.uint8, 0, 16, torch.int8, -8, 8, None, None, 64),
    ],
    ids=[
        "iu8-signed-k32",
        "iu8-unsigned-k32",
        "iu8-mixed-sign-k32",
        "iu4-signed-k32",
        "iu4-unsigned-k32",
        "iu4-mixed-sign-k32",
        "iu4-signed-k64",
        "iu4-unsigned-k64",
        "iu4-mixed-sign-k64",
    ],
)
def test_rdna4_swmmac_integer_atom(
    elem_cls_a, elem_cls_b, dtype_a, low_a, high_a, dtype_b, low_b, high_b, sign_a, sign_b, k
):
    torch.manual_seed(2026 + k)
    a_comp_logical = torch.randint(low_a, high_a, (M, k // 2), dtype=dtype_a)
    b_logical = torch.randint(low_b, high_b, (N, k), dtype=dtype_b)
    a_comp_logical[0].fill_(low_a)
    a_comp_logical[1].fill_(high_a - 1)
    b_logical[0].fill_(high_b - 1)
    b_logical[1].fill_(low_b)

    a_dense_logical, sparse_idx_cpu = _expand_2to4_and_pack_lane_i32(a_comp_logical, k)
    stream = torch.cuda.current_stream()
    if elem_cls_a in (fx.Int4, fx.Uint4):
        a_dev = torch.from_numpy(pack_int4(a_comp_logical.numpy())).contiguous().to("cuda")
        b_dev = torch.from_numpy(pack_int4(b_logical.numpy())).contiguous().to("cuda")
    else:
        a_dev = (
            a_comp_logical.view(torch.int8).contiguous().to("cuda")
            if elem_cls_a is fx.Int8
            else a_comp_logical.contiguous().to("cuda")
        )
        b_dev = (
            b_logical.view(torch.int8).contiguous().to("cuda")
            if elem_cls_b is fx.Int8
            else b_logical.contiguous().to("cuda")
        )

    sparse_idx = sparse_idx_cpu.to("cuda")
    c_init = torch.randint(-100, 100, (M, N), dtype=torch.int32, device="cuda")
    d = torch.full((M, N), -1, dtype=torch.int32, device="cuda")

    launch = _compile_integer_swmmac(elem_cls_a, k, elem_cls_b=elem_cls_b, sign_a=sign_a, sign_b=sign_b)
    launch(a_dev, sparse_idx, b_dev, c_init, d, stream=stream)
    stream.synchronize()

    ref = a_dense_logical.to(torch.int64) @ b_logical.to(torch.int64).T + c_init.cpu().to(torch.int64)
    torch.testing.assert_close(d.cpu(), ref.to(torch.int32), atol=0, rtol=0)


def _compile_nvfp4_pair_select_swmmac(sign_a: bool):
    """16x16x64 iu4 via make_rmem_tensor + fx.gemm with constant i32 selector 0x44444444."""
    k = 64
    elem_cls_a = fx.Int4 if sign_a else fx.Uint4

    @flyc.kernel
    def swmmac_nvfp4_rmem_kernel(A_comp: fx.Tensor, B: fx.Tensor, D: fx.Tensor):
        lane = fx.thread_idx.x
        lane16 = lane % 16
        g = lane // 16
        a2d = fx.make_view(fx.get_iter(A_comp), fx.make_layout((M, 4), (4, 1)))
        b2d = fx.make_view(fx.get_iter(B), fx.make_layout((N, 8), (8, 1)))
        d2d = fx.make_view(fx.get_iter(D), fx.make_layout((M, N), (N, 1)))

        atom = fx.make_mma_atom(fx.rocdl.SWMMAC(M, N, k, elem_cls_a, fx.Int32, elem_ty_b=fx.Int4, clamp=False))
        sw_a = fx.make_rmem_tensor(32, fx.SparseElem(2, elem_cls_a))
        sw_ix = fx.make_rmem_tensor(1, fx.Int32)
        sw_b = fx.make_rmem_tensor(32, fx.Int4)
        sw_c = fx.make_rmem_tensor(8, fx.Int32)

        sw_a.store(
            fx.Vector.from_elements([a2d[lane16, 2 * g + w] for w in fx.range_constexpr(2)], fx.Int32).bitcast(
                elem_cls_a
            )
        )
        sw_ix.store(fx.Vector.from_elements([fx.Int32(0x44444444)], fx.Int32))
        sw_b.store(
            fx.Vector.from_elements([b2d[lane16, 4 * g + w] for w in fx.range_constexpr(4)], fx.Int32).bitcast(fx.Int4)
        )
        sw_c.store(fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32))
        fx.gemm(atom, sw_c, [sw_a, sw_ix], [sw_b], sw_c)

        res = fx.Vector(sw_c.load())
        for v in fx.range_constexpr(8):
            d2d[8 * g + v, lane16] = res[v]

    @flyc.jit
    def launch(A_comp: fx.Tensor, B: fx.Tensor, D: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        swmmac_nvfp4_rmem_kernel(A_comp, B, D).launch(grid=(1, 1, 1), block=(WAVE_SIZE, 1, 1), stream=stream)

    return launch


@pytest.mark.parametrize("sign_a", [True, False], ids=["i4_x_i4", "u4_x_i4"])
def test_rdna4_swmmac_iu4_k64_rmem_gemm_nvfp4_pair_select(sign_a: bool):
    """Test 16x16x64 iu4 via make_rmem_tensor + fx.gemm with explicit i32 selector 0x44444444."""
    k = 64
    torch.manual_seed(1377 + int(sign_a))
    act_16 = (
        torch.randint(-8, 8, (M, 16), dtype=torch.int8) if sign_a else torch.randint(0, 16, (M, 16), dtype=torch.uint8)
    )
    a_comp = act_16.repeat_interleave(2, dim=1)  # (M, 32)

    pq_pairs = ((0, 0), (1, 0), (1, 1), (2, 1), (2, 2), (3, 3), (4, 4), (6, 6))
    codes = torch.randint(-7, 8, (N, 16), dtype=torch.int64)
    b_dense = torch.zeros((N, k), dtype=torch.int8)
    w_doubled = torch.zeros((N, 16), dtype=torch.int64)
    for r in range(N):
        for d_idx in range(16):
            c_val = int(codes[r, d_idx].item())
            p_abs, q_abs = pq_pairs[abs(c_val)]
            sgn = -1 if c_val < 0 else 1
            p_val, q_val = sgn * p_abs, sgn * q_abs
            b_dense[r, 4 * d_idx + 0] = p_val
            b_dense[r, 4 * d_idx + 1] = q_val
            w_doubled[r, d_idx] = p_val + q_val

    stream = torch.cuda.current_stream()
    a_dev = torch.from_numpy(pack_int4(a_comp.numpy())).contiguous().to("cuda")
    b_dev = torch.from_numpy(pack_int4(b_dense.numpy())).contiguous().to("cuda")
    out = torch.full((M, N), -1, dtype=torch.int32, device="cuda")

    launch = _compile_nvfp4_pair_select_swmmac(sign_a)
    launch(a_dev, b_dev, out, stream=stream)
    stream.synchronize()

    ref = (act_16.to(torch.int64) @ w_doubled.T).to(torch.int32)
    torch.testing.assert_close(out.cpu(), ref, atol=0, rtol=0)


@pytest.mark.parametrize(
    "elem_cls, k",
    [
        (fx.Int8, 32),
        (fx.Int4, 32),
        (fx.Int4, 64),
    ],
    ids=["iu8_k32_clamp", "iu4_k32_clamp", "iu4_k64_clamp"],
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
    # Exercise both half-waves (rows 0..7 and 8..15) on positive and negative overflow.
    a_comp_logical[0].fill_(pos_max)
    a_comp_logical[1].fill_(neg_min)
    a_comp_logical[8].fill_(pos_max)
    a_comp_logical[9].fill_(neg_min)
    b_logical[0].fill_(pos_max)
    b_logical[1].fill_(pos_max)

    a_dense_logical, sparse_idx_cpu = _expand_2to4_and_pack_lane_i32(a_comp_logical, k)

    c_init_cpu = torch.randint(-500, 501, (M, N), dtype=torch.int32)
    c_init_cpu[0, 0] = i32_max - 100
    c_init_cpu[1, 0] = i32_min + 100
    c_init_cpu[8, 1] = i32_max - 50
    c_init_cpu[9, 1] = i32_min + 50

    stream = torch.cuda.current_stream()
    if elem_cls is fx.Int4:
        a_dev = torch.from_numpy(pack_int4(a_comp_logical.numpy())).contiguous().to("cuda")
        b_dev = torch.from_numpy(pack_int4(b_logical.numpy())).contiguous().to("cuda")
    else:
        a_dev = a_comp_logical.contiguous().to("cuda")
        b_dev = b_logical.contiguous().to("cuda")

    sparse_idx = sparse_idx_cpu.to("cuda")
    c_init = c_init_cpu.contiguous().to("cuda")
    d = torch.zeros((M, N), dtype=torch.int32, device="cuda")

    launch = _compile_integer_swmmac(elem_cls, k, clamp=True)
    launch(a_dev, sparse_idx, b_dev, c_init, d, stream=stream)
    stream.synchronize()

    ref_i64 = a_dense_logical.to(torch.int64) @ b_logical.to(torch.int64).T + c_init_cpu.to(torch.int64)
    assert bool((ref_i64 > i32_max).any()), "positive overflow case must exceed INT32_MAX"
    assert bool((ref_i64 < i32_min).any()), "negative overflow case must fall below INT32_MIN"
    assert bool(((ref_i64 >= i32_min) & (ref_i64 <= i32_max)).any()), "must also include non-saturated outputs"
    ref = ref_i64.clamp(i32_min, i32_max).to(torch.int32)
    torch.testing.assert_close(d.cpu(), ref, atol=0, rtol=0)


def _compile_int_tiled_swmmac_gemm(
    elem_cls_a,
    elem_cls_b,
    k_atom: int,
    *,
    sign_a: bool | None = None,
    sign_b: bool | None = None,
    m_tile: int = 16,
    n_tile: int = 16,
    k_tile: int | None = None,
    waves_mn: tuple[int, int] = (1, 1),
):
    """Tiled integer SWMMAC GEMM using TiledMma + make_fragment_{A,E,B,C} + make_tiled_copy_{A,E,B,C}."""
    k_tile = k_atom if k_tile is None else k_tile
    sa = fx.SparseElem(2, elem_cls_a)
    se = fx.SparseElem(8, fx.Int8)
    wm, wn = waves_mn
    block_threads = WAVE_SIZE * wm * wn
    # Per-lane physical widths for contiguous half-wave integer SWMMAC:
    #   A: (k_atom / 4) physical elems -> 64b for iu8 K=32 and iu4 K=64, 32b for iu4 K=32
    #   E: (k_atom / 2) selector bits  -> 16b for K=32, 32b for K=64
    #   B: (k_atom / 2) physical elems -> 128b for iu8 K=32 and iu4 K=64, 64b for iu4 K=32
    copy_a_bits = (k_atom // 4) * elem_cls_a.width
    copy_e_bits = k_atom // 2
    copy_b_bits = (k_atom // 2) * elem_cls_b.width

    @flyc.kernel
    def swmmac_int_tiled_kernel(A_comp: fx.Tensor, E_meta: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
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
            fx.rocdl.SWMMAC(M, N, k_atom, elem_cls_a, elem_ty_b=elem_cls_b, sign_a=sign_a, sign_b=sign_b)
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
        copy_c = fx.make_copy_atom(fx.rocdl.BufferCopy(32), fx.Int32)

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
        swmmac_int_tiled_kernel(A_comp, E_meta, B, C).launch(grid=(1, 1, 1), block=(block_threads, 1, 1), stream=stream)

    return launch


@pytest.mark.parametrize(
    "elem_cls_a, elem_cls_b, dtype_a, low_a, high_a, dtype_b, low_b, high_b, sign_a, sign_b, k_atom, m_tile, n_tile, k_tile, waves_mn",
    [
        (fx.Int8, fx.Int8, torch.int8, -64, 64, torch.int8, -64, 64, True, True, 32, 16, 16, 32, (1, 1)),
        (fx.Uint8, fx.Uint8, torch.uint8, 0, 128, torch.uint8, 0, 128, False, False, 32, 16, 16, 32, (1, 1)),
        (fx.Int8, fx.Uint8, torch.int8, -64, 64, torch.uint8, 0, 128, True, False, 32, 16, 16, 32, (1, 1)),
        (fx.Int4, fx.Int4, torch.int8, -8, 8, torch.int8, -8, 8, True, True, 32, 16, 16, 32, (1, 1)),
        (fx.Uint4, fx.Uint4, torch.uint8, 0, 16, torch.uint8, 0, 16, False, False, 32, 16, 16, 32, (1, 1)),
        (fx.Int4, fx.Uint4, torch.int8, -8, 8, torch.uint8, 0, 16, True, False, 32, 16, 16, 32, (1, 1)),
        (fx.Int4, fx.Int4, torch.int8, -8, 8, torch.int8, -8, 8, True, True, 64, 16, 16, 64, (1, 1)),
        (fx.Uint4, fx.Uint4, torch.uint8, 0, 16, torch.uint8, 0, 16, False, False, 64, 16, 16, 64, (1, 1)),
        (fx.Uint4, fx.Int4, torch.uint8, 0, 16, torch.int8, -8, 8, False, True, 64, 16, 16, 64, (1, 1)),
        (fx.Int8, fx.Int8, torch.int8, -64, 64, torch.int8, -64, 64, True, True, 32, 32, 32, 64, (2, 2)),
        (fx.Int4, fx.Int4, torch.int8, -8, 8, torch.int8, -8, 8, True, True, 32, 32, 32, 64, (2, 2)),
        (fx.Int4, fx.Int4, torch.int8, -8, 8, torch.int8, -8, 8, True, True, 64, 32, 32, 128, (2, 2)),
    ],
    ids=[
        "iu8_k32_signed_tiled",
        "iu8_k32_unsigned_tiled",
        "iu8_k32_mixed_tiled",
        "iu4_k32_signed_tiled",
        "iu4_k32_unsigned_tiled",
        "iu4_k32_mixed_tiled",
        "iu4_k64_signed_tiled",
        "iu4_k64_unsigned_tiled",
        "iu4_k64_mixed_tiled",
        "iu8_k32_multiwave_multik",
        "iu4_k32_multiwave_multik",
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
    torch.manual_seed(3000 + k_atom + k_tile + int(sign_a) * 3 + int(sign_b))
    a_comp_logical = torch.randint(low_a, high_a, (m_tile, k_tile // 2), dtype=dtype_a)
    b_logical = torch.randint(low_b, high_b, (n_tile, k_tile), dtype=dtype_b)
    c_init_cpu = torch.randint(-100, 100, (m_tile, n_tile), dtype=torch.int32)
    a_dense_cpu, meta_cpu = _expand_2to4_and_pack_meta(a_comp_logical, k_tile)

    stream = torch.cuda.current_stream()
    if elem_cls_a in (fx.Int4, fx.Uint4):
        a_dev = torch.from_numpy(pack_int4(a_comp_logical.numpy())).contiguous().to("cuda")
        b_dev = torch.from_numpy(pack_int4(b_logical.numpy())).contiguous().to("cuda")
    else:
        a_dev = a_comp_logical.contiguous().to("cuda")
        b_dev = b_logical.contiguous().to("cuda")

    meta_dev = meta_cpu.contiguous().to("cuda")
    c_dev = c_init_cpu.contiguous().to("cuda")

    launch = _compile_int_tiled_swmmac_gemm(
        elem_cls_a,
        elem_cls_b,
        k_atom,
        sign_a=sign_a,
        sign_b=sign_b,
        m_tile=m_tile,
        n_tile=n_tile,
        k_tile=k_tile,
        waves_mn=waves_mn,
    )
    launch(a_dev, meta_dev, b_dev, c_dev, stream=stream)
    stream.synchronize()

    ref = (a_dense_cpu.to(torch.int64) @ b_logical.to(torch.int64).T + c_init_cpu.to(torch.int64)).to(torch.int32)
    torch.testing.assert_close(c_dev.cpu(), ref, atol=0, rtol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
