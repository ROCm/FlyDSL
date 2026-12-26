# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Device correctness tests for all 28 CDNA3/CDNA4 wave64 SMFMAC 2:4 sparse MMA atoms."""

from __future__ import annotations

import pytest

import flydsl  # noqa: F401 -- preload comgr before torch/HIP loads LLVM
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.runtime.device import get_rocm_arch

try:
    import torch
except ImportError:
    torch = None

pytestmark = [pytest.mark.l2_device, pytest.mark.rocm_lower]

WAVE_SIZE = 64
VALID_2_OF_4_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))

CDNA_1XK_CASES = (
    (16, 16, 32, "f16", "f16"),
    (32, 32, 16, "f16", "f16"),
    (16, 16, 32, "bf16", "bf16"),
    (32, 32, 16, "bf16", "bf16"),
    (16, 16, 64, "i8", "i8"),
    (32, 32, 32, "i8", "i8"),
    (16, 16, 64, "fp8", "fp8"),
    (16, 16, 64, "fp8", "bf8"),
    (16, 16, 64, "bf8", "fp8"),
    (16, 16, 64, "bf8", "bf8"),
    (32, 32, 32, "fp8", "fp8"),
    (32, 32, 32, "fp8", "bf8"),
    (32, 32, 32, "bf8", "fp8"),
    (32, 32, 32, "bf8", "bf8"),
)

CDNA4_2XK_CASES = (
    (16, 16, 64, "f16", "f16"),
    (32, 32, 32, "f16", "f16"),
    (16, 16, 64, "bf16", "bf16"),
    (32, 32, 32, "bf16", "bf16"),
    (16, 16, 128, "i8", "i8"),
    (32, 32, 64, "i8", "i8"),
    (16, 16, 128, "fp8_ocp", "fp8_ocp"),
    (16, 16, 128, "fp8_ocp", "bf8_ocp"),
    (16, 16, 128, "bf8_ocp", "fp8_ocp"),
    (16, 16, 128, "bf8_ocp", "bf8_ocp"),
    (32, 32, 64, "fp8_ocp", "fp8_ocp"),
    (32, 32, 64, "fp8_ocp", "bf8_ocp"),
    (32, 32, 64, "bf8_ocp", "fp8_ocp"),
    (32, 32, 64, "bf8_ocp", "bf8_ocp"),
)

TILED_CASES = (
    # (require_cdna4, m_atom, n_atom, k_atom, m_total, n_total, k_total, tag_a, tag_b)
    (False, 16, 16, 32, 64, 64, 128, "f16", "f16"),
    (False, 32, 32, 16, 128, 128, 64, "bf16", "bf16"),
    (False, 16, 16, 64, 64, 64, 256, "i8", "i8"),
    (False, 16, 16, 64, 64, 64, 256, "fp8", "bf8"),
    (True, 16, 16, 64, 64, 64, 256, "f16", "f16"),
    (True, 16, 16, 64, 64, 64, 256, "bf16", "bf16"),
    (True, 32, 32, 32, 128, 128, 128, "bf16", "bf16"),
    (True, 32, 32, 64, 128, 128, 256, "i8", "i8"),
    (True, 16, 16, 128, 64, 64, 512, "fp8_ocp", "bf8_ocp"),
)

ABID_CASES = (
    # (require_cdna4, m, n, k, tag, abid)
    (False, 16, 16, 32, "f16", 0),
    (False, 16, 16, 32, "f16", 1),
    (False, 16, 16, 32, "f16", 2),
    (False, 16, 16, 32, "f16", 3),
    (False, 32, 32, 16, "f16", 0),
    (False, 32, 32, 16, "f16", 1),
    (False, 32, 32, 16, "f16", 2),
    (False, 32, 32, 16, "f16", 3),
    (False, 16, 16, 64, "i8", 0),
    (False, 16, 16, 64, "i8", 1),
    (False, 32, 32, 32, "i8", 0),
    (False, 32, 32, 32, "i8", 1),
    (True, 16, 16, 64, "f16", 0),
    (True, 16, 16, 64, "f16", 1),
)


def _require_smfmac_arch(*, require_cdna4: bool = False) -> str:
    if torch is None or not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm not available. Skipping GPU tests.")
    arch = str(get_rocm_arch() or "")
    if require_cdna4:
        if not arch.startswith("gfx95"):
            pytest.skip(f"CDNA4 2x-K SMFMAC requires gfx95x, got {arch!r}")
    elif not arch.startswith(("gfx942", "gfx95")):
        pytest.skip(f"CDNA3/CDNA4 SMFMAC requires gfx942 or gfx95x, got {arch!r}")
    return arch


def _resolve_dtype(tag: str, arch: str) -> tuple[type[fx.Numeric], torch.dtype]:
    if tag == "f16":
        return fx.Float16, torch.float16
    if tag == "bf16":
        return fx.BFloat16, torch.bfloat16
    if tag == "i8":
        return fx.Int8, torch.int8
    if tag == "fp8":
        if arch.startswith("gfx942"):
            return fx.Float8E4M3FNUZ, torch.float8_e4m3fnuz
        return fx.Float8E4M3FN, torch.float8_e4m3fn
    if tag == "bf8":
        if arch.startswith("gfx942"):
            return fx.Float8E5M2FNUZ, torch.float8_e5m2fnuz
        return fx.Float8E5M2, torch.float8_e5m2
    if tag == "fp8_ocp":
        return fx.Float8E4M3FN, torch.float8_e4m3fn
    if tag == "bf8_ocp":
        return fx.Float8E5M2, torch.float8_e5m2
    raise ValueError(f"Unsupported SMFMAC dtype tag: {tag!r}")


def _resolve_acc_dtype(tag_a: str) -> tuple[type[fx.Numeric], torch.dtype]:
    if tag_a == "i8":
        return fx.Int32, torch.int32
    return fx.Float32, torch.float32


def _copy_bit_widths(
    m_atom: int, k_atom: int, elem_a: type[fx.Numeric], elem_b: type[fx.Numeric]
) -> tuple[int, int, int]:
    k_per_lane = k_atom // (WAVE_SIZE // m_atom)
    if elem_a.width == 16:
        return 8 * k_per_lane, k_per_lane, 128
    return 32, 8, (128 if elem_b.width == 16 else 64)


def _make_exact_host_matrix(
    shape: tuple[int, int],
    torch_dtype: torch.dtype,
    gen: torch.Generator,
    *,
    nonzero: bool = False,
) -> torch.Tensor:
    if torch_dtype == torch.int8:
        vals = torch.randint(-128, 128, shape, generator=gen, dtype=torch.int32)
        if nonzero:
            vals = torch.where(vals == 0, torch.ones_like(vals), vals)
        elif shape[0] >= 2 and shape[1] >= 2:
            vals[0, 0] = -128
            vals[0, 1] = 127
        return vals.to(torch.int8).contiguous()
    # Multiples of 0.5 in [-4.0, 4.0] are exact in fp8 (e4m3/e5m2 fn & fnuz), bf16, f16, and f32.
    raw = torch.randint(-8, 9, shape, generator=gen, dtype=torch.int32)
    if nonzero:
        raw = torch.where(raw == 0, torch.ones_like(raw), raw)
    return (raw.to(torch.float32) * 0.5).to(torch_dtype).contiguous()


def _make_exact_acc_init(shape: tuple[int, int], acc_torch_dtype: torch.dtype, gen: torch.Generator) -> torch.Tensor:
    if acc_torch_dtype == torch.int32:
        return torch.randint(-512, 512, shape, generator=gen, dtype=torch.int32).contiguous()
    return (torch.randint(-32, 33, shape, generator=gen, dtype=torch.int32).to(torch.float32) * 0.25).contiguous()


def _make_2_to_4_sparse_host_tensors(
    m: int,
    k: int,
    torch_dtype_a: torch.dtype,
    gen: torch.Generator,
    *,
    nonzero_a: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct compressed 2:4 sparse A [M, K//2], packed metadata E [M, K//8] int8, and dense A [M, K]."""
    num_quads = k // 4
    a_comp = _make_exact_host_matrix((m, k // 2), torch_dtype_a, gen, nonzero=nonzero_a)
    choices = torch.randint(0, len(VALID_2_OF_4_PAIRS), (m, num_quads), generator=gen)
    flat_choices = choices.view(-1)
    for idx in range(min(len(VALID_2_OF_4_PAIRS), flat_choices.numel())):
        flat_choices[idx] = idx

    pairs_tensor = torch.tensor(VALID_2_OF_4_PAIRS, dtype=torch.int64)
    idx0 = pairs_tensor[choices, 0]
    idx1 = pairs_tensor[choices, 1]

    num_dtype = torch.int32 if torch_dtype_a == torch.int8 else torch.float32
    a_comp_3d = a_comp.to(num_dtype).view(m, num_quads, 2)
    a_dense_3d = torch.zeros((m, num_quads, 4), dtype=num_dtype)
    a_dense_3d.scatter_(2, idx0.unsqueeze(-1), a_comp_3d[:, :, 0:1])
    a_dense_3d.scatter_(2, idx1.unsqueeze(-1), a_comp_3d[:, :, 1:2])

    nibbles = (idx0.to(torch.int32) & 0x3) | ((idx1.to(torch.int32) & 0x3) << 2)
    e_u8 = (nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)).to(torch.uint8)
    e_meta = e_u8.view(torch.int8).contiguous()
    a_dense = a_dense_3d.view(m, k).to(torch_dtype_a).contiguous()
    return a_comp, e_meta, a_dense


def _decompress_2_to_4_host(a_comp: torch.Tensor, e_meta: torch.Tensor) -> torch.Tensor:
    """Reconstruct dense [M, K] from compressed [M, K//2] and packed metadata [M, K//8] int8."""
    m, half_k = a_comp.shape
    k = half_k * 2
    num_quads = k // 4
    e_u8 = e_meta.view(torch.uint8).to(torch.int64)
    nibbles = torch.empty((m, num_quads), dtype=torch.int64)
    nibbles[:, 0::2] = e_u8 & 0xF
    nibbles[:, 1::2] = (e_u8 >> 4) & 0xF
    idx0 = nibbles & 0x3
    idx1 = (nibbles >> 2) & 0x3
    num_dtype = torch.int32 if a_comp.dtype == torch.int8 else torch.float32
    a_comp_3d = a_comp.to(num_dtype).view(m, num_quads, 2)
    a_dense_3d = torch.zeros((m, num_quads, 4), dtype=num_dtype)
    a_dense_3d.scatter_(2, idx0.unsqueeze(-1), a_comp_3d[:, :, 0:1])
    a_dense_3d.scatter_(2, idx1.unsqueeze(-1), a_comp_3d[:, :, 1:2])
    return a_dense_3d.view(m, k).to(a_comp.dtype).contiguous()


def _pack_per_lane_i32_selectors(
    e_meta_slices: list[torch.Tensor],
    m: int,
    k: int,
    *,
    is_16bit: bool,
) -> torch.Tensor:
    """Pack 4x8-bit (KPerLane=8) or 2x16-bit (KPerLane=16) metadata slices into per-lane int32 [64]."""
    k_per_lane = k // (WAVE_SIZE // m)
    num_slices = 32 // k_per_lane
    if len(e_meta_slices) != num_slices:
        raise ValueError(f"Expected {num_slices} metadata slices for KPerLane={k_per_lane}, got {len(e_meta_slices)}")

    packed = torch.zeros((WAVE_SIZE,), dtype=torch.int64)
    lane_ids = torch.arange(WAVE_SIZE, dtype=torch.int64)
    rows = lane_ids % m
    grps = lane_ids // m
    mask = (1 << k_per_lane) - 1

    for s_idx, e_meta in enumerate(e_meta_slices):
        e_u8 = e_meta.view(torch.uint8).to(torch.int64)
        if k_per_lane == 8:
            lane_bits = e_u8[rows, grps]
        elif is_16bit:
            lane_bits = e_u8[rows, 2 * grps] | (e_u8[rows, 2 * grps + 1] << 8)
        else:
            half_bytes = k // 16
            lane_bits = e_u8[rows, grps] | (e_u8[rows, grps + half_bytes] << 8)
        packed |= (lane_bits & mask) << (s_idx * k_per_lane)

    return (packed & 0xFFFFFFFF).to(torch.uint32).view(torch.int32).contiguous()


def _compute_reference(a_dense: torch.Tensor, b_dense: torch.Tensor, c_init: torch.Tensor) -> torch.Tensor:
    if c_init.dtype == torch.int32:
        return (a_dense.to(torch.int64) @ b_dense.to(torch.int64).T + c_init.to(torch.int64)).to(torch.int32)
    return a_dense.to(torch.float32) @ b_dense.to(torch.float32).T + c_init.to(torch.float32)


def _build_single_wave_smfmac(
    m: int,
    n: int,
    k: int,
    elem_a: type[fx.Numeric],
    elem_b: type[fx.Numeric],
    elem_acc: type[fx.Numeric],
):
    """Single-wave D[M,N] = sparse_2_of_4(A, E)[M,K] @ B[N,K].T + C[M,N]."""
    sparse_a = fx.SparseElem(2, elem_a)
    sparse_e = fx.SparseElem(8, fx.Int8)
    copy_a_bits, copy_e_bits, copy_b_bits = _copy_bit_widths(m, k, elem_a, elem_b)

    @flyc.kernel(known_block_size=(WAVE_SIZE, 1, 1))
    def smfmac_single_kernel(A: fx.Tensor, E: fx.Tensor, B: fx.Tensor, C: fx.Tensor, D: fx.Tensor):
        tid = fx.thread_idx.x

        bA = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.make_sparse_ptr(2, fx.get_iter(A)), fx.make_layout((m, k), (k, 1))),
            max_size=False,
        )
        bE = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.make_sparse_ptr(8, fx.get_iter(E)), fx.make_layout((m, k), (k, 1))),
            max_size=False,
        )
        bB = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.get_iter(B), fx.make_layout((n, k), (k, 1))),
            max_size=False,
        )
        bC = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.get_iter(C), fx.make_layout((m, n), (n, 1))),
            max_size=False,
        )
        bD = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.get_iter(D), fx.make_layout((m, n), (n, 1))),
            max_size=False,
        )

        mma_atom = fx.make_mma_atom(fx.rocdl.SMFMAC(m, n, k, elem_a, elem_b, elem_acc))
        tiled_mma = fx.make_tiled_mma(mma_atom, fx.make_layout((1, 1, 1), (0, 0, 0)))
        thr_mma = tiled_mma.thr_slice(tid)

        frag_A = thr_mma.make_fragment_A(bA)
        frag_E = thr_mma.make_fragment_E(bE)
        frag_B = thr_mma.make_fragment_B(bB)
        frag_C = thr_mma.make_fragment_C(bC)

        copy_a = fx.make_copy_atom(fx.rocdl.BufferCopy(copy_a_bits), sparse_a)
        copy_e = fx.make_copy_atom(fx.rocdl.BufferCopy(copy_e_bits), sparse_e)
        copy_b = fx.make_copy_atom(fx.rocdl.BufferCopy(copy_b_bits), elem_b)
        copy_c = fx.make_copy_atom(fx.rocdl.BufferCopy(32), elem_acc)

        tc_A = fx.make_tiled_copy_A(copy_a, tiled_mma).get_slice(tid)
        tc_E = fx.make_tiled_copy_E(copy_e, tiled_mma).get_slice(tid)
        tc_B = fx.make_tiled_copy_B(copy_b, tiled_mma).get_slice(tid)
        tc_C = fx.make_tiled_copy_C(copy_c, tiled_mma).get_slice(tid)

        fx.copy(copy_a, tc_A.partition_S(bA), tc_A.retile(frag_A))
        fx.copy(copy_e, tc_E.partition_S(bE), tc_E.retile(frag_E))
        fx.copy(copy_b, tc_B.partition_S(bB), tc_B.retile(frag_B))
        fx.copy(copy_c, tc_C.partition_S(bC), tc_C.retile(frag_C))

        fx.gemm(tiled_mma, frag_C, [frag_A, frag_E], frag_B, frag_C)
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
        smfmac_single_kernel(A, E, B, C, D).launch(grid=(1, 1, 1), block=(WAVE_SIZE, 1, 1), stream=stream)

    return launch


def _build_tiled_multiwave_smfmac(
    m_atom: int,
    n_atom: int,
    k_atom: int,
    m_total: int,
    n_total: int,
    k_total: int,
    elem_a: type[fx.Numeric],
    elem_b: type[fx.Numeric],
    elem_acc: type[fx.Numeric],
    *,
    waves_m: int = 2,
    waves_n: int = 2,
    k_unroll: int = 2,
):
    """Multi-wave (2x2 waves = 256 threads) + multi-K-tile + multi-block tiled sparse GEMM."""
    sparse_a = fx.SparseElem(2, elem_a)
    sparse_e = fx.SparseElem(8, fx.Int8)
    copy_a_bits, copy_e_bits, copy_b_bits = _copy_bit_widths(m_atom, k_atom, elem_a, elem_b)

    block_m = m_atom * waves_m
    block_n = n_atom * waves_n
    block_k = k_atom * k_unroll
    num_threads = waves_m * waves_n * WAVE_SIZE
    grid_m = m_total // block_m
    grid_n = n_total // block_n
    num_k_blocks = k_total // block_k

    @flyc.kernel(known_block_size=(num_threads, 1, 1))
    def smfmac_tiled_kernel(A: fx.Tensor, E: fx.Tensor, B: fx.Tensor, C: fx.Tensor, D: fx.Tensor):
        tid = fx.thread_idx.x
        bx = fx.block_idx.x
        by = fx.block_idx.y

        bA_all = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.make_sparse_ptr(2, fx.get_iter(A)), fx.make_layout((m_total, k_total), (k_total, 1))),
            max_size=False,
        )
        bE_all = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.make_sparse_ptr(8, fx.get_iter(E)), fx.make_layout((m_total, k_total), (k_total, 1))),
            max_size=False,
        )
        bB_all = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.get_iter(B), fx.make_layout((n_total, k_total), (k_total, 1))),
            max_size=False,
        )
        bC_all = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.get_iter(C), fx.make_layout((m_total, n_total), (n_total, 1))),
            max_size=False,
        )
        bD_all = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.get_iter(D), fx.make_layout((m_total, n_total), (n_total, 1))),
            max_size=False,
        )

        tA_tiles = fx.zipped_divide(bA_all, (block_m, block_k))
        tE_tiles = fx.zipped_divide(bE_all, (block_m, block_k))
        tB_tiles = fx.zipped_divide(bB_all, (block_n, block_k))
        tC_tiles = fx.zipped_divide(bC_all, (block_m, block_n))
        tD_tiles = fx.zipped_divide(bD_all, (block_m, block_n))

        blkC = fx.slice(tC_tiles, (None, (bx, by)))
        blkD = fx.slice(tD_tiles, (None, (bx, by)))

        mma_atom = fx.make_mma_atom(fx.rocdl.SMFMAC(m_atom, n_atom, k_atom, elem_a, elem_b, elem_acc))
        tiled_mma = fx.make_tiled_mma(mma_atom, fx.make_layout((waves_m, waves_n, 1), (1, waves_m, 0)))
        thr_mma = tiled_mma.thr_slice(tid)

        copy_a = fx.make_copy_atom(fx.rocdl.BufferCopy(copy_a_bits), sparse_a)
        copy_e = fx.make_copy_atom(fx.rocdl.BufferCopy(copy_e_bits), sparse_e)
        copy_b = fx.make_copy_atom(fx.rocdl.BufferCopy(copy_b_bits), elem_b)
        copy_c = fx.make_copy_atom(fx.rocdl.BufferCopy(32), elem_acc)

        tc_A = fx.make_tiled_copy_A(copy_a, tiled_mma).get_slice(tid)
        tc_E = fx.make_tiled_copy_E(copy_e, tiled_mma).get_slice(tid)
        tc_B = fx.make_tiled_copy_B(copy_b, tiled_mma).get_slice(tid)
        tc_C = fx.make_tiled_copy_C(copy_c, tiled_mma).get_slice(tid)

        frag_C = thr_mma.make_fragment_C(blkC)
        fx.copy(copy_c, tc_C.partition_S(blkC), tc_C.retile(frag_C))

        for kb in fx.range_constexpr(num_k_blocks):
            blkA = fx.slice(tA_tiles, (None, (bx, kb)))
            blkE = fx.slice(tE_tiles, (None, (bx, kb)))
            blkB = fx.slice(tB_tiles, (None, (by, kb)))

            frag_A = thr_mma.make_fragment_A(blkA)
            frag_E = thr_mma.make_fragment_E(blkE)
            frag_B = thr_mma.make_fragment_B(blkB)

            fx.copy(copy_a, tc_A.partition_S(blkA), tc_A.retile(frag_A))
            fx.copy(copy_e, tc_E.partition_S(blkE), tc_E.retile(frag_E))
            fx.copy(copy_b, tc_B.partition_S(blkB), tc_B.retile(frag_B))
            fx.gemm(tiled_mma, frag_C, [frag_A, frag_E], frag_B, frag_C)

        fx.copy(copy_c, tc_C.retile(frag_C), tc_C.partition_D(blkD))

    @flyc.jit
    def launch(
        A: fx.Tensor,
        E: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        D: fx.Tensor,
        stream: fx.Stream = fx.Stream(None),
    ):
        smfmac_tiled_kernel(A, E, B, C, D).launch(
            grid=(grid_m, grid_n, 1),
            block=(num_threads, 1, 1),
            stream=stream,
        )

    return launch


def _build_abid_smfmac(
    m: int,
    n: int,
    k: int,
    elem_a: type[fx.Numeric],
    elem_b: type[fx.Numeric],
    elem_acc: type[fx.Numeric],
    abid: int,
):
    """Single-wave SMFMAC reading slice `abid` from a packed per-lane i32 selector register."""
    sparse_a = fx.SparseElem(2, elem_a)
    copy_a_bits, _, copy_b_bits = _copy_bit_widths(m, k, elem_a, elem_b)

    @flyc.kernel(known_block_size=(WAVE_SIZE, 1, 1))
    def smfmac_abid_kernel(A: fx.Tensor, E_packed: fx.Tensor, B: fx.Tensor, C: fx.Tensor, D: fx.Tensor):
        tid = fx.thread_idx.x

        bA = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.make_sparse_ptr(2, fx.get_iter(A)), fx.make_layout((m, k), (k, 1))),
            max_size=False,
        )
        bE_packed = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.get_iter(E_packed), fx.make_layout(WAVE_SIZE, 1)),
            max_size=False,
        )
        bB = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.get_iter(B), fx.make_layout((n, k), (k, 1))),
            max_size=False,
        )
        bC = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.get_iter(C), fx.make_layout((m, n), (n, 1))),
            max_size=False,
        )
        bD = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.get_iter(D), fx.make_layout((m, n), (n, 1))),
            max_size=False,
        )

        mma_atom = fx.make_mma_atom(fx.rocdl.SMFMAC(m, n, k, elem_a, elem_b, elem_acc, abid=abid))
        tiled_mma = fx.make_tiled_mma(mma_atom, fx.make_layout((1, 1, 1), (0, 0, 0)))
        thr_mma = tiled_mma.thr_slice(tid)

        frag_A = thr_mma.make_fragment_A(bA)
        frag_B = thr_mma.make_fragment_B(bB)
        frag_C = thr_mma.make_fragment_C(bC)
        frag_idx = fx.make_rmem_tensor((1, 1, 1), fx.Int32)
        frag_idx[(0, 0, 0)] = bE_packed[tid]

        copy_a = fx.make_copy_atom(fx.rocdl.BufferCopy(copy_a_bits), sparse_a)
        copy_b = fx.make_copy_atom(fx.rocdl.BufferCopy(copy_b_bits), elem_b)
        copy_c = fx.make_copy_atom(fx.rocdl.BufferCopy(32), elem_acc)

        tc_A = fx.make_tiled_copy_A(copy_a, tiled_mma).get_slice(tid)
        tc_B = fx.make_tiled_copy_B(copy_b, tiled_mma).get_slice(tid)
        tc_C = fx.make_tiled_copy_C(copy_c, tiled_mma).get_slice(tid)

        fx.copy(copy_a, tc_A.partition_S(bA), tc_A.retile(frag_A))
        fx.copy(copy_b, tc_B.partition_S(bB), tc_B.retile(frag_B))
        fx.copy(copy_c, tc_C.partition_S(bC), tc_C.retile(frag_C))

        fx.gemm(tiled_mma, frag_C, [frag_A, frag_idx], frag_B, frag_C)
        fx.copy(copy_c, tc_C.retile(frag_C), tc_C.partition_D(bD))

    @flyc.jit
    def launch(
        A: fx.Tensor,
        E_packed: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        D: fx.Tensor,
        stream: fx.Stream = fx.Stream(None),
    ):
        smfmac_abid_kernel(A, E_packed, B, C, D).launch(grid=(1, 1, 1), block=(WAVE_SIZE, 1, 1), stream=stream)

    return launch


def _build_abid_multi_k_callback_smfmac():
    """16x16x128 f16 sparse GEMM stepping abid=0..3 across 4 K=32 tiles from a single packed i32 load."""
    m, n, k_atom, num_k_tiles = 16, 16, 32, 4
    k_total = k_atom * num_k_tiles
    sparse_a = fx.SparseElem(2, fx.Float16)

    @flyc.kernel(known_block_size=(WAVE_SIZE, 1, 1))
    def smfmac_abid_multi_k_kernel(A: fx.Tensor, E_packed: fx.Tensor, B: fx.Tensor, C: fx.Tensor, D: fx.Tensor):
        tid = fx.thread_idx.x

        bA = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.make_sparse_ptr(2, fx.get_iter(A)), fx.make_layout((m, k_total), (k_total, 1))),
            max_size=False,
        )
        bE_packed = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.get_iter(E_packed), fx.make_layout(WAVE_SIZE, 1)),
            max_size=False,
        )
        bB = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.get_iter(B), fx.make_layout((n, k_total), (k_total, 1))),
            max_size=False,
        )
        bC = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.get_iter(C), fx.make_layout((m, n), (n, 1))),
            max_size=False,
        )
        bD = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.get_iter(D), fx.make_layout((m, n), (n, 1))),
            max_size=False,
        )

        mma_atom = fx.make_mma_atom(fx.rocdl.SMFMAC(m, n, k_atom, fx.Float16, fx.Float16, fx.Float32))
        tiled_mma = fx.make_tiled_mma(mma_atom, fx.make_layout((1, 1, 1), (0, 0, 0)))
        thr_mma = tiled_mma.thr_slice(tid)

        frag_A = thr_mma.make_fragment_A(bA)
        frag_B = thr_mma.make_fragment_B(bB)
        frag_C = thr_mma.make_fragment_C(bC)
        # Broadcast one i32 selector word across all 4 K-atom tiles while abid=0..3 picks each byte.
        frag_idx = fx.make_rmem_tensor(fx.make_layout((1, 1, num_k_tiles), (0, 0, 0)), fx.Int32)
        frag_idx[(0, 0, 0)] = bE_packed[tid]

        copy_a = fx.make_copy_atom(fx.rocdl.BufferCopy(64), sparse_a)
        copy_b = fx.make_copy_atom(fx.rocdl.BufferCopy(128), fx.Float16)
        copy_c = fx.make_copy_atom(fx.rocdl.BufferCopy(32), fx.Float32)

        tc_A = fx.make_tiled_copy_A(copy_a, tiled_mma).get_slice(tid)
        tc_B = fx.make_tiled_copy_B(copy_b, tiled_mma).get_slice(tid)
        tc_C = fx.make_tiled_copy_C(copy_c, tiled_mma).get_slice(tid)

        fx.copy(copy_a, tc_A.partition_S(bA), tc_A.retile(frag_A))
        fx.copy(copy_b, tc_B.partition_S(bB), tc_B.retile(frag_B))
        fx.copy(copy_c, tc_C.partition_S(bC), tc_C.retile(frag_C))

        fx.gemm(
            tiled_mma,
            frag_C,
            [frag_A, frag_idx],
            frag_B,
            frag_C,
            atom_callback=lambda _atom, mnk: fx.make_mma_atom(
                fx.rocdl.SMFMAC(m, n, k_atom, fx.Float16, fx.Float16, fx.Float32, abid=mnk[2])
            ),
        )
        fx.copy(copy_c, tc_C.retile(frag_C), tc_C.partition_D(bD))

    @flyc.jit
    def launch(
        A: fx.Tensor,
        E_packed: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        D: fx.Tensor,
        stream: fx.Stream = fx.Stream(None),
    ):
        smfmac_abid_multi_k_kernel(A, E_packed, B, C, D).launch(grid=(1, 1, 1), block=(WAVE_SIZE, 1, 1), stream=stream)

    return launch


@pytest.mark.parametrize(
    "m,n,k,tag_a,tag_b",
    CDNA_1XK_CASES,
    ids=[f"{m}x{n}x{k}-{ta}_{tb}" for m, n, k, ta, tb in CDNA_1XK_CASES],
)
def test_cdna_smfmac_1xk_all_14_ops(m: int, n: int, k: int, tag_a: str, tag_b: str):
    """Execute all 14 CDNA3/CDNA4 1x-K SMFMAC ops (FNUZ FP8 on gfx942, OCP FP8 on gfx950) with non-zero C."""
    arch = _require_smfmac_arch(require_cdna4=False)
    elem_a, torch_a = _resolve_dtype(tag_a, arch)
    elem_b, torch_b = _resolve_dtype(tag_b, arch)
    elem_acc, torch_acc = _resolve_acc_dtype(tag_a)

    gen = torch.Generator(device="cpu").manual_seed(2026 + m + k)
    a_comp_cpu, e_meta_cpu, a_dense_cpu = _make_2_to_4_sparse_host_tensors(m, k, torch_a, gen)
    b_cpu = _make_exact_host_matrix((n, k), torch_b, gen)
    c_cpu = _make_exact_acc_init((m, n), torch_acc, gen)
    ref_cpu = _compute_reference(a_dense_cpu, b_cpu, c_cpu)

    stream = torch.cuda.current_stream()
    with torch.cuda.stream(stream):
        a_dev = a_comp_cpu.to(device="cuda")
        e_dev = e_meta_cpu.to(device="cuda")
        b_dev = b_cpu.to(device="cuda")
        c_dev = c_cpu.to(device="cuda")
        d_dev = torch.empty_like(c_dev)

    launch = _build_single_wave_smfmac(m, n, k, elem_a, elem_b, elem_acc)
    launch(a_dev, e_dev, b_dev, c_dev, d_dev, stream=stream)
    stream.synchronize()

    torch.testing.assert_close(d_dev.cpu(), ref_cpu, atol=0, rtol=0)


@pytest.mark.parametrize(
    "m,n,k,tag_a,tag_b",
    CDNA4_2XK_CASES,
    ids=[f"{m}x{n}x{k}-{ta}_{tb}" for m, n, k, ta, tb in CDNA4_2XK_CASES],
)
def test_cdna4_smfmac_2xk_all_14_ops(m: int, n: int, k: int, tag_a: str, tag_b: str):
    """Execute all 14 CDNA4 2x-K SMFMAC ops on gfx950 (skipped cleanly on gfx942) with non-zero C."""
    arch = _require_smfmac_arch(require_cdna4=True)
    elem_a, torch_a = _resolve_dtype(tag_a, arch)
    elem_b, torch_b = _resolve_dtype(tag_b, arch)
    elem_acc, torch_acc = _resolve_acc_dtype(tag_a)

    gen = torch.Generator(device="cpu").manual_seed(4096 + m + k)
    a_comp_cpu, e_meta_cpu, a_dense_cpu = _make_2_to_4_sparse_host_tensors(m, k, torch_a, gen)
    b_cpu = _make_exact_host_matrix((n, k), torch_b, gen)
    c_cpu = _make_exact_acc_init((m, n), torch_acc, gen)
    ref_cpu = _compute_reference(a_dense_cpu, b_cpu, c_cpu)

    stream = torch.cuda.current_stream()
    with torch.cuda.stream(stream):
        a_dev = a_comp_cpu.to(device="cuda")
        e_dev = e_meta_cpu.to(device="cuda")
        b_dev = b_cpu.to(device="cuda")
        c_dev = c_cpu.to(device="cuda")
        d_dev = torch.empty_like(c_dev)

    launch = _build_single_wave_smfmac(m, n, k, elem_a, elem_b, elem_acc)
    launch(a_dev, e_dev, b_dev, c_dev, d_dev, stream=stream)
    stream.synchronize()

    torch.testing.assert_close(d_dev.cpu(), ref_cpu, atol=0, rtol=0)


@pytest.mark.parametrize(
    "require_cdna4,m_atom,n_atom,k_atom,m_total,n_total,k_total,tag_a,tag_b",
    TILED_CASES,
    ids=[
        f"{'cdna4' if cdna4 else 'cdna3'}_{ma}x{na}x{ka}_tile_{mt}x{nt}x{kt}_{ta}_{tb}"
        for cdna4, ma, na, ka, mt, nt, kt, ta, tb in TILED_CASES
    ],
)
def test_cdna_smfmac_multiwave_multik_tiled_gemm(
    require_cdna4: bool,
    m_atom: int,
    n_atom: int,
    k_atom: int,
    m_total: int,
    n_total: int,
    k_total: int,
    tag_a: str,
    tag_b: str,
):
    """Multi-wave (2x2 waves = 256 threads) + multi-K-tile + multi-block sparse GEMM with non-zero C."""
    arch = _require_smfmac_arch(require_cdna4=require_cdna4)
    elem_a, torch_a = _resolve_dtype(tag_a, arch)
    elem_b, torch_b = _resolve_dtype(tag_b, arch)
    elem_acc, torch_acc = _resolve_acc_dtype(tag_a)

    gen = torch.Generator(device="cpu").manual_seed(8192 + m_total + k_total)
    a_comp_cpu, e_meta_cpu, a_dense_cpu = _make_2_to_4_sparse_host_tensors(m_total, k_total, torch_a, gen)
    b_cpu = _make_exact_host_matrix((n_total, k_total), torch_b, gen)
    c_cpu = _make_exact_acc_init((m_total, n_total), torch_acc, gen)
    ref_cpu = _compute_reference(a_dense_cpu, b_cpu, c_cpu)

    stream = torch.cuda.current_stream()
    with torch.cuda.stream(stream):
        a_dev = a_comp_cpu.to(device="cuda")
        e_dev = e_meta_cpu.to(device="cuda")
        b_dev = b_cpu.to(device="cuda")
        c_dev = c_cpu.to(device="cuda")
        d_dev = torch.empty_like(c_dev)

    launch = _build_tiled_multiwave_smfmac(
        m_atom,
        n_atom,
        k_atom,
        m_total,
        n_total,
        k_total,
        elem_a,
        elem_b,
        elem_acc,
    )
    launch(a_dev, e_dev, b_dev, c_dev, d_dev, stream=stream)
    stream.synchronize()

    torch.testing.assert_close(d_dev.cpu(), ref_cpu, atol=0, rtol=0)


@pytest.mark.parametrize(
    "require_cdna4,m,n,k,tag,abid",
    ABID_CASES,
    ids=[f"{'cdna4' if cdna4 else 'cdna3'}_{m}x{n}x{k}_{tag}_abid{abid}" for cdna4, m, n, k, tag, abid in ABID_CASES],
)
def test_cdna_smfmac_abid_selector_slicing(
    require_cdna4: bool,
    m: int,
    n: int,
    k: int,
    tag: str,
    abid: int,
):
    """Verify abid selects the active 8-bit (abid=0..3) or 16-bit (abid=0..1) slice of packed i32 selectors."""
    arch = _require_smfmac_arch(require_cdna4=require_cdna4)
    elem_ty, torch_ty = _resolve_dtype(tag, arch)
    elem_acc, torch_acc = _resolve_acc_dtype(tag)

    k_per_lane = k // (WAVE_SIZE // m)
    num_slices = 32 // k_per_lane
    gen = torch.Generator(device="cpu").manual_seed(16384 + 31 * m + 7 * k)
    slices = [_make_2_to_4_sparse_host_tensors(m, k, torch_ty, gen, nonzero_a=True) for _ in range(num_slices)]
    e_packed_cpu = _pack_per_lane_i32_selectors([s[1] for s in slices], m, k, is_16bit=(elem_ty.width == 16))

    b_cpu = ((torch.arange(1, n * k + 1, dtype=torch.int32).reshape(n, k) % 7) + 1).to(torch_ty).contiguous()
    c_cpu = _make_exact_acc_init((m, n), torch_acc, gen)
    a_comp_cpu, _, a_dense_cpu = slices[abid]
    ref_cpu = _compute_reference(a_dense_cpu, b_cpu, c_cpu)

    # Sanity-check on host that every non-active slice in E_packed yields a distinct reference,
    # both against its own slice matrix and when decoding active a_comp_cpu with the wrong abid.
    for other_abid in range(num_slices):
        if other_abid == abid:
            continue
        other_dense_cpu = slices[other_abid][2]
        assert not torch.equal(ref_cpu, _compute_reference(other_dense_cpu, b_cpu, c_cpu))
        wrong_decoded_cpu = _decompress_2_to_4_host(a_comp_cpu, slices[other_abid][1])
        assert not torch.equal(ref_cpu, _compute_reference(wrong_decoded_cpu, b_cpu, c_cpu))

    stream = torch.cuda.current_stream()
    with torch.cuda.stream(stream):
        a_dev = a_comp_cpu.to(device="cuda")
        e_dev = e_packed_cpu.to(device="cuda")
        b_dev = b_cpu.to(device="cuda")
        c_dev = c_cpu.to(device="cuda")
        d_dev = torch.empty_like(c_dev)

    launch = _build_abid_smfmac(m, n, k, elem_ty, elem_ty, elem_acc, abid)
    launch(a_dev, e_dev, b_dev, c_dev, d_dev, stream=stream)
    stream.synchronize()

    torch.testing.assert_close(d_dev.cpu(), ref_cpu, atol=0, rtol=0)


def test_cdna_smfmac_abid_multi_k_single_i32_load():
    """Step abid=0..3 across 4 K=32 tiles in one 16x16x128 f16 GEMM using a single packed i32 load per lane."""
    _require_smfmac_arch(require_cdna4=False)
    m, n, k_atom, num_k_tiles = 16, 16, 32, 4
    k_total = k_atom * num_k_tiles

    gen = torch.Generator(device="cpu").manual_seed(32768)
    slices = [
        _make_2_to_4_sparse_host_tensors(m, k_atom, torch.float16, gen, nonzero_a=True) for _ in range(num_k_tiles)
    ]
    a_comp_cpu = torch.cat([s[0] for s in slices], dim=1).contiguous()
    a_dense_cpu = torch.cat([s[2] for s in slices], dim=1).contiguous()
    e_packed_cpu = _pack_per_lane_i32_selectors([s[1] for s in slices], m, k_atom, is_16bit=True)
    b_cpu = _make_exact_host_matrix((n, k_total), torch.float16, gen, nonzero=True)
    c_cpu = _make_exact_acc_init((m, n), torch.float32, gen)
    ref_cpu = _compute_reference(a_dense_cpu, b_cpu, c_cpu)

    stream = torch.cuda.current_stream()
    with torch.cuda.stream(stream):
        a_dev = a_comp_cpu.to(device="cuda")
        e_dev = e_packed_cpu.to(device="cuda")
        b_dev = b_cpu.to(device="cuda")
        c_dev = c_cpu.to(device="cuda")
        d_dev = torch.empty_like(c_dev)

    launch = _build_abid_multi_k_callback_smfmac()
    launch(a_dev, e_dev, b_dev, c_dev, d_dev, stream=stream)
    stream.synchronize()

    torch.testing.assert_close(d_dev.cpu(), ref_cpu, atol=0, rtol=0)
