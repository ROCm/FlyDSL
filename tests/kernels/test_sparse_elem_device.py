# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Target-agnostic ROCm device correctness tests for ``fx.SparseElem``."""

import numpy as np
import pytest

import flydsl  # noqa: F401
import flydsl.compiler as flyc
import flydsl.expr as fx
from tests.kernels.int4_pack import pack_int4, unpack_int4

try:
    import torch
except ImportError:
    torch = None

pytestmark = [pytest.mark.l2_device, pytest.mark.rocm_lower]

if torch is None or not torch.cuda.is_available():
    pytest.skip("CUDA/ROCm not available", allow_module_level=True)


_TILED_COPY_CASES = [
    pytest.param(2, fx.Float16, "float16", 128, "make_sparse_ptr", id="s2-f16-sparse_ptr"),
    pytest.param(2, fx.Float16, "float16", 128, "recast_iter", id="s2-f16-recast_iter"),
    pytest.param(2, fx.BFloat16, "bfloat16", 128, "make_sparse_ptr", id="s2-bf16"),
    pytest.param(2, fx.Float32, "float32", 128, "make_sparse_ptr", id="s2-f32"),
    pytest.param(2, fx.Int8, "int8", 64, "make_sparse_ptr", id="s2-i8"),
    pytest.param(2, fx.Int4, "uint8", 32, "recast_iter", id="s2-i4-bytes"),
    pytest.param(2, fx.Int4, "int32", 32, "recast_iter", id="s2-i4-int32"),
    pytest.param(8, fx.Int8, "int8", 32, "make_sparse_ptr", id="s8-i8-meta"),
    pytest.param(16, fx.Uint8, "uint8", 32, "recast_iter", id="s16-u8-meta"),
]


def _tiled_copy_shape(sparsity: int, raw_type, storage_dtype_name: str, copy_bits: int):
    vals_per_atom = (copy_bits // raw_type.width) * sparsity
    logical_m = 64
    logical_k = 8 * vals_per_atom
    total_phys_bits_per_row = (logical_k // sparsity) * raw_type.width
    storage_elem_bits = getattr(torch, storage_dtype_name).itemsize * 8
    phys_cols = total_phys_bits_per_row // storage_elem_bits
    return logical_m, logical_k, phys_cols, vals_per_atom


def _build_sparse_tiled_copy_launcher(
    sparsity: int,
    raw_type,
    copy_bits: int,
    ptr_mode: str,
    copy_kind: str,
):
    sparse_dtype = fx.SparseElem(sparsity, raw_type)
    vals_per_atom = (copy_bits // raw_type.width) * sparsity
    block_threads = 64
    tile_m = 32
    tile_k = 4 * vals_per_atom

    @flyc.kernel
    def sparse_tiled_copy_kernel(
        src: fx.Tensor,
        dst: fx.Tensor,
        linear_dump: fx.Tensor,
        M: fx.Constexpr[int],
        K: fx.Constexpr[int],
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x

        if fx.const_expr(ptr_mode == "make_sparse_ptr"):
            src_ptr = fx.make_sparse_ptr(sparsity, src.iter)
            dst_ptr = fx.make_sparse_ptr(sparsity, dst.iter)
            dump_ptr = fx.make_sparse_ptr(sparsity, linear_dump.iter)
        else:
            src_ptr = fx.recast_iter(sparse_dtype, src.iter)
            dst_ptr = fx.recast_iter(sparse_dtype, dst.iter)
            dump_ptr = fx.recast_iter(sparse_dtype, linear_dump.iter)

        g_layout = fx.make_layout((M, K), stride=(K, 1))
        g_src = fx.make_view(src_ptr, g_layout)
        g_dst = fx.make_view(dst_ptr, g_layout)

        if fx.const_expr(copy_kind == "buffer"):
            mem_src = fx.rocdl.make_buffer_tensor(g_src, max_size=False)
            mem_dst = fx.rocdl.make_buffer_tensor(g_dst, max_size=False)
            copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy(copy_bits), sparse_dtype)
        else:
            mem_src = g_src
            mem_dst = g_dst
            copy_atom = fx.make_copy_atom(fx.UniversalCopy(copy_bits), sparse_dtype)

        b_src = fx.slice(fx.zipped_divide(mem_src, (tile_m, tile_k)), (None, bid))
        b_dst = fx.slice(fx.zipped_divide(mem_dst, (tile_m, tile_k)), (None, bid))

        thr_layout = fx.make_layout((16, 4), stride=(4, 1))
        val_layout = fx.make_layout((2, vals_per_atom), stride=(vals_per_atom, 1))
        tiled_copy = fx.make_tiled_copy_tv(copy_atom, thr_layout, val_layout)
        thr_copy = tiled_copy.get_slice(tid)

        t_src = thr_copy.partition_S(b_src)
        t_dst = thr_copy.partition_D(b_dst)
        frag = fx.make_fragment_like(t_src)

        fx.copy(tiled_copy, t_src, frag)

        # Asymmetric verification 1: dump each thread's 2 register sub-rows directly to a flat
        # linear slot `(bid * 64 + tid) * 2 + subrow` without TiledCopy so no self-inverting
        # intra-tile permutation can cancel out.
        num_blocks_const = (M // tile_m) * (K // tile_k)
        dump_view = fx.make_view(
            dump_ptr,
            fx.make_layout((num_blocks_const * block_threads * 2, vals_per_atom), stride=(vals_per_atom, 1)),
        )
        slot_base = (bid * fx.Int32(block_threads) + tid) * fx.Int32(2)
        u_atom = fx.make_copy_atom(fx.UniversalCopy(copy_bits), sparse_dtype)
        fx.copy(u_atom, frag[(None, 0), 0, 0], dump_view[slot_base, None])
        fx.copy(u_atom, frag[(None, 1), 0, 0], dump_view[slot_base + fx.Int32(1), None])

        # Asymmetric verification 2: swap register sub-rows 0 <-> 1 into a fresh fragment and store
        # through TiledCopy so dst receives pairwise-flipped rows (2*r <-> 2*r + 1) rather than src.
        frag_swapped = fx.make_fragment_like(t_src)
        fx.copy(u_atom, frag[(None, 1), 0, 0], frag_swapped[(None, 0), 0, 0])
        fx.copy(u_atom, frag[(None, 0), 0, 0], frag_swapped[(None, 1), 0, 0])
        fx.copy(tiled_copy, frag_swapped, t_dst)

    @flyc.jit
    def launch(
        src: fx.Tensor,
        dst: fx.Tensor,
        linear_dump: fx.Tensor,
        M: fx.Constexpr[int],
        K: fx.Constexpr[int],
        stream: fx.Stream = fx.Stream(None),
    ):
        num_blocks = (M // tile_m) * (K // tile_k)
        sparse_tiled_copy_kernel(src, dst, linear_dump, M, K).launch(
            grid=(num_blocks, 1, 1),
            block=(block_threads, 1, 1),
            stream=stream,
        )

    return launch


def _make_distinct_storage_pair(
    logical_m: int,
    logical_k: int,
    sparsity: int,
    raw_type,
    storage_dtype_name: str,
    phys_cols: int,
    device: str,
):
    torch_dtype = getattr(torch, storage_dtype_name)
    rows = np.arange(logical_m, dtype=np.int64)[:, None]
    if raw_type is fx.Int4 and storage_dtype_name == "int32":
        phys_nibbles = logical_k // sparsity
        cols = np.arange(phys_nibbles, dtype=np.int64)[None, :]
        logical_i4 = (((rows * 13 + cols * 7 + 3) % 16) - 8).astype(np.int8)
        packed = pack_int4(logical_i4)
        src = torch.from_numpy(packed).to(device=device, dtype=torch.int32)
        dst = torch.full((logical_m, phys_cols), -1, device=device, dtype=torch.int32)
        return src, dst, logical_i4

    cols = np.arange(phys_cols, dtype=np.int64)[None, :]
    pattern = rows * 131 + cols * 17 + 5
    if torch_dtype in (torch.float16, torch.bfloat16, torch.float32):
        vals = ((pattern % 503) - 251).astype(np.float32) * 0.25
        src = torch.from_numpy(vals).to(device=device, dtype=torch_dtype)
        dst = torch.full((logical_m, phys_cols), -1024.0, device=device, dtype=torch_dtype)
    elif torch_dtype == torch.int8:
        vals = ((pattern % 251) - 125).astype(np.int8)
        src = torch.from_numpy(vals).to(device=device, dtype=torch.int8)
        dst = torch.full((logical_m, phys_cols), -128, device=device, dtype=torch.int8)
    elif torch_dtype == torch.uint8:
        vals = ((pattern % 251) + 1).astype(np.uint8)
        src = torch.from_numpy(vals).to(device=device, dtype=torch.uint8)
        dst = torch.zeros((logical_m, phys_cols), device=device, dtype=torch.uint8)
    else:
        raise ValueError(f"Unsupported storage dtype {torch_dtype}")
    return src, dst, None


@pytest.mark.parametrize("copy_kind", ["universal", "buffer"])
@pytest.mark.parametrize(
    ("sparsity", "raw_type", "storage_dtype_name", "copy_bits", "ptr_mode"),
    _TILED_COPY_CASES,
)
def test_sparse_tiled_copy_global_rmem_roundtrip(
    sparsity,
    raw_type,
    storage_dtype_name,
    copy_bits,
    ptr_mode,
    copy_kind,
):
    logical_m, logical_k, phys_cols, vals_per_atom = _tiled_copy_shape(
        sparsity, raw_type, storage_dtype_name, copy_bits
    )
    src, dst, logical_i4 = _make_distinct_storage_pair(
        logical_m,
        logical_k,
        sparsity,
        raw_type,
        storage_dtype_name,
        phys_cols,
        device="cuda",
    )
    linear_dump = torch.zeros_like(dst).reshape(-1)
    launch = _build_sparse_tiled_copy_launcher(sparsity, raw_type, copy_bits, ptr_mode, copy_kind)
    launch(src, dst, linear_dump, logical_m, logical_k, stream=torch.cuda.current_stream())

    # 1. dst has adjacent even/odd rows swapped (2*r <-> 2*r + 1), never equal to src.
    expected_dst = src.view(logical_m // 2, 2, phys_cols).flip(1).reshape(logical_m, phys_cols)
    assert not torch.equal(expected_dst, src)
    assert torch.equal(dst, expected_dst)
    if logical_i4 is not None:
        unpacked = unpack_int4(dst.cpu().numpy())
        expected_i4 = logical_i4.reshape(logical_m // 2, 2, -1)[:, ::-1, :].reshape(logical_m, -1)
        assert np.array_equal(unpacked, expected_i4)

    # 2. linear_dump directly records every (bid, tid, subrow) atom chunk in closed-form order:
    # zipped_divide((M, K), (32, 4*vals_per_atom)) orders blocks column-major (bm + (M//32) * bk),
    # and thr_layout = (16, 4):(4, 1) maps tid = 4 * tr + tc to rows (2*tr, 2*tr + 1), col chunk tc.
    tile_m = 32
    m_blocks = logical_m // tile_m
    k_blocks = logical_k // (4 * vals_per_atom)
    phys_per_atom = phys_cols // (k_blocks * 4)
    src_blocks = src.view(m_blocks, 16, 2, k_blocks, 4, phys_per_atom)
    # Permute to (bk, bm, tr, tc, subrow, atom_elem) matching bid = bm + m_blocks * bk, tid = 4*tr + tc.
    expected_dump = src_blocks.permute(3, 0, 1, 4, 2, 5).contiguous().reshape(-1)
    assert torch.equal(linear_dump, expected_dump)


def _build_swizzled_sparse_lds_launcher(swizzle_mode: str, static_lds: bool):
    s2_f16 = fx.SparseElem(2, fx.Float16)
    tile_m = 16
    tile_k = 128
    lds_bytes = (tile_m * tile_k // 2) * 2
    block_threads = 128

    # Align the LDS buffer to its full 2048-byte span so pointer-level Swizzle<3, 4, 3>
    # XORs row bits [7..9] into granule bits [4..6] without carry from the LDS symbol base.
    @fx.struct
    class SharedStorage:
        tile: fx.Array[s2_f16, tile_m * tile_k, lds_bytes]

    @flyc.kernel
    def swizzled_sparse_lds_kernel(
        src: fx.Tensor,
        dst_roundtrip: fx.Tensor,
        dst_raw_lds: fx.Tensor,
        M: fx.Constexpr[int],
        K: fx.Constexpr[int],
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x

        lds = fx.SharedAllocator(base_alignment=lds_bytes, static=static_lds).allocate(SharedStorage).peek()
        base_lds_layout = fx.make_layout((tile_m, tile_k), stride=(tile_k, 1))
        s_raw = lds.tile.view(base_lds_layout)

        swz = fx.static(fx.SwizzleType.get(3, 4, 3))
        if fx.const_expr(swizzle_mode == "pointer_recast"):
            raw_f16_ptr = fx.recast_iter(fx.Float16, lds.tile.ptr)
            swz_f16_ptr = fx.apply_swizzle(raw_f16_ptr, swz)
            swz_sparse_ptr = fx.recast_iter(s2_f16, swz_f16_ptr)
            s_swz = fx.make_view(swz_sparse_ptr, base_lds_layout)
        else:
            s_swz = lds.tile.view(fx.make_composed_layout(swz, base_lds_layout))

        g_layout = fx.make_layout((M, K), stride=(K, 1))
        g_src = fx.make_view(fx.make_sparse_ptr(2, src.iter), g_layout)
        g_dst_rt = fx.make_view(fx.make_sparse_ptr(2, dst_roundtrip.iter), g_layout)
        g_dst_raw = fx.make_view(fx.make_sparse_ptr(2, dst_raw_lds.iter), g_layout)

        b_src = fx.slice(fx.zipped_divide(g_src, (tile_m, tile_k)), (None, bid))
        b_dst_rt = fx.slice(fx.zipped_divide(g_dst_rt, (tile_m, tile_k)), (None, bid))
        b_dst_raw = fx.slice(fx.zipped_divide(g_dst_raw, (tile_m, tile_k)), (None, bid))

        write_atom = fx.make_copy_atom(fx.UniversalCopy128b(), s2_f16)
        tiled_write = fx.make_tiled_copy_tv(
            write_atom,
            fx.make_layout((16, 8), stride=(8, 1)),
            fx.make_layout((1, 16), stride=(16, 1)),
        )
        thr_write = tiled_write.get_slice(tid)
        fx.copy(tiled_write, thr_write.partition_S(b_src), thr_write.partition_D(s_swz))

        fx.gpu.barrier()

        perm_tid = tid ^ fx.Int32(0x5A)
        read_atom = fx.make_copy_atom(fx.UniversalCopy32b(), s2_f16)
        tiled_read = fx.make_tiled_copy_tv(
            read_atom,
            fx.make_layout((4, 32), stride=(1, 4)),
            fx.make_layout((4, 4), stride=(4, 1)),
        )
        thr_read = tiled_read.get_slice(perm_tid)
        t_smem_read = thr_read.partition_S(s_swz)
        t_gmem_rt = thr_read.partition_D(b_dst_rt)
        frag_rt = fx.make_fragment_like(t_smem_read)
        fx.copy(tiled_read, t_smem_read, frag_rt)
        fx.copy(tiled_read, frag_rt, t_gmem_rt)

        t_smem_raw = thr_write.partition_S(s_raw)
        t_gmem_raw = thr_write.partition_D(b_dst_raw)
        frag_raw = fx.make_fragment_like(t_smem_raw)
        fx.copy(tiled_write, t_smem_raw, frag_raw)
        fx.copy(tiled_write, frag_raw, t_gmem_raw)

    @flyc.jit
    def launch(
        src: fx.Tensor,
        dst_roundtrip: fx.Tensor,
        dst_raw_lds: fx.Tensor,
        M: fx.Constexpr[int],
        K: fx.Constexpr[int],
        stream: fx.Stream = fx.Stream(None),
    ):
        num_blocks = (M // tile_m) * (K // tile_k)
        swizzled_sparse_lds_kernel(src, dst_roundtrip, dst_raw_lds, M, K).launch(
            grid=(num_blocks, 1, 1),
            block=(block_threads, 1, 1),
            stream=stream,
        )

    return launch


def _expected_swizzled_lds_f16(src: "torch.Tensor") -> "torch.Tensor":
    num_tiles = src.shape[0] // 16
    blocks = src.reshape(num_tiles, 16, 8, 8)
    expected = torch.empty_like(blocks)
    for r in range(16):
        for g in range(8):
            expected[:, r, g ^ (r & 7), :] = blocks[:, r, g, :]
    return expected.reshape_as(src)


@pytest.mark.parametrize("static_lds", [True, False], ids=["static_lds", "dynamic_lds"])
@pytest.mark.parametrize("swizzle_mode", ["pointer_recast", "composed_layout"])
def test_sparse_swizzled_lds_roundtrip(swizzle_mode, static_lds):
    logical_m, logical_k = 32, 128
    phys_cols = logical_k // 2
    src, dst_roundtrip, _ = _make_distinct_storage_pair(
        logical_m,
        logical_k,
        2,
        fx.Float16,
        "float16",
        phys_cols,
        device="cuda",
    )
    dst_raw_lds = torch.full_like(dst_roundtrip, -2048.0)

    launch = _build_swizzled_sparse_lds_launcher(swizzle_mode, static_lds)
    launch(src, dst_roundtrip, dst_raw_lds, logical_m, logical_k, stream=torch.cuda.current_stream())

    expected_raw = _expected_swizzled_lds_f16(src)
    assert torch.equal(dst_roundtrip, src)
    assert not torch.equal(dst_raw_lds, src)
    assert torch.equal(dst_raw_lds, expected_raw)


def _build_from_c_void_p_recast_u32_launcher():
    s2_f16 = fx.SparseElem(2, fx.Float16)
    block_threads = 64
    tile_m = 16
    tile_k = 64

    @flyc.kernel
    def recast_u32_kernel(
        src_ptr: fx.Pointer,
        dst_ptr: fx.Pointer,
        M: fx.Constexpr[int],
        K: fx.Constexpr[int],
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x

        g_layout = fx.make_layout((M, K), stride=(K, 1))
        g_src = fx.make_view(src_ptr, g_layout)
        g_dst = fx.make_view(dst_ptr, g_layout)

        b_src = fx.slice(fx.zipped_divide(g_src, (tile_m, tile_k)), (None, bid))
        b_dst = fx.slice(fx.zipped_divide(g_dst, (tile_m, tile_k)), (None, bid))

        copy_atom = fx.make_copy_atom(fx.UniversalCopy128b(), s2_f16)
        tiled_copy = fx.make_tiled_copy_tv(
            copy_atom,
            fx.make_layout((16, 4), stride=(4, 1)),
            fx.make_layout((1, 16), stride=(16, 1)),
        )
        thr_copy = tiled_copy.get_slice(tid)

        t_src = thr_copy.partition_S(b_src)
        t_dst = thr_copy.partition_D(b_dst)
        frag_sparse = fx.make_fragment_like(t_src)
        fx.copy(tiled_copy, t_src, frag_sparse)

        frag_u32 = frag_sparse.recast(fx.Uint32)
        words = frag_u32.load()
        swapped_neg = ((words >> fx.Uint32(16)) | (words << fx.Uint32(16))) ^ fx.Uint32(0x80008000)

        out_u32 = fx.make_rmem_tensor(frag_u32.layout, fx.Uint32)
        out_u32.store(swapped_neg)
        out_sparse = fx.recast(s2_f16, out_u32)
        fx.copy(tiled_copy, out_sparse, t_dst)

    @flyc.jit
    def launch(
        src_ptr: fx.Pointer,
        dst_ptr: fx.Pointer,
        M: fx.Constexpr[int],
        K: fx.Constexpr[int],
        stream: fx.Stream = fx.Stream(None),
    ):
        num_blocks = (M // tile_m) * (K // tile_k)
        recast_u32_kernel(src_ptr, dst_ptr, M, K).launch(
            grid=(num_blocks, 1, 1),
            block=(block_threads, 1, 1),
            stream=stream,
        )

    return launch


@pytest.mark.parametrize("use_side_stream", [False, True], ids=["default_stream", "side_stream"])
def test_sparse_from_c_void_p_and_recast_u32_roundtrip(use_side_stream):
    s2_f16 = fx.SparseElem(2, fx.Float16)
    logical_m, logical_k = 32, 128
    phys_cols = logical_k // 2

    rows = torch.arange(1, logical_m + 1, device="cuda", dtype=torch.float32)[:, None]
    cols = torch.arange(1, phys_cols + 1, device="cuda", dtype=torch.float32)[None, :]
    sign = torch.where(((rows.to(torch.int32) + cols.to(torch.int32)) & 1) == 0, 1.0, -1.0)
    src = ((rows * 8.0 + cols * 0.25) * sign).to(torch.float16).contiguous()
    dst = torch.full_like(src, -512.0)

    src_arg = flyc.from_c_void_p(s2_f16, src.data_ptr(), assumed_align=16)
    dst_arg = flyc.from_c_void_p(s2_f16, dst.data_ptr(), assumed_align=16)
    launch = _build_from_c_void_p_recast_u32_launcher()

    if use_side_stream:
        side_stream = torch.cuda.Stream(device=src.device)
        side_stream.wait_stream(torch.cuda.current_stream())
        launch(src_arg, dst_arg, logical_m, logical_k, stream=side_stream)
        torch.cuda.current_stream().wait_stream(side_stream)
        side_stream.synchronize()
    else:
        launch(src_arg, dst_arg, logical_m, logical_k, stream=torch.cuda.current_stream())

    expected = (-src.reshape(logical_m, phys_cols // 2, 2).flip(-1)).reshape_as(src)
    assert torch.equal(dst, expected)


def _build_dense_sparse_view_recast_launcher():
    s2_f16 = fx.SparseElem(2, fx.Float16)
    block_threads = 64
    tile_m = 16
    tile_k = 64

    @flyc.kernel
    def dense_sparse_recast_kernel(
        src_dense: fx.Tensor,
        dst_dense: fx.Tensor,
        m_rows: fx.Int32,
        K: fx.Constexpr[int],
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x

        dense_layout = fx.make_layout((m_rows, K // 2), stride=(K // 2, 1))
        g_src_dense = fx.make_view(src_dense.iter, dense_layout)
        g_dst_dense = fx.make_view(dst_dense.iter, dense_layout)

        g_src_sparse = fx.recast(s2_f16, g_src_dense)
        g_dst_sparse = g_dst_dense.recast(s2_f16)

        b_src = fx.slice(fx.zipped_divide(g_src_sparse, (tile_m, tile_k)), (None, bid))
        b_dst = fx.slice(fx.zipped_divide(g_dst_sparse, (tile_m, tile_k)), (None, bid))

        copy_atom = fx.make_copy_atom(fx.UniversalCopy128b(), s2_f16)
        tiled_copy = fx.make_tiled_copy_tv(
            copy_atom,
            fx.make_layout((16, 4), stride=(4, 1)),
            fx.make_layout((1, 16), stride=(16, 1)),
        )
        thr_copy = tiled_copy.get_slice(tid)

        t_src = thr_copy.partition_S(b_src)
        t_dst = thr_copy.partition_D(b_dst)
        frag_sparse = fx.make_fragment_like(t_src)
        fx.copy(tiled_copy, t_src, frag_sparse)

        frag_dense = frag_sparse.recast(fx.Float16)
        frag_dense.store(frag_dense.load() * fx.Float16(2.0))
        fx.copy(tiled_copy, frag_dense.recast(s2_f16), t_dst)

    @flyc.jit
    def launch(
        src_dense: fx.Tensor,
        dst_dense: fx.Tensor,
        m_rows: fx.Int32,
        K: fx.Constexpr[int],
        num_blocks: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        dense_sparse_recast_kernel(src_dense, dst_dense, m_rows, K).launch(
            grid=(num_blocks, 1, 1),
            block=(block_threads, 1, 1),
            stream=stream,
        )

    return launch


def test_sparse_dense_tensor_recast_roundtrip():
    logical_m, logical_k = 32, 128
    phys_cols = logical_k // 2
    src, dst, _ = _make_distinct_storage_pair(
        logical_m,
        logical_k,
        2,
        fx.Float16,
        "float16",
        phys_cols,
        device="cuda",
    )
    num_blocks = (logical_m // 16) * (logical_k // 64)
    launch = _build_dense_sparse_view_recast_launcher()
    launch(src, dst, logical_m, logical_k, num_blocks, stream=torch.cuda.current_stream())

    assert torch.equal(dst, src * 2.0)
