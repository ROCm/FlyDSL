# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Fused multi-GPU AllReduce + Residual + RMSNorm kernels on ROCm.

Eliminates the intermediate global-memory round-trip and second kernel launch
between tensor-parallel AllReduce and post-communication (Add +) RMSNorm:

  residual_out = sum_{r=0}^{W-1} inp_r [+ residual_in]
  norm_out     = (residual_out / sqrt(mean(residual_out^2) + eps)) * gamma

Two kernels are built per shape:
  - ``run_1stage``: single-stage cross-GPU pull + LDS reduction + fused norm
    (lowest latency for decode / small-to-medium batches).
  - ``run_2stage``: per-row reduce-scatter into uncached IPC scratch followed by
    wave-uniform all-gather + fused norm (4x lower XGMI read traffic at ws=8).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import Float32, Int32, Int64, ReductionOp, Stream, T
from flydsl.runtime.device import check_smem_capacity, get_rocm_arch
from kernels.comm.custom_all_reduce import _KMAXBLOCKS as _MAX_BLOCKS
from kernels.comm.custom_all_reduce_kernel import (
    _extract_i64,
    _pack_i64_vec,
    _signal_end_sync,
    _signal_start_sync,
)
from kernels.common.kernels_common import dtype_to_elem_type
from kernels.norm.rmsnorm_common import (
    load_vec,
    load_weight_vec,
    resolve_rmsnorm_weight_dtype,
    store_vec,
    to_elem_vec,
    weight_vec_width,
)

_BYTES_PER_PACK = 16
_WORDS_PER_PACK = 4
_PTR_ARRAY_BYTES = 8 * 8
_MAX_REG_CHUNKS = 8


def _normalize_dtype_str(dtype_str: str) -> str:
    d = (dtype_str or "").strip().lower()
    if d in {"f32", "fp32"}:
        return "f32"
    if d in {"f16", "fp16"}:
        return "f16"
    if d == "bf16":
        return "bf16"
    raise ValueError(f"unsupported dtype_str: {dtype_str!r}")


def _u(v):
    return fx.Uint32(v)


def _sgpr_i64(addr_i64):
    """Promote a wave-uniform 64-bit address into an SGPR pair."""
    return fx.Int64(rocdl.readfirstlane(T.i64, fx.Int64(addr_i64)))


def _ipc_vec4_buffer(addr_i64, num_records_bytes: int):
    """Wrap a wave-uniform i64 IPC device address as a bounded v4i32 buffer tensor."""
    ptr_ty = fx.PointerType.get(
        fx.Int32.ir_type,
        address_space=fx.AddressSpace.Global,
        alignment=_BYTES_PER_PACK,
    )
    ptr = fx.inttoptr(ptr_ty, _sgpr_i64(addr_i64))
    layout = fx.make_layout((num_records_bytes // _BYTES_PER_PACK, _WORDS_PER_PACK), (_WORDS_PER_PACK, 1))
    return fx.rocdl.make_buffer_tensor(
        fx.make_view(ptr, layout),
        max_size=False,
        num_records_bytes=num_records_bytes,
    )


def make_allreduce_rmsnorm_kernels(
    *,
    M: int,
    H: int,
    dtype_str: str,
    world_size: int,
    has_residual: bool = True,
    store_reduced: bool = True,
    weight_dtype_str: str | None = None,
    threads: int = 512,
    arch: str | None = None,
):
    """Build compiled 1-stage and 2-stage fused AllReduce + (Add +) RMSNorm launchers.

    Args:
        M:                Number of rows (tokens), ``M >= 1``.
        H:                Hidden size (row width), multiple of 16 bytes.
        dtype_str:        Activation dtype: ``"bf16"``, ``"f16"``, or ``"f32"``.
        world_size:       Number of GPUs (2, 4, or 8).
        has_residual:     Add ``ResidualIn`` to the all-reduced sum before RMSNorm.
        store_reduced:    Write the post-allreduce (and post-residual) tensor to ``ResidualOut``.
        weight_dtype_str: Gamma dtype (matches ``dtype_str``, or ``"f32"`` with half activations).
        threads:          Threads per block (default 512; ``threads // world_size`` must be a
                          power-of-two multiple of 64 so per-warp peer descriptors stay wave-uniform).
    """
    if world_size not in {2, 4, 8}:
        raise ValueError(f"world_size must be one of {{2, 4, 8}}, got {world_size}")
    if threads <= 0 or threads % 64 != 0 or threads % world_size != 0:
        raise ValueError(f"threads={threads} must be a positive multiple of 64 and world_size={world_size}")
    tnum_gpu = threads // world_size
    if tnum_gpu < 64 or tnum_gpu % 64 != 0 or (tnum_gpu & (tnum_gpu - 1)) != 0:
        raise ValueError(
            f"threads/world_size must be a power-of-two multiple of 64, got "
            f"threads={threads}, world_size={world_size}, threads/world_size={tnum_gpu}"
        )

    dtype_str = _normalize_dtype_str(dtype_str)
    norm_w_dtype = None if weight_dtype_str is None else _normalize_dtype_str(weight_dtype_str)
    weight_dtype_str = resolve_rmsnorm_weight_dtype(dtype_str, norm_w_dtype)

    elem_bytes = 4 if dtype_str == "f32" else 2
    elem_bits = elem_bytes * 8
    weight_elem_bits = 32 if weight_dtype_str == "f32" else 16
    pack_elems = _BYTES_PER_PACK // elem_bytes

    if M <= 0:
        raise ValueError(f"M must be > 0, got {M}")
    if H <= 0 or H % pack_elems != 0:
        raise ValueError(f"H={H} must be > 0 and a multiple of pack_elems={pack_elems}")

    row_packs = H // pack_elems
    num_packs = M * row_packs
    total_bytes = num_packs * _BYTES_PER_PACK
    if total_bytes > 0x7FFFFFFF:
        raise ValueError(f"total tensor bytes {total_bytes} exceed 2 GiB 32-bit MUBUF descriptor bound")

    has_residual = bool(has_residual)
    store_reduced = bool(store_reduced)
    gamma_bytes = H * (weight_elem_bits // 8)
    if gamma_bytes > 0x7FFFFFFF:
        raise ValueError(f"gamma bytes {gamma_bytes} exceed 2 GiB 32-bit MUBUF descriptor bound")

    arch = (arch or get_rocm_arch()).lower()
    use_hw_cvt_bf16 = arch.startswith("gfx95")

    is_f32 = dtype_str == "f32"
    inv_h_float = 1.0 / float(H)
    gamma_vec_w = 4 if is_f32 else weight_vec_width(weight_dtype_str)

    # Bound smem to <= 32 KiB (world_size * subs * tnum_gpu * 16 == subs * threads * 16 <= 32768)
    # so SharedStorage1Stage and SharedStorage2Stage always fit 64 KiB LDS (e.g. gfx942 at threads=1024).
    lds_sub_cap = max(1, 2048 // threads)
    max_subs_1s = min(lds_sub_cap, 4 if world_size == 8 else (2 if world_size == 4 else 1))
    subs_1s = max(1, min(max_subs_1s, (row_packs + tnum_gpu - 1) // tnum_gpu))
    chunk_packs_1s = subs_1s * tnum_gpu
    num_chunks_1s = (row_packs + chunk_packs_1s - 1) // chunk_packs_1s
    use_reg_1s = num_chunks_1s <= _MAX_REG_CHUNKS
    write_res_1s = has_residual or store_reduced or (not use_reg_1s)

    # 2-stage per-row reduce-scatter sizing.
    stride_row_p = (row_packs + world_size - 1) // world_size
    tmp_total_packs = M * stride_row_p
    tmp_total_bytes = tmp_total_packs * _BYTES_PER_PACK
    if tmp_total_bytes > 0x7FFFFFFF:
        raise ValueError(f"2-stage scratch bytes {tmp_total_bytes} exceed 2 GiB MUBUF descriptor bound")
    max_subs_2s = min(lds_sub_cap, 4 if world_size == 8 else (2 if world_size == 4 else 1))
    subs_2s = max(1, min(max_subs_2s, (stride_row_p + tnum_gpu - 1) // tnum_gpu))
    chunk_packs_2s = subs_2s * tnum_gpu
    num_chunks_2s_s1 = (stride_row_p + chunk_packs_2s - 1) // chunk_packs_2s
    num_iters_2s_s2 = (stride_row_p + tnum_gpu - 1) // tnum_gpu
    use_reg_2s = num_iters_2s_s2 <= _MAX_REG_CHUNKS
    preload_gamma_2s = use_reg_2s and (num_iters_2s_s2 <= 4)
    write_res_2s = has_residual or store_reduced or (not use_reg_2s)
    grid_x = max(1, min(_MAX_BLOCKS, M))

    red_lds_upper_bound = ((threads // 32) + 4) * 4
    check_smem_capacity(world_size * chunk_packs_1s * _BYTES_PER_PACK + red_lds_upper_bound, arch)
    check_smem_capacity(world_size * chunk_packs_2s * _BYTES_PER_PACK + red_lds_upper_bound, arch)

    BlockReduce = fx.coop.BlockReduce[fx.Float32, threads]
    RedStorage = BlockReduce.SharedStorage

    @fx.struct
    class SharedStorage1Stage:
        smem: fx.Array[fx.Int32, world_size * chunk_packs_1s * _WORDS_PER_PACK, 16]
        red: RedStorage

    @fx.struct
    class SharedStorage2Stage:
        smem: fx.Array[fx.Int32, world_size * chunk_packs_2s * _WORDS_PER_PACK, 16]
        red: RedStorage

    def _raw_to_f32(raw_v4i32, elem_dtype):
        if const_expr(is_f32):
            return raw_v4i32.bitcast(fx.Float32)
        return raw_v4i32.bitcast(elem_dtype).to(fx.Float32)

    def _f32_to_elem(vec_f32, elem_dtype):
        if const_expr(is_f32):
            return vec_f32
        return to_elem_vec(dtype_str, elem_dtype, use_hw_cvt_bf16, vec_f32)

    def _load_gamma_f32(gamma_div, gamma_atom, weight_elem_dtype, col_pack):
        if const_expr(is_f32):
            return load_vec(gamma_atom, 4, fx.Float32, gamma_div, col_pack)
        return load_weight_vec(gamma_atom, weight_dtype_str, weight_elem_dtype, gamma_div, col_pack)

    # -----------------------------------------------------------------------
    # GPU Kernel 1: 1-stage fused AllReduce + (Add +) RMSNorm
    # -----------------------------------------------------------------------
    @flyc.kernel(known_block_size=[threads, 1, 1])
    def allreduce_rmsnorm_1stage(
        rank: Int32,
        self_sg: Int64,
        sg_ptrs: fx.Tensor,
        in_ptrs: fx.Tensor,
        ResidualIn: fx.Tensor,
        Gamma: fx.Tensor,
        NormOut: fx.Tensor,
        ResidualOut: fx.Tensor,
        eps_val: Float32,
    ):
        elem_dtype = dtype_to_elem_type(dtype_str)
        weight_elem_dtype = dtype_to_elem_type(weight_dtype_str)
        fm_fast = arith.FastMathFlags.fast
        v4i32_ty = fx.Vector.make_type(_WORDS_PER_PACK, fx.Int32)

        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        grid_x = fx.grid_dim.x

        sg_ptrs_buf = fx.rocdl.make_buffer_tensor(sg_ptrs, max_size=False, num_records_bytes=_PTR_ARRAY_BYTES)
        in_ptrs_buf = fx.rocdl.make_buffer_tensor(in_ptrs, max_size=False, num_records_bytes=_PTR_ARRAY_BYTES)
        sgs = [sg_ptrs_buf[i] for i in range_constexpr(world_size)]
        in_ptrs_arr = [in_ptrs_buf[i] for i in range_constexpr(world_size)]

        _signal_start_sync(
            lane_i32=tid,
            rank_i32=rank,
            bid_i32=bid,
            self_sg_i64=self_sg,
            sgs_i64=sgs,
            ngpus=world_size,
        )

        warp_id = _u(tid) // tnum_gpu
        lane_id = _u(tid) % tnum_gpu

        peer_in_addr = _extract_i64(_pack_i64_vec(in_ptrs_arr), warp_id)
        peer_in_buf = _ipc_vec4_buffer(peer_in_addr, total_bytes)
        ipc_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Int32)
        local_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), elem_bits)
        gamma_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), weight_elem_bits)

        Gamma_buf = fx.rocdl.make_buffer_tensor(Gamma, max_size=False, num_records_bytes=gamma_bytes)
        gamma_div = fx.logical_divide(Gamma_buf, fx.make_layout(gamma_vec_w, 1))
        NormOut_buf = fx.rocdl.make_buffer_tensor(NormOut, max_size=False, num_records_bytes=total_bytes)
        if const_expr(has_residual):
            ResIn_buf = fx.rocdl.make_buffer_tensor(ResidualIn, max_size=False, num_records_bytes=total_bytes)
        if const_expr(write_res_1s):
            ResOut_buf = fx.rocdl.make_buffer_tensor(ResidualOut, max_size=False, num_records_bytes=total_bytes)

        lds = fx.SharedAllocator().allocate(SharedStorage1Stage).peek()
        smem_ptr = lds.smem.ptr
        c_zero_f = fx.Float32(0.0)

        for row_idx in range(bid, M, grid_x):
            row_pack_base = row_idx * row_packs
            row_norm_div = fx.logical_divide(fx.slice(NormOut_buf, (row_idx, None)), fx.make_layout(pack_elems, 1))
            if const_expr(has_residual):
                row_res_in_div = fx.logical_divide(fx.slice(ResIn_buf, (row_idx, None)), fx.make_layout(pack_elems, 1))
            if const_expr(write_res_1s):
                row_res_out_div = fx.logical_divide(
                    fx.slice(ResOut_buf, (row_idx, None)), fx.make_layout(pack_elems, 1)
                )

            thread_sumsq = c_zero_f
            add_local = []

            def _pass1_chunk_1s(chunk_i):
                # Issue all sub-step 128-bit peer loads back-to-back before LDS stores;
                # out-of-bounds tail columns route to num_packs (dropped by MUBUF num_records).
                loaded_subs = []
                for sub in range_constexpr(subs_1s):
                    col = chunk_i * chunk_packs_1s + sub * tnum_gpu + lane_id
                    in_b = col < row_packs
                    in_idx = in_b.select(row_pack_base + col, fx.Int32(num_packs))
                    raw_reg = fx.make_rmem_tensor(_WORDS_PER_PACK, fx.Int32)
                    fx.copy(ipc_atom, fx.slice(peer_in_buf, (in_idx, None)), raw_reg)
                    loaded_subs.append((in_b, sub, fx.memref_load_vec(raw_reg)))
                for in_b, sub, raw in loaded_subs:
                    if in_b:
                        smem_slot = warp_id * chunk_packs_1s + sub * tnum_gpu + lane_id
                        fx.ptr_store(raw, smem_ptr + (smem_slot * _WORDS_PER_PACK))
                gpu.barrier()

                col_r = chunk_i * chunk_packs_1s + tid
                is_valid = (tid < chunk_packs_1s) & (col_r < row_packs)
                # Slot 0 is always written because chunk_i * chunk_packs_1s < row_packs.
                tid_safe = is_valid.select(tid, 0)
                col_safe = is_valid.select(col_r, 0)

                acc = None
                for wi in range_constexpr(world_size):
                    raw_i = fx.ptr_load(
                        smem_ptr + ((wi * chunk_packs_1s + tid_safe) * _WORDS_PER_PACK),
                        result_type=v4i32_ty,
                    )
                    vf = _raw_to_f32(raw_i, elem_dtype)
                    acc = vf if acc is None else (acc + vf)

                if const_expr(has_residual):
                    res_v = load_vec(local_atom, pack_elems, elem_dtype, row_res_in_div, col_safe)
                    res_f32 = res_v if const_expr(is_f32) else res_v.to(fx.Float32)
                    acc = acc + res_f32

                added_e = _f32_to_elem(acc, elem_dtype)
                added_f32 = added_e if const_expr(is_f32) else added_e.to(fx.Float32)
                red2 = (added_f32 * added_f32).reduce(ReductionOp.ADD, fastmath=fm_fast)
                contrib = is_valid.select(red2, c_zero_f)

                if const_expr(write_res_1s):
                    if is_valid:
                        store_vec(local_atom, pack_elems, elem_dtype, added_e, row_res_out_div, col_r)

                gpu.barrier()
                return added_e, contrib

            if const_expr(use_reg_1s):
                for chunk_i in range_constexpr(num_chunks_1s):
                    added_e, contrib = _pass1_chunk_1s(chunk_i)
                    add_local.append(added_e)
                    thread_sumsq = thread_sumsq + contrib
            else:
                for chunk_i in range(num_chunks_1s):
                    _, contrib = _pass1_chunk_1s(chunk_i)
                    thread_sumsq = thread_sumsq + contrib

            with fx.fastmath(fm_fast):
                sum_sq = BlockReduce(thread_sumsq, fx.ReductionOp.ADD, storage=lds.red)
            rrms = fmath.rsqrt(sum_sq * inv_h_float + eps_val, fastmath=fm_fast)

            if const_expr(use_reg_1s):
                for chunk_i in range_constexpr(num_chunks_1s):
                    col_r = chunk_i * chunk_packs_1s + tid
                    is_valid = (tid < chunk_packs_1s) & (col_r < row_packs)
                    if is_valid:
                        added_e = add_local[chunk_i]
                        added_f32 = added_e if const_expr(is_f32) else added_e.to(fx.Float32)
                        g_f32 = _load_gamma_f32(gamma_div, gamma_atom, weight_elem_dtype, col_r)
                        y_e = _f32_to_elem((added_f32 * rrms) * g_f32, elem_dtype)
                        store_vec(local_atom, pack_elems, elem_dtype, y_e, row_norm_div, col_r)
            else:
                for chunk_i in range(num_chunks_1s):
                    col_r = chunk_i * chunk_packs_1s + tid
                    is_valid = (tid < chunk_packs_1s) & (col_r < row_packs)
                    if is_valid:
                        added_e = load_vec(local_atom, pack_elems, elem_dtype, row_res_out_div, col_r)
                        added_f32 = added_e if const_expr(is_f32) else added_e.to(fx.Float32)
                        g_f32 = _load_gamma_f32(gamma_div, gamma_atom, weight_elem_dtype, col_r)
                        y_e = _f32_to_elem((added_f32 * rrms) * g_f32, elem_dtype)
                        store_vec(local_atom, pack_elems, elem_dtype, y_e, row_norm_div, col_r)

        # Ensure all peer reads and local stores finish before releasing input buffers
        # for subsequent eager copies or in-place CUDAGraph replays.
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        _signal_end_sync(
            lane_i32=tid,
            rank_i32=rank,
            bid_i32=bid,
            self_sg_i64=self_sg,
            sgs_i64=sgs,
            ngpus=world_size,
        )

    # -----------------------------------------------------------------------
    # GPU Kernel 2: 2-stage fused ReduceScatter + AllGather + (Add +) RMSNorm
    # -----------------------------------------------------------------------
    @flyc.kernel(known_block_size=[threads, 1, 1])
    def allreduce_rmsnorm_2stage(
        rank: Int32,
        self_sg: Int64,
        sg_ptrs: fx.Tensor,
        in_ptrs: fx.Tensor,
        tmp_ptrs: fx.Tensor,
        ResidualIn: fx.Tensor,
        Gamma: fx.Tensor,
        NormOut: fx.Tensor,
        ResidualOut: fx.Tensor,
        eps_val: Float32,
    ):
        elem_dtype = dtype_to_elem_type(dtype_str)
        weight_elem_dtype = dtype_to_elem_type(weight_dtype_str)
        fm_fast = arith.FastMathFlags.fast
        v4i32_ty = fx.Vector.make_type(_WORDS_PER_PACK, fx.Int32)

        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        grid_x = fx.grid_dim.x

        sg_ptrs_buf = fx.rocdl.make_buffer_tensor(sg_ptrs, max_size=False, num_records_bytes=_PTR_ARRAY_BYTES)
        in_ptrs_buf = fx.rocdl.make_buffer_tensor(in_ptrs, max_size=False, num_records_bytes=_PTR_ARRAY_BYTES)
        tmp_ptrs_buf = fx.rocdl.make_buffer_tensor(tmp_ptrs, max_size=False, num_records_bytes=_PTR_ARRAY_BYTES)
        sgs = [sg_ptrs_buf[i] for i in range_constexpr(world_size)]
        in_ptrs_arr = [in_ptrs_buf[i] for i in range_constexpr(world_size)]
        tmp_ptrs_arr = [tmp_ptrs_buf[i] for i in range_constexpr(world_size)]

        _signal_start_sync(
            lane_i32=tid,
            rank_i32=rank,
            bid_i32=bid,
            self_sg_i64=self_sg,
            sgs_i64=sgs,
            ngpus=world_size,
        )

        warp_id = _u(tid) // tnum_gpu
        lane_id = _u(tid) % tnum_gpu

        peer_in_addr = _extract_i64(_pack_i64_vec(in_ptrs_arr), warp_id)
        peer_in_buf = _ipc_vec4_buffer(peer_in_addr, total_bytes)
        self_tmp_addr = _extract_i64(_pack_i64_vec(tmp_ptrs_arr), rank)
        self_tmp_buf = _ipc_vec4_buffer(self_tmp_addr, tmp_total_bytes)
        peer_tmp_addr = _extract_i64(_pack_i64_vec(tmp_ptrs_arr), warp_id)
        peer_tmp_buf = _ipc_vec4_buffer(peer_tmp_addr, tmp_total_bytes)

        ipc_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Int32)
        local_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), elem_bits)
        gamma_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), weight_elem_bits)

        lds = fx.SharedAllocator().allocate(SharedStorage2Stage).peek()
        smem_ptr = lds.smem.ptr

        # ---- Stage 1: Per-row Reduce-Scatter owned by block `bid` ----
        # Block `bid` reduces rank's column shard of `row_idx in range(bid, M, grid_x)`
        # so the per-block `_signal_end_sync` orders every Stage-2 peer read without
        # any cross-block dependency.
        rank_col_start = rank * stride_row_p
        s1_iter_fn = range_constexpr if num_chunks_2s_s1 <= _MAX_REG_CHUNKS else range
        for row_idx in range(bid, M, grid_x):
            row_pack_base = row_idx * row_packs
            tmp_row_base = row_idx * stride_row_p
            for c_i in s1_iter_fn(num_chunks_2s_s1):
                loaded_s1 = []
                for sub in range_constexpr(subs_2s):
                    local_p = c_i * chunk_packs_2s + sub * tnum_gpu + lane_id
                    col = rank_col_start + local_p
                    in_b = (local_p < stride_row_p) & (col < row_packs)
                    in_idx = in_b.select(row_pack_base + col, fx.Int32(num_packs))
                    raw_reg = fx.make_rmem_tensor(_WORDS_PER_PACK, fx.Int32)
                    fx.copy(ipc_atom, fx.slice(peer_in_buf, (in_idx, None)), raw_reg)
                    loaded_s1.append((in_b, sub, fx.memref_load_vec(raw_reg)))
                for in_b, sub, raw in loaded_s1:
                    if in_b:
                        smem_slot = warp_id * chunk_packs_2s + sub * tnum_gpu + lane_id
                        fx.ptr_store(raw, smem_ptr + (smem_slot * _WORDS_PER_PACK))
                gpu.barrier()

                local_r = c_i * chunk_packs_2s + tid
                col_r = rank_col_start + local_r
                is_valid_s1 = (tid < chunk_packs_2s) & (local_r < stride_row_p) & (col_r < row_packs)
                if is_valid_s1:
                    acc = None
                    for wi in range_constexpr(world_size):
                        raw_i = fx.ptr_load(
                            smem_ptr + ((wi * chunk_packs_2s + tid) * _WORDS_PER_PACK),
                            result_type=v4i32_ty,
                        )
                        vf = _raw_to_f32(raw_i, elem_dtype)
                        acc = vf if acc is None else (acc + vf)
                    out_raw = _f32_to_elem(acc, elem_dtype).bitcast(fx.Int32)
                    out_reg = fx.make_rmem_tensor(_WORDS_PER_PACK, fx.Int32)
                    fx.memref_store_vec(out_raw, out_reg)
                    fx.copy(ipc_atom, out_reg, fx.slice(self_tmp_buf, (tmp_row_base + local_r, None)))
                if const_expr(num_chunks_2s_s1 > 1 or M > _MAX_BLOCKS):
                    gpu.barrier()

        # Drain all Stage-1 uncached scratch stores across waves before signaling peers.
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        _signal_end_sync(
            lane_i32=tid,
            rank_i32=rank,
            bid_i32=bid,
            self_sg_i64=self_sg,
            sgs_i64=sgs,
            ngpus=world_size,
        )

        # ---- Stage 2: Wave-uniform All-Gather + (Add +) RMSNorm ----
        Gamma_buf = fx.rocdl.make_buffer_tensor(Gamma, max_size=False, num_records_bytes=gamma_bytes)
        gamma_div = fx.logical_divide(Gamma_buf, fx.make_layout(gamma_vec_w, 1))
        NormOut_buf = fx.rocdl.make_buffer_tensor(NormOut, max_size=False, num_records_bytes=total_bytes)
        if const_expr(has_residual):
            ResIn_buf = fx.rocdl.make_buffer_tensor(ResidualIn, max_size=False, num_records_bytes=total_bytes)
        if const_expr(write_res_2s):
            ResOut_buf = fx.rocdl.make_buffer_tensor(ResidualOut, max_size=False, num_records_bytes=total_bytes)

        c_zero_f = fx.Float32(0.0)

        for row_idx in range(bid, M, grid_x):
            tmp_row_base = row_idx * stride_row_p
            row_norm_div = fx.logical_divide(fx.slice(NormOut_buf, (row_idx, None)), fx.make_layout(pack_elems, 1))
            if const_expr(has_residual):
                row_res_in_div = fx.logical_divide(fx.slice(ResIn_buf, (row_idx, None)), fx.make_layout(pack_elems, 1))
            if const_expr(write_res_2s):
                row_res_out_div = fx.logical_divide(
                    fx.slice(ResOut_buf, (row_idx, None)), fx.make_layout(pack_elems, 1)
                )

            thread_sumsq = c_zero_f
            add_local_2s = []
            gamma_local_2s = []

            if const_expr(use_reg_2s):
                # Issue all peer-scratch XGMI loads, local residual loads, and gamma loads
                # in one branchless pipelined VMEM burst (OOB lanes route to tmp_total_packs).
                raw_vecs = []
                res_vecs = []
                for s2_i in range_constexpr(num_iters_2s_s2):
                    col_in_owner = s2_i * tnum_gpu + lane_id
                    col = warp_id * stride_row_p + col_in_owner
                    is_valid = (col_in_owner < stride_row_p) & (col < row_packs)
                    col_safe = is_valid.select(col, 0)
                    tmp_idx = is_valid.select(tmp_row_base + col_in_owner, fx.Int32(tmp_total_packs))

                    raw_reg = fx.make_rmem_tensor(_WORDS_PER_PACK, fx.Int32)
                    fx.copy(ipc_atom, fx.slice(peer_tmp_buf, (tmp_idx, None)), raw_reg)
                    raw_vecs.append(fx.memref_load_vec(raw_reg))
                    if const_expr(has_residual):
                        res_vecs.append(load_vec(local_atom, pack_elems, elem_dtype, row_res_in_div, col_safe))
                    if const_expr(preload_gamma_2s):
                        gamma_local_2s.append(_load_gamma_f32(gamma_div, gamma_atom, weight_elem_dtype, col_safe))

                for s2_i in range_constexpr(num_iters_2s_s2):
                    col_in_owner = s2_i * tnum_gpu + lane_id
                    col = warp_id * stride_row_p + col_in_owner
                    is_valid = (col_in_owner < stride_row_p) & (col < row_packs)
                    acc = _raw_to_f32(raw_vecs[s2_i], elem_dtype)
                    if const_expr(has_residual):
                        res_v = res_vecs[s2_i]
                        res_f32 = res_v if const_expr(is_f32) else res_v.to(fx.Float32)
                        acc = acc + res_f32
                    added_e = _f32_to_elem(acc, elem_dtype)
                    add_local_2s.append(added_e)
                    added_f32 = added_e if const_expr(is_f32) else added_e.to(fx.Float32)
                    red2 = (added_f32 * added_f32).reduce(ReductionOp.ADD, fastmath=fm_fast)
                    thread_sumsq = thread_sumsq + is_valid.select(red2, c_zero_f)
                    if const_expr(write_res_2s):
                        if is_valid:
                            store_vec(local_atom, pack_elems, elem_dtype, added_e, row_res_out_div, col)
            else:
                for s2_i in range(num_iters_2s_s2):
                    col_in_owner = s2_i * tnum_gpu + lane_id
                    col = warp_id * stride_row_p + col_in_owner
                    is_valid = (col_in_owner < stride_row_p) & (col < row_packs)
                    col_safe = is_valid.select(col, 0)
                    tmp_idx = is_valid.select(tmp_row_base + col_in_owner, fx.Int32(tmp_total_packs))

                    raw_reg = fx.make_rmem_tensor(_WORDS_PER_PACK, fx.Int32)
                    fx.copy(ipc_atom, fx.slice(peer_tmp_buf, (tmp_idx, None)), raw_reg)
                    acc = _raw_to_f32(fx.memref_load_vec(raw_reg), elem_dtype)
                    if const_expr(has_residual):
                        res_v = load_vec(local_atom, pack_elems, elem_dtype, row_res_in_div, col_safe)
                        res_f32 = res_v if const_expr(is_f32) else res_v.to(fx.Float32)
                        acc = acc + res_f32
                    added_e = _f32_to_elem(acc, elem_dtype)
                    added_f32 = added_e if const_expr(is_f32) else added_e.to(fx.Float32)
                    red2 = (added_f32 * added_f32).reduce(ReductionOp.ADD, fastmath=fm_fast)
                    thread_sumsq = thread_sumsq + is_valid.select(red2, c_zero_f)
                    if is_valid:
                        store_vec(local_atom, pack_elems, elem_dtype, added_e, row_res_out_div, col)

            with fx.fastmath(fm_fast):
                sum_sq = BlockReduce(thread_sumsq, fx.ReductionOp.ADD, storage=lds.red)
            rrms = fmath.rsqrt(sum_sq * inv_h_float + eps_val, fastmath=fm_fast)

            if const_expr(use_reg_2s):
                for s2_i in range_constexpr(num_iters_2s_s2):
                    col_in_owner = s2_i * tnum_gpu + lane_id
                    col = warp_id * stride_row_p + col_in_owner
                    is_valid = (col_in_owner < stride_row_p) & (col < row_packs)
                    if is_valid:
                        added_e = add_local_2s[s2_i]
                        added_f32 = added_e if const_expr(is_f32) else added_e.to(fx.Float32)
                        if const_expr(preload_gamma_2s):
                            g_f32 = gamma_local_2s[s2_i]
                        else:
                            g_f32 = _load_gamma_f32(gamma_div, gamma_atom, weight_elem_dtype, col)
                        y_e = _f32_to_elem((added_f32 * rrms) * g_f32, elem_dtype)
                        store_vec(local_atom, pack_elems, elem_dtype, y_e, row_norm_div, col)
            else:
                for s2_i in range(num_iters_2s_s2):
                    col_in_owner = s2_i * tnum_gpu + lane_id
                    col = warp_id * stride_row_p + col_in_owner
                    is_valid = (col_in_owner < stride_row_p) & (col < row_packs)
                    if is_valid:
                        added_e = load_vec(local_atom, pack_elems, elem_dtype, row_res_out_div, col)
                        added_f32 = added_e if const_expr(is_f32) else added_e.to(fx.Float32)
                        g_f32 = _load_gamma_f32(gamma_div, gamma_atom, weight_elem_dtype, col)
                        y_e = _f32_to_elem((added_f32 * rrms) * g_f32, elem_dtype)
                        store_vec(local_atom, pack_elems, elem_dtype, y_e, row_norm_div, col)

            if const_expr(M > _MAX_BLOCKS):
                gpu.barrier()

    flat_wg_size_attr = f"{threads},{threads}"

    @flyc.jit
    def run_1stage(
        rank: Int32,
        self_sg: Int64,
        sg_ptrs: fx.Tensor,
        in_ptrs: fx.Tensor,
        ResidualIn: fx.Tensor,
        Gamma: fx.Tensor,
        NormOut: fx.Tensor,
        ResidualOut: fx.Tensor,
        eps_val: Float32,
        stream: Stream = Stream(None),
    ):
        allreduce_rmsnorm_1stage(
            rank,
            self_sg,
            sg_ptrs,
            in_ptrs,
            ResidualIn,
            Gamma,
            NormOut,
            ResidualOut,
            eps_val,
            value_attrs={"rocdl.flat_work_group_size": flat_wg_size_attr},
        ).launch(grid=(grid_x, 1, 1), block=(threads, 1, 1), stream=stream)

    @flyc.jit
    def run_2stage(
        rank: Int32,
        self_sg: Int64,
        sg_ptrs: fx.Tensor,
        in_ptrs: fx.Tensor,
        tmp_ptrs: fx.Tensor,
        ResidualIn: fx.Tensor,
        Gamma: fx.Tensor,
        NormOut: fx.Tensor,
        ResidualOut: fx.Tensor,
        eps_val: Float32,
        stream: Stream = Stream(None),
    ):
        allreduce_rmsnorm_2stage(
            rank,
            self_sg,
            sg_ptrs,
            in_ptrs,
            tmp_ptrs,
            ResidualIn,
            Gamma,
            NormOut,
            ResidualOut,
            eps_val,
            value_attrs={"rocdl.flat_work_group_size": flat_wg_size_attr},
        ).launch(grid=(grid_x, 1, 1), block=(threads, 1, 1), stream=stream)

    arch_tag = arch.replace("-", "_")
    res_tag = f"r{int(has_residual)}s{int(store_reduced)}"
    _suffix = f"_M{M}_H{H}_{dtype_str}_w{weight_dtype_str}_ws{world_size}_t{threads}_{res_tag}_{arch_tag}"
    run_1stage.func.__name__ = f"run_ar_rmsnorm_1stage{_suffix}"
    run_2stage.func.__name__ = f"run_ar_rmsnorm_2stage{_suffix}"

    return {
        "run_1stage": run_1stage,
        "run_2stage": run_2stage,
        "grid_x": grid_x,
        "needs_res_scratch_1stage": (not use_reg_1s) and (not has_residual) and (not store_reduced),
        "needs_res_scratch_2stage": (not use_reg_2s) and (not has_residual) and (not store_reduced),
        "tmp_total_bytes": tmp_total_bytes,
    }


__all__ = ["make_allreduce_rmsnorm_kernels"]
