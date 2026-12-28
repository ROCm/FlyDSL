# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Stage 2. Schedule the FMHA hot loop while keeping FlyDSL control flow and arithmetic.

Start with prepare_product for FP8 packing and V reads. Then follow product
and step to see how PV and QK overlap LDS reads and K/V prefetches.
Run this file on gfx950 or use --compile-only for offline compilation.
"""

import argparse
import math
import os
from pathlib import Path

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.expr.rocdl.experimental.inst import ScheduleMode, ScheduleRegion, cdna4

DIM, BLOCK_M, BLOCK_N, THREADS = 128, 256, 64, 512
Q_BYTES, K_BYTES, V_BYTES = DIM * 2, DIM * 2, DIM
K_SLOT_BYTES, V_SLOT_BYTES = 0x4100, 0x2080
ALPHA = 1.0 / math.sqrt(DIM)
# One BF16 exponent step spans 128 codes in the unsigned 16-bit packing.
EXP_SCALE = 65535.0 / 128.0
Q_SCALE = ALPHA * math.log2(math.e) / EXP_SCALE
FP8_BIAS, FP8_BOUND = 16252.125 / 65535.0, 17248.0 / 65535.0
V_ROW_BITS = (4, 3, 5, 1, 2)


@flyc.kernel
def fmha(
    q: fx.Pointer,
    k: fx.Pointer,
    v: fx.Pointer,
    out: fx.Pointer,
    lse: fx.Pointer,
    scale: fx.Pointer,
    heads: fx.Int32,
    rows: fx.Int32,
    kv_length: fx.Int32,
):
    tile = fx.block_idx.x * BLOCK_M
    head = fx.Int64(fx.block_idx.z) * heads + fx.block_idx.y
    q_start, kv_start = head * rows * DIM, head * kv_length * DIM
    tid = fx.thread_idx.x
    lane = tid & 63
    wave = fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type, tid >> 6))
    r = Registers()
    r.length = kv_length
    r.full_end = kv_length & -BLOCK_N
    r.column[0] = 0
    r.lane_column = (lane >> 5) * 4

    # Bound each DMA to one head so a partial KV tile reads zeros past its end.
    q_buf = fx.rocdl.make_buffer_ptr(fx.recast_iter(fx.Int8, q + q_start), rows * Q_BYTES)
    r.k = fx.rocdl.make_buffer_ptr(fx.recast_iter(fx.Int8, k + kv_start), kv_length * K_BYTES)
    r.v = fx.rocdl.make_buffer_ptr(fx.recast_iter(fx.Int8, v + kv_start), kv_length * V_BYTES)
    v_scale = scale[0]

    # Track the first row maximum and any later exponent shifts.
    r.peak[0] = -math.inf
    r.total[0], r.correction[0] = 0.0, 0.0

    # A sparse matrix of FP8 ones lets SMFMAC accumulate the row sums.
    ones = ((lane & 3) < 2).select(0x38383838, 0)
    for i in fx.range_constexpr(4):
        r.sparse[i] = ((lane & 4) == (i // 2) * 4).select(ones, 0)
    r.index = ((lane & 3) == 1).select(fx.Int32(0xEEEEEEEE), 0x44444444)

    # Prefetch Q into LDS while clearing the four PV accumulators.
    query_row = tile + wave * 2 + ((lane >> 3) & 1) + (lane >> 4) * 32
    query_start = query_row * Q_BYTES + (lane & 7) * 16
    q_dst = 0x8200 + wave * 0x408
    for half in fx.range_constexpr(2):
        for i in fx.range_constexpr(4):
            offset = query_start + (half * 128 + (i % 2) * 16) * Q_BYTES + (i // 2) * 128
            prefetch(r, q_buf, q_dst + (half * 4 + i) * 0x2040, offset)
            if fx.const_expr(half == 0):
                r.output_tiles[i].fill(0.0)

    # LDS read offsets within the first slot. K and V alternate between two slots.
    half_wave = lane >> 5
    q_lds = 0x8200 + (wave & 3) * 0x100 + (wave >> 2) * 0x8100
    q_lds = q_lds + ((lane & 31) >> 1) * 0x408 + (lane & 1) * 128 + half_wave * 16
    k_lds = ((lane & 31) >> 3) * 0x820 + ((lane >> 2) & 1) * 256
    k_lds = k_lds + ((lane >> 1) & 1) * 0x410 + (lane & 1) * 128 + half_wave * 16
    v_lds = 0x8200 + ((lane >> 2) & 3) * 0x820 + ((lane >> 1) & 1) * 128
    v_lds = v_lds + (lane & 1) * 8 + ((lane >> 4) & 1) * 16 + half_wave * 0x410
    r.k_src, r.v_src = k_lds, v_lds

    # Global offsets and DMA destinations for K and V.
    kv_col = (lane & 7) * 16
    k_row = (lane >> 5) * 32 + ((lane >> 4) & 1) * 4 + ((lane >> 3) & 1)
    k_row = k_row + (wave & 1) * 2 + ((wave >> 1) & 1) * 8 + (wave >> 2) * 16
    v_group = (wave << 3) + (lane >> 3)
    v_row = v_group & 1
    for dest, bit in enumerate(V_ROW_BITS, 1):
        v_row = v_row | (((v_group >> bit) & 1) << dest)
    r.k_offset = k_row * K_BYTES + kv_col
    r.v_offset = v_row * V_BYTES + kv_col
    r.k_dst, r.v_dst = wave * 0x410, 0x8200 + wave * 0x410

    if kv_length != 0:
        for half in fx.range_constexpr(2):
            prefetch(r, r.k, r.k_dst + half * 0x2080, r.k_offset + half * 128)
        fx.rocdl.cdna4.s_waitcnt(vmcnt=2)
        fx.rocdl.s_barrier()
        # Keep the 64-bit reads separate on the 0x408-byte padded Q rows.
        query_pairs = groups(r.query, 2)
        for i in fx.range_constexpr(2):
            for j in fx.range_constexpr(8):
                addr = r.lds + q_lds + i * 0x4080 + 32 * (j // 2) + 8 * (j % 2)
                query_pairs.ref(None, 8 * i + j).store(fx.generic_load(addr, dtype=fx.Int32x2, volatile=True))
        fx.rocdl.cdna4.s_waitcnt(vmcnt=0)
        fx.rocdl.s_barrier()
        for j in fx.range_constexpr(8):
            read_key_pair(r, 0, j)
        fx.rocdl.cdna4.s_waitcnt(lgkmcnt=0)
        fx.rocdl.s_barrier()

        # Overlap the first QK product with the next K and the first V.
        query = groups(r.query, 4, fx.BFloat16)
        keys = groups(r.keys, 4, fx.BFloat16)
        scores = groups(r.scores[0], 16, fx.Float32)
        for col in fx.range_constexpr(2):
            score = scores.ref(None, col)
            score.fill(0.0)
            for j in fx.range_constexpr(8):
                key = keys.ref(None, col * 8 + j)
                fx.gemm(r.qk, score, key, query.ref(None, j), score)
                issue = 8 * col + j
                if fx.const_expr(issue == 0 or issue == 2):
                    half = issue // 2
                    prefetch(r, r.k, r.k_dst + K_SLOT_BYTES + half * 0x2080, r.k_offset + half * 128, BLOCK_N * K_BYTES)
                elif fx.const_expr(issue == 4):
                    prefetch(r, r.v, r.v_dst, r.v_offset)

        if r.column[0] >= r.full_end:
            mask_tail(r, 0)
        with ScheduleRegion(mode=ScheduleMode.Manual):
            more = prepare_product(r, 0, first=True)
        if more:
            fx.rocdl.cdna4.s_waitcnt(vmcnt=0)
            fx.rocdl.s_barrier()
            read_values(r, 0, 0, 2)
            fx.rocdl.s_setprio(1)
            if wave < 4:
                pipeline(r, prefetch_k=True)
            else:
                pipeline(r, prefetch_k=False)
        else:
            drain(r, 0)

    # Recover the natural-log LSE and normalize the four output tiles.
    total = r.total[0]
    reciprocal = fx.Float32(fx.rocdl.rcp(fx.Float32.ir_type, total))
    normalizer = (total == 0.0).select(0.0, reciprocal)
    ln2 = fx.Float32(math.log(2.0))
    log_sum = fx.fma(fx.log2(total) + r.correction[0], ln2, r.peak[0] * ALPHA) - ln2
    row = tile + wave * 32
    out_offset = (row + (lane & 15)) * DIM + ((lane >> 4) & 1) * 16 + (lane >> 5) * 8
    out_head = out + q_start
    for i, acc in enumerate(r.output_tiles):
        packed = fx.make_rmem_tensor(8, fx.Int32)
        values = (acc.load() * v_scale) * normalizer
        packed.store(values.to(fx.BFloat16).bitcast(fx.Int32))
        for half in fx.range_constexpr(2):
            for j in fx.range_constexpr(2):
                word = 4 * half + j
                pair = cdna4.V_PERMLANE32_SWAP_B32(packed[word], packed[word + 2])
                packed[word], packed[word + 2] = pair[0], pair[1]
        for j in fx.range_constexpr(4):
            pair = cdna4.V_PERMLANE16_SWAP_B32(packed[j], packed[j + 4])
            packed[j], packed[j + 4] = pair[0], pair[1]
        for half in fx.range_constexpr(2):
            data = groups(packed, 4).ref(None, half)
            dst = out_head + out_offset + half * 16 * DIM + i * 32
            dst.store(data.load().bitcast(fx.BFloat16))
    lse[head * rows + row + (lane & 31)] = (log_sum >= normalizer).select(log_sum, normalizer)
    fx.rocdl.cdna4.s_waitcnt(vmcnt=0)
    fx.rocdl.cdna4.s_waitcnt(lgkmcnt=0)


@flyc.jit
def pipeline(r, prefetch_k):
    """Process a pair of alternating buffers. Either one can hold the last tile."""
    if not prefetch_k:
        fx.rocdl.s_barrier()

    # The initial step consumes PV in slot 0 and leaves QK scores in slot 1.
    step(r, 0, prefetch_k)
    more = fx.Boolean(True)
    while more:
        for slot in fx.range_constexpr(2):
            if more:
                phase = 1 - slot
                if r.column[0] >= r.full_end:
                    mask_tail(r, phase)

                logits = r.scores[phase]
                fx.rocdl.s_setprio(0)
                left, right = logits[0], logits[16]
                for i in fx.range_constexpr(1, 16):
                    left = fx.maxnumf(left, logits[i])
                    right = fx.maxnumf(right, logits[16 + i])
                peak = fx.maxnumf(left, right)
                # Rescale the whole wave if any active lane exceeds the FP8 bound.
                if fx.Int64(fx.rocdl.ballot(fx.Int64.ir_type, peak > FP8_BOUND)) != 0:
                    row_peak = fx.maxnumf(peak, fx.shuffle_xor(peak, 32, 64))
                    delta = (row_peak > FP8_BOUND).select(row_peak - FP8_BIAS, 0.0)
                    for i in fx.range_constexpr(32):
                        logits[i] = logits[i] - delta
                    shift = -EXP_SCALE * delta
                    correction, total, bias = r.correction, r.total, r.bias
                    correction[0] = correction[0] - shift
                    factor = fx.exp2(shift)
                    for acc in r.output_tiles:
                        acc.store(acc.load() * factor)
                    total[0] = total[0] * factor
                    bias[0] = bias[0] - delta

                with ScheduleRegion(mode=ScheduleMode.Manual):
                    more = prepare_product(r, phase)
                if prefetch_k:
                    # Pair with the V waves before they reuse the LDS slot.
                    fx.rocdl.s_barrier()
                if more:
                    step(r, phase, prefetch_k)
                else:
                    drain(r, phase)
                    if prefetch_k:
                        fx.rocdl.s_barrier()


def step(r, phase, prefetch_k):
    """Accumulate PV, then interleave the next QK product with split K/V prefetches."""
    with ScheduleRegion(mode=ScheduleMode.Manual):
        product(r, phase, waits=(4, 4, 4, 4))
        query = groups(r.query, 4, fx.BFloat16)
        keys = groups(r.keys, 4, fx.BFloat16)
        scores = groups(r.scores[1 - phase], 16, fx.Float32)
        next_column = r.column[0] + BLOCK_N
        for j, wait in enumerate((4, 6, 8, 8, 6, 4, 2, 0)):
            cdna4.S_WAITCNT(lgkmcnt=wait)
            for col in range(2):
                dst = scores.ref(None, col)
                acc = scores.ref(None, 1) if j == 0 else dst
                key = keys.ref(None, col * 8 + j)
                cdna4.V_MFMA_F32_32X32X16_BF16(key, query.ref(None, j), acc, out=dst)

                issue = 2 * j + col
                if issue < 5:
                    read_key_pair(r, 1 - phase, issue + 3)
                elif prefetch_k:
                    if issue in (5, 6, 9, 10):
                        group, half = divmod(issue - 5, 4)
                        dst_lds = r.k_dst + phase * K_SLOT_BYTES + group * 0x1040 + half * 0x2080
                        offset = r.k_offset + group * 16 * K_BYTES + half * 128
                        cdna4.BUFFER_LOAD_DWORDX4_LDS(r.k, r.lds + dst_lds, offset, next_column * K_BYTES)
                elif issue in (5, 7):
                    if issue == 5:
                        # All waves must finish reading V before tile n + 2 overwrites tile n.
                        cdna4.S_WAITCNT(lgkmcnt=0)
                        cdna4.S_BARRIER()
                    group = (issue - 5) // 2
                    dst_lds = r.v_dst + phase * V_SLOT_BYTES - group * 0x1040
                    offset = r.v_offset - group * 8 * V_BYTES
                    cdna4.BUFFER_LOAD_DWORDX4_LDS(r.v, r.lds + dst_lds, offset, next_column * V_BYTES)
        cdna4.S_BARRIER()


def drain(r, phase):
    with ScheduleRegion(mode=ScheduleMode.Manual):
        product(r, phase, drain=True, waits=(4, 4, 4, 0))


def mask_tail(r, phase):
    count = r.length - r.column[0] - r.lane_column
    scores = r.scores[phase]
    for i in range(32):
        key = i // 4 * 8 + i % 4
        scores[i] = (count > key).select(scores[i], -math.inf)


def prepare_product(r, phase, *, first=False):
    """Pack scores into FP8 and seed the second accumulator of the next QK fragment."""
    scores = r.scores[phase]
    if first:
        r.column[0] = r.column[0] + BLOCK_N
        left, right = scores[0], scores[16]
        for i in range(1, 16):
            left = fx.maxnumf(left, scores[i])
            right = fx.maxnumf(right, scores[16 + i])
        peak = fx.maxnumf(left, right)
        peak = fx.maxnumf(peak, fx.shuffle_xor(peak, 32, 64))
        r.peak[0] = peak
        r.bias[0] = FP8_BIAS - peak * Q_SCALE
        for i in range(32):
            scores[i] = fx.fma(scores[i], fx.Float32(Q_SCALE), r.bias[0])

    # Interpret the two normalized 16-bit codes as BF16 before converting to FP8.
    pairs = groups(scores, 1, fx.Int16)
    for i in range(16):
        cdna4.V_CVT_PKNORM_U16_F32(scores.ref(2 * i), scores.ref(2 * i + 1), out=pairs.ref(None, i))
    for i in range(8):
        dst = pairs.ref(None, i)
        cdna4.V_CVT_SCALEF32_PK_FP8_BF16(dst, pairs.ref(None, 2 * i), 0.5, False, out=dst)
        cdna4.V_CVT_SCALEF32_PK_FP8_BF16(dst, pairs.ref(None, 2 * i + 1), 0.5, True, out=dst)

    if first:
        # Scale Q once so later QK products can use the broadcast bias directly.
        query = groups(r.query, 4, fx.BFloat16)
        for i in range(8):
            frag = query.ref(None, i)
            frag.store((frag.load().to(fx.Float32) * Q_SCALE).to(fx.BFloat16))
    next_scores = groups(r.scores[1 - phase], 16, fx.Float32)
    # Broadcast eight pairs so the QK accumulator can be initialized two words at a time.
    pair = fx.full(2, r.bias[0], fx.Float32).bitcast(fx.Int64)[0]
    broadcast = fx.full(8, pair, fx.Int64)
    next_scores.ref(None, 1).store(broadcast.bitcast(fx.Float32))

    if first:
        cdna4.S_WAITCNT(vmcnt=0)
        cdna4.S_BARRIER()
        read_values(r, phase, 0, 4)
        cdna4.S_WAITCNT(lgkmcnt=0)
        cdna4.S_BARRIER()
        cdna4.BUFFER_LOAD_DWORDX4_LDS(r.v, r.lds + r.v_dst + V_SLOT_BYTES, r.v_offset, BLOCK_N * V_BYTES)
    else:
        read_values(r, phase, 0, 2)
        r.column[0] = r.column[0] + BLOCK_N
        cdna4.S_WAITCNT(vmcnt=0)
    more = r.column[0] < r.length
    if not first:
        cdna4.S_SETPRIO(1)
        cdna4.S_BARRIER()
    return more


def product(r, phase, *, waits, drain=False):
    """Interleave the sparse row sum and four PV MFMAs with LDS reads for the next QK tile."""
    prob = groups(r.scores[phase], 8, fx.Float8E4M3FN).ref(None, 0)
    values = groups(r.values, 8, fx.Float8E4M3FN)
    sparse = groups(r.sparse, 4, fx.Float8E4M3FN).ref(None, 0)
    partial = fx.make_rmem_tensor(4, fx.Float32)
    partial.fill(0.0)
    cdna4.V_SMFMAC_F32_16X16X128_FP8_FP8(sparse, prob, partial, r.index, out=partial)
    for j, acc in enumerate(r.output_tiles):
        cdna4.S_WAITCNT(lgkmcnt=waits[j])
        cdna4.V_MFMA_F32_32X32X64_F8F6F4(values.ref(None, j), prob, acc, out=acc)
        if j < 2:
            read_values(r, phase, j + 2, j + 3)
        elif not drain:
            for i in ((0, 1) if j == 2 else (2,)):
                read_key_pair(r, 1 - phase, i)
    r.total[0] = r.total[0] + (partial[0] + partial[1])


def read_key_pair(r, phase, j):
    keys = groups(r.keys, 4)
    base = phase * K_SLOT_BYTES + (j // 4) * 0x2080 + (j % 4) * 32
    for col in range(2):
        cdna4.DS_READ_B128(r.lds + r.k_src, force=True, offset=base + col * 512, out=keys.ref(None, col * 8 + j))


def read_values(r, phase, begin, end):
    tiles = groups(r.values, 2)
    addr = r.lds + r.v_src
    for tile in range(begin, end):
        for j in range(4):
            offset = phase * V_SLOT_BYTES + 32 * tile + 256 * j
            cdna4.DS_READ_B64_TR_B8(addr, force=True, offset=offset, out=tiles.ref(None, 4 * tile + j))


def prefetch(r, src, dst, offset, base=0):
    chunk = fx.make_layout(1, 1)
    fx.copy(r.dma, (src + offset).view(chunk), (r.lds + dst).view(chunk), soffset=fx.Int32(base))


def groups(tensor, width, dtype=fx.Int32):
    """View the same registers in groups of `width` 32-bit words, with elements of the requested type."""
    count = fx.size(tensor).get_static_leaf_int
    elements = width * 32 // dtype.width
    layout = fx.make_layout((elements, count // width), (1, elements))
    return fx.recast_iter(dtype, tensor.iter).view(layout)


class Registers:
    """Register fragments and state shared by the two alternating KV slots."""

    def __init__(self):
        self.lds = fx.SharedAllocator().allocate(fx.Array[fx.Int8, 163840], alignment=16).peek().ptr
        self.dma = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS(128), 128)
        self.qk = fx.make_mma_atom(fx.rocdl.cdna4.MFMA(32, 32, 16, fx.BFloat16))

        self.column = fx.make_rmem_tensor(1, fx.Int32)
        self.peak, self.bias, self.total, self.correction = (fx.make_rmem_tensor(1, fx.Float32) for _ in range(4))
        self.sparse = fx.make_rmem_tensor(4, fx.Int32)
        self.query = fx.make_rmem_tensor(32, fx.Int32)
        self.keys = fx.make_rmem_tensor(64, fx.Int32)
        self.values = fx.make_rmem_tensor(32, fx.Int32)
        self.scores = (fx.make_rmem_tensor(32, fx.Float32), fx.make_rmem_tensor(32, fx.Float32))
        self.output_tiles = [fx.make_rmem_tensor(16, fx.Float32) for _ in range(4)]


@flyc.jit
def launch(
    q: fx.Pointer,
    k: fx.Pointer,
    v: fx.Pointer,
    out: fx.Pointer,
    lse: fx.Pointer,
    scale: fx.Pointer,
    batch: fx.Int32,
    heads: fx.Int32,
    rows: fx.Int32,
    kv_length: fx.Int32,
    stream: fx.Stream = fx.Stream(None),
):
    """Launch contiguous HD128 attention. The batch count only sets grid.z."""
    # Flush FP32 subnormals as in the expert kernel.
    attrs = {
        "llvm.denormal_fpenv": ir.Attribute.parse(
            "#llvm.denormal_fpenv<default_output_mode = ieee, default_input_mode = ieee, "
            "float_output_mode = preservesign, float_input_mode = preservesign>"
        )
    }
    fmha(q, k, v, out, lse, scale, heads, rows, kv_length, value_attrs=attrs).launch(
        grid=(rows // BLOCK_M, heads, batch), block=(THREADS, 1, 1), stream=stream
    )


def example_inputs(batch, heads, m, n, device):
    q = torch.randn(batch, heads, m, DIM, dtype=torch.bfloat16, device=device)
    k = torch.randn(batch, heads, n, DIM, dtype=torch.bfloat16, device=device)
    v = torch.randn(batch, heads, n, DIM, device=device).to(torch.float8_e4m3fn)
    out = torch.full_like(q, math.nan)
    lse = torch.full((batch, heads, m), math.nan, device=device, dtype=torch.float32)
    scale = torch.ones(1, device=device, dtype=torch.float32)
    return q, k, v, out, lse, scale


def check_result(q, k, v, out, lse, scale):
    """Compare all rows against FP32 attention, one query tile at a time."""
    kt = k.float().transpose(-2, -1)
    values = v.float() * scale
    error = torch.zeros((), device=q.device)
    norm = torch.zeros_like(error)
    lse_error = torch.zeros_like(error)
    for start in range(0, q.size(2), BLOCK_M):
        rows = slice(start, start + BLOCK_M)
        scores = (q[:, :, rows].float() @ kt) / math.sqrt(DIM)
        expected = scores.softmax(-1) @ values
        error += (out[:, :, rows] - expected).square().sum()
        norm += expected.square().sum()
        lse_error = torch.maximum(lse_error, (lse[:, :, rows] - scores.logsumexp(-1)).abs().max())
    relative_l2 = (error / norm).sqrt().item()
    print(f"Relative L2 {relative_l2:.4%}  max LSE error {lse_error.item():.5f}")
    if not (relative_l2 < 0.05 and lse_error.item() < 0.1):
        raise AssertionError("FMHA exceeds the BF16/FP8 tolerance")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--length", type=int, default=2048, help="query length, a multiple of 256")
    parser.add_argument("--kv-length", type=int, help="defaults to the query length")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--compile-only", action="store_true", help="export a dynamic gfx950 launcher without a GPU")
    parser.add_argument("--dump-dir", type=Path, help="write the code object and the FlyDSL launcher here")
    args = parser.parse_args()
    m = args.length
    n = args.kv_length if args.kv_length is not None else m
    if min(args.batch, args.heads, m, n, args.iterations) <= 0 or m % BLOCK_M:
        parser.error("sizes must be positive and query length must be a multiple of 256")
    if args.compile_only:
        os.environ["FLYDSL_GPU_ARCH"] = "gfx950"
    elif (
        not torch.version.hip
        or not torch.cuda.is_available()
        or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")
    ):
        parser.error("execution requires gfx950, use --compile-only for cross-compilation")

    # Typed null pointers declare the ABI without allocating example tensors.
    dtypes = (fx.BFloat16, fx.BFloat16, fx.Float8E4M3FN, fx.BFloat16, fx.Float32, fx.Float32)
    pointers = tuple(flyc.from_c_void_p(dtype, None) for dtype in dtypes)
    shape = (args.batch, args.heads, m, n)
    compiled = flyc.compile(launch, *pointers, *shape, fx.Stream(None), compile_only=True)
    if args.dump_dir is not None or args.compile_only:
        directory = args.dump_dir or Path("build-inst-isa/progressive/hot_loop")
        directory.mkdir(parents=True, exist_ok=True)
        (binary,) = compiled.binaries().values()
        (directory / "fmha.hsaco").write_bytes(binary)
        compiled.export_to_c(str(directory), "fmha")
        print(directory / "fmha.o")
    if args.compile_only:
        return

    torch.manual_seed(42)
    inputs = example_inputs(*shape, "cuda")
    stream = torch.cuda.current_stream()
    addresses = tuple(tensor.data_ptr() for tensor in inputs)
    launch_args = (*addresses, *shape, stream)
    compiled(*launch_args)
    check_result(*inputs)
    for _ in range(10):
        compiled(*launch_args)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record(stream)
    for _ in range(args.iterations):
        compiled(*launch_args)
    end.record(stream)
    end.synchronize()
    us = start.elapsed_time(end) * 1000 / args.iterations
    print(f"hot_loop  B={args.batch} H={args.heads} Q={m} KV={n}  {us:.2f} us/launch")


if __name__ == "__main__":
    main()
