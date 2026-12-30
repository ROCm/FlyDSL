# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Stage 3. Reproduce the expert gfx950 HD128 kernel with explicit instructions.

The pipeline matches stage 2. This stage also fixes register placement and basic block order.
Compare the arithmetic below with the functions of the same name in 02-fmha_hot_loop.py.
Run this file on gfx950 or use --compile-only for offline compilation.
Use --reference-order for offline comparison without the V reuse barrier.

Reference AITER kernel
https://github.com/ROCm/aiter/blob/a29547a2f8a986c90b9173fcf13769f6b3cf0502/hsa/gfx950/fmha_v4_fwd/fwd_hd128_bf16fp8.co

To reproduce the [full disassembly](../../../build-isa/fwd_hd128_bf16fp8.s),
download the code object into build-isa/ and run the following command there.

    llvm-objdump -d fwd_hd128_bf16fp8.co > fwd_hd128_bf16fp8.s
"""

import argparse
import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import cf, llvm, scf
from flydsl.experimental import register_allocation as reg
from flydsl.expr.rocdl.experimental.inst import ScheduleMode, ScheduleRegion, cdna4
from flydsl.expr.typing import as_ir_value

DIM, BLOCK_M, THREADS = 128, 256, 512
V_SLOT_BYTES = 0x2080
V_ROW_BITS = (4, 3, 5, 1, 2)


@dataclass(frozen=True)
class CompileOptions:
    reference_order: bool = False
    requests: list = field(default_factory=list, compare=False, repr=False)


@flyc.kernel
def fmha(params, options: fx.Constexpr):
    """Read the launch arguments via s[0:1] at the byte offsets used by AITER."""
    r = Registers()

    with ScheduleRegion(mode=ScheduleMode.Manual) as region:
        blocks = Blocks(sync_v=not options.reference_order)

        with ir.InsertionPoint(blocks.entry):
            high = r.args.ref(1)
            cdna4.S_AND_B32(high, 0xFFFF, out=high)
            # TODO Consider a simpler way to load kernel arguments into their assigned registers.
            for name, offset in ARGUMENTS.items():
                dst = getattr(r, name)
                if fx.const_expr(name in ("o", "q", "k", "v", "lse")):
                    cdna4.S_LOAD_DWORDX2(r.args, soffset=offset, out=groups(dst, 2).ref(None, 0))
                elif fx.const_expr(name in ("lengths", "v_scale")):
                    cdna4.S_LOAD_DWORDX2(r.args, soffset=offset, out=dst)
                else:
                    cdna4.S_LOAD_DWORD(r.args, soffset=offset, out=dst)

            y, z, wave = r.col, r.q_src[0], r.q_src[1]
            cdna4.V_LSHRREV_B32(10, r.lane, out=y)
            cdna4.V_LSHRREV_B32(10, y, out=z)
            for x in (z, y, r.lane):
                cdna4.V_AND_B32(0x3FF, x, out=x)
            cdna4.V_LSHRREV_B32(6, r.lane, out=wave)
            cdna4.V_AND_B32(63, r.lane, out=r.lane)
            for x in (r.tile, r.head, r.batch):
                cdna4.S_MOV_B32(x, out=x)
            cdna4.V_READFIRSTLANE_B32(wave, out=r.wave)
            cdna4.S_WAITCNT(lgkmcnt=0)
            cdna4.S_LOAD_DWORD(r.v_scale, soffset=0, out=r.v_scale.ref(0))
            branch(cdna4.S_CMP_EQ_U64(doubleword(r.lengths), 0), blocks.setup, blocks.variable)

        # TODO Consider a simpler way to express the optional per-batch length update.
        with ir.InsertionPoint(blocks.variable):
            high = r.lengths.ref(1)
            cdna4.S_AND_B32(high, 0xFFFF, out=high)
            cdna4.S_MOV_B32(r.length, out=r.mid)
            cdna4.S_LSHL_B32(r.batch, 2, out=r.lo)
            cdna4.S_LOAD_DWORD(r.lengths, soffset=r.lo, out=r.length)
            cdna4.S_WAITCNT(lgkmcnt=0)
            cdna4.S_MIN_U32(r.length, r.mid, out=r.length)
            jump(blocks.setup)

        with ir.InsertionPoint(blocks.setup):
            # Limit each buffer to one head before applying the batch and head offsets.
            for count, stride, desc in (
                (r.rows, r.q_stride, r.q),
                (r.rows, r.o_stride, r.o),
                (r.length, r.k_stride, r.k),
                (r.length, r.v_stride, r.v),
                (r.rows, 4, r.lse),
            ):
                cdna4.S_MUL_I32(count, stride, out=r.lo)
                cdna4.S_MOV_B32(r.lo, out=desc.ref(2))
            for desc in (r.o, r.q, r.k, r.v, r.lse):
                cdna4.S_MOV_B32(0x20000, out=desc.ref(3))
            for desc in (r.o, r.q, r.k, r.v, r.lse):
                high = desc.ref(1)
                cdna4.S_AND_B32(high, 0xFFFF, out=high)
            cdna4.S_NOP(0)
            cdna4.S_NOP(0)
            cdna4.S_MOV_B32(r.head, out=r.dividend)
            cdna4.S_MOV_B32(r.ratio, out=r.divisor)
            divide(r, r.dividend, r.divisor, r.kv_head)
            cdna4.S_MOV_B32(0, out=r.k_base)
            cdna4.S_MOV_B32(0, out=r.v_base)
            cdna4.S_MUL_I32(64, r.k_stride, out=r.k_step)
            cdna4.S_MUL_I32(64, r.v_stride, out=r.v_step)
            advance(r, r.q, r.head, r.q_head, r.q_batch)
            advance(r, r.o, r.head, r.o_head, r.o_batch)
            cdna4.S_MUL_I32(r.heads, r.lse_head, out=r.lo)
            cdna4.S_MUL_I32(r.batch, r.lo, out=r.lo)
            cdna4.S_MUL_I32(r.head, r.lse_head, out=r.mid)
            cdna4.S_NOP(0)
            cdna4.S_ADD_I32(r.lo, r.mid, out=r.lo)
            add_address(r.lse, r.lo, 0)
            advance(r, r.k, r.kv_head, r.k_head, r.k_batch)
            advance(r, r.v, r.kv_head, r.v_head, r.v_batch)

            # Set up the running maximum and the base-2 softmax scale.
            x, y, z, w = (r.work.ref(i) for i in fx.range_constexpr(4))
            xf, yf, peak = floats(x), floats(y), r.peak
            cdna4.S_MOV_B32(0, out=r.column)
            cdna4.S_MOV_B32(64, out=r.width)
            cdna4.S_MOV_B32(0x3FB8AA3B, out=r.log2e)
            cdna4.V_MOV_B32(0xFF800000, out=r.fallback)
            cdna4.S_LSHR_B32(r.length, 6, out=r.full_end)
            cdna4.S_LSHL_B32(r.full_end, 6, out=r.full_end)
            cdna4.V_LSHRREV_B32(5, r.lane, out=x)
            cdna4.V_MUL_I32_I24_e32(4, x, out=r.col)
            cdna4.S_MOV_B32(r.length, out=r.limit)
            cdna4.S_MOV_B32(0, out=r.consumed)
            cdna4.V_MOV_B32(r.log2e, out=y)
            cdna4.V_MOV_B32(r.alpha, out=x)
            cdna4.V_MUL_F32(r.log2e, x, out=xf)
            cdna4.V_RCP_F32(y, out=yf)
            cdna4.V_MOV_B32(0xFF7FFFFF, out=peak)
            for dst in (r.delta, r.total, r.correction):
                cdna4.V_MOV_B32(0, out=dst)
            cdna4.V_READFIRSTLANE_B32(x, out=r.temperature)
            cdna4.V_READFIRSTLANE_B32(y, out=r.ln2)
            cdna4.V_RCP_F32(x, out=xf)
            cdna4.S_NOP(1)
            cdna4.V_MUL_F32(peak, x, out=xf)
            cdna4.V_MAX_F32(peak, x, out=floats(peak))

            # A sparse matrix of FP8 ones lets SMFMAC accumulate the row sums.
            cdna4.V_MOV_B32(0x38383838, out=x)
            cdna4.V_AND_B32(3, r.lane, out=y)
            cdna4.V_CMP_LT_U32_e64(y, 2, out=r.mask)
            cdna4.V_CNDMASK_B32_e64(0, x, r.mask, out=z)
            cdna4.V_AND_B32(4, r.lane, out=w)
            cdna4.V_CMP_EQ_U32_e64(0, w, out=r.mask)
            for i in fx.range_constexpr(2):
                cdna4.V_CNDMASK_B32_e64(0, z, r.mask, out=r.sparse.ref(i))
            for i in fx.range_constexpr(2):
                cdna4.V_CNDMASK_B32_e64(z, 0, r.mask, out=r.sparse.ref(i + 2))
            cdna4.V_MOV_B32(0x44444444, out=r.index)
            cdna4.V_MOV_B32(0xEEEEEEEE, out=x)
            cdna4.V_AND_B32(3, r.lane, out=y)
            cdna4.V_CMP_EQ_U32_e64(1, y, out=r.mask)
            cdna4.V_CNDMASK_B32_e64(r.index, x, r.mask, out=r.index)

            # Prefetch Q into LDS while clearing the four PV accumulators.
            a, b, c, d = r.offsets
            cdna4.S_MUL_I32(r.tile, r.tile_bytes, out=r.tile_offset)
            cdna4.V_LSHRREV_B32(3, r.lane, out=x)
            cdna4.V_AND_B32(1, x, out=y)
            cdna4.V_MUL_I32_I24_e32(r.q_stride, y, out=y)
            cdna4.V_LSHRREV_B32(1, x, out=z)
            cdna4.V_MUL_I32_I24_e32(r.q_stride, z, out=z)
            cdna4.V_MUL_I32_I24_e32(32, z, out=z)
            cdna4.V_AND_B32(7, r.lane, out=x)
            cdna4.V_LSHLREV_B32(4, x, out=x)
            cdna4.S_MUL_I32(r.wave, r.q_stride, out=r.lo)
            cdna4.S_MUL_I32(2, r.lo, out=r.lo)
            cdna4.S_ADD_U32(r.tile_offset, r.lo, out=r.lo)
            cdna4.V_ADD_U32(r.lo, x, out=a)
            cdna4.V_ADD_U32(y, a, out=a)
            cdna4.V_ADD_U32(z, a, out=a)
            cdna4.S_MUL_I32(16, r.q_stride, out=r.lo)
            cdna4.V_ADD_U32(r.lo, a, out=b)
            cdna4.V_ADD_U32(0x80, a, out=c)
            cdna4.V_ADD_U32(r.lo, c, out=d)
            cdna4.S_MUL_I32(0x408, r.wave, out=r.q_dst)
            cdna4.S_ADD_U32(0x8200, r.q_dst, out=r.q_dst)
            q_dst = cdna4.S_MOV_B32(r.q_dst)
            cdna4.S_MUL_I32(r.q_stride, 0x80, out=r.lo)
            for half in fx.range_constexpr(2):
                for i in fx.range_constexpr(4):
                    q_offset = r.offsets[i]
                    cdna4.BUFFER_LOAD_DWORDX4_LDS(r.q, r.lds + q_dst, q_offset)
                    q_dst = cdna4.S_ADD_U32(0x2040, q_dst)
                    if fx.const_expr(half == 1 and i == 3):
                        commit_m0(q_dst)
                    cdna4.V_ADD_U32(r.lo, q_offset, out=q_offset)
                    if fx.const_expr(half == 0):
                        for j in fx.range_constexpr(16):
                            cdna4.V_MOV_B32(0, out=r.acc.ref(16 * i + j))
            branch(cdna4.S_CMP_LE_U32(r.length, 0), blocks.write, blocks.first)

        with ir.InsertionPoint(blocks.first):
            # The two sets of LDS addresses let K and V alternate between slots.
            q0, q1 = r.q_src
            k0, k1 = r.k_src
            v0, v1 = r.v_src
            cdna4.V_AND_B32(31, r.lane, out=x)
            cdna4.V_AND_B32(1, x, out=y)
            cdna4.V_MUL_I32_I24_e32(0x80, y, out=y)
            cdna4.V_LSHRREV_B32(1, x, out=z)
            cdna4.V_MUL_I32_I24_e32(0x408, z, out=z)
            cdna4.V_LSHRREV_B32(5, r.lane, out=x)
            cdna4.V_MUL_I32_I24_e32(16, x, out=x)
            cdna4.V_ADD_U32(x, y, out=q0)
            cdna4.V_ADD_U32(z, q0, out=q0)
            cdna4.V_ADD_U32(0x8200, q0, out=q0)
            cdna4.S_AND_B32(3, r.wave, out=r.lo)
            cdna4.S_MUL_I32(r.lo, 0x100, out=r.lo)
            cdna4.V_ADD_U32(r.lo, q0, out=q0)
            cdna4.S_LSHR_B32(r.wave, 2, out=r.lo)
            cdna4.S_MUL_I32(r.lo, 0x8100, out=r.lo)
            cdna4.V_ADD_U32(r.lo, q0, out=q0)
            cdna4.V_ADD_U32(0x4080, q0, out=q1)

            cdna4.V_LSHRREV_B32(5, r.lane, out=x)
            cdna4.V_MUL_I32_I24_e32(16, x, out=k0)
            cdna4.V_AND_B32(31, r.lane, out=x)
            cdna4.V_LSHRREV_B32(2, x, out=x)
            for column_bytes in (0x100, 0x80):
                if fx.const_expr(column_bytes == 0x80):
                    cdna4.V_AND_B32(3, r.lane, out=x)
                cdna4.V_AND_B32(1, x, out=y)
                cdna4.V_MUL_I32_I24_e32(column_bytes, y, out=y)
                cdna4.V_LSHRREV_B32(1, x, out=x)
                if fx.const_expr(column_bytes == 0x100):
                    cdna4.V_MUL_I32_I24_e32(2, x, out=x)
                cdna4.V_MUL_I32_I24_e32(0x410, x, out=x)
                cdna4.V_ADD_U32(k0, x, out=k0)
                cdna4.V_ADD_U32(k0, y, out=k0)
            cdna4.V_ADD_U32(0, k0, out=k0)
            cdna4.V_ADD_U32(0x4100, k0, out=k1)

            cdna4.V_LSHRREV_B32(1, r.lane, out=x)
            cdna4.V_AND_B32(7, x, out=x)
            cdna4.V_AND_B32(1, x, out=y)
            cdna4.V_MUL_I32_I24_e32(0x80, y, out=y)
            cdna4.V_LSHRREV_B32(1, x, out=x)
            cdna4.V_MUL_I32_I24_e32(0x820, x, out=x)
            cdna4.V_ADD_U32(y, x, out=v0)
            cdna4.V_AND_B32(1, r.lane, out=x)
            cdna4.V_MUL_I32_I24_e32(8, x, out=x)
            cdna4.V_ADD_U32(x, v0, out=v0)
            cdna4.V_LSHRREV_B32(4, r.lane, out=x)
            cdna4.V_AND_B32(1, x, out=y)
            cdna4.V_MUL_I32_I24_e32(16, y, out=y)
            cdna4.V_ADD_U32(y, v0, out=v0)
            cdna4.V_LSHRREV_B32(1, x, out=y)
            cdna4.V_MUL_I32_I24_e32(0x410, y, out=y)
            cdna4.V_ADD_U32(y, v0, out=v0)
            cdna4.V_ADD_U32(0x8200, v0, out=v0)
            cdna4.V_ADD_U32(V_SLOT_BYTES, v0, out=v1)

            # Global offsets and DMA destinations for K and V.
            k_low, k_high, v_offset = r.offsets[:3]
            cdna4.V_LSHRREV_B32(3, r.lane, out=x)
            cdna4.V_LSHRREV_B32(2, x, out=y)
            cdna4.V_LSHLREV_B32(5, y, out=y)
            cdna4.V_AND_B32(3, x, out=x)
            cdna4.V_LSHRREV_B32(1, x, out=x)
            cdna4.V_LSHLREV_B32(2, x, out=x)
            cdna4.V_ADD_U32(y, x, out=y)
            cdna4.V_LSHRREV_B32(3, r.lane, out=x)
            cdna4.V_AND_B32(1, x, out=x)
            cdna4.V_ADD_U32(y, x, out=x)
            cdna4.V_MUL_I32_I24_e32(r.k_stride, x, out=x)
            cdna4.V_AND_B32(7, r.lane, out=k_low)
            cdna4.V_LSHLREV_B32(4, k_low, out=k_low)
            cdna4.V_ADD_U32(x, k_low, out=k_low)
            cdna4.S_AND_B32(1, r.wave, out=r.lo)
            cdna4.S_MUL_I32(r.lo, r.k_stride, out=r.lo)
            cdna4.S_MUL_I32(r.lo, 2, out=r.lo)
            cdna4.S_AND_B32(3, r.wave, out=r.hi)
            cdna4.S_LSHR_B32(r.hi, 1, out=r.mid)
            cdna4.S_MUL_I32(r.mid, r.k_stride, out=r.mid)
            cdna4.S_MUL_I32(r.mid, 8, out=r.mid)
            cdna4.S_LSHR_B32(r.wave, 2, out=r.hi)
            cdna4.S_MUL_I32(r.hi, r.k_stride, out=r.hi)
            cdna4.S_MUL_I32(r.hi, 16, out=r.hi)
            cdna4.S_ADD_U32(r.mid, r.lo, out=r.lo)
            cdna4.S_ADD_U32(r.hi, r.lo, out=r.lo)
            cdna4.V_ADD_U32(r.lo, k_low, out=k_low)
            cdna4.V_ADD_U32(0x80, k_low, out=k_high)
            cdna4.S_MUL_I32(0x410, r.wave, out=r.k_dst[0])
            cdna4.S_ADD_U32(0, r.k_dst[0], out=r.k_dst[0])
            cdna4.S_ADD_U32(0x4100, r.k_dst[0], out=r.k_dst[1])

            cdna4.V_LSHRREV_B32(3, r.lane, out=x)
            cdna4.S_LSHL_B32(r.wave, 3, out=r.lo)
            cdna4.V_ADD_U32(r.lo, x, out=x)
            cdna4.V_AND_B32(1, x, out=y)
            for dest, bit in enumerate(V_ROW_BITS, 1):
                cdna4.V_BFE_U32_e64(x, bit, 1, out=z)
                cdna4.V_LSHLREV_B32(dest, z, out=z)
                cdna4.V_OR_B32(y, z, out=y)
            cdna4.V_OR_B32(y, z, out=x)
            cdna4.V_MUL_I32_I24_e32(r.v_stride, x, out=v_offset)
            cdna4.V_AND_B32(7, r.lane, out=x)
            cdna4.V_LSHLREV_B32(4, x, out=x)
            cdna4.V_ADD_U32(x, v_offset, out=v_offset)
            cdna4.S_MUL_I32(0x410, r.wave, out=r.v_dst[0])
            cdna4.S_ADD_U32(0x8200, r.v_dst[0], out=r.v_dst[0])
            cdna4.S_ADD_U32(V_SLOT_BYTES, r.v_dst[0], out=r.v_dst[1])

            dma_dst = cdna4.S_MOV_B32(r.k_dst[0])
            dma_dst = load_key(r, dma_dst, 0)
            load_key(r, dma_dst, 1)
            cdna4.S_ADD_I32(r.k_step, r.k_base, out=r.k_base)
            cdna4.S_WAITCNT(vmcnt=2)
            cdna4.S_BARRIER()
            query_pairs = groups(r.query, 2)
            for i, q_base in enumerate(r.q_src):
                for j in fx.range_constexpr(8):
                    cdna4.DS_READ_B64(
                        r.lds + q_base[0],
                        force=True,
                        offset=32 * (j // 2) + 8 * (j % 2),
                        out=query_pairs.ref(None, 8 * i + j),
                    )
            cdna4.S_WAITCNT(vmcnt=0)
            cdna4.S_BARRIER()
            key_addr = r.lds + r.k_src[0][0]
            for key_half, key_tile in enumerate((r.kv, r.keys)):
                for key_row in fx.range_constexpr(4):
                    read_key_pair(r, key_addr, key_tile, key_row, key_half * 0x2080)
            cdna4.S_WAITCNT(lgkmcnt=0)
            cdna4.S_BARRIER()

            # Overlap the first QK product with the next K and the first V.
            dma_dst = cdna4.S_MOV_B32(r.k_dst[1])
            query = groups(r.query, 4, fx.BFloat16)
            scores = groups(r.scores[0], 16, fx.Float32)
            for score_col in fx.range_constexpr(2):
                score = scores.ref(None, score_col)
                for j in fx.range_constexpr(8):
                    key_words = r.kv if fx.const_expr(j < 4) else r.keys
                    key = groups(key_words, 4, fx.BFloat16).ref(None, score_col * 4 + j % 4)
                    acc = fx.full(16, 0.0, fx.Float32) if fx.const_expr(j == 0) else score
                    cdna4.V_MFMA_F32_32X32X16_BF16(key, query.ref(None, j), acc, out=score)

                    issue = 8 * score_col + j
                    if fx.const_expr(issue == 0):
                        dma_dst = load_key(r, dma_dst, 0)
                    elif fx.const_expr(issue == 2):
                        load_key(r, dma_dst, 1)
                        dma_dst = cdna4.S_MOV_B32(r.v_dst[0])
                    elif fx.const_expr(issue == 4):
                        load_value(r, dma_dst)
            cdna4.S_ADD_I32(r.k_step, r.k_base, out=r.k_base)
            cdna4.S_ADD_I32(r.v_step, r.v_base, out=r.v_base)

            branch(cdna4.S_CMP_LT_I32(r.column, r.full_end), blocks.normalize, blocks.tail)
        with ir.InsertionPoint(blocks.tail):
            mask_tail(r, 0)
            jump(blocks.normalize)

        with ir.InsertionPoint(blocks.normalize):
            branch(prepare_product(r, 0, first=True), blocks.multiple, blocks.single)

        with ir.InsertionPoint(blocks.single):
            product(r, 0, drain=True, waits=(4, 4, 4, 0))
            jump(blocks.write)
        with ir.InsertionPoint(blocks.multiple):
            cdna4.S_NOP(0)
            cdna4.S_WAITCNT(vmcnt=0)
            cdna4.S_BARRIER()
            read_values(r, 0, 0, 2)
            cdna4.S_SETPRIO(1)
            branch(cdna4.S_CMP_LT_I32(r.wave, 4), blocks.keys.start, blocks.values.start)
        pipeline(r, blocks.keys, blocks.write)
        pipeline(r, blocks.values, blocks.write)

        with ir.InsertionPoint(blocks.write):
            # Reuse the Q address registers for LSE after the final PV.
            x, y, z = (r.work.ref(i) for i in fx.range_constexpr(3))
            out_offsets = groups(r.partial, 2).ref(None, 1)
            out0, out1 = out_offsets.ref(0), out_offsets.ref(1)
            log_sum, lse_offset = r.q_src
            divide(r, r.tile_offset, r.q_stride, r.tile_offset)
            cdna4.S_MUL_I32(r.tile_offset, r.o_stride, out=r.tile_offset)
            cdna4.V_LSHRREV_B32(4, r.lane, out=x)
            cdna4.V_AND_B32(1, x, out=y)
            cdna4.V_MUL_I32_I24_e32(32, y, out=y)
            cdna4.V_LSHRREV_B32(1, x, out=z)
            cdna4.V_MUL_I32_I24_e32(16, z, out=z)
            cdna4.V_ADD_U32(z, y, out=y)
            cdna4.V_AND_B32(15, r.lane, out=x)
            cdna4.V_MUL_I32_I24_e32(r.o_stride, x, out=x)
            cdna4.V_ADD_U32(y, x, out=x)
            cdna4.S_MUL_I32(r.wave, r.o_stride, out=r.lo)
            cdna4.S_MUL_I32(r.lo, 32, out=r.lo)
            cdna4.S_ADD_U32(r.tile_offset, r.lo, out=r.lo)
            cdna4.V_ADD_U32(r.lo, x, out=out0)
            cdna4.S_MUL_I32(r.tile, 0x100, out=r.lo)
            cdna4.V_AND_B32(31, r.lane, out=lse_offset)
            cdna4.V_ADD_U32(r.lo, lse_offset, out=lse_offset)
            cdna4.S_MUL_I32(r.wave, 32, out=r.lo)
            cdna4.V_ADD_U32(r.lo, lse_offset, out=lse_offset)
            cdna4.V_LSHLREV_B32(2, lse_offset, out=lse_offset)
            cdna4.S_WAITCNT(lgkmcnt=0)

            output = floats(r.acc)
            for j in fx.range_constexpr(64):
                element = output.ref(j)
                cdna4.V_MUL_F32(r.v_scale.ref(0), element, out=element)

            # Correct the exponent shift when recovering the natural-log LSE.
            cdna4.V_MUL_F32(r.alpha, r.peak, out=floats(x))
            cdna4.V_LOG_F32(r.total, out=floats(y))
            cdna4.V_CMP_EQ_F32_e64(r.total, 0, out=r.mask)
            cdna4.S_NOP(1)
            cdna4.V_RCP_F32(r.total, out=floats(r.total))
            cdna4.S_NOP(1)
            cdna4.V_CNDMASK_B32_e64(r.total, 0, r.mask, out=r.total)
            cdna4.V_ADD_F32(y, r.correction, out=floats(y))
            cdna4.V_FMA_F32(y, r.ln2, x, out=floats(log_sum))
            cdna4.V_ADD_F32(fx.Uint32(0xBF317218), log_sum, out=floats(log_sum))
            cdna4.S_MUL_I32(r.o_stride, 16, out=r.lo)
            cdna4.V_ADD_U32(r.lo, out0, out=out1)
            cdna4.V_MOV_B32(r.total, out=r.fallback)
            factor = fx.make_rmem_tensor(2, fx.Int32)
            factor[0], factor[1] = r.total[0], r.fallback[0]

            # Normalize and pack the four output tiles into BF16.
            out_words = groups(r.acc, 4)
            out_pairs = groups(r.acc, 2, fx.Float32)
            bf16 = groups(r.acc, 1, fx.BFloat16)
            normalizer = floats(factor)
            for tile in fx.range_constexpr(4):
                for j in fx.range_constexpr(8):
                    x = out_pairs.ref(None, 8 * tile + j)
                    cdna4.V_PK_MUL_F32(normalizer, x, out=x)
                for half in fx.range_constexpr(2):
                    row = 16 * tile + 8 * half
                    for j in fx.range_constexpr(4):
                        pair = out_pairs.ref(None, row // 2 + j)
                        cdna4.V_CVT_PK_BF16_F32(pair.ref(0), pair.ref(1), out=bf16.ref(None, row + j))
                    cdna4.V_NOP()
                    for j in fx.range_constexpr(2):
                        x, y = r.acc.ref(row + j), r.acc.ref(row + j + 2)
                        cdna4.V_PERMLANE32_SWAP_B32_e32(x, y, out=(x, y))
                for j in fx.range_constexpr(4):
                    x, y = r.acc.ref(16 * tile + j), r.acc.ref(16 * tile + j + 8)
                    cdna4.V_PERMLANE16_SWAP_B32_e32(x, y, out=(x, y))
                for half in fx.range_constexpr(2):
                    data = out_words.ref(None, 4 * tile + 2 * half)
                    cdna4.BUFFER_STORE_DWORDX4(data, r.o, out_offsets.ref(half), force=True, offset=64 * tile)
            branch(cdna4.S_CMP_EQ_U32(r.save_lse, 0), blocks.done, blocks.save)

        with ir.InsertionPoint(blocks.save):
            cdna4.V_CMP_GE_F32_e64(log_sum, r.fallback, out=r.mask)
            cdna4.V_CNDMASK_B32_e64(r.fallback, log_sum, r.mask, out=log_sum)
            cdna4.BUFFER_STORE_DWORD(log_sum, r.lse, lse_offset)
            jump(blocks.done)

        with ir.InsertionPoint(blocks.done):
            cdna4.S_WAITCNT(vmcnt=0)
            cdna4.S_WAITCNT(lgkmcnt=0)
            scf.YieldOp([])
    options.requests.extend(region.requests)


def pipeline(r, pipe, write):
    """Consume PV from one buffer while building QK in the other."""

    with ir.InsertionPoint(pipe.start):
        if not pipe.prefetch_k:
            cdna4.S_BARRIER()
        step(r, 0, pipe)
        jump(pipe.stages[0].check)
    for slot, stage in enumerate(pipe.stages):
        phase = 1 - slot
        with ir.InsertionPoint(stage.check):
            if slot:
                step(r, 1, pipe)
            branch(cdna4.S_CMP_LT_I32(r.column, r.full_end), stage.maximum, stage.mask)
        with ir.InsertionPoint(stage.mask):
            mask_tail(r, phase)
            jump(stage.maximum)
        with ir.InsertionPoint(stage.maximum):
            logits = floats(r.scores[phase])
            bound, peak = r.partial.ref(0), r.partial.ref(1)
            cdna4.S_SETPRIO(0)
            cdna4.V_MOV_B32(r.scores[phase].ref(0), out=peak)
            for i in range(0, 32, 2):
                cdna4.V_MAX3_F32(logits.ref(i), logits.ref(i + 1), peak, out=floats(peak))
            cdna4.V_MOV_B32(0x3E86C087, out=bound)
            overflow = cdna4.V_CMP_LT_F32_e32(bound, peak)
            # Rescale the whole wave if any active lane exceeds the FP8 bound.
            any_overflow = fx.Int64(fx.rocdl.ballot(fx.Int64.ir_type, as_ir_value(overflow))) != 0
            branch(any_overflow, pipe.overflow[slot], stage.pack)
        with ir.InsertionPoint(pipe.overflow[slot]):
            scratch = bound
            cdna4.V_MOV_B32(peak, out=scratch)
            cdna4.V_NOP()
            cdna4.V_NOP()
            cdna4.V_PERMLANE32_SWAP_B32_e32(scratch, peak, out=(scratch, peak))
            cdna4.V_MAX_F32(scratch, peak, out=floats(peak))
            cdna4.V_MOV_B32(0x3E86C087, out=scratch)
            lane_overflow = cdna4.V_CMP_LT_F32_e32(scratch, peak)
            cdna4.V_MOV_B32(0x3E7DF17E, out=scratch)
            cdna4.V_SUB_F32(peak, scratch, out=floats(r.delta))
            cdna4.V_CNDMASK_B32_e32(0, r.delta, lane_overflow, out=r.delta)
            for i in range(32):
                x = logits.ref(i)
                cdna4.V_SUB_F32(x, r.delta, out=x)
            cdna4.V_MOV_B32(0xC3FFFF00, out=scratch)
            cdna4.V_MUL_F32(scratch, r.delta, out=floats(scratch))
            cdna4.V_SUB_F32(r.correction, scratch, out=floats(r.correction))
            cdna4.V_EXP_F32(scratch, out=floats(scratch))
            cdna4.S_NOP(3)
            acc = floats(r.acc)
            for i in range(64):
                x = acc.ref(i)
                cdna4.V_MUL_F32(scratch, x, out=x)
            cdna4.V_MUL_F32(scratch, r.total, out=floats(r.total))
            cdna4.V_SUB_F32(r.bias, r.delta, out=r.bias)
            jump(stage.pack)
        with ir.InsertionPoint(stage.pack):
            again = prepare_product(r, phase)
            if pipe.prefetch_k and pipe.sync_v:
                # Pair with the V waves before they reuse the LDS slot.
                cdna4.S_BARRIER()
            branch(again, pipe.repeat if slot else pipe.stages[1].check, pipe.drain[slot])
        with ir.InsertionPoint(pipe.drain[slot]):
            product(r, phase, drain=True, waits=(4, 4, 4, 0))
            if pipe.prefetch_k:
                cdna4.S_BARRIER()
            jump(write)
    with ir.InsertionPoint(pipe.repeat):
        step(r, 0, pipe)
        jump(pipe.stages[0].check)


def step(r, phase, pipe):
    """Accumulate PV, then interleave the next QK product with split K/V prefetches."""
    product(r, phase, waits=(4, 4, 4, 4))

    key_addr = r.lds + r.k_src[1 - phase][0]
    query = groups(r.query, 4, fx.BFloat16)
    previous = groups(r.scores[phase], 4, fx.BFloat16)
    scores = groups(r.scores[1 - phase], 16, fx.Float32)
    addr = cdna4.S_MOV_B32(r.k_dst[phase] if pipe.prefetch_k else r.v_dst[phase])
    for j, wait in enumerate((4, 6, 8, 8, 6, 4, 2, 0)):
        cdna4.S_WAITCNT(lgkmcnt=wait)
        for col in range(2):
            if j < 3:
                k = previous.ref(None, 2 + 2 * j + col)
            else:
                k = groups(r.kv if j == 3 else r.keys, 4, fx.BFloat16).ref(None, 4 * col + j % 4)
            dst = scores.ref(None, col)
            acc = scores.ref(None, 1) if j == 0 else dst
            cdna4.V_MFMA_F32_32X32X16_BF16(k, query.ref(None, j), acc, out=dst)

            issue = 2 * j + col
            if issue == 0:
                read_key_pair(r, key_addr, r.kv, 3)
            elif issue < 5:
                read_key_pair(r, key_addr, r.keys, issue - 1, 0x2080)
            elif pipe.prefetch_k:
                a, b = r.offsets[:2]
                if issue in (5, 9):
                    addr = load_key(r, addr, 0)
                elif issue in (6, 10):
                    addr = load_key(r, addr, 1)
                elif issue == 7:
                    cdna4.S_LSHL_B32(r.k_stride, 4, out=r.lo)
                    cdna4.V_ADD_U32(r.lo, a, out=a)
                elif issue == 8:
                    cdna4.V_ADD_U32(r.lo, b, out=b)
                    addr = cdna4.S_ADD_U32(r.k_dst[phase], 0x1040)
                elif issue == 13:
                    cdna4.V_SUB_U32_e64(a, r.lo, out=a)
                    cdna4.V_SUB_U32_e64(b, r.lo, out=b)
                    cdna4.S_ADD_I32(r.k_step, r.k_base, out=r.k_base)
            else:
                off = r.offsets[2]
                if issue == 5 and pipe.sync_v:
                    # All waves must finish reading V before tile n + 2 overwrites tile n.
                    cdna4.S_WAITCNT(lgkmcnt=0)
                    cdna4.S_BARRIER()
                if issue in (5, 7):
                    load_value(r, addr)
                elif issue == 6:
                    cdna4.S_LSHL_B32(r.v_stride, 3, out=r.lo)
                    cdna4.V_SUB_U32_e64(off, r.lo, out=off)
                    addr = cdna4.S_SUB_U32(addr, 0x1040)
                elif issue == 13:
                    cdna4.V_ADD_U32(r.lo, off, out=off)
                    cdna4.S_ADD_I32(r.v_step, r.v_base, out=r.v_base)
    cdna4.S_BARRIER()


def mask_tail(r, phase):
    count = r.work.ref(0)
    cdna4.S_SUB_I32(r.length, r.column, out=r.lo)
    cdna4.V_SUB_I32_e64(r.lo, r.col, out=count)
    for i in range(0, 32, 2):
        for j in range(2):
            cdna4.V_CMP_LT_I32_e64(8 * (i // 4) + i % 4 + j, count, out=r.valid[j])
        for j in range(2):
            x = r.scores[phase].ref(i + j)
            cdna4.V_CNDMASK_B32_e64(r.fallback, x, r.valid[j], out=x)


def prepare_product(r, phase, *, first=False):
    """Pack scores into FP8 and broadcast the bias into the second accumulator of the next QK fragment."""
    scores = floats(r.scores[phase])
    bias = r.bias
    if first:
        next_tile(r)
        other, mx = r.partial.ref(0), r.partial.ref(1)
        stats = floats(r.partial)
        peak, scaled_peak = stats.ref(1), stats.ref(3)
        cdna4.V_MOV_B32(r.peak, out=mx)
        for i in range(0, 32, 2):
            cdna4.V_MAX3_F32(scores.ref(i), scores.ref(i + 1), peak, out=peak)
        cdna4.V_MOV_B32(mx, out=other)
        cdna4.V_NOP()
        cdna4.V_NOP()
        cdna4.V_PERMLANE32_SWAP_B32_e32(other, mx, out=(other, mx))
        cdna4.V_MAX_F32(other, mx, out=peak)
        cdna4.V_MOV_B32(mx, out=r.peak)
        cdna4.V_MOV_B32(0x3B000080, out=mx)
        cdna4.V_MUL_F32(r.temperature, peak, out=peak)
        cdna4.V_MUL_F32(peak, r.peak, out=scaled_peak)
        cdna4.V_MOV_B32(0x3E7DF17E, out=other)
        cdna4.V_SUB_F32(other, scaled_peak, out=bias)
        cdna4.V_READFIRSTLANE_B32(peak, out=r.scale)
        for i in range(32):
            x = scores.ref(i)
            cdna4.V_FMA_F32(x, r.scale, bias, out=x)

    # Pack scores in place before converting them to FP8.
    pairs = groups(r.scores[phase], 1, fx.Int16)
    for i in range(16):
        cdna4.V_CVT_PKNORM_U16_F32(scores.ref(2 * i), scores.ref(2 * i + 1), out=pairs.ref(None, i))
    for i in range(8):
        dst = pairs.ref(None, i)
        cdna4.V_CVT_SCALEF32_PK_FP8_BF16(dst, pairs.ref(None, 2 * i), 0.5, False, out=dst)
        cdna4.V_CVT_SCALEF32_PK_FP8_BF16(dst, pairs.ref(None, 2 * i + 1), 0.5, True, out=dst)

    partial = groups(r.partial, 2, fx.Int64)
    for j in range(2):
        cdna4.V_MOV_B64(0, out=partial.ref(None, j))
    scratch = groups(r.work, 2).ref(None, 0)
    if first:
        # Scale Q once so later QK products can use the broadcast bias directly.
        packed = groups(r.query, 1, fx.BFloat16)
        low, high = scratch.ref(0), scratch.ref(1)
        halves = floats(scratch)
        for i in range(32):
            word = r.query.ref(i)
            cdna4.V_LSHLREV_B32(16, word, out=low)
            cdna4.V_AND_B32(-65536, word, out=high)
            cdna4.V_MUL_F32(r.scale, low, out=halves.ref(0))
            cdna4.V_MUL_F32(r.scale, high, out=halves.ref(1))
            cdna4.V_CVT_PK_BF16_F32(low, high, out=packed.ref(None, i))

    cdna4.V_MOV_B32(bias, out=scratch.ref(0))
    cdna4.V_MOV_B32(bias, out=scratch.ref(1))
    pair = doubleword(scratch)
    broadcast = groups(r.scores[1 - phase], 2, fx.Int64)
    for j in range(8):
        cdna4.V_MOV_B64(pair, out=broadcast.ref(None, j + 8))

    if first:
        cdna4.S_WAITCNT(vmcnt=0)
        cdna4.S_BARRIER()
        read_values(r, phase, 0, 4)
        cdna4.S_WAITCNT(lgkmcnt=0)
        cdna4.S_BARRIER()
        load_value(r, cdna4.S_MOV_B32(r.v_dst[1]))
        cdna4.S_ADD_I32(r.v_step, r.v_base, out=r.v_base)
    else:
        read_values(r, phase, 0, 2)
        next_tile(r)
        cdna4.S_WAITCNT(vmcnt=0)
    more = cdna4.S_CMP_LT_I32(r.consumed, r.limit)
    if not first:
        cdna4.S_SETPRIO(1)
        cdna4.S_BARRIER()
    return more


def product(r, phase, *, waits, drain=False):
    """Interleave the sparse row sum and four PV MFMAs with LDS reads for the next QK tile."""
    prob = groups(r.scores[phase], 8, fx.Float8E4M3FN).ref(None, 0)
    values = groups(r.kv, 8, fx.Float8E4M3FN)
    partial = floats(r.partial)
    sparse = groups(r.sparse, 4, fx.Float8E4M3FN).ref(None, 0)
    cdna4.V_SMFMAC_F32_16X16X128_FP8_FP8(sparse, prob, r.index, partial, out=partial)
    for j, acc in enumerate(r.output_tiles):
        cdna4.S_WAITCNT(lgkmcnt=waits[j])
        cdna4.V_MFMA_F32_32X32X64_F8F6F4(values.ref(None, j), prob, acc, out=acc)
        if j < 2:
            read_values(r, phase, j + 2, j + 3)
        elif not drain:
            keys = groups(r.scores[phase], 4)
            for i in ((0, 1) if j == 2 else (2,)):
                for col in range(2):
                    dst = keys.ref(None, 2 + 2 * i + col)
                    cdna4.DS_READ_B128(r.lds + r.k_src[1 - phase][0], force=True, offset=i * 32 + col * 512, out=dst)
    cdna4.V_ADD_F32(partial.ref(0), partial.ref(1), out=partial.ref(0))
    cdna4.V_ADD_F32(r.total, partial.ref(0), out=floats(r.total))


def next_tile(r):
    cdna4.S_ADDK_I32(r.consumed, 0x40, out=r.consumed)
    cdna4.S_ADD_I32(r.column, r.width, out=r.column)


def read_key_pair(r, address, words, row, base=0):
    tile = groups(words, 4)
    for half in range(2):
        dst = tile.ref(None, 4 * half + row)
        offset = base + 32 * row + 512 * half
        cdna4.DS_READ_B128(address, offset=offset, out=dst)


def read_values(r, phase, begin, end):
    addr = r.lds + r.v_src[phase][0]
    tiles = groups(r.kv, 2)
    for tile in range(begin, end):
        for j in range(4):
            cdna4.DS_READ_B64_TR_B8(addr, force=True, offset=32 * tile + 256 * j, out=tiles.ref(None, 4 * tile + j))


def load_key(r, address, half):
    cdna4.BUFFER_LOAD_DWORDX4_LDS(r.k, r.lds + address, r.offsets[half], r.k_base)
    address = cdna4.S_ADD_U32(0x2080, address)
    if half:
        commit_m0(address)
    return address


def load_value(r, address):
    cdna4.BUFFER_LOAD_DWORDX4_LDS(r.v, r.lds + address, r.offsets[2], r.v_base)


def commit_m0(address):
    # No DMA consumes the final address update, so we must write M0 explicitly.
    # TODO Consider a simpler way to write the final address to M0.
    md = llvm.mlir_metadata_as_value(ir.Attribute.parse('#llvm.md_node<#llvm.md_string<"m0">>'))
    llvm.call_intrinsic(None, "llvm.write_register.i32", [md, as_ir_value(address)], [], [])


def advance(r, desc, head, head_bytes, batch_bytes):
    cdna4.S_MUL_I32(r.batch, batch_bytes, out=r.lo)
    cdna4.S_MUL_HI_U32(r.batch, batch_bytes, out=r.hi)
    cdna4.S_AND_B32(r.hi, 0xFFFF, out=r.hi)
    cdna4.S_MUL_I32(head, head_bytes, out=r.mid)
    cdna4.S_ADD_U32(r.lo, r.mid, out=r.lo)
    add_address(desc, r.lo, r.hi)


def add_address(desc, lo, hi):
    lower, upper = desc.ref(0), desc.ref(1)
    value, carry = cdna4.S_ADD_U32(lo, lower, return_scc=True)
    lower[0] = value
    cdna4.S_ADDC_U32(hi, upper, carry, out=upper)


def divide(r, numerator, denominator, result):
    """Estimate the quotient using a reciprocal, then correct it twice using the remainder."""
    q, tmp, inc, rem = (r.work.ref(i) for i in range(4))
    f = floats(q)
    cdna4.V_CVT_F32_U32_e32(denominator, out=f)
    cdna4.S_SUB_I32(0, denominator, out=r.lo)
    cdna4.V_RCP_IFLAG_F32_e32(f, out=f)
    cdna4.S_NOP(0)
    cdna4.V_MUL_F32(fx.Int32(0x4F7FFFFE), f, out=f)
    cdna4.V_CVT_U32_F32_e32(f, out=q)
    cdna4.V_MUL_LO_U32(r.lo, q, out=tmp)
    cdna4.V_MUL_HI_U32_e64(q, tmp, out=tmp)
    cdna4.V_ADD_U32(q, tmp, out=q)
    cdna4.V_MUL_HI_U32_e64(numerator, q, out=q)
    cdna4.V_MUL_LO_U32(q, denominator, out=tmp)
    cdna4.V_SUB_U32(numerator, tmp, out=rem)
    cdna4.V_ADD_U32(1, q, out=inc)
    more = cdna4.V_CMP_LE_U32_e32(denominator, rem)
    cdna4.V_SUBREV_U32(denominator, rem, out=tmp)
    cdna4.S_NOP(0)
    cdna4.V_CNDMASK_B32_e32(q, inc, more, out=q)
    cdna4.V_CNDMASK_B32_e32(rem, tmp, more, out=rem)
    cdna4.V_ADD_U32(1, q, out=tmp)
    more = cdna4.V_CMP_LE_U32_e32(denominator, rem)
    cdna4.S_NOP(1)
    cdna4.V_CNDMASK_B32_e32(q, tmp, more, out=rem)
    cdna4.S_NOP(3)
    cdna4.V_READFIRSTLANE_B32(rem, out=result)
    cdna4.S_NOP(3)


def branch(cond, yes, no):
    cf.CondBranchOp(as_ir_value(cond), [], [], yes, no)


def jump(target):
    cf.BranchOp([], target)


class Stage:
    def __init__(self, create):
        self.check = create()
        self.mask = create()
        self.maximum = create()
        self.pack = create()


class Pipeline:
    def __init__(self, create, *, prefetch_k, sync_v):
        self.prefetch_k = prefetch_k
        self.sync_v = sync_v
        self.start = create()
        self.stages = (Stage(create), Stage(create))
        self.repeat = create()
        self.drain = (create(), create())


class Blocks:
    """Allocate the 39 basic blocks in reference layout order. Branches determine execution order."""

    def __init__(self, *, sync_v):
        create = scf.ExecuteRegionOp([]).regions[0].blocks.append
        self.entry, self.variable, self.setup, self.first = (create() for _ in range(4))
        self.tail, self.normalize, self.single, self.multiple = (create() for _ in range(4))
        self.keys = Pipeline(create, prefetch_k=True, sync_v=sync_v)
        self.values = Pipeline(create, prefetch_k=False, sync_v=sync_v)
        self.keys.overflow = (create(), create())
        self.values.overflow = (create(), create())
        self.write, self.save, self.done = create(), create(), create()


def groups(tensor, width, dtype=fx.Int32):
    """View the same registers in groups of `width` 32-bit words, with elements of the requested type."""
    count = fx.size(tensor).get_static_leaf_int
    elements = width * 32 // dtype.width
    layout = fx.make_layout((elements, count // width), (1, elements))
    if dtype is fx.Int32:
        return tensor.view(layout)
    return fx.recast_iter(dtype, tensor.iter).view(layout)


def registers(bank, start, count):
    # A 64-bit mask and its two 32-bit words must alias.
    # TODO Consider a simpler way to declare overlapping register views.
    dtype, size = (fx.Int32, count) if count % 2 else (fx.Int64, count // 2)
    data = fx.make_rmem_tensor(size, dtype)
    reg.register_place(data, bank, start_idx=start)
    if dtype is fx.Int32:
        return data
    return fx.recast_iter(fx.Int32, data.iter).view(fx.make_layout(count, 1))


def floats(words):
    return fx.recast_iter(fx.Float32, words.iter).view(words.layout)


def doubleword(pair):
    return fx.recast_iter(fx.Int64, pair.iter).view(fx.make_layout(1, 1))


class Registers:
    """Place each fragment once. The two QK fragments alternate between packing probabilities and prefetching K."""

    def __init__(self):
        def sgpr(start, count=1):
            return registers(reg.rocdl.SGPR32, start, count)

        def vgpr(start, count=1):
            return registers(reg.rocdl.VGPR32, start, count)

        self.args = sgpr(0, 2)
        self.tile, self.head, self.batch, self.wave = (sgpr(i) for i in range(2, 6))
        self.length = sgpr(7)
        self.q, self.k, self.v, self.o, self.lse = (sgpr(i, 4) for i in range(8, 28, 4))
        self.alpha, self.log2e, self.rows, self.tile_bytes = (sgpr(i) for i in range(28, 32))
        self.q_head, self.q_batch, self.k_base, self.v_base = (sgpr(i) for i in range(32, 36))
        self.temperature, self.limit, self.consumed = (sgpr(i) for i in range(37, 40))
        temp = sgpr(40, 2)
        self.lo, self.mid, self.hi = temp.ref(0), temp.ref(1), sgpr(42)
        self.mask = doubleword(temp)
        self.k_step, self.v_step, self.ln2, self.ratio = (sgpr(i) for i in range(43, 47))
        self.k_stride, self.k_head, self.k_batch, self.q_stride = (sgpr(i) for i in range(47, 51))
        self.column, self.width, self.full_end = (sgpr(i) for i in range(52, 55))
        self.save_lse = sgpr(56)
        self.tile_offset = sgpr(59)
        self.dividend, self.divisor, self.kv_head = (sgpr(i) for i in range(60, 63))
        self.q_dst = sgpr(63)
        self.k_dst = (sgpr(64), sgpr(65))
        self.v_dst = (sgpr(66), sgpr(67))
        self.valid = (doubleword(sgpr(68, 2)), doubleword(sgpr(70, 2)))
        self.lengths = sgpr(74, 2)
        self.v_stride, self.v_head, self.v_batch = (sgpr(i) for i in range(76, 79))
        self.o_stride, self.o_head, self.o_batch, self.lse_head = (sgpr(i) for i in range(79, 83))
        self.v_scale = sgpr(88, 2)
        self.heads, self.scale = sgpr(90), floats(sgpr(91))

        self.lane, self.col = vgpr(0), vgpr(1)
        self.q_src = (vgpr(2), vgpr(3))
        self.offsets = tuple(vgpr(i) for i in range(4, 8))
        self.k_src, self.v_src = (vgpr(8), vgpr(9)), (vgpr(10), vgpr(11))
        self.work = vgpr(12, 4)
        self.delta, self.index = vgpr(16), vgpr(17)
        self.total, self.fallback = vgpr(18), vgpr(19)
        self.partial = vgpr(20, 4)
        self.peak, self.bias, self.correction = vgpr(24), floats(vgpr(25)), vgpr(26)
        self.sparse = vgpr(28, 4)
        self.scores = (vgpr(32, 32), vgpr(64, 32))
        self.acc = vgpr(96, 64)
        tiles = groups(self.acc, 16, fx.Float32)
        self.output_tiles = [tiles.ref(None, i) for i in range(4)]
        self.query = vgpr(160, 32)
        self.kv = vgpr(192, 32)
        self.keys = vgpr(224, 32)
        self.lds = fx.SharedAllocator().allocate(fx.Array[fx.Int8, 163840], alignment=16).peek().ptr

        # TODO Consider a simpler way to get the base address of the kernel argument segment.
        args = llvm.call_intrinsic(ir.Type.parse("!llvm.ptr<4>"), "llvm.amdgcn.kernarg.segment.ptr", [], [], [])
        doubleword(self.args)[0] = fx.Int64(llvm.ptrtoint(fx.Int64.ir_type, args))
        self.tile[0], self.head[0], self.batch[0] = (
            fx.Int32(fx.block_idx.x),
            fx.Int32(fx.block_idx.y),
            fx.Int32(fx.block_idx.z),
        )
        self.lane[0] = fx.Int32(fx.thread_idx.x)


def kernel_attrs():
    # Match the reference kernel's FLOAT_DENORM_MODE_32.
    return {
        "llvm.denormal_fpenv": ir.Attribute.parse(
            "#llvm.denormal_fpenv<default_output_mode = ieee, default_input_mode = ieee, "
            "float_output_mode = preservesign, float_input_mode = preservesign>"
        )
    }


# Byte offsets of fields read from the AITER HD128 BF16/FP8 argument segment.
ARGUMENT_BYTES = 656
ARGUMENTS = {
    "o": 0x00,
    "q": 0x10,
    "k": 0x20,
    "v": 0x30,
    "lse": 0x40,
    "alpha": 0x50,
    "rows": 0x60,
    "q_stride": 0x70,
    "tile_bytes": 0x80,
    "q_head": 0x90,
    "q_batch": 0xA0,
    "ratio": 0xB0,
    "k_stride": 0xC0,
    "k_head": 0xD0,
    "k_batch": 0xE0,
    "save_lse": 0x100,
    "length": 0x110,
    "heads": 0x140,
    "v_stride": 0x150,
    "v_head": 0x160,
    "v_batch": 0x170,
    "o_stride": 0x180,
    "o_head": 0x190,
    "o_batch": 0x1A0,
    "lengths": 0x1C0,
    "lse_head": 0x1D0,
    "v_scale": 0x220,
}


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
    options: fx.Constexpr = None,
):
    """Launch contiguous HD128 attention. The batch count only sets grid.z."""
    # AITER spaces fields 16 bytes apart and reads only the low word of each scalar.
    fields = dict(
        q=q,
        k=k,
        v=v,
        o=out,
        lse=lse,
        v_scale=scale,
        alpha=fx.Int64(fx.Float32(1.0 / math.sqrt(DIM)).bitcast(fx.Int32)),
        rows=fx.Int64(rows),
        length=fx.Int64(kv_length),
        heads=fx.Int64(heads),
        tile_bytes=fx.Int64(BLOCK_M * DIM * 2),
        lse_head=fx.Int64(rows * 4),
        lengths=fx.Int64(0),
        ratio=fx.Int64(1),
        save_lse=fx.Int64(1),
    )
    for name, sequence, row_bytes in (
        ("q", rows, DIM * 2),
        ("k", kv_length, DIM * 2),
        ("v", kv_length, DIM),
        ("o", rows, DIM * 2),
    ):
        head_bytes = sequence * row_bytes
        fields[name + "_stride"] = fx.Int64(row_bytes)
        fields[name + "_head"] = fx.Int64(head_bytes)
        fields[name + "_batch"] = fx.Int64(heads * head_bytes)
    # TODO Consider a simpler way to pack arguments at the byte offsets AITER expects.
    slots = [fx.Int64(0)] * (ARGUMENT_BYTES // 8)
    for name, offset in ARGUMENTS.items():
        slots[offset // 8] = fields[name]
    fmha(
        tuple(slots),
        options if options is not None else CompileOptions(),
        value_attrs=kernel_attrs(),
    ).launch(grid=(rows // BLOCK_M, heads, batch), block=(THREADS, 1, 1), stream=stream)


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
    parser.add_argument(
        "--reference-order", action="store_true", help="omit the V reuse barrier for offline disassembly only"
    )
    args = parser.parse_args()
    m = args.length
    n = args.kv_length if args.kv_length is not None else m
    if min(args.batch, args.heads, m, n, args.iterations) <= 0 or m % BLOCK_M:
        parser.error("sizes must be positive and query length must be a multiple of 256")
    if args.reference_order:
        args.compile_only = True
        args.dump_dir = args.dump_dir or Path("build-inst-isa/fmha-kernel")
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
    options = CompileOptions(reference_order=args.reference_order)
    compiled = flyc.compile(launch, *pointers, *shape, fx.Stream(None), options, compile_only=True)
    if args.dump_dir is not None or args.compile_only:
        directory = args.dump_dir or Path("build-inst-isa/progressive/expert")
        directory.mkdir(parents=True, exist_ok=True)
        (binary,) = compiled.binaries().values()
        (directory / "fmha.hsaco").write_bytes(binary)
        requests = [asdict(req) for req in options.requests]
        (directory / "requests.json").write_text(json.dumps(requests, indent=2) + "\n")
        if args.reference_order:
            print(directory / "fmha.hsaco")
        else:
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
    print(f"expert  B={args.batch} H={args.heads} Q={m} KV={n}  {us:.2f} us/launch")


if __name__ == "__main__":
    main()
