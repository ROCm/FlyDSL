# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Overlap GEMM with prefetching using two alternating buffers.

Follow the CDNA instructions in tile_pair. Each stage computes one K tile
while loading the next. In tail the final stage skips all eight global loads.
"""

from itertools import product
from types import SimpleNamespace

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.experimental import register_allocation as reg
from flydsl.expr.rocdl.experimental.inst import ScheduleRegion, cdna3, cdna4
from flydsl.runtime.device import get_rocm_arch

BLOCK_M = 128
BLOCK_N = 128
BLOCK_K = 64
THREADS = 256
STAGES = 2
LDS_BYTES = STAGES * BLOCK_M * BLOCK_K * 2  # FP16

M, N, K = 4096, 4096, 4096


# Each MFMA updates c[m, n] from a[m, k] and b[buffer_index, n, k].
# Each LDS or buffer load moves eight FP16 values per lane.
def tile_pair(cdna, v, k, *, last=False):
    """Compute K tiles k and k + 1. Only the final tile skips prefetching."""
    a, b, c = v.a, v.b, v.c
    k1 = fx.Int32(k + 1)
    offsets = [(k1 * v.stride_a, k1 * v.stride_b)]
    if not last:
        k2 = fx.Int32(k + 2)
        offsets.append((k2 * v.stride_a, k2 * v.stride_b))

    # This is a plain Python function. Its loops unroll while FlyDSL traces the kernel.
    with ScheduleRegion("tail" if last else "hot", mode="manual"):
        for stage in range(STAGES):
            # Read A from LDS and B from registers while filling the other buffer pair.
            other = 1 - stage
            prefetch = stage < len(offsets)
            if prefetch:
                offset_a, offset_b = offsets[stage]

            # Start the first K half and get the LDS reads ahead of the MFMAs.
            cdna.DS_READ_B128(v.lds_src[stage, 0, 0], out=v.read_a[0, 0])
            cdna.DS_READ_B128(v.lds_src[stage, 1, 0], out=v.read_a[1, 0])
            cdna.V_MFMA_F32_16X16X16_F16(a[0, 0], b[stage, 0, 0], c[0, 0], out=c[0, 0])
            cdna.V_MFMA_F32_16X16X16_F16(a[0, 1], b[stage, 0, 1], c[0, 0], out=c[0, 0])
            cdna.DS_READ_B128(v.lds_src[stage, 2, 0], out=v.read_a[2, 0])
            cdna.V_MFMA_F32_16X16X16_F16(a[0, 0], b[stage, 1, 0], c[0, 1], out=c[0, 1])
            cdna.DS_READ_B128(v.lds_src[stage, 3, 0], out=v.read_a[3, 0])
            cdna.V_MFMA_F32_16X16X16_F16(a[1, 0], b[stage, 0, 0], c[1, 0], out=c[1, 0])
            cdna.V_MFMA_F32_16X16X16_F16(a[0, 1], b[stage, 1, 1], c[0, 1], out=c[0, 1])

            # Interleave one global load and one LDS read with each row of MFMAs.
            for m in range(1, 8):
                if prefetch:
                    if m <= 4:
                        i = m - 1
                        cdna.BUFFER_LOAD_DWORDX4(v.global_a[i], 0, soffset=offset_a, out=v.copy_a[i])
                    else:
                        i = m - 5
                        cdna.BUFFER_LOAD_DWORDX4(v.global_b[i], 0, soffset=offset_b, out=v.next_b[other, i])

                if m < 4:
                    cdna.V_MFMA_F32_16X16X16_F16(a[m, 1], b[stage, 0, 1], c[m, 0], out=c[m, 0])
                    cdna.V_MFMA_F32_16X16X16_F16(a[m, 0], b[stage, 1, 0], c[m, 1], out=c[m, 1])
                else:
                    cdna.V_MFMA_F32_16X16X16_F16(a[m, 0], b[stage, 1, 0], c[m, 1], out=c[m, 1])
                    cdna.V_MFMA_F32_16X16X16_F16(a[m, 1], b[stage, 0, 1], c[m, 0], out=c[m, 0])

                half, row = divmod(m + 3, 8)
                cdna.DS_READ_B128(v.lds_src[stage, row, half], out=v.read_a[row, half])

                # Preserve the original GEMM's issue order at row boundaries.
                if m in (1, 3, 4):
                    cdna.V_MFMA_F32_16X16X16_F16(a[m + 1, 0], b[stage, 0, 0], c[m + 1, 0], out=c[m + 1, 0])
                    cdna.V_MFMA_F32_16X16X16_F16(a[m, 1], b[stage, 1, 1], c[m, 1], out=c[m, 1])
                else:
                    cdna.V_MFMA_F32_16X16X16_F16(a[m, 1], b[stage, 1, 1], c[m, 1], out=c[m, 1])
                    row = (m + 1) % 8
                    step = 2 if m == 7 else 0
                    cdna.V_MFMA_F32_16X16X16_F16(a[row, step], b[stage, 0, step], c[row, 0], out=c[row, 0])

            # Finish the second K half while writing A to the other LDS buffer.
            if prefetch:
                cdna.BUFFER_LOAD_DWORDX4(v.global_b[3], 0, soffset=offset_b, out=v.next_b[other, 3])
            for m in range(6):
                cdna.V_MFMA_F32_16X16X16_F16(a[m, 2], b[stage, 1, 2], c[m, 1], out=c[m, 1])
                cdna.V_MFMA_F32_16X16X16_F16(a[m, 3], b[stage, 0, 3], c[m, 0], out=c[m, 0])
                if m < 5:
                    cdna.DS_READ_B128(v.lds_src[stage, m + 3, 1], out=v.read_a[m + 3, 1])
                if m < 4:
                    cdna.V_MFMA_F32_16X16X16_F16(a[m + 1, 2], b[stage, 0, 2], c[m + 1, 0], out=c[m + 1, 0])
                    cdna.V_MFMA_F32_16X16X16_F16(a[m, 3], b[stage, 1, 3], c[m, 1], out=c[m, 1])
                else:
                    cdna.V_MFMA_F32_16X16X16_F16(a[m, 3], b[stage, 1, 3], c[m, 1], out=c[m, 1])
                    cdna.V_MFMA_F32_16X16X16_F16(a[m + 1, 2], b[stage, 0, 2], c[m + 1, 0], out=c[m + 1, 0])
                if m >= 2:
                    cdna.DS_WRITE_B128(v.copy_a[m - 2], v.lds_dst[other, m - 2])

            fx.gpu.barrier()
            cdna.V_MFMA_F32_16X16X16_F16(a[6, 2], b[stage, 1, 2], c[6, 1], out=c[6, 1])
            cdna.V_MFMA_F32_16X16X16_F16(a[6, 3], b[stage, 0, 3], c[6, 0], out=c[6, 0])
            cdna.V_MFMA_F32_16X16X16_F16(a[6, 3], b[stage, 1, 3], c[6, 1], out=c[6, 1])
            cdna.V_MFMA_F32_16X16X16_F16(a[7, 2], b[stage, 0, 2], c[7, 0], out=c[7, 0])
            cdna.V_MFMA_F32_16X16X16_F16(a[7, 2], b[stage, 1, 2], c[7, 1], out=c[7, 1])
            cdna.V_MFMA_F32_16X16X16_F16(a[7, 3], b[stage, 0, 3], c[7, 0], out=c[7, 0])
            cdna.V_MFMA_F32_16X16X16_F16(a[7, 3], b[stage, 1, 3], c[7, 1], out=c[7, 1])


# Starting VGPRs for the accumulators, A, double-buffered B and the copy of A.
VGPR_C, VGPR_A, VGPR_B, VGPR_COPY_A = 0, 64, 128, 160


def tile_layouts(cdna):
    """A is copied in 16-byte chunks. Four waves split the output along N."""
    width = 8  # FP16 values per lane
    cols = BLOCK_K // width
    rows = THREADS // cols
    copy_a = fx.make_tiled_copy(
        fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float16),
        fx.make_layout(((cols, rows), (1, width)), ((rows * width, 1), (1, rows))),
        fx.make_tile(rows, BLOCK_K),
    )
    mma = fx.make_tiled_mma(
        fx.make_mma_atom(cdna.V_MFMA_F32_16X16X16_F16.mma_op),
        fx.make_layout((1, 4, 1), (0, 1, 0)),
        fx.make_tile(None, None, fx.make_layout((4, 4, 2), (1, 8, 4))),
    )
    return copy_a, mma


def make_tile_views(cdna, A, B, C):
    """Map the block tile to each lane's buffer addresses and instruction operands."""
    tid = fx.thread_idx.x
    bx, by, _ = fx.block_idx
    A = fx.rocdl.make_buffer_tensor(A, max_size=False)
    B = fx.rocdl.make_buffer_tensor(B, max_size=False)
    C = fx.rocdl.make_buffer_tensor(C, max_size=False)
    gA = fx.flat_divide(A, (BLOCK_M, BLOCK_K))[None, None, bx, None]
    gB = fx.flat_divide(B, (BLOCK_N, BLOCK_K))[None, None, by, None]
    gC = fx.flat_divide(C, (BLOCK_M, BLOCK_N))[None, None, bx, by]

    # A goes through LDS. Preshuffled B goes straight to registers.
    copy_a, mma = tile_layouts(cdna)
    lane = mma.thr_slice(tid)
    write_a = copy_a.get_slice(tid)
    wide = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Float16)
    short = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.Float16)
    read_a = fx.make_tiled_copy_A(wide, mma).get_slice(tid)
    load_b = fx.make_tiled_copy_B(wide, mma).get_slice(tid)
    store_c = fx.make_tiled_copy_C(short, mma).get_slice(tid)
    layout = fx.make_composed_layout(
        fx.static(fx.SwizzleType.get(3, 3, 3)),
        fx.make_ordered_layout((BLOCK_M, BLOCK_K, STAGES), (1, 0, 2)),
    )
    sA = fx.make_view(fx.get_dyn_shared(fx.Float16), layout)
    src_a, dst_a = write_a.partition_S(gA), write_a.partition_D(sA)
    lds_a = read_a.partition_S(sA)
    src_b = load_b.partition_S(gB)
    output = store_c.partition_S(gC)

    # The load and MFMA views share the same registers.
    tmp = fx.make_fragment_like(dst_a[None, None, None, 0])
    a = lane.make_fragment_A(sA[None, None, 0])
    b = lane.make_fragment_B(gB, stages=STAGES)
    c = lane.make_fragment_C(gC)
    reg.register_place(c, reg.rocdl.VGPR32, start_idx=VGPR_C)
    reg.register_place(a, reg.rocdl.VGPR32, start_idx=VGPR_A)
    reg.register_place(b, reg.rocdl.VGPR32, start_idx=VGPR_B)
    reg.register_place(tmp, reg.rocdl.VGPR32, start_idx=VGPR_COPY_A)
    loaded_a, loaded_b = read_a.retile(a), load_b.retile(b)

    # One wave computes 8 x 2 MFMA tiles, with four K steps per tile.
    rows, cols, steps = range(8), range(2), range(4)
    stages, halves, loads = range(STAGES), range(2), range(4)
    # Moving down 16 rows leaves the swizzle bits unchanged. Share one LDS base per K half.
    base = [lds_a.iter + fx.get_scalar(lds_a.layout(0, 0, h, 0)) for h in halves]
    return SimpleNamespace(
        accumulators=c,
        output=output,
        # Buffer offsets count bytes, tensor strides count FP16 elements.
        stride_a=fx.get_scalar(gA.stride[2]) * 2,
        stride_b=fx.get_scalar(gB.stride[2]) * 2,
        # MFMA inputs and accumulators.
        a={(m, k): a[None, m, (k % 2, k // 2)] for m, k in product(rows, steps)},
        b={(s, n, k): b[None, n, (k % 2, k // 2), s] for s, n, k in product(stages, cols, steps)},
        c={(m, n): c[(None, 0), m, n] for m, n in product(rows, cols)},
        # A moves from global memory through temporary registers and LDS.
        global_a=[fx.get_iter(src_a[None, i, 0, 0]) for i in loads],
        copy_a=[tmp[None, i, 0] for i in loads],
        lds_dst={(s, i): dst_a.iter + fx.get_scalar(dst_a.layout(0, i, 0, s)) for s, i in product(stages, loads)},
        lds_src={(s, m, h): base[h] + (s * BLOCK_M + m * 16) * BLOCK_K for s, m, h in product(stages, rows, halves)},
        read_a={(m, h): loaded_a[None, m, h] for m, h in product(rows, halves)},
        # B loads directly into the next set of MFMA registers.
        global_b=[fx.get_iter(src_b[None, i % 2, i // 2, 0]) for i in loads],
        next_b={(s, i): loaded_b[None, i % 2, i // 2, s] for s, i in product(stages, loads)},
    )


@flyc.kernel
def gemm_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
    cdna = cdna4 if get_rocm_arch().startswith("gfx950") else cdna3
    view = make_tile_views(cdna, A, B, C)

    # Prime the first tile with A in LDS and B in registers.
    for i in fx.range_constexpr(4):
        cdna.BUFFER_LOAD_DWORDX4(view.global_a[i], 0, out=view.copy_a[i])
        cdna.BUFFER_LOAD_DWORDX4(view.global_b[i], 0, out=view.next_b[0, i])

    view.accumulators.fill(0)
    for i in fx.range_constexpr(4):
        cdna.DS_WRITE_B128(view.copy_a[i], view.lds_dst[0, i])
    fx.gpu.barrier()

    # The last pair skips the prefetch past the end of K.
    last_pair = K // BLOCK_K - 2
    for k in range(0, last_pair, 2):
        tile_pair(cdna, view, k)
    tile_pair(cdna, view, last_pair, last=True)

    # Each lane writes four rows per MFMA. Reuse the row offsets across both columns.
    row_bytes = fx.Int32(fx.get_scalar(C.stride[0])) * 2
    for m in fx.range_constexpr(8):
        for n in fx.range_constexpr(2):
            dst = fx.get_iter(view.output[(None, 0), m, n])
            values = view.c[m, n].load().to(fx.Float16)
            for i in fx.range_constexpr(4):
                cdna.BUFFER_STORE_SHORT(values[i], dst, 0, soffset=i * row_bytes)


@flyc.jit
def preshuffle_gemm(
    A: fx.Tensor,
    B: fx.Tensor,
    C: fx.Tensor,
    stream: fx.Stream = fx.Stream(None),
):
    preshuffle_layout_B = fx.make_layout(((16, N // 16), (8, 4, K // 32)), ((8, 16 * K), (1, 8 * 16, 8 * 16 * 4)))
    preshuffle_B = fx.Tensor(fx.make_view(fx.get_iter(B), preshuffle_layout_B))

    gemm_kernel(A, preshuffle_B, C).launch(
        grid=(M // BLOCK_M, N // BLOCK_N, 1), block=(THREADS, 1, 1), smem=LDS_BYTES, stream=stream
    )


def shuffle_weight(x: torch.Tensor, layout=(16, 16)) -> torch.Tensor:
    """``x`` in the order the preshuffled loads of B read it: tiles of ``layout`` rows by 16-byte columns.

    Here, not imported from the tests of the repository: the example runs from any folder.
    """
    rows, columns = layout
    width, per_load = columns * 2, 16 // x.element_size()
    tiles = x.view(-1, x.shape[-2] // rows, rows, x.shape[-1] // width, width // per_load, per_load)
    return tiles.permute(0, 1, 3, 4, 2, 5).contiguous().view(*x.shape)


def make_args(A, B, C):
    tA = flyc.from_dlpack(A).mark_layout_dynamic(leading_dim=1, divisibility=16)
    tC = flyc.from_dlpack(C).mark_layout_dynamic(leading_dim=1, divisibility=16)
    return tA, shuffle_weight(B, layout=(16, 16)), tC


def compile_demo():
    host = [torch.zeros(shape, dtype=torch.float16) for shape in ((M, K), (N, K), (M, N))]
    compiled = flyc.compile(preshuffle_gemm, *make_args(*host), compile_only=True)
    (report,) = compiled.region_reports().values()
    assert report["status"] == "ok", report["violations"]
    hot_region, tail_region = report["regions"]
    assert (hot_region["name"], tail_region["name"]) == ("hot", "tail")

    for region, expected_loads in ((hot_region, 16), (tail_region, 8)):
        assert region["mode"] == "manual" and region["order"]["result"] == "ok"
        ops = [inst["asm"] for inst in region["listing"]]
        loads = sum(op.startswith("buffer_load") for op in ops)
        mmas = sum(op.startswith("v_mfma") for op in ops)
        assert loads == expected_loads and mmas == 128
        print(f"{region['name']:4}  {loads:2} global loads, {mmas} MFMAs, {region['waits']} waits")
    return compiled


def run_demo(compiled) -> None:
    A = torch.randn(M, K, dtype=torch.float16).cuda()
    B = torch.randn(N, K, dtype=torch.float16).cuda()
    C = torch.zeros(M, N, dtype=torch.float16).cuda()
    compiled(*make_args(A, B, C), torch.cuda.current_stream())
    torch.testing.assert_close(C.float(), (A @ B.T).float(), atol=1e-3, rtol=1e-3)


if __name__ == "__main__":
    compiled = compile_demo()
    if torch.cuda.is_available():
        run_demo(compiled)
        print("Result correct: True")
    else:
        print("No device: compiled only.")
