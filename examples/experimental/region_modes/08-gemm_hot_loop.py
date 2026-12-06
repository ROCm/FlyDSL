# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""The hot loop of the preshuffle GEMM of `examples/04-preshuffle_gemm.py`, written as a schedule table.

The kernel, its tiles and its launcher are those of example 04. There the order of the loop is a request to
the scheduler (`hot_loop_scheduler()`); here it is data: `SCHEDULE_TEXT` has one step per machine instruction,
one emitter turns the steps into calls inside a `mode="manual"` region, and `lock=True` compares what was
emitted with `08-gemm_hot_loop.py.regions.lock` on every compile. The table is the order of the build of
example 04 with its hints, so the listing can be read against that build. The first loads, the zeroing and
the store of C are outside the regions and stay the compiler's.

Run: `python3 examples/experimental/region_modes/08-gemm_hot_loop.py`

Look at:
- "the listing against the table": the memory accesses, the MFMAs and the barrier of the region `hot` are the
  steps of the table with the registers the fragments are placed in, one by one, for both pipeline stages of
  the loop body (asserted, and for the region `tail` too);
- the rows of the report: status `ok`, and the waits as `written+added`, all of them added by the compiler;
- "the lock": the region `hot` was compared with its section of the lock file;
- "Result correct: True" on a device: the output equals `A @ B.T` within the tolerance of example 04.
"""

import os
import re
import sys

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler import region_report as rr
from flydsl.experimental import register_allocation as reg

BLOCK_M = 128
BLOCK_N = 128
BLOCK_K = 64
STAGES_A = 2

M, N, K = 4096, 4096, 4096

# Where the fragments are placed: the first register of the accumulators, of the A fragment (LDS reads), of
# the two stages of the B fragment, and of the copy fragment (A on its way to LDS).
VGPR_C, VGPR_A, VGPR_B, VGPR_COPY_A = 0, 64, 128, 160

# One pipeline stage, one step per machine instruction, in the order it is to run:
#   R(m,kb)    ds_read:     LDS -> A fragment, row atom m, K half kb
#   M(m,n,k)   MFMA:        C[m,n] += A[m,k] * B[n,k]
#   LA(i)      buffer_load: A atom i of the next K tile -> copy fragment
#   LB(j)      buffer_load: B atom j of the next K tile -> the other stage of the B fragment
#   W(i)       ds_write:    copy fragment atom i -> LDS, the other stage
#   BAR        s_barrier
# The order of memory accesses, MFMAs and barrier is the one the build of example 04 has with its scheduler
# hints: two MFMAs between memory accesses but in five places (none once, one once, four three times), the LDS
# writes at the end, seven MFMAs behind the barrier. A reorder is an edit of this text; the lock then stops the compile ("region lock check failed")
# until it is written again with FLYDSL_REGION_LOCK=update.
SCHEDULE_TEXT = (
    "R(0,0) R(1,0) M(0,0,0) M(0,0,1) R(2,0) M(0,1,0) R(3,0) M(1,0,0) M(0,1,1) "
    "LA(0) M(1,0,1) M(1,1,0) R(4,0) M(2,0,0) M(1,1,1) "
    "LA(1) M(2,0,1) M(2,1,0) R(5,0) M(2,1,1) M(3,0,0) "
    "LA(2) M(3,0,1) M(3,1,0) R(6,0) M(4,0,0) M(3,1,1) "
    "LA(3) M(4,1,0) M(4,0,1) R(7,0) M(5,0,0) M(4,1,1) "
    "LB(0) M(5,1,0) M(5,0,1) R(0,1) M(5,1,1) M(6,0,0) "
    "LB(1) M(6,1,0) M(6,0,1) R(1,1) M(6,1,1) M(7,0,0) "
    "LB(2) M(7,1,0) M(7,0,1) R(2,1) M(7,1,1) M(0,0,2) "
    "LB(3) M(0,1,2) M(0,0,3) R(3,1) M(1,0,2) M(0,1,3) "
    "M(1,1,2) M(1,0,3) R(4,1) M(2,0,2) M(1,1,3) "
    "M(2,1,2) M(2,0,3) R(5,1) M(3,0,2) M(2,1,3) W(0) "
    "M(3,1,2) M(3,0,3) R(6,1) M(4,0,2) M(3,1,3) W(1) "
    "M(4,1,2) M(4,0,3) R(7,1) M(4,1,3) M(5,0,2) W(2) "
    "M(5,1,2) M(5,0,3) M(5,1,3) M(6,0,2) W(3) "
    "BAR M(6,1,2) M(6,0,3) M(6,1,3) M(7,0,2) M(7,1,2) M(7,0,3) M(7,1,3)"
)


def parse_schedule(text):
    steps = []
    for word in text.split():
        name, _, rest = word.partition("(")
        steps.append((name,) + tuple(int(x) for x in rest.rstrip(")").split(",") if x))
    return tuple(steps)


def check_schedule(steps):
    """Refuse a table with an MFMA in front of the read of its A atom, with the K atoms of an accumulator out of
    order, or with another number of steps of a kind. Nothing else is checked (a write in front of its load, for
    one): the region check proves the order, not that the order is right."""
    count, read, k_of = {}, set(), {}
    for step in steps:
        count[step[0]] = count.get(step[0], 0) + 1
        if step[0] == "R":
            read.add(step[1:])
        if step[0] == "M":
            m, n, k = step[1:]
            assert (m, k // 2) in read, f"M{step[1:]} runs before its A atom is read"
            # per accumulator the K atoms in ascending order: that keeps the result bit for bit
            assert k_of.get((m, n), 0) == k, f"M{step[1:]}: K atoms of C[{m},{n}] out of order"
            k_of[(m, n)] = k + 1
    assert count == {"R": 16, "M": 64, "LA": 4, "LB": 4, "W": 4, "BAR": 1}, count
    return steps


SCHEDULE = check_schedule(parse_schedule(SCHEDULE_TEXT))


def atom_views(
    thr_gA_k, thr_gB_k, thr_sA, thr_sA_s2r, copy_frag_A, frag_A, frag_B, frag_C, frag_A_retile, frag_B_retile
):
    """Every one-atom view a step uses, sliced once: a copy or an MMA on such a view is one instruction."""
    v = {}
    for m in range(8):
        for kb in range(2):
            v["rd_dst", m, kb] = frag_A_retile[None, m, kb]
            for stage in range(2):
                # K half and stage first, then the row atom: the LDS address is one base plus a constant
                v["rd_src", stage, m, kb] = thr_sA_s2r[None, None, kb, stage][None, m]
        for k in range(4):
            v["A", m, k] = frag_A[None, m, (k % 2, k // 2)]
        for n in range(2):
            v["C", m, n] = frag_C[(None, 0), m, n]
    for n in range(2):
        for k in range(4):
            for stage in range(2):
                v["B", stage, n, k] = frag_B[None, n, (k % 2, k // 2), stage]
    for i in range(4):
        v["gA", i] = thr_gA_k[None, i, 0, 0]
        v["cpA", i] = copy_frag_A[None, i, 0]
        v["gB", i] = thr_gB_k[None, i % 2, i // 2, 0]
        for stage in range(2):
            v["wr_dst", stage, i] = thr_sA[None, i, 0, stage]
            v["ldB_dst", stage, i] = frag_B_retile[None, i % 2, i // 2, stage]
    return v


@flyc.kernel
def gemm_kernel(
    A: fx.Tensor,
    B: fx.Tensor,
    C: fx.Tensor,
    tiled_mma: fx.TiledMma,
    tiled_copy_g2s_A: fx.TiledCopy,
):
    tid = fx.thread_idx.x
    bid_x, bid_y, _ = fx.block_idx

    A = fx.rocdl.make_buffer_tensor(A, max_size=False)
    B = fx.rocdl.make_buffer_tensor(B, max_size=False)
    C = fx.rocdl.make_buffer_tensor(C, max_size=False)

    gA_k = fx.flat_divide(A, (BLOCK_M, BLOCK_K))[None, None, bid_x, None]  # (BM, BK, k)
    gB_k = fx.flat_divide(B, (BLOCK_N, BLOCK_K))[None, None, bid_y, None]  # (BN, BK, k)
    gC = fx.flat_divide(C, (BLOCK_M, BLOCK_N))[None, None, bid_x, bid_y]  # (BM, BN)

    thr_mma = tiled_mma.thr_slice(tid)
    thr_copy_g2s_A = tiled_copy_g2s_A.get_slice(tid)

    uni_copy_128b = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float16)
    buffer_copy_128b = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Float16)
    buffer_copy_16b = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.Float16)

    thr_copy_s2r_A = fx.make_tiled_copy_A(buffer_copy_128b, tiled_mma).get_slice(tid)
    thr_copy_g2r_B = fx.make_tiled_copy_B(buffer_copy_128b, tiled_mma).get_slice(tid)
    thr_copy_r2g_C = fx.make_tiled_copy_C(buffer_copy_16b, tiled_mma).get_slice(tid)

    composed_layout_A = fx.make_composed_layout(
        fx.static(fx.SwizzleType.get(3, 3, 3)),
        fx.make_ordered_layout((BLOCK_M, BLOCK_K, STAGES_A), (1, 0, 2)),
    )
    sA = fx.make_view(fx.get_dyn_shared(fx.Float16), composed_layout_A)  # (BM, BK, STAGES_A)

    thr_gA_k = thr_copy_g2s_A.partition_S(gA_k)  # (VA, VM, VK, k)
    thr_sA = thr_copy_g2s_A.partition_D(sA)  # (VA, VM, VN, STAGES_A)

    thr_sA_s2r = thr_copy_s2r_A.partition_S(sA)  # (VA, VM, VK, STAGES_A)
    thr_gB_k = thr_copy_g2r_B.partition_S(gB_k)  # (VB, VN, VK, k)
    thr_gC = thr_copy_r2g_C.partition_S(gC)  # (VC, VM, VN)

    copy_frag_A = fx.make_fragment_like(thr_sA[None, None, None, 0])  # (VA, VM, VN)

    mma_frag_A = thr_mma.make_fragment_A(sA[None, None, 0])  # (VA, VM, VN)
    mma_frag_B = thr_mma.make_fragment_B(gB_k, stages=2)  # (VB, VM, VK, 2)
    mma_frag_C = thr_mma.make_fragment_C(gC)  # (VC, VM, VN)

    # The four fragments are placed in registers: every MFMA accumulates in place, and the instructions of the
    # loop do not depend on what the allocator does with the rest of the kernel. Placed at fixed, disjoint
    # ranges, they raise the register count of the kernel: the second line of the report has it.
    reg.register_place(mma_frag_C, reg.rocdl.VGPR32, start_idx=VGPR_C)
    reg.register_place(mma_frag_A, reg.rocdl.VGPR32, start_idx=VGPR_A)
    reg.register_place(mma_frag_B, reg.rocdl.VGPR32, start_idx=VGPR_B)
    reg.register_place(copy_frag_A, reg.rocdl.VGPR32, start_idx=VGPR_COPY_A)

    mma_frag_A_retile = thr_copy_s2r_A.retile(mma_frag_A)
    mma_frag_B_retile = thr_copy_g2r_B.retile(mma_frag_B)

    gA_k_stride = fx.get_scalar(gA_k.stride[2])
    gB_k_stride = fx.get_scalar(gB_k.stride[2])

    view = atom_views(
        thr_gA_k,
        thr_gB_k,
        thr_sA,
        thr_sA_s2r,
        copy_frag_A,
        mma_frag_A,
        mma_frag_B,
        mma_frag_C,
        mma_frag_A_retile,
        mma_frag_B_retile,
    )

    def run_pipeline_stage(read_stage, next_k, read_next=True):
        """One pipeline stage, instruction by instruction in the order of SCHEDULE."""
        write_stage = read_stage ^ 1
        soffset = {}
        if fx.const_expr(read_next):
            next_k = fx.Int32(next_k)
            soffset["A"] = next_k * gA_k_stride  # global offset is added on the soffset of buffer_copy_atom
            soffset["B"] = next_k * gB_k_stride

        def read_A(m, kb):
            fx.copy(uni_copy_128b, view["rd_src", read_stage, m, kb], view["rd_dst", m, kb])

        def mma(m, n, k):
            fx.gemm(tiled_mma, view["C", m, n], view["A", m, k], view["B", read_stage, n, k], view["C", m, n])

        def load_A(i):
            if fx.const_expr(read_next):
                fx.copy(buffer_copy_128b, view["gA", i], view["cpA", i], soffset=soffset["A"])

        def load_B(j):
            if fx.const_expr(read_next):
                fx.copy(buffer_copy_128b, view["gB", j], view["ldB_dst", write_stage, j], soffset=soffset["B"])

        def write_A(i):
            fx.copy(uni_copy_128b, view["cpA", i], view["wr_dst", write_stage, i])

        emit = {"R": read_A, "M": mma, "LA": load_A, "LB": load_B, "W": write_A, "BAR": fx.gpu.barrier}
        for step in SCHEDULE:
            emit[step[0]](*step[1:])

    fx.copy(buffer_copy_128b, thr_gA_k[None, None, None, 0], copy_frag_A)
    fx.copy(buffer_copy_128b, thr_gB_k[None, None, None, 0], mma_frag_B_retile[None, None, None, 0])

    mma_frag_C.fill(0)

    fx.copy(uni_copy_128b, copy_frag_A, thr_sA[None, None, None, 0])
    fx.gpu.barrier()

    for k_iter in range(0, K // BLOCK_K - 2, 2):
        # The region is the loop body, not the loop. Its lock is 08-gemm_hot_loop.py.regions.lock: a copy of this
        # file has none, so its first build writes one and says so on stderr.
        with fx.region("hot", mode="manual", lock=True):
            run_pipeline_stage(read_stage=0, next_k=k_iter + 1)
            run_pipeline_stage(read_stage=1, next_k=k_iter + 2)

    with fx.region("tail", mode="manual"):  # the last two stages, through the same table
        run_pipeline_stage(read_stage=0, next_k=K // BLOCK_K - 1)
        run_pipeline_stage(read_stage=1, next_k=None, read_next=False)

    mma_frag_C_f16 = fx.make_fragment_like(mma_frag_C, fx.Float16)
    mma_frag_C_retile = thr_copy_r2g_C.retile(mma_frag_C_f16)
    mma_frag_C_f16.store(mma_frag_C.load().to(fx.Float16))
    fx.copy(buffer_copy_16b, mma_frag_C_retile, thr_gC)


@flyc.jit
def preshuffle_gemm(
    A: fx.Tensor,
    B: fx.Tensor,
    C: fx.Tensor,
    stream: fx.Stream = fx.Stream(None),
):
    preshuffle_layout_B = fx.make_layout(((16, N // 16), (8, 4, K // 32)), ((8, 16 * K), (1, 8 * 16, 8 * 16 * 4)))
    preshuffle_B = fx.Tensor(fx.make_view(fx.get_iter(B), preshuffle_layout_B))

    val_per_thr = 8  # 16B / f16
    thrs_col = BLOCK_K // val_per_thr
    thrs_row = 256 // thrs_col

    tiled_copy_g2s_A = fx.make_tiled_copy(
        fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float16),
        fx.make_layout(((thrs_col, thrs_row), (1, val_per_thr)), ((thrs_row * val_per_thr, 1), (1, thrs_row))),
        fx.make_tile(thrs_row, BLOCK_K),
    )
    tiled_mma = fx.make_tiled_mma(
        fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 16, fx.Float16)),
        fx.make_layout((1, 4, 1), (0, 1, 0)),
        fx.make_tile(None, None, fx.make_layout((4, 4, 2), (1, 8, 4))),
    )

    gemm_kernel(A, preshuffle_B, C, tiled_mma, tiled_copy_g2s_A).launch(
        grid=(M // BLOCK_M, N // BLOCK_N, 1), block=(256, 1, 1), smem=32768, stream=stream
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


def step_registers(step, read_stage):
    """The first register of every vector range in the instruction of a step, from where the fragments are placed."""
    name, *i = step
    if name == "R":
        return (VGPR_A + 8 * i[0] + 4 * i[1],)
    if name == "M":
        m, n, k = i
        c = VGPR_C + 8 * m + 4 * n
        return (c, VGPR_A + 8 * m + 2 * k, VGPR_B + 16 * read_stage + 8 * n + 2 * k, c)
    if name == "LB":
        return (VGPR_B + 16 * (read_stage ^ 1) + 8 * (i[0] % 2) + 4 * (i[0] // 2),)
    return (VGPR_COPY_A + 4 * i[0],) if name in ("LA", "W") else ()


MNEMONIC = {"R": "ds_read_b128", "M": "v_mfma_", "LA": "buffer_load_", "LB": "buffer_load_", "W": "ds_write_b128"}
MNEMONIC["BAR"] = "s_barrier"


def check_listing(region, stages):
    """Assert that the instructions of `region` are the steps of the table, in order; return (step, asm) pairs."""
    want = [(step, stage) for stage, loads in stages for step in SCHEDULE if loads or step[0] not in ("LA", "LB")]
    got = [inst["asm"] for inst in region["listing"] if inst["asm"].startswith(tuple(MNEMONIC.values()))]
    assert len(got) == len(want), f"region {region['name']}: {len(got)} instructions for {len(want)} steps"
    for (step, stage), asm in zip(want, got):
        ranges = tuple(int(x) for x in re.findall(r"v\[(\d+):", asm))
        assert asm.startswith(MNEMONIC[step[0]]) and ranges == step_registers(step, stage), f"{step}: {asm}"
    return [(step, asm) for (step, _), asm in zip(want, got)]


def compile_demo() -> None:
    words = SCHEDULE_TEXT.split()
    print(f"== the table: {len(SCHEDULE)} steps per pipeline stage")
    print(" ".join(words[:12]), "...", " ".join(words[-8:]))

    host = [torch.zeros(shape, dtype=torch.float16) for shape in ((M, K), (N, K), (M, N))]
    compiled = flyc.compile(preshuffle_gemm, *make_args(*host), compile_only=True)
    (report,) = compiled.region_reports().values()
    print("\n== the report")
    print("\n\n".join(rr.format_report(report).split("\n\n")[:2]))  # the kernel and one row per region
    assert report["status"] == "ok", report["violations"]
    hot, tail = report["regions"]
    assert (hot["name"], tail["name"]) == ("hot", "tail")

    print('\n== the listing against the table (region "hot")')
    pairs = check_listing(hot, stages=((0, True), (1, True)))  # the loop body: read stage 0, then 1
    check_listing(tail, stages=((0, True), (1, False)))  # the last stage loads no next K tile
    for step, asm in pairs[:10]:
        print(f"{step[0]}({','.join(map(str, step[1:]))})".ljust(10), asm)
    other = len(hot["listing"]) - len(pairs)
    print(f"... {len(pairs)} of {len(pairs)} steps are the instructions of the region, in order;")
    print(f"    {other} more instructions are the address of the next K tile, {hot['waits']} waits are the compiler's")
    assert all(
        wait["origin"] == "compiler" for wait in hot["added_lines"]
    ), "a wait of the region is not the compiler's"

    print("\n== the lock")
    if os.environ.get("FLYDSL_REGION_LOCK") == "update":  # the lock was recorded, not compared
        print("lock written, run again without FLYDSL_REGION_LOCK")
    else:
        # The comparison of tools/region_report.py --lock, on this report: a cached one was stored by its compile,
        # and one stored under FLYDSL_REGION_LOCK=update does not say that the lock was compared.
        section = rr.read_lock(rr.lock_file(__file__))[hot["lock_key"]]
        changes = rr.diff_section(section, rr.section_lines(report, hot["id"]))
        assert not changes, f"region hot differs from its lock: {changes}"
        print(f"region \"hot\" equals section [{hot['lock_key']}] of {__file__.rsplit('/', 1)[-1]}.regions.lock")


def run_demo() -> bool:
    A = torch.randn(M, K, dtype=torch.float16).cuda()
    B = torch.randn(N, K, dtype=torch.float16).cuda()
    C = torch.zeros(M, N, dtype=torch.float16).cuda()
    preshuffle_gemm(*make_args(A, B, C), stream=torch.cuda.current_stream())
    torch.cuda.synchronize()
    expected = (A @ B.T).to(torch.float32)
    tol = 1e-3 + 1e-3 * expected.abs()  # the tolerance of example 04
    return bool(((C.to(torch.float32) - expected).abs() <= tol).all().item())


if __name__ == "__main__":
    compile_demo()
    if not torch.cuda.is_available():
        print("No device: compiled only.")
        sys.exit(0)
    ok = run_demo()
    print("Result correct:", ok)
    sys.exit(0 if ok else 1)
