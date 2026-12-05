# The schedule as a table, with a dependency model

Load this when you write a hot loop as a `manual` region. The pattern below is the one that held up in
practice: the instruction order is data in the kernel file, one emitter turns it into calls, and a model
checked at import refuses an order that breaks the data flow.

The excerpts apply it to the preshuffle GEMM of `examples/04-preshuffle_gemm.py` (f16, two LDS stages, 64 MFMAs
per stage and wave); the names `thr_sA_s2r`, `mma_frag_A`, `copy_frag_A`, `uni_copy_128b`, `buffer_copy_128b`,
`tiled_mma`, `gA_k`, `K`, `BLOCK_K` are that example's. Written this way, the loop keeps the
example's instructions and output bit for bit. It is a pattern to adapt, not a kernel to copy: a complete
kernel does not belong in this directory.

## 1. The table

One entry per machine instruction of a pipeline stage, in the order it is to run. Take the first version from
the listing of the best existing build (`hotloop.py`), so that the written order starts as a known one:
`python3 $REPO/tools/asm2region.py $PWD/hotloop.lst --steps --stages 2` (`--stages`: the pipeline stages of the
loop body) prints, behind the step table, the steps in this form, one string per stage, named from the data flow
only. On example 08's own hot loop each stage's string is example 08's `SCHEDULE_TEXT` (the table below) word for word:

```
schedule: the steps as a schedule text in the words of the skill's references/schedule-table.md, 2 stage(s); rows without a word (waits and nops not counted): branch 1, other 6
R(m,kb) an LDS read whose result only the MMAs M(m,..) of its stage take as A operand, kb its rank among those reads (by the first k it feeds); RB(n,kb) the same for B operands; RO(i) any other LDS read
W(i) an LDS write, i the rank of its offset; W(i,g) when the stage writes through more than one address register, g that register in the order of first use
LA(i) or LA(i,g) a load whose result W(i) or W(i,g) writes to LDS, LB(j) any other load, S(i) a store, each counted in the stage; BAR s_barrier
M(m,n,k) an MMA: one m for the MMAs that share an A operand or an accumulator, one n for those that share a B operand or an accumulator (each numbered by the step that wrote the operand), k its place on its accumulator in the stage
SCHEDULE_TEXT = (
    # stage 0
    "R(0,0) R(1,0) M(0,0,0) M(0,0,1) R(2,0) M(0,1,0) R(3,0) M(1,0,0) M(0,1,1) LA(0) M(1,0,1) M(1,1,0) "
    # ... the rest of stage 0, then "# stage 1" and its string ...
)
```

`R(m,kb)`, `W(i)`, `LA(i)` and `M(m,n,k)` mean what they mean in the table below, named from the data
flow of the listing; the words this table does not use are `RB(n,kb)` (a read feeding B), `RO(i)` (any other
read), `S(i)` (a store), `W(i,g)` / `LA(i,g)` (a stage that writes through more than one address register)
and `M(i)` (the A and B operands do not tell the MMAs apart; a note line says so). LDS reads that feed MMAs of
another stage are `RO(i)`, with the note `stage s: N LDS reads feed MMAs of another stage: they are named RO(i)
(check --stages)`: a wrong `--stages` shows that way. A load straight into LDS (`buffer_load_dword ... lds`) has no LDS write W, so it is LB(j) even when it carries the A operand.
Paste it, then check that each index means what your emitter takes.

```python
#   R(m,kb)    ds_read:     LDS -> A fragment, row atom m, K half kb
#   M(m,n,k)   MFMA:        C[m,n] += A[m,k] * B[n,k]
#   LA(i)      buffer_load: global A atom i of the next K tile -> copy fragment
#   LB(j)      buffer_load: global B atom j of the next K tile -> the other stage of the B fragment
#   W(i)       ds_write:    copy fragment atom i -> LDS, the other stage
#   BAR        s_barrier
_SCHEDULE_TEXT = (
    # read stage 0 (stage 1 is a second string of the same kind)
    "R(0,0) R(1,0) M(0,0,0) M(0,0,1) R(2,0) M(0,1,0) R(3,0) M(1,0,0) M(0,1,1) "
    "LA(0) M(1,0,1) M(1,1,0) R(4,0) M(2,0,0) M(1,1,1) "
    "LA(1) M(2,0,1) M(2,1,0) R(5,0) M(2,1,1) M(3,0,0) "
    # ... 64 M, 16 R, 4 LA, 4 LB, 4 W in all ...
    "M(5,1,2) M(5,0,3) M(5,1,3) M(6,0,2) W(3) "
    "BAR M(6,1,2) M(6,0,3) M(6,1,3) M(7,0,2) M(7,1,2) M(7,0,3) M(7,1,3)",
)


def _parse_schedule(text):
    steps = []
    for word in text.split():
        name, _, rest = word.partition("(")
        steps.append((name,) + tuple(int(x) for x in rest.rstrip(")").split(",") if x))
    return tuple(steps)
```

## 2. The model, checked at import

The region check proves that the emitted order is the written one. It cannot know that the written one is
right. So the module refuses a table that breaks a dependency, before anything is compiled. The smallest
useful model:

```python
def _check_schedule(steps):
    count, read, k_of = {}, set(), {}
    for step in steps:
        count[step[0]] = count.get(step[0], 0) + 1
        if step[0] == "R":
            read.add(step[1:])
        if step[0] == "M":
            m, n, k = step[1:]
            assert (m, k // 2) in read, f"M{step[1:]} runs before its A atom is read"
            assert k_of.get((m, n), 0) == k, f"M{step[1:]}: K atoms of C[{m},{n}] out of order"
            k_of[(m, n)] = k + 1
    assert count == {"R": 16, "M": 64, "LA": 4, "LB": 4, "W": 4, "BAR": 1}, count
    return steps


SCHEDULE = tuple(_check_schedule(_parse_schedule(text)) for text in _SCHEDULE_TEXT)
```

"Per accumulator the K atoms in the original order" is what keeps the floating-point result bit-identical
under a reorder.

For tuning, where instructions move across stage boundaries, the model has to follow the registers and the
LDS through prologue, loop and tail. The small model above is not enough for tuning; these rules are:

- every MFMA finds the K tile it expects in its A register and in its B register;
- per accumulator the K atoms come in the original order, tile after tile;
- no register is overwritten (by an LDS read or a global load) while an MFMA still needs its old content;
- a copy-fragment atom is written to the LDS before it is loaded again;
- an LDS stage is read only between the barrier behind its last write and the barrier in front of its next
  write (the other waves of the work-group read and write it too);
- at the end every accumulator has seen every K atom.

It helps to describe the loop as a **cycle**, what runs from behind one barrier to the next, with *positions*
counted in MFMAs: an order of the tile's MFMAs plus "this load in front of the MFMA at position 14". A tuning
variant is then one line, and a spacing rule ("loads at least 5 MFMAs apart") is an assertion over positions.
The model checks data flow only. Waits are the compiler's; spacing is what you assert yourself.

## 3. One-atom views, made once

Every operand of a step is sliced before the loop, in plain Python (it runs while the kernel is traced). Below in a
helper outside the kernel body (example 08's `atom_views`), where `range` is Python's; written in the kernel body
itself, each of these loops is `for m in fx.range_constexpr(8):` (`SKILL.md`, section 2):

```python
view = {}
for m in range(8):
    for kb in range(2):
        view["rd_dst", m, kb] = mma_frag_A_retile[None, m, kb]
        for stage in range(2):
            # K half and stage first, then the row atom: the swizzled LDS address then folds to one base
            # per (kb, stage) plus a constant. Otherwise the loop keeps more address arithmetic.
            view["rd_src", stage, m, kb] = thr_sA_s2r[None, None, kb, stage][None, m]
    for k in range(4):
        view["A", m, k] = mma_frag_A[None, m, (k % 2, k // 2)]
    for n in range(2):
        view["C", m, n] = mma_frag_C[(None, 0), m, n]   # the nested first mode (4, 1) needs (None, 0)
```

## 4. The emitter and the regions

```python
reg.register_place(mma_frag_C, reg.rocdl.VGPR32, start_idx=0)     # accumulators: every MFMA in place
reg.register_place(mma_frag_A, reg.rocdl.VGPR32, start_idx=64)
reg.register_place(mma_frag_B, reg.rocdl.VGPR32, start_idx=128)
reg.register_place(copy_frag_A, reg.rocdl.VGPR32, start_idx=160)


def run_pipeline_stage(read_stage, next_k, read_next=True):
    write_stage = read_stage ^ 1
    soffset = {}
    if fx.const_expr(read_next):
        next_k = fx.Int32(next_k)
        soffset["A"] = next_k * gA_k_stride
        soffset["B"] = next_k * gB_k_stride

    def read_A(m, kb):
        fx.copy(uni_copy_128b, view["rd_src", read_stage, m, kb], view["rd_dst", m, kb])

    def mma(m, n, k):
        fx.gemm(tiled_mma, view["C", m, n], view["A", m, k], view["B", read_stage, n, k], view["C", m, n])

    def load_A(i):
        if fx.const_expr(read_next):
            fx.copy(buffer_copy_128b, view["gA", i], view["cpA", i], soffset=soffset["A"])

    # load_B, write_A likewise; barrier = fx.gpu.barrier()
    emit = {"R": read_A, "M": mma, "LA": load_A, "LB": load_B, "W": write_A, "BAR": barrier}
    for step in SCHEDULE[read_stage]:
        emit[step[0]](*step[1:])


for k_iter in range(0, K // BLOCK_K - 2, 2):          # a plain range: a 32-bit loop counter
    with fx.region("hot", mode="manual", lock=True):  # the region is the loop body, not the loop
        run_pipeline_stage(read_stage=0, next_k=k_iter + 1)
        run_pipeline_stage(read_stage=1, next_k=k_iter + 2)

with fx.region("tail", mode="manual"):                # the last two stages, through the same table
    run_pipeline_stage(read_stage=0, next_k=K // BLOCK_K - 1)
    run_pipeline_stage(read_stage=1, next_k=None, read_next=False)
```

- The prologue (first loads, zeroing C, first LDS write) and the epilogue (the C store) stay `auto`: they were
  never ordered by hand, and nothing is gained by freezing them.
- The tail gets a region of its own so that the last stages are not left to the scheduler.
- Only the four fragments are placed. The address registers of the loads and LDS accesses are the
  allocator's; the default lock compares them as values, so it survives edits outside the region. The report
  of this form shows some arithmetic instructions `relocated` (LDS addresses hoisted in front of the loop): allowed.
- What this costs in the report: more VGPRs (the placed fragments are not reused). Check that
  the occupancy of your kernel can afford it; here the LDS limits a SIMD to two waves either way.

## 5. What the table cannot say

The gains of a tuned order are spacing properties ("these loads at least N MFMAs apart", "no LDS read behind
the first LDS write"). The table records positions, the lock records positions, and neither records the
reason: an edit that keeps every dependency and bunches two loads passes every check and can lose time. Put
the reason in a comment beside the table and the spacing into an assertion of the model.
