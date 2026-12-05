# Tuning playbook: the method, the instruments, the levers

## Tuning

The levers below are those of gfx942.

1. **Find the saturated resource first, from a thread trace of the shipped kernel**
   (`/capture-kernel-trace`). It gives the stop condition, and only then the levers. The
   waves per SIMD and the matrix unit's idle share of a decoded dispatch directory:

   ```bash
   REGION_GPU=none ${CLAUDE_SKILL_DIR}/scripts/run.sh 120 'python3 $TOOLS/mfma_idle.py $PWD/trace_out/ui_output_agent_<pid>_dispatch_<n>'
   ```

   | Saturated | Sign | What gains | No room when |
   |---|---|---|---|
   | the matrix unit, two waves per SIMD | the unit idles while every wave of the SIMD is blocked in the loop | the order of loads, LDS reads and writes, barriers around the MFMAs | what is idle has a wave outside the loop, or all waves at loads that stall at their own issue |
   | the matrix unit, three waves per SIMD | the unit is almost fully busy as shipped | not order: fewer VALU instructions in the loop, the VGPR count under the next threshold | from the start |
   | the vector ALU (no matrix instructions, many waves) | a VALU instruction executes nearly all the time | the instruction form through `fx.rocdl.mir` (one-register instructions share a slot, packed ones do not) | the order of loads, stores and barriers: from the start |
   | wave waiting | waits, barriers and stalled loads are a large share of an iteration | loads earlier and spread, loads where the wave waits anyway, fewer instructions | an iteration takes (waves per SIMD) x its issue time |
   | memory | many waves, the unit mostly idle, loads stall at their issue | nothing in the order | from the start |

   Two waves on a SIMD compete for its matrix unit: short instructions between two MFMAs
   hide (a wait that does not block, an LDS read, a scalar instruction), long ones do not
   (loads, LDS writes, barriers, VALU instructions).
2. **Take the gains that are not order, and name them as such**: occupancy (the VGPR count
   of every variant); address arithmetic out of the loop through `soffset=` (no region
   needed); the instruction form through `fx.rocdl.mir`; `hoist=True` on the region (`references/levels.md`),
   as an arm of its own, with the waves per SIMD of both arms.
3. **Then the order, one change per arm**, each timed:

   ```bash
   REGION_GPU=0 ${CLAUDE_SKILL_DIR}/scripts/run.sh 1800 'python3 $TOOLS/ab.py --out $PWD/ab1 --rounds 5 --aa orig --arm orig=file:$PWD/orig_case.py --arm mine=file:$PWD/mine_case.py --arm nohints=file:$PWD/nohints_case.py'
   ```

   - **Two timing states**: consecutive GPU processes can alternate between two states of
     the same binary, a small step apart; `ab.py` runs two processes per arm per round and
     repeats one arm (`--aa`) as the noise floor. Never compare single runs. **A gain
     counts only beyond the A/A band**; three rounds are a *screen*, a reported number is
     from five. Do not pipe `ab.py` through `tail` if you rely on its exit status. Repeat a
     disturbed run (one outlying round, a wide A/A band).
   - **Levers that recurred** on matrix-bound kernels with two waves: global loads spread
     apart (a train of close loads costs, one close pair does not); LDS reads kept out from
     between and behind the LDS writes; LDS writes earlier before the barrier; the next
     stage's first reads issued ahead. With three waves none of them applied and one hurt.
   - **What never gained**: fewer wait lines (a wait that does not block is free); bunching
     memory instructions; removing compiler padding.
   - **Time every shape the kernel is used with**: an order that is fastest at one size
     can be slower at another (the waves of a SIMD take unequal turns).
4. **A thread trace** shows which instruction stalls and for how long, and it is the only
   way to the stop condition; it does not replace timing (a suggestion of
   the trace can be slower, and the traced CU can predict a gain where the launch loses). Scripts for loops,
   loops with branches, unrolled pipelines and kernels without matrix instructions:
   `references/tuning.md` section 6. Without a trace: one `fx.rocdl.s_nop(15)` per stage in
   front of one instruction, one arm per place plus a control; it says *that* the wave is
   blocked, not on what.
5. **Write down why**: the gains are spacing properties, the table states positions, the
   lock records positions and not reasons. Put the reason and its measurement beside the
   table and assert it in the model. A rule is an envelope of what was measured, not a
   cause.
6. **Report, for every result**: the kernel from `kernels/` and its configuration (which
   test or benchmark row), build and arch, the case file and the code object with their
   sha256, the `ab.py` ratio line with its A/A band and the positive control, `vgpr_count`
   and waves per SIMD, the split of the gain into "no region needed", "instruction form"
   and "order", whether the output is bit-identical, and what was not verified.

Load this before the first `ab.py` run or thread trace of a tuning task. Everything was measured on gfx942 at
the LLVM pin of this feature: treat the levers as hypotheses on another target, the method as given.

## 1. The method: find the saturated resource first

Order is one lever among several, and on some kernels it has no room. So the first step is a thread
trace of the shipped kernel (section 6) and one question: **which resource is saturated?** The answer gives the
stop condition, and only then the levers.

| Saturated resource | How it shows in the trace | What gains | Stop when | Kernels |
|---|---|---|---|---|
| **The matrix (MFMA) unit, two waves per SIMD** | the unit idles while every wave of the SIMD is blocked in the loop (waits, loads, LDS writes, barrier); launch time follows the unit's idle share | the order of memory instructions around the MFMAs: loads spread, reads out from between writes, writes earlier before the barrier, reads behind the barrier | what is idle has a wave outside the loop, or every wave at a load that stalls at its own issue | the example GEMM, production GEMM bf16, MoE prefill |
| **The matrix unit, three waves per SIMD** | the unit is almost fully busy as shipped; all waves are blocked in the loop at once for a negligible share of the time | not order. Fewer VALU instructions in the loop (address arithmetic out of it), the VGPR count kept under the next threshold | at once: check the VGPR thresholds and the in-loop VALU count, then stop | production GEMM fp8 |
| **The vector ALU** (no or few matrix instructions, many waves per SIMD) | a VALU instruction executes nearly all the time; barriers and load waits of one wave are filled by the others | the instruction *form*: one-register instructions share a slot, packed ones do not; the written order of those instructions. Not the order of loads, stores, barriers | the ALU is busy and slot sharing no longer rises | softmax |
| **Wave waiting** (waits, barriers and loads stalling at their issue are a large share of an iteration) | per-iteration accounting by kind of instruction | loads issued earlier and spread, loads placed where the wave waits for an LDS result anyway, fewer instructions (constants and addresses in placed registers) | the waiting share is down and an iteration takes about (waves per SIMD) x the issue time of its instructions | paged-attention decode |
| **Memory** | many waves per SIMD, the matrix unit mostly idle, loads stall at their issue for a long time, MFMAs a small part of a wave's time | nothing in the order | at once | MoE decode shape |

Rules that held across the kernels:

- **Waves per SIMD first.** On gfx942 `floor(512 / vgpr_count)`, capped by LDS (work-groups per CU = LDS per CU
  / LDS per work-group) and at 8; the region report states it in its second line, and the trace shows it as
  the wave slots in use (`mfma_idle.py`). It decides which row of the table you are in, and the order changes
  it (section 2).
- **What hides between two matrix instructions of a wave and what does not.** Two waves on a SIMD compete for
  its matrix unit; while the unit serves the other wave, a short instruction is free. Hides: a `s_waitcnt` that
  does not block, an LDS read, a scalar instruction. Does not hide: a global load, an LDS write, a barrier, a
  wait that really waits, two instructions between the same two MFMAs, and **a VALU instruction** (it runs on
  the pipeline the other waves' MFMAs need).
- **In the traces taken, the oldest wave of a SIMD was served first**, for the matrix unit and for the vector
  ALU. A wave keeps the unit until it blocks; if nothing blocks between barriers the waves take unequal turns
  and the dispatch ends late (a launch can be slower at one size and fastest at another). So: time every shape the kernel is
  used with, and compare the launch durations of the trace run with the traced CU's span.
- **The traced CU is not the launch.** One CU per shader engine is traced; it can predict a gain where the launch
  loses. Every change goes through `ab.py`.
- **A trace suggestion can be wrong**: LDS writes reversed to save waits can be slower in the launch.
- **The prediction to check**: the ratio of the busy shares of two builds should be their timing ratio.
- **In a kernel bound by the vector ALU, write the loads first.** In the order "load, arithmetic, load,
  arithmetic" every load is waited for before the next is issued, and a `manual` region keeps that order.

## 2. Before the order: three things that are not order

1. **Occupancy.** Unplaced registers are values whose lifetimes follow the written order, so the order sets
   `vgpr_count`, and `vgpr_count` sets the waves per SIMD. One register buffer per fragment kind can gain a wave
   per SIMD where two buffers cost registers; the order is what makes the single buffer legal (MoE prefill), and
   the gain is not occupancy alone when the schedules differ too. An unhinted build can lose a wave (production
   GEMM fp8). No check stops it without a lock (`reg.cap` checks a region's footprint, not the kernel's count; a
   lock records the occupancy and fails when the waves per SIMD the registers allow change): **read the waves per SIMD of every variant**
   (the second line of the region report; `hotloop.py` prints `vgpr_count`; `/isa-resource-diff`). "Placing fragments whole costs nothing" holds
   only where LDS limits occupancy anyway.
2. **Gains that need no region.** Vector address arithmetic of the loads out of the loop: slice the atoms of K
   tile 0 before the loop and pass the K tile as `soffset=`; a dynamic K-tile index makes every atom address a
   per-iteration `v_add_u32`. Try
   such changes on the shipped kernel first and take *its* listing as the starting order; report them apart
   from the order. Not every such change gains: scalar tile offsets on the MoE kernel were slower.
   Inside a `manual` region invariant arithmetic stays in the loop unless the region is written `hoist=True`
   (`references/levels.md`): time it as an arm of its own, with the waves per SIMD of both arms (what leaves holds its
   registers across the loop), and report it apart from the order too.
3. **Gains from the instruction form.** Arithmetic written as `fx.rocdl.mir` fixes which instruction is emitted
   (and is ordered like a memory instruction). Softmax gained from this, not from order. Report it as
   "instruction form", not as order.

## 3. The A/B method

`ab.py --out <new dir> --rounds 5 --aa <base> --arm <base>=<case> --arm <name>=<case>[,K=V] ...`: each arm in
its own processes with fresh caches, arm order rotated per round, the first `--arm` the base of every ratio,
`--aa` a second copy of one arm.

- **Two timing states**: consecutive GPU processes alternated between two states of the same binary, a fraction of a
  percent apart. Two consecutive processes per arm per round cancel it. Never compare two single runs.
- **Verdict**: "beyond noise" = every round's ratio outside the range of the A/A ratios of the same run. A band is
  narrow on a quiet GPU and widens with fewer rounds and on very short kernels. A band can be so narrow that a
  tiny ratio reads "beyond noise": that is no finding.
- **Screening against reporting**: three rounds (or one) rank variants; a number in a report is from five.
- **A ratio between two arms neither of which is the base** has no verdict line: compute it per round
  (`python3 ${CLAUDE_SKILL_DIR}/scripts/pair_ratio.py <ab dir> a/b`), judged by the same rule, and say so.
- **Positive control in every run, on the kernel under test**: the kernel's own hint switch
  (`enable_scheduler=False`; fences removed), not the example's pair. First compare
  the code object's sha256 of the no-hints build with the shipped one: the hints can all be inactive in the
  configuration under test, and then the control has to come from another shape or a control variant. **An
  added `s_nop` can be absorbed** (a short nop train behind the loads can be within noise while a much
  longer one costs): use
  a control on the resource the trace shows saturated (8 extra
  `fx.rocdl.mir("V_EXP_F32_e32", x, type=fx.Float32, side_effects=True)`). Hints are not
  always worth something: in some configurations they make a kernel slower.
- **What a control must show, and what to conclude when it does not.** The control is an arm that is
  slower by construction, by about the size of the effect you look for: it must come out slower beyond
  the A/A band in every round, or the run cannot see such a change. On a GEMM hot loop of loads and MMAs,
  nop-train and written-wait controls were absorbed or came out faster in 5 of 6 runs; the controls that
  registered were one more load per iteration (whose result a store keeps) and a nop train at a small grid.
  **A control within the band or faster than A makes the run not
  attributable**: no claim from it, in either direction. Change the control (another resource, a smaller
  grid) and run again; say so where a result would have been.
- **Freeze the sources of a run.** Every process imports the case file and the kernel again: editing a file an
  A/B run in flight uses changes an arm between rounds or ends the run. Copy the sources into a snapshot
  directory per run and point the case at it, or do not edit until the run has ended.
- **Long and short kernels.** The default is 2100 launches per process. For a kernel whose launch is so long
  that this would take minutes per process: `--samples 20 --launches 5 --warmup 10`.
- **A disturbed run** shows as a large in-process spread or one outlying round (a busy host can turn
  verdicts into "within noise"): look at the per-round ratios
  and repeat the run. Compile-only jobs beside a timing run widen the band.
- **Integrity**: `ab.py` exits 1 and prints `PROBLEM:` when an arm's binary changes between rounds, the A/A pair
  is not one binary, or outputs differ between arms. A pipe through `tail` hides the exit status. A kernel whose
  reductions are fast-math is not bit-identical after a restructuring: `--allow-output-diff`, the test's own
  tolerance, and the number of differing elements in the report.
- **A bit comparison is weak evidence for the accumulation order with fp8 inputs**: most products add exactly
  in f32, so a reversed order can differ in only a few words. The order is guaranteed by the dependency model's
  static check (`schedule-table.md`), not by the output comparison.
- **One change per arm.**
- Every `ab.py` process compiles against the lock: a variant in a copy needs its own lock or `lock=False`
  while exploring. An arm's settings are split at commas: a value cannot hold one.

## 4. Levers and non-levers across the kernels

| Lever | Applied | Did not apply |
|---|---|---|
| Global loads spread apart (not bunched; a train of close loads costs, one close pair does not) | example; GEMM bf16; MoE (bunched, and 4 against 6 apart); paged attention: the main gain, with issuing them earlier | GEMM fp8 with three waves: 6 apart is *slower* |
| LDS reads kept out from between and behind the LDS writes | example; GEMM bf16; MoE | GEMM fp8: nothing; paged attention: LDS traffic is a small part of an iteration |
| LDS writes earlier before the barrier | example; MoE | production GEMM: already 22 MFMAs before the barrier; paged attention: the writes depend on the result computed right before |
| The next stage's first reads issued ahead (behind the barrier, or some MFMAs ahead of their use) | example; GEMM bf16; GEMM fp8 for two reads | GEMM fp8: one read must *not* be ahead (unequal turns); more reads ahead slower at one size |
| Memory instructions in the places where the wave waits anyway | paged attention: two loads per waiting place (three or four are slower) | |
| Constants and addresses in placed registers, set before the loop | paged attention | MoE: fragments in fixed registers; paged attention: placed LDS offsets no gain, placed invariants cost |
| Loop-invariant arithmetic out of the loop with `hoist=True` (`references/levels.md`) | a paged-attention decode loop on gfx942, one measurement on a loaded host: 2.9 % faster than the same manual-mode code without it, every round beyond the A/A band, output bit-identical; measured with the developer switch `-amdgpu-fly-manual-hoist=2` (all manual-mode code asking), which gives the same code object as `hoist=True` on the region | not measured on another kernel |
| The barrier's position among the MFMAs | MoE: the best position depends on the waves per SIMD | production GEMM: within noise |
| Fewer wait lines (an order that lets the compiler need fewer; written group waits) | nowhere: a wait that does not block is free (example, paged attention: fewer wait lines, no gain) | |
| Removing compiler padding | not available and not provable | |

Costs: an `s_nop 15` where the wave is not blocked costs measurably; a
`manual` region around a `for` loop keeps the test at the top (one compare and one branch more per iteration);
`range(..., init=[...])` gives a 64-bit loop counter.

## 5. The nop probe: locating a stall without a trace

One `fx.rocdl.s_nop(15)` per stage in front of one instruction, in `manual` code; one arm per place, plus a
control arm with the nop in front of an MFMA that needs nothing new. Where the wave is blocked anyway the nop is
absorbed; the shortfall against the control says how much of the nop's length the wave is blocked there.

- Limits: it saturates at the nop's length; it credits blocking to the probe even if the blocking wait is some
  instructions later; it cannot see the barrier; it says that the wave is blocked, not on what; where the
  saturated resource is not the wave's own (softmax) it is absorbed everywhere.
- **Half-absorbed probes can mislead**: a wait that the probe credits may not block. Use it for strong
  contrasts only.

## 6. Thread trace

A `rocprofv3` thread trace gives, per instruction, how often it ran and how long it took and stalled, and per
wave the time line. Capture it as `/capture-kernel-trace` describes (the decoder library, one GPU pinned with
`ROCR_VISIBLE_DEVICES`); `/kernel-trace-analysis` ranks stalls over the whole kernel. Check that the traced
dispatch's time agrees with the timed one.

**Positive control**: the kernel's no-hints build against the shipped one must show in the trace what timing
shows.

**Reading it**

- The first traced dispatch is cold: with `kernel_iteration_range: "[1, [3-4]]"` read the last two dispatches
  and require that they agree.
- Captures of one binary differ in time per iteration (a few dozen waves are sampled): compare
  kinds and shares, not single totals. A capture taken while another process used the GPU (the tool reports
  context save-restores or an incomplete stitch) is discarded.
- Trace a long kernel on a smaller grid with the same code object (`trace_drive.py` prints the code object's
  sha256, which ties a capture to the timed binary).
- With three waves per SIMD the time per iteration summed over a wave's instructions is too low (the time a
  wave waits for the unit between two instructions belongs to no instruction), and the per-instruction "stall"
  of an MFMA or a VALU instruction is mostly waiting for a turn. The headline "total stalls" of a whole-kernel
  ranking counts that as stall, which reads as the opposite of what is going on.
- The idle share depends on the window: compare builds with one script and one window. The time of the SIMD per
  matrix instruction predicted the timing ratios better than the idle share on one kernel.

**Scripts** (`${CLAUDE_SKILL_DIR}/scripts/`; each takes a decoded dispatch directory
`<output_directory>/ui_output_agent_<pid>_dispatch_<n>`):

| Script | Computes | For |
|---|---|---|
| `mfma_idle.py <dir>` | per SIMD: wave slots in use, waves alive on average, the distribution of distances between matrix instructions, **the idle share of the matrix unit** | any MFMA kernel; the first thing to run |
| `loopstat.py <dir> [--list]` | time per loop iteration per wave by kind of instruction; with `--list` every non-MFMA instruction with its average time and stall | a hot loop of one block |
| `cfloopstat.py <dir> [--list]` | the same for the loop, the prologue and the epilogue | a hot loop of several blocks (conditional arms) |
| `barrierstat.py <dir> [--tiles] [--fold P] [--list A:B]` | the kernel cut at its `s_barrier` instructions; segments folded with period P | a kernel without a loop (a pipeline unrolled at trace time) |
| `valustat.py <dir>` (needs numpy) | per SIMD: the busy share of the vector ALU, the share of time two instructions execute, what the waves do while it is idle | a kernel bound by the vector ALU |
| `trace_drive.py <case file> [launches]` | the driver for a capture: compiles a case file, launches it, prints the build and the code object's sha256 | every capture |

Job-file settings used: `kernel_iteration_range: "[1, [3-4]]"`, `advanced_thread_trace: true`,
`att_target_cu: 1` (one CU per shader engine is traced), `att_shader_engine_mask: "0xf"`,
`att_simd_select: "0xf"`, `att_buffer_size: "0x6000000"`.

**What it is worth**: a trace from the start saves compiles: the largest gains are usually the largest
non-MFMA entries of the first capture.

## 7. Spacing, and what the source cannot say

- The gains are spacing properties ("these loads at least N MFMAs apart", "this read in front of that write",
  "this read *not* ahead of its use"). The table states positions; the dependency model checks data flow; the
  lock records positions, not reasons. An edit that keeps every dependency and bunches a train of loads passes
  every check and can lose time. Put the reason and its measurement in a comment beside the table and an
  assertion into the model (`schedule-table.md`).
- A spacing rule is an envelope of what was measured, not a cause: a rule can refuse cases that were
  never measured. Widen a rule by a measurement, never by argument.
- **The same order is not the same speed.** An order lifted into a region can be slower than the code it came
  from: address arithmetic is emitted at each copy (a VALU instruction between two MFMAs is not free), and the
  region's end is a scheduling boundary, so what follows the region no longer interleaves with its last MFMAs.
- **The compiler's own order is no template**: it can move MFMAs across barriers and load more than one tile
  ahead. Lift it by data flow, and expect the model to need more fragment buffers than the source has.
- **Library code in a region**: a library helper that writes several narrow LDS reads (`fx.coop.BlockReduce`
  writes one scalar read per warp) has them merged by the compiler, and the region fails with `removed`
  (`messages.md`). End the region in front of the library call and begin another behind it.
- There is no scheduling helper in the tree: write the table and its model per kernel.
- Not expressible: a probe as a compile option; per-instruction timing in the region report; a guard on the
  kernel's VGPR count.
