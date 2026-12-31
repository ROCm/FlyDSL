# Placing waits in a manual region

## Find the hazard before editing

1. Compile the same kernel with the same target, scheduling options and inputs.
   Keep `force=True` and omit only the restriction under investigation.
   Use the final ISA and the offline listing to locate the region and block.
2. Trace the producer, physical register or LDS range, and the first dependent
   use or overwrite. Check both branch paths, the loop backedge and the tail.
   A wait may protect an operation issued before the region.
3. Place the wait after the producer and any safe independent work, immediately
   before the first hazard on every relevant path. Keep it before a whole
   instruction clause when inserting inside that clause would break it.
4. Recompile with only the relevant mnemonic restricted. Recheck the final
   registers and placement after every edit. Allocation can change the hazard.

A counter threshold allows up to that many outstanding events in its domain.
Start with zero for the specific dependency. Relax only after proving completion
order and counting younger events on **every** path. Two instructions in the
source need not mean two hardware events. Never derive a threshold from the
number of intervening lines or reuse an immediate across architectures.
A wave-local wait does not synchronize other waves or establish memory scope.
For an LDS handoff, check producer completion, a convergent workgroup barrier
when required, and the consumer's own LDS-read dependency separately.

## CDNA counters

For gfx942 and gfx950, use named fields of `fx.rocdl.s_waitcnt`. Omitted
fields are unconstrained. The FlyDSL wrapper accepts 0..63 for VM, 0..15
for LGKM and 0..7 for EXP. `disable_insert="s_waitcnt"` selects the whole
instruction. Individual fields such as `vmcnt` are not selectors.

| Dependency | First conservative action |
|---|---|
| Buffer or global load into VGPRs | Place `fx.rocdl.s_waitcnt(vmcnt=0)` before reading or reusing the destination. |
| LDS read into VGPRs or scalar memory load into SGPRs | Place `fx.rocdl.s_waitcnt(lgkmcnt=0)` before the first use or overwrite. |
| Same consumer depends on both | Use `fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)`. |
| Flat or mixed traffic | Identify all possible domains. Drain both if either path can supply the value. |
| Global to LDS through an asynchronous wrapper | Complete the marked batches as described below. Check VM completion before reading LDS. |
| MFMA result used by arithmetic | Check the target's register hazard table. Memory waits alone do not establish MFMA spacing. |

Keep `expcnt` separate. It tracks GDS on gfx942 and is unused on gfx950.
Do not import gfx1250 split waits, `s_wait_alu` or `s_delay_alu` into these
CDNA paths.

### Relaxing a wait

Count younger events in each domain after the **newest required** event.
Require in-order completion for the events being counted. Take the minimum
safe threshold over incoming paths. Keep zero for uncertain ordering,
including mixed scalar memory and LDS traffic in LGKM.

For example, suppose four ordered buffer reads V0..V3 and two ordered LDS
reads D0..D1 have issued, each contributing one event, with no other traffic.
A consumer of V0 and D0 can use `fx.rocdl.s_waitcnt(vmcnt=3, lgkmcnt=1)`.
For V2 and D1 the corresponding bounds are 1 and 0. Recount when the loop
drains, the compiler combines accesses or a branch skips a load.

### Direct LDS transfers

- Close each batch with `fx.rocdl.asyncmark()`. Place
  `fx.rocdl.wait_asyncmark(0)` before consuming the last outstanding batch.
  With two independent batches G0 then G1, use `wait_asyncmark(1)` for G0
  only when G1 may remain outstanding. Drain the tail. These arguments count
  batches. Inspect the resulting VM events separately.
- Check the LDS base in M0 and the gap to the buffer load. Preserve any
  required `s_nop 0` there. This gap protects the address setup.
- For cross-wave reuse, synchronize after producers complete and again
  before overwriting storage still needed by readers. Each LDS read result
  has its own LGKM dependency.
- If `disable_insert="s_waitcnt"` reports `requires s_waitcnt vmcnt(0)`
  at `wait_asyncmark(0)` for a single CDNA batch, try a full VM drain
  between the marks. Keep any required workgroup barrier.

  ```python
  fx.rocdl.asyncmark()
  fx.rocdl.s_waitcnt(vmcnt=0)
  fx.rocdl.wait_asyncmark(0)
  ```

  This drains all outstanding VM traffic and may reduce overlap. Do not
  apply it blindly to a pipelined partial wait. Recompile, inspect the
  ISA and stop before launch if the conflict remains.

### Register spacing

Treat the tables as pinned LLVM results for adjacent instructions. Check
the physical register ranges after allocation. Try independent work first,
then recompile. An `s_nop n` supplies n+1 wait states in this model. For
example, seven remaining states correspond to `fx.rocdl.s_nop(6)`. Zero
remaining states need no instruction. Do not turn source line counts into
wait states or assume these values are measured latency.

For other pairs, inspect `checkMAIVALUHazards`, `getMFMAReadWaitStates`
and `getMFMAOverlappedSrcCWaitStates` in `GCNHazardRecognizer.cpp`. Replay
`mai-hazards-gfx942.mir` with the matching target. For memory accounting,
check `SIInsertWaitcnts.cpp` and `lds-dma-waitcnt.mir` in the pinned LLVM.

## Verify before launch

Compare the baseline, the restricted version and the corrected candidate.
Keep missing-wait probes compile-only. Check for the suppression warning
and verify the wait is absent in the final ISA. Expect a compile error
for restricted hardware workarounds and synchronization. Use a fresh
compile without caching when checking diagnostics.
Check the final ISA, run the offline order check, then validate the corrected
kernel against a reference on the target GPU before timing it.
