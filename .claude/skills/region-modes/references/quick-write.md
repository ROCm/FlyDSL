# Quick path: write a region around a hot stretch

Four steps. The long text is behind each link; read it only where a step fails.

1. **Run the starter, compile only**, so that you see a report that is ok before you change anything:
   `REGION_GPU=none $RUN 300 'python3 $REPO/examples/experimental/region_modes/00-starter.py'`
   (`$RUN` and the wrapper: `SKILL.md` section 1; the build: `setup.md`). The last lines say the two MMA forms give
   the same instructions in the same order.
2. **Wrap only the stretch where the order of memory accesses and MMAs matters**: `with fx.region("name",
   mode="manual"):`. Slice one-atom views and make the buffer tensors before the region; write a loop that only
   builds views as `fx.range_constexpr`; write an `if` that only chooses what is traced as `fx.const_expr`.
   Leave arithmetic-heavy stretches (a softmax) outside. `SKILL.md` sections 2 and 4, `writing.md`.
3. **Read the report**: `status ok`, `order ok`, the waits and nops as `written+added`, and the occupancy line
   (waves per SIMD). A build can pass every check at one wave per SIMD. `report.md`; a message and its cure:
   `messages.md`.
4. **Only then lock it** (`lock=True`) and run the survival test: an edit outside the region must pass, a swap
   inside it must fail. `lock.md`.

What manual-mode code leaves to you (hoisting, constants, fused LDS accesses): `levels.md`.
