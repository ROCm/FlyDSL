# Quick path: migrate a kernel off scheduler hints

Four steps, each compiled and compared before the next. The long text: `writing.md`, "Migrating an existing
kernel".

1. **Reference first**: save the output and the listing of the hinted build's hot loop, and its counts of MMA,
   LDS read, buffer load and buffer store instructions (`hotloop.py CO --whole --json F.json`, `SKILL.md`
   section 8).
2. **Hints out, region in.** Delete every scheduling hint in the code the region holds, and every bare
   `sched_barrier(0)` with them, also in a branch this build does not trace: it is accepted in manual code and
   does nothing there. A helper shared with `auto` code stays: make it mode-aware (`fx.region.current_mode()`) or
   call it inside `with fx.region.drop_hints_in_manual():`. A wait is not a hint: decide each written wait on its
   own (`levels.md`, the waits row; a strict `vmcnt(0)` removes the compiler's finer waits).
3. **Order from the reference listing**, as a step table: `tools/asm2region.py LISTING --steps --stages N`
   (`lifting.md`, "The step table"; `schedule-table.md`).
4. **Counts equal the reference's.** A difference in LDS reads is usually two reads (or writes) that the hinted
   build fused: name the wide instruction with `fx.rocdl.mir`. For writes:

   ```python
   # ds_write2_b64 addr, data0, data1 offset1:2 (the offsets count 8 bytes); data0 and data1 are 64-bit values
   fx.rocdl.mir("DS_WRITE2_B64_gfx9", addr, data0, data1, 0, 2, False, side_effects=True)
   ```

   The read form is `DS_READ2_B64_gfx9` (`SKILL.md` section 4, `api.md`). Also read the waves per SIMD and, on
   gfx950, the `s_nop` count of the softmax (`levels.md`).
