# Registers and occupancy

The detail behind the card (`SKILL.md`), which keeps the procedure.

## Registers and occupancy

`from flydsl.experimental import register_allocation as reg`. A **placement** asks for a
value at given register numbers. In a kernel with a region it is validated before
allocation and checked after it; a placement that is not met is a `RegionError`.

- **Occupancy first: the VGPR count sets the waves per SIMD, the written order and the
  number of register buffers change it, and without a lock no check stops it.** On gfx942
  `floor(512 / vgpr_count)` waves, capped by LDS: 148 VGPRs three waves, 176 two. Losing a
  wave costs throughput; a version with one register buffer per fragment kind (the order
  makes the single buffer legal, the buffer saves the registers) can reach another wave.
  **Read the occupancy line of
  the report (`references/report.md`) for every variant.** Placing fragments whole raises the count: free only
  where LDS limits occupancy anyway.
- **Place only what has to stay put.** The default lock compares a register nobody planned
  as a *value* (`v%3`), so an edit elsewhere that renumbers registers does not fail it.
- **Worth placing**: MMA accumulators, so that every MFMA accumulates in place:
  `reg.register_place(frag, reg.rocdl.VGPR32, start_idx=n)` on the fragment itself, in the
  block that creates it. **All loaded fragments or none**: a placed fragment holds its
  registers only while it is live, and unplaced values move into the gap. A value:
  `x = reg.rocdl.VGPR32[40](x)`; use only what is returned. A buffer resource:
  `gA = reg.rocdl.SGPR32[36:40](fx.rocdl.make_buffer_tensor(A))`. The result of a named
  instruction: `out=`. A constant: the placed named move of `references/levels.md`.
- **A placed value whose original is still used costs a copy** at the placement (`copy_of`
  in the plan), in the loop if the call is. "Used" includes what the compiler derives: a
  common subexpression, the same value in library code, an induction variable, a shared
  constant. Place a value where it is computed last, and in the part where it is read. In
  a `compiler="check"` region the copy is an error.
- **A value anchor is not a placement**: `v = reg.anchor(v, reg.rocdl.VGPR32)` (a list or
  tuple gives the same shape back) keeps the value in some VGPR at that point, no fixed number;
  the compiler neither moves its computation across the call nor folds it into its reader.
  It replaces the hand-written empty inline asm (`"=v,0"`) and works in a
  `compiler="check"` region too, where it adds no instruction; there the value must already
  have its register (it enters the region, or `out=` made it), and reading the value
  without the anchor behind the call is an error. Use the returned value from there on.
  `docs/experimental/register_allocation.md`, "`reg.anchor`".
- **Placing is not always a gain**: fixed registers against write-after-read,
  placed LDS offsets and placed invariants can gain nothing or cost. Measure each.
- **Placements are checked only in a kernel that has a region, manual-mode code, a group or
  a cap**; elsewhere they are hints. The VGPR budget (stated in every report; it follows
  the launcher's `block=`, and a placement past it is `past-budget`), the reserved
  registers and more patterns: `references/api.md`.
