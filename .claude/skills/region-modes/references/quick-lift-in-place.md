# Quick path: change a few instructions of a kernel you already have

The kernel stays as the compiler makes it; one stretch becomes a `compiler="check"` region you can edit. The
walk-through, run on a small kernel: `docs/experimental/region_modes_lift_in_place.md`.

1. **Compile the kernel and keep the listing**, find the stretch in it and slice it (`hotloop.py ... --slice`).
2. **Lift the slice** with `tools/asm2region.py` and put the generated region into the kernel where the stretch
   was; the values that enter and leave it are passed in and out (`lifting.md`, "What you still write by hand").
3. **Edit the lifted instructions**, compile, and compare with the old build: `tools/region_compare.py --outside`
   says whether the code outside the region is unchanged (`SKILL.md` section 5).
4. **Lock the region** and run the survival test (`lock.md`).

A stretch with a loop head, an exit test or rotated loop counters does not lift as one region in place
(`docs/experimental/region_modes_limits.md`).
