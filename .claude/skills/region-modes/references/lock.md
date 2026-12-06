# The lock

The detail behind the card (`SKILL.md`), which keeps the procedure.

## The lock

`fx.region(..., lock=True)` stores the region's emitted instructions in
`<file>.regions.lock`, beside the source file that contains the `with fx.region(...)`
statement, and compares them on a compile and on a disk-cache hit. A build whose lock file does
not exist yet (a new file, a copied example in a directory of its own) writes the file and goes on,
with one line on stderr: `region lock: <path> did not exist; wrote it with <n> lines for <k> region[s]. Later builds are compared with it.` A lock file
this process did not write on a first build (or one put in its place since) that has no section for the region (a new shape, another arch, a
region added to a locked kernel) fails: build it with `FLYDSL_REGION_LOCK=update`, as below, then without.
A lock file this process wrote on a first build takes the sections it lacks (another arch, shape or
configuration later in the process; its present sections are compared as always), with one line on stderr:
`region lock: <path> was written by a first build earlier in this process and had no section for <k> region[s] of this build; added <n> lines. Later builds are compared with it.` A locked region that a
switch makes `auto` is an experiment: not compared, one `RegionWarning` (`region "qk": lock not
compared: ...`), and `FLYDSL_REGION_LOCK=update` under the switch is a `RegionError` that
leaves the file as it is. A later call in the same process
is checked again, with its warnings and its `FLYDSL_REGION_REPORT` file, only when the
lock file, `FLYDSL_REGION_LOCK`, `FLYDSL_REGION_REPORT`, the warning filters or what the
kernel declares changed since its last check that passed; a failed check is repeated on
every call, and `update` records on every call. `lock=` on a region
written `mode="auto"` is an error, and so is `lock=` on a region without `mode=` that the kernel's own mode makes
`"auto"` (a `flydsl.RegionError` naming the line of the `with`); one that a switch makes `"auto"` is compiled
without its lock, with a `lock not compared` line (on stderr for `FLYDSL_REGION_MODE`, a warning for the hint).

```bash
RUN=${CLAUDE_SKILL_DIR}/scripts/run.sh
FLYDSL_REGION_LOCK=update REGION_GPU=0 $RUN 600 'python3 $TOOLS/run_arm.py --case file:$PWD/mine_case.py --out $PWD/try1'   # write
REGION_GPU=0 $RUN 600 'python3 $TOOLS/run_arm.py --case file:$PWD/mine_case.py --out $PWD/try2'                             # check
```

- **Write it only by a build (the first one, or `FLYDSL_REGION_LOCK=update`), never by hand**: the file is the
  compiler's statement of what it emitted. A copied kernel writes its own lock on
  its first build, or takes a copy of the original's.
- It compares (*lock format 4*; format 3 files are read too): order, opcodes, immediates, the waits and nops you wrote,
  and planned registers literally; unplanned registers as values, per part; what the
  compiler added (`~` lines): a change is one `RegionWarning` and the compile goes on,
  whatever `hazards=` of the region says (part of the error when the check fails for
  another reason; for a strict check, the warning filter of `references/report.md`). `lock="literal"` compares every
  register. A lock holds what the build that wrote it emitted: where `hazards="fix"`
  merges or tightens waits you wrote, the same source under `"warn"` / `"error"` does not
  match it (and the other way round), so write the lock under the `hazards=` value the
  region is compiled with. In a region that is mostly arithmetic it locks every arithmetic instruction
  the compiler chose. In a lock, an `s_mov_b32 m0, sN` that the compiler puts in front of an LDS load (with or
  without `m0=`) is a `~` line, told but not compared; an `s_movk_i32 m0, K` of a plain load stays a compared
  line, because K is the load's LDS address.
- **One section per kernel, region, arch and key.** The name of a section ends with a digest of
  the kernel's signature and of the plain constants (numbers, strings, booleans, `None`, and
  tuples, lists and dicts of them) the kernel function reads from the function that makes it,
  such as an argument of a factory. Another problem shape, an edited schedule table the kernel
  reads from its factory, or a new factory parameter is "no section", not a diff: the error lists
  the sections the file holds for the region on the same arch, when it holds any. **A value that changes from build to build, such
  as an instruction order, goes in a module-level table**, which is not part of the name: an edit
  of it is then compared with the lock. A kernel needs one section per shape it is compiled for;
  a new shape fails to compile until the lock is updated.
- **`lock="digest"`** keeps, per part, one line `= digest sha256:<64 hex> lines=<n>`: the sha256
  of the lines a `lock=True` part compares. A difference is one line per part, `part <p>: differs
  from the digest the lock holds (<n> lines locked, <m> now), and a digest keeps no lines`, with
  the cure to lock with `lock=True` and update to see the lines. A digest lock compares the
  compared lines only: a change of a `~` line (what the compiler added) is not reported by the
  lock; the report's `m0:` line and its wait / nop counts show it. Changing `lock=True` to
  `"digest"` (or back) on the same code is no change. The counts of the reference kernels in
  `examples/experimental/region_kernels/` are watched by `compile_all.py --check` there, not by
  their locks.
- **Survival test, before relying on it**: on a copy of kernel and lock, an edit outside
  the region that changes the code object (check its sha256: an edit the optimiser deletes
  proves nothing) must still pass, and a swap of two instructions inside it must fail with
  `region lock check failed` (`operands changed` at the positions that use the swapped
  results, or `removed` + `added`; `swapped: positions` only with planned registers). A
  lock holds the region, not the code around it. **But its `~` lines can change with that
  code**: an edit in front of the loop that leaves a load pending at the region's entry adds
  a wait inside the region, and the compile warns (`region lock: what the compiler added
  changed`, `+ s_waitcnt lgkmcnt(0) after position 8`). **Cure: a wait written in front of
  the loop** (`fx.rocdl.s_waitcnt(lgkmcnt=0)` for that line), lock rewritten with it. On a
  flash attention migrated to manual regions (gfx942, compile level), `fx.rocdl.s_nop(0)`
  in front of the loop then gave no warning; the added wait stayed in the region in both
  builds. Written in the loop in front of the region, the `~` lines were those of the
  build without the edit, at one wait per iteration. If the edit is intended,
  `FLYDSL_REGION_LOCK=update`. Test one edit in front of the loop and one between two
  regions inside it. Writing or dropping `hoist=True` fails the
  lock once too when something left the loop, by `removed` and `operands changed` (`references/levels.md`).
  So does a change of LLVM or of FlyDSL that changes the region's instructions: read the
  diff, then `FLYDSL_REGION_LOCK=update`.
- **Occupancy is recorded, the waves the registers allow are compared**: each section
  keeps the comment `# occupancy: vgprs=.. agprs=.. sgprs=.. lds=.. waves=.. lds_waves=..` of the whole
  kernel (`lds_waves=`: what the LDS of the compile that wrote it allowed; never compared), and a compile whose registers allow another number of waves per SIMD fails the
  lock check. The limit the LDS of a launch sets is not in the lock; a lock whose `waves=`
  is a number the LDS limited fails once and is rewritten with `update`.
- `FLYDSL_REGION_LOCK=update` records the locks instead of checking them, and the compile
  says so in one line on stderr.
