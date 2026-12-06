---
name: region-modes
description: >
  Write, migrate, lock and tune the instruction order and register placement of a FlyDSL hot loop
  with region modes (experimental): `fx.region(name, mode="auto"|"manual",
  compiler="assist"|"check"|"none", hazards=..., lock=...)`, `reg.*` placement, `fx.rocdl.mir(...)`,
  the region report and lock, `tools/asm2region.py`, `tools/asm2raw.py`, `r.bind` / `r.read`.
  Use to write a hot loop as a manual region, migrate a kernel off scheduler hints, fences or
  inline asm, keep an assembly sequence, place values in fixed registers, lock a hot loop, tune
  from a thread trace and A/B timing, or read a `RegionError`, a region report or a
  `.regions.lock` file. Kernel structure: `/flydsl-kernel-authoring`; LLVM knobs: `/llvm`.
  Usage: /region-modes <kernel, region or question>
allowed-tools: Read Write Edit Bash Grep Glob
---

# Region Modes: Written Instruction Order and Register Placement

A region lets the kernel author decide what LLVM's schedulers and register allocator otherwise decide; after
code generation the compiler checks that it kept what was written. A compile that did not is a
`flydsl.RegionError` naming the instruction, and no binary is returned or cached.

**Experimental**: gfx942 on the device, gfx950 compile only, gfx1250 partly (`references/architectures.md`);
names may change without a deprecation period. Authoritative: `docs/experimental/region_modes.md`,
`docs/experimental/register_allocation.md`, `docs/experimental/machine_instructions.md`. This card covers
writing, comparing, the report and the lock; the rest is in `references/` (table at the end). **Prove the
instrument before reading it**: a check that cannot fail tells nothing (`references/setup.md`).

## 1. Start here

Read and run `examples/experimental/region_modes/00-starter.py`: one whole kernel (loads, MFMAs, stores) with a
manual region, the MMA written as `fx.gemm` and as `fx.rocdl.mir`, a `fx.range_constexpr` loop, a
`fx.const_expr` flag, and the report printed. Examples 01-10 each show one more part (their README).
Every run goes through the wrapper, with a fresh JIT cache (a warm one hands back an older binary):

```bash
RUN=${CLAUDE_SKILL_DIR}/scripts/run.sh                              # run.sh <timeout seconds> '<command>'
REGION_GPU=none $RUN 300 'python3 $REPO/examples/experimental/region_modes/00-starter.py'   # compile only
REGION_GPU=0 $RUN 600 'python3 $TOOLS/run_arm.py --case file:$PWD/mine_case.py --out $PWD/try1'
```

`$REPO`, `$TOOLS`, `$PWD` expand inside. **Where a tool is**: `asm2region.py`, `asm2raw.py`,
`region_report.py` and `region_compare.py` are `$REPO/tools/`; every other tool of this skill (`run_arm.py`,
`hotloop.py`, `compare_listing.py`, `skeleton.py`, `ab.py`, ...) is `$TOOLS/`. `REGION_GPU=<n>` runs on idle GPU n,
`none` sets `COMPILE_ONLY=1` (unset it for pytest). Work outside the repository. Build check, case files, controls:
`references/setup.md`.

`run_arm.py --case file:CASE.py --out DIR --json [--fail-on-warning]` compiles only and prints one JSON result
(also `DIR/compile.json`): code object, listing, report, lock verdict, warnings, and why it failed (no traceback in
the result). stdout stays empty only when the compiler aborts the process (an LLVM ERROR) or `--out` names a folder
that `run_arm.py` did not make. The same DIR can be given again: the earlier run's folder is kept as `DIR.earlier-<n>`, and the last key,
`replaced`, says what that run gave (its `ok` is that run's, not this one's).
`unscoped_lds_loads` counts the loads into LDS of manual regions that have no alias scope, by cause; `"m0"` (an
address from `fx.rocdl.write_m0`, `fx.copy(m0=)`) means the compiler adds no wait for a later LDS read of the
loaded data: that wait (`s_waitcnt vmcnt`, and the barrier) is yours to write.

**Quick paths**: one short page per task, three or four steps with a link to the long text.

| You want to | Page |
|---|---|
| write a region around a hot stretch | `references/quick-write.md` |
| migrate a kernel off scheduler hints | `references/quick-migrate.md` |
| keep an assembly sequence in a kernel | `references/quick-assembly.md` |
| change a few instructions of a kernel you have (lift in place) | `references/quick-lift-in-place.md` |

## 2. Python that runs while the kernel is traced

A kernel body is traced once; plain Python in it runs then, not on the device.

- **A loop that only repeats what is traced, or builds views or a dict of them: `for k in fx.range_constexpr(n):`.**
  `k` is a Python int, so it indexes a fragment. `range(n)` and `fx.range(n)` make a loop of the kernel (a dict
  built in one: `TypeError: for-body: carried variable ...`), and a region around or inside it becomes several.
- **An `if` that only chooses what is traced: `if fx.const_expr(flag):`.** One branch is traced. A value first
  set in a branch of a bare `if flag:` on a Python value is not defined behind it (`NameError`).

## 3. The words

`with fx.region(name, mode=..., compiler=..., hazards=..., lock=..., hoist=...):` (everything but the name by
keyword; leave an argument out for its default; `None` is refused).

| Level | You write | Checked | Stays the compiler's |
|---|---|---|---|
| `mode="auto"` (also the kernel default) | a name | nothing; the two ends are scheduling boundaries | everything |
| `mode="manual"` (level `compiler="assist"`, also when left out) | the order of everything in it | each instruction-level op emitted once, in its block, in the written order | unplaced registers, waits and nops, which instructions compute arithmetic, branches |
| `mode="manual", compiler="check"` | order, every register, every encoding; straight-line code | on top: every defined register placed, only instruction-level ops, `fx.rocdl.mir` kept as written; a missing wait or nop is a finding of `hazards=` | what is added in front of the region for its first instruction |
| `mode="manual", compiler="none"` | every instruction on registers, labels, branches | that LLVM can encode it; nothing is added inside | `references/none-level.md` |

`hazards=` is written only on a `compiler="check"` region: `"warn"` (left out on gfx942 / gfx950: nothing is
added, the warning names the call to write), `"error"`, `"fix"` (left out elsewhere: the compiler adds it). An
**instruction-level op** is what is one instruction: a memory access (`fx.copy` of one atom, a load or store),
one MMA (`fx.gemm` on one atom), a wait, nop or barrier, an `fx.rocdl.mir` op. Arithmetic is not one.
Switches set only `auto` or `manual`: `FLYDSL_REGION_MODE='*=auto'` gives the compiler's build of a migrated
kernel, `FLYDSL_REGION_MODE=mma=manual` one region. Full rules: `references/levels.md`.

Older spellings are each an error that gives the line to write: `mode="exact"` is
`mode="manual", compiler="check"`; `padding="report"` / `"error"` is `hazards="fix"` / `"error"`;
the compile hint `region_modes={"mma": "manual"}` is `region_mode="mma=manual"`; the switch value `exact` is
`mode="manual", compiler="check"` in the source; `fx.rocdl.mi` is `fx.rocdl.mir`.
<!-- api-check: ignore -->

## 4. Wrap: a manual region around a stretch

From `00-starter.py`:

```python
acc_C = frag_C[(None, 0), 0, 0]  # the accumulator of the one atom: four values per lane
with fx.region("mma", mode="manual"):  # the written order is the emitted order
    for k in fx.range_constexpr(K_STEPS):  # a loop that builds views is written so too
        fx.copy(copy_atom, src_A[None, 0, k], dst_A[None, 0, k])
        fx.copy(copy_atom, src_B[None, 0, k], dst_B[None, 0, k])
        if fx.const_expr(use_mir):
            a = frag_A[None, 0, k].load()[0]
            b = frag_B[None, 0, k].load()[0]
            acc = fx.rocdl.mir(MFMA, a, b, acc_C.load(), 0, 0, 0, type=fx.Vector[fx.Float32, 4])
            acc_C.store(acc)
        else:
            fx.gemm(mma_atom, acc_C, frag_A[None, 0, k], frag_B[None, 0, k], acc_C)
```

- **Regions inside the loop, around the stretches where the order of memory accesses and MMAs matters, in an
  `auto` kernel.** Leave an arithmetic-heavy stretch (a softmax) between two regions: in a region it is not
  scheduled and can be slower. A region around a `for` keeps the loop's test at the top.
- **One op, one instruction**: slice one-atom views before the region; `fx.gemm` on rank-1 slices is one MFMA;
  a fragment whose first mode is nested, such as C's `(4, 1)`, is indexed `frag[(None, 0), m, n]`. Make buffer
  tensors before the region. Write each access once and use its value.
- **Write the order as a table** of steps and one emitter, checked by a dependency model at import, so that a
  reorder is an edit of the table: `references/schedule-table.md`.
- **No scheduling hint in manual-mode code** (refused while tracing). `sched_barrier(0)` is accepted and has no effect there: the written order is final,
  and the final ISA is the same with and without it (`references/writing.md`, "Migrating an existing kernel").
  A migration off hints drops it too, also in a branch that this build does not trace. A helper
  shared with `auto` code: call it inside `with fx.region.drop_hints_in_manual():`.
- **Arithmetic is not scheduled, but still the compiler's**: folded, merged, selected in another form; two
  independent steps can be merged into packed instructions behind an op written after them, and the report
  still says `order ok`. Read the listing when the place matters.
- **Waits and nops are the compiler's** at every level but `none`: recomputed for the final order; a wait you
  write stays as written, and a strict one (`vmcnt(0)`) leaves the compiler no per-consumer wait to add after it:
  it can remove the compiler's waits and serialize the loads. `fx.rocdl.wait(load=0)` is `s_waitcnt vmcnt(0)` on gfx942 (`load=`, `lds=` on every target,
  or the target's counter: `vmcnt=0`); a nop is `fx.rocdl.s_nop(1)`.

What the compiler no longer does in manual-mode code, and you do (the table with the symptoms:
`references/levels.md`): hoisting loop invariants (every loop around manual-mode code is fenced: compute them
before the loop, or write `hoist=True`); keeping constants in registers across the loop (a placed
`fx.rocdl.mir("S_MOV_B32", ...)` before the loop); merging arithmetic shared by branch arms; fusing neighbouring
LDS accesses (LLVM's load and store optimizer merges two `ds_read_b64` of auto code into one `ds_read2_b64` and
leaves the memory instructions of manual-mode code as written: name the wide instruction, below); issuing loads
ahead of the arithmetic between them (write the loads first); refining the kernel's own pipeline waits (delete
them in the region). The shipped order copied into a region is slower until this list is worked off.

Two LDS reads of 8 bytes, 16 bytes apart, that the hinted build reads with one `ds_read2_b64`:

```python
addr = fx.Int32(byte_offset)  # the LDS byte address of the first read
pair = fx.rocdl.mir("DS_READ2_B64_gfx9", addr, 0, 2, False, type=fx.Vector[fx.Int32, 4], side_effects=True)
first = fx.Vector(pair).shuffle(fx.Vector(pair), [0, 1])  # words 0-1: the read at addr
second = fx.Vector(pair).shuffle(fx.Vector(pair), [2, 3])  # words 2-3: the read 16 bytes on
```

The two offsets count 8 bytes (`0, 2` is emitted as `offset1:2`). In `flash_attn_generic` on gfx942 (B 2, S 256, 8
heads, D 128, bf16, causal: `test_lse_dense[2-256-8-8-128-dtype0-True]`), migrated to a manual region, the kernel
has 64 LDS reads and the hinted build 62; with this form for the two pairs, 62.

**`hoist=True`** (`mode="manual"`, level `assist`) lets the compiler take loop-invariant arithmetic and
constants out of the loop; listed under `hoisted`. An arm of its own: read the waves per SIMD of both arms.

**`fx.rocdl.mir`** names one machine instruction: LLVM name with its form, operands in the instruction's order,
`type=` for the result, `out=` for its register, `side_effects=True` for a memory access; `scc=`, `vcc=`, `m0=`
for implicit operands; `alias=` on LDS accesses: `fx.rocdl.mir("V_ADD_U32_e64", a, b, type=fx.Int32)`; `api.md`.

**Loads into LDS, M0 where you put it**: in a `mode="manual"` region `m0 = fx.rocdl.write_m0(dst)` writes M0
at its place and `fx.copy(atom, src, dst, m0=m0)` reads it, instead of the compiler's `s_mov_b32 m0` (and its
`s_nop 0`) in front of each load; the report line `m0:` counts the writes the compiler had to copy
again. `references/writing.md`.

**Registers**: `from flydsl.experimental import register_allocation as reg`;
`reg.register_place(frag, reg.rocdl.VGPR32, start_idx=32)` places a fragment, `x = reg.rocdl.VGPR32[40](x)` a
value (use what is returned). Place only what has to stay put (MMA accumulators). The VGPR count sets the waves
per SIMD (gfx942: `floor(512 / vgprs)`): read the occupancy line of every variant. `references/registers.md`.

## 5. Compare

```bash
REGION_GPU=none $RUN 300 'python3 $REPO/tools/region_compare.py -- python3 $TOOLS/run_arm.py --case file:$PWD/mine_case.py --compile-only'
REGION_GPU=none $RUN 300 'python3 $REPO/tools/region_compare.py -- python3 $PWD/mine.py'   # a script of your own
```

It compiles your command twice, as written and with each manual region switched to `auto` (the command must pass
both and be repeatable: an assertion on the manual report or a fixed `--out` fails the second; `run_arm.py`
without `--out` makes a new directory per run), and counts both builds per region by class (wide
reads, constants, address arithmetic, waits, nops; last column manual minus auto). For a migration, then the hot
loop against the reference by data flow: `hotloop.py`, `compare_listing.py --mnemonics-only`, `skeleton.py`,
`bitident.py` (`references/setup.md`, "Verifying"); ten fresh processes whenever a wait or barrier changed.

`$REPO/tools/region_compare.py --outside ORIG.lst NEW.lst --orig-slice A:B --report R.json --region NAME` says
whether the code outside one region is unchanged between two whole-function listings (`hotloop.py --whole`): EQUAL,
REORDERED, REGISTERS or DIFFERENT, exit 0 only for EQUAL, which also needs the same instructions in front of the
region and behind it (one that crossed the region gives REORDERED and is named; with registers changed too it
gives DIFFERENT and the crossing is named by mnemonic); waits and nops outside are reported,
`--waits` makes them decide.

`hotloop.py CO --whole --json F.json --report R.json` (or `waitnop.py LISTING.lst`) counts nops under the
instruction behind them, waits by counter, per loop and per region part. A count by neighbour is a count, not a
cause: a nop stands in front of an instruction; the hazard it covers can lie with one before it.

## 6. Read the report

```python
compiled = flyc.compile(launch, *host_args, compile_only=True)
print(compiled.region_report_text(listing=True))  # the dicts: compiled.region_reports()
```

Or keep every report and print it: `FLYDSL_REGION_REPORT=$PWD/rep` on the run, then
`python3 $REPO/tools/region_report.py $PWD/rep --listing --plan` (the report is kept for a failing compile too).
`run_arm.py` keeps them in `<out>/regions`, unless `FLYDSL_REGION_REPORT` is set: then they go where it points
(one stderr line says so). The head line's `mode` is the kernel's mode, not a region's.

- Line 2 is the occupancy: `registers .. VGPRs, .. AGPRs, .. SGPRs, LDS .. bytes (static LDS only): N waves per SIMD (registers allow .., LDS allows ..; waves_per_eu asks for .. | waves_per_eu not set)`. When the registers allow fewer waves than `waves_per_eu` asks for, the compile passes with a
  `flydsl.RegionWarning` that names both numbers (`waves_asked` in the JSON).
- One row per part: mode, block, status, instructions, waits and nops as `written+added`, compiler copies,
  register footprint, `relocated` (arithmetic written there and emitted elsewhere), the order check. Under it,
  per check region, `region "clamp": hazards="error"`: the value compiled with (left out: the target's default).
- The listing marks with `~` the waits and nops the compiler added, `c` its copies; `allowed, no action:` needs none.
- **A compile can pass every check and be worse.** Each time: the listing against your table; the added waits
  against the reference; the `created` lines (constants made in the loop); the waves per SIMD.

| Message starts with | Change |
|---|---|
| `plan: pin of ...` | another register, or place the wider value (`references/registers.md`) |
| `removed: ... is in no emitted instruction` | an access merged or deleted: write it once and use its value; write the wide access |
| `moved: ... is outside it` | write the op where it is read; buffer tensors before the region |
| `moved: ... is selected behind it` | write the read at its first use, or another table |
| `a compiler="check" region needs a wait or nop that is not written` | write the call the line names, or `hazards="fix"` |
| `shape:` | control flow other than `if` / `else` and one-exit loops: end the region before it |
| `region lock check failed` | section 7 |

Every message and its cure: `references/messages.md`; the report: `references/report.md`. Every `RegionWarning`
an error: `warnings.simplefilter("error", flydsl.RegionWarning)`, or `python3 -W error::RuntimeWarning` inside
`$RUN`'s quotes; `-W error::flydsl.RegionWarning` works in pytest only (`python3` ignores it and goes on).

## 7. Lock

`lock=True` on a `mode="manual"` region keeps its emitted instructions in `<file>.regions.lock`, beside the
source file that holds the `with fx.region(...)` statement, and compares them on every compile and cache hit.
A build whose lock file does not exist yet writes it and goes on, with one line on stderr:
`region lock: <path> did not exist; wrote it with <n> lines for <k> region[s]. Later builds are compared with it.`
A lock file that has no section for the region (a new shape, another arch) takes it, with one line on stderr:
`region lock: <path> had no section for <k> region[s] of this build; added <n> lines. Later builds are compared with it.` `FLYDSL_REGION_LOCK=compare` (a CI run) writes
nothing: a missing file or section fails.

```bash
FLYDSL_REGION_LOCK=update REGION_GPU=none $RUN 600 'python3 $PWD/mine.py'       # write
REGION_GPU=none $RUN 600 'python3 $PWD/mine.py'                                 # check
```

- **Write it only by a build (the first one, or `FLYDSL_REGION_LOCK=update`), never by hand.**
- It compares order, opcodes, immediates, your waits and nops, and planned registers literally; unplanned
  registers as values (`v%3`), so an edit elsewhere that renumbers registers does not fail it. `lock="literal"`
  compares every register. The waves per SIMD the registers allow are compared too.
- What the compiler added (`~` lines) is compared as a `RegionWarning`, not an error: an edit in front of the
  loop can change them. Cure: a wait written in front of the loop, then the lock rewritten.
- **One section per kernel, region, arch and key.** The key of a section ends with a digest of the kernel's
  signature and of the plain constants (numbers, strings, booleans, `None`, and tuples, lists and dicts of them)
  the kernel function reads from the function that makes it, such as an argument of a factory. A new shape, or
  an instruction order passed as a factory argument and edited, is another section: "no section", not a diff.
  **Read a value that changes from build to build, such as the order of a schedule table, from a module-level
  table**: it is not part of the key, so an edit of it is compared with the lock.
- `lock="digest"` keeps one line per part, `= digest sha256:<64 hex> lines=<n> waits=<w> nops=<p> copies=<c>`, instead of its lines: the same
  comparison, but a difference names the part only, and a changed count of the `~` lines warns without lines.
- `lock=` on a region that is `auto` (written, or by the kernel's mode with `mode=` left out) is an error.

**Before `FLYDSL_REGION_LOCK=update`, read the diff.** A failed check names the first differences; to see all,
keep the report of the failing compile and compare it with the lock:

```bash
FLYDSL_REGION_REPORT=$PWD/rep REGION_GPU=none $RUN 600 'python3 $PWD/mine.py'
REGION_GPU=none $RUN 120 'python3 $REPO/tools/region_report.py $PWD/rep --lock $PWD/mine.py.regions.lock'
```

Show the lines under `differs from the lock` to whoever owns the change; update only when each one is intended
(an edit of the table, a change of LLVM or FlyDSL). **Survival test** before relying on a lock: an edit outside
the region that changes the code object must pass, a swap inside must fail. `references/lock.md`.

## 8. Migrate, tune, other levels

- **Migrate** on a copy, one step at a time, each compiled, compared and timed: reference output, listing and
  one `ab.py` run first; helpers mode-aware, not forked (`fx.region.current_mode()`); fences
  out, regions in, the order from the reference listing as a table: `tools/asm2region.py LISTING --steps --stages N
  --out DIR --name NAME` prints its steps (a row named by its pos) and the schedule text, and writes both to
  `DIR/NAME_steps.txt` and `DIR/NAME_steps.json` (`schedule`: the stage strings; `rows`): read the file, do not cut
  the text out of stdout; LISTING may be `hotloop.py`'s of your own build; then section 4's list; inline asm to `fx.rocdl.mir`; lock, survival test last.
  A migration is done when the counts of MMA, LDS read, buffer load and buffer store instructions equal the hinted
  build's (`hotloop.py CO --whole --json F.json`: `counts` `mfma`, `ds_read`, `buffer_load`, and the `buffer_store`
  entries of `by_mnemonic`); a difference is cured (two LDS reads the hinted build fused: the `DS_READ2_B64_gfx9`
  form of section 4) or explained.
- **Tune** from the saturated resource in a thread trace of the shipped kernel; take and name the gains that
  are not order (occupancy, `soffset=`, the instruction form, `hoist=True`); then one change of order per arm,
  timed with `ab.py` against an A/A band and a positive control that registers; a control that is absorbed or
  faster makes the run not attributable (`references/tuning.md`, "Positive control"). State results against a kernel from
  `kernels/` with its own test's configurations. `references/tuning.md`.
- **`compiler="check"`**: a straight-line stretch that must come out register for register, typically lifted
  from assembly with `tools/asm2region.py`, nested in a manual region (`references/lifting.md`).
- **`compiler="none"`**: a whole kernel, or a region inside other code, written on registers; launch hints,
  `r.bind` / `r.read`, places and exits: `references/none-level.md`. `tools/asm2raw.py` lifts a code object.

## References

| File | Load when |
|---|---|
| `references/quick-write.md`, `quick-migrate.md`, `quick-assembly.md`, `quick-lift-in-place.md` | the short path of a task, before the long pages |
| `references/setup.md` | the build, the run wrapper, case files, positive controls, verifying a result |
| `references/levels.md` | the levels, `hazards=` and the switches in full; what manual-mode code leaves to you |
| `references/writing.md` | writing a region (control flow, parts, library code); migrating a kernel |
| `references/schedule-table.md` | a hot loop as a table with a dependency model |
| `references/registers.md` | placements, anchors, occupancy |
| `references/report.md`, `references/messages.md` | reading the report; a message and its cure |
| `references/lock.md` | the lock in full |
| `references/tuning.md` | before the first A/B run or thread trace |
| `references/tools.md` | a tool's options, case files for bf16 / fp8 kernels |
| `references/lifting.md` | keeping an assembly sequence; lifting a code object |
| `references/none-level.md` | `compiler="none"`, places, launch hints |
| `references/api.md` | a signature, the lock file format, a placement or `mir` pattern |
| `references/architectures.md` | the target is not gfx942; the verified environment |

## Keeping this skill current

This file ships with the feature: change it in the same change that changes the feature. A renamed or removed
name, option, report column or message: fix it here and in `references/`, and run the command that shows it
once. `python3 scripts/check_docs_api.py --all` checks that the `fx.*` names resolve (not the paths). Keep this
file a card (a rule with its reason, a command that runs); detail goes to `references/`.
