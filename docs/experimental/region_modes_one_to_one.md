---
orphan: true
---

<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 FlyDSL Project Contributors -->

# Assembly one to one: a listing as a `compiler="check"` region (experimental)

You have straight-line assembly or a hot loop, from a code object, an objdump listing or an inline-asm block,
and you want a FlyDSL kernel that emits exactly those instructions. `tools/asm2region.py` writes the source of a
`compiler="check"` region from the listing, and three checks show that the region is faithful. This page says what
"one to one" promises, which check shows it, and what the tool refuses. The reference for the options is
[`region_modes.md`](region_modes.md) ("Lifting assembly into a region"); the limits are in
[`region_modes_limits.md`](region_modes_limits.md).

Words used here: a *listing* is text with one instruction per line (objdump text, a code object, or the
`hotloop.py` form in which a wait or nop line starts with `~`); a *fragment* is the part of it that is lifted; a
*live-in* is a register the fragment reads before it writes it, a *live-out* one it leaves written; a *check
region* is `fx.region(..., mode="manual", compiler="check")`; the *lock* is the file `<source>.regions.lock`, with
one *section* per locked region.

## What one to one means

For the fragment, the build that contains the region emits, inside the region:

- the instructions of the listing, in the order of the listing, with the registers, the immediates and the
  encodings of the listing;
- the waits, nops and barriers of the listing, as written;
- nothing else: the compiler adds no instruction, removes none and changes none.

The guarantee covers a branch-free stretch of a hot loop. A whole loop with inner branches is not covered: the
tool cuts the fragment at each branch (see "What is refused, and why"), and what lies between the pieces is yours.

It does not mean that the code around the region is the code of the original build, and it does not mean that
the region is the same as the original on a device: it is the same instructions, entered in the state the
fragment was cut in (the registers the author binds, the loads still in flight). Both are in the limits page.

A wait or nop that the compiler needs and the listing does not hold is the one case where a binary can differ
from the listing. The setting `hazards=` decides what happens:

| `hazards=` | A needed wait or nop that the listing lacks |
| --- | --- |
| not written (`"warn"` on gfx942 and gfx950) | a `flydsl.RegionWarning` that names it; the compile passes and the binary lacks it, so a region under the default can build a binary that lacks a needed wait, with only a warning |
| `"error"` | a `flydsl.RegionError`; no binary |
| `"fix"` | the compiler adds it; the region then emits the listing plus what it added, not the listing |

The guarantee is shown under `hazards="error"`. `asm2region.py --hazards error` writes it into the region.

A wait that the first instruction of the region needs because of the code in front of the region is not a
finding of the region. The compiler adds it in front of the region and says so in a warning, also under
`hazards="error"`: `the compiler added 's_waitcnt vmcnt(0)' in front of the region, for the code before the
region; write fx.rocdl.wait(vmcnt=0) first in the region to own it`.

## The three checks

| Check | It shows | How |
| --- | --- | --- |
| The faithful-lift check | the compiled code contains the fragment, instruction for instruction | `compare_listing.py --expected NAME.expected.lst --got CODE_OBJECT --whole --fragment` ends with `PASS: fragment matches: 16 instructions, same order, same operands` and `waits and nops: equal (4)` |
| A lock with no `~` line | the compiler added nothing inside the region | write the lock (`lock=True`, `FLYDSL_REGION_LOCK=update`); `grep -c '^~' NAME_region.py.regions.lock` prints `0` |
| `hazards="error"` | no needed wait or nop is missing | the compile succeeds |

None of the three replaces the others. The comparison reads the binary, the lock keeps the result for the next
compile, and `hazards="error"` makes a missing wait a failure at compile time instead of a line in the output.
The output of the compiled kernel is a fourth check, on a device, and it is yours to run.

## The steps

The commands are those of the example below, from the repository root with FlyDSL importable (the skill's
`run.sh` only sets that up). `SCRIPTS` is `.claude/skills/region-modes/scripts`.

```bash
# 1. The listing: instructions 0..15 of the hot loop of a code object; the waits and nops between them stay.
python3 $SCRIPTS/hotloop.py kernel.hsaco --slice 0:15 --out frag.lst
# 2. Lift: lift/frag_region.py holds the region, lift/frag.expected.lst what it must emit.
python3 tools/asm2region.py frag.lst --arch gfx942 --out lift --name frag --hazards error
# 3. Compile a kernel that calls the region (no device needed) and compare what it emitted with what was lifted.
python3 $SCRIPTS/run_arm.py --case file:frag_case.py --out lift/run --compile-only
python3 $SCRIPTS/compare_listing.py --expected lift/frag.expected.lst --got lift/run/kernels.hsaco --whole --fragment
```

`frag_case.py` is yours: a case file for `run_arm.py` whose kernel binds every live-in, calls `frag(...)` of
`lift/frag_region.py` and uses every live-out (next section). `asm2region.py --test-kernel` writes such a kernel with
a made-up value in every live-in register; that option is experimental.

The tool needs the instruction list of the LLVM in use: the `llc` of `$MLIR_PATH`, else that of `$REF_LLVM`, writes it
into `--out` as `machine-op-list-<arch>.tsv`.

The example is the first 16 instructions of the hot loop of the preshuffle GEMM of `examples/04-preshuffle_gemm.py`
on gfx942: the lift reports `lines 21: instructions 16, waits 4, nops 1`, `written in the region: 16 of 16
instructions, and all 4 waits and 1 nops` and `cannot be written: 0`, and step 3 ends with the two `PASS` lines
above. The lock of the same region, written with `lock=True`, has the section header, `# occupancy: ...`, `= check`
and the 16 instructions, 4 waits and 1 nop, and no `~` line.

`--slice A:B` counts instructions from 0, not waits and nops, and holds both ends: `--slice 0:15` is 16 instructions,
with the waits and nops in front of A and between A and B, and none behind B (the same for `hotloop.py` and
`asm2region.py`). `--only REGEX` keeps only the instructions that match
(the waits and nops stay), for a fragment into which the compiler mixed instructions of the code behind it;
`--addr` and `--func` pick a stretch of objdump text.

The head of `<name>_region.py` says which file is generated: lifting again
with the same `--out` and `--name` writes `<name>_region.py`, `<name>_report.txt`, `<name>_report.json` and
`<name>.expected.lst` anew, and an edit made there is lost. To change the region, copy the file next to your
kernel and edit the copy ([`region_modes_lift_in_place.md`](region_modes_lift_in_place.md), steps 5 and 6).

A real kernel lifted this way is
[`pa_decode_tile_qk_region.py`](../../examples/experimental/region_kernels/pa_decode_tile_qk_region.py): the
paged-attention decode kernel of `kernels/attention/` with the QK chain of its KV loop, 47 MFMA, kept one to one as a
check region for one BF16 configuration, on gfx942 and gfx950, and its lock. The lifted lines are written there as
the loop they are, with a table of the registers of each target. What keeping the stretch costs the code around it
is in [`region_modes_limits.md`](region_modes_limits.md) ("Lifting in place and none regions").
What you still write is in the next section.

## What you still write

The tool writes the region; the kernel around it is yours:

- The binding of every live-in: which value is in which register at entry. The region file's `live_ins()`
  places them: call the region as `<name>(**live_ins(**values), name=..., lock=...)`, `values` naming the kernel value
  of each `LIVE_IN` parameter, of any type whose bits fill its registers. Nothing checks which value goes to which
  parameter: the lock holds registers and instruction order, so two live-ins of the same size bound the wrong way
  round compile and pass the lock. The report lists them (`live-in
  registers (13 values, 35 registers): live_ins() of the region file places them; the author names the kernel value of each`), each with the line that reads
  it first. Usually one placement per value, `reg.rocdl.VGPR32[a:b](value)`.
- The use of every live-out the report marks `NOT read inside`: a kept instruction whose result nothing reads
  fails the compile.
- The loop control around a lifted loop body (`--loop`), and the meaning of each register.
- The state at entry. The waits of the listing are emitted as written and are right only if the region is
  entered in the state it was cut in; the report says how many operations it expected in flight
  (`the fragment was scheduled for at least 4 vm operations in flight at entry`).

## What is refused, and why

A region is straight-line code that the compiler checks instruction by instruction, so the tool refuses a line
whose result it cannot place or whose effect the region cannot hold. The report lists each such line with its
reason under `cannot be written`, for example:

```
cannot be written: 1
  1 x control-flow: a branch or the end of the program: a region is straight-line code
    line 12: s_endpgm   [a branch or the end of the program]
```

| Reason in the report | What it is |
| --- | --- |
| `control-flow` | a branch or the end of the program |
| `register-carry` | a value of SCC, VCC or M0 that is read with no writer in the fragment (across a back edge or a cut), or written with no reader |
| `flag-only-result` | a compare whose flag only a branch reads |
| EXEC as an operand, `s_and_saveexec_b64` | the lane mask is not a value the region can take or give |
| `lifter` | an instruction the tool has no mapping for: `ds_swizzle_b32`, `v_permlane32_swap`, `s_buffer_load_*` with a register offset, an `op_sel` entry for the result |
| a VCC operand of a long compare | the result is left unplaced (`unassigned`) |

A line that cannot be written and has written lines on both sides cuts the fragment: the tool writes one region
per piece (`NAME_p0`, `NAME_p1`, ...) and you write the cut line as ordinary code between them. For the other
gaps of the lifter, see the limits page.

What the compile refuses is the missing wait. Take the same fragment without its two `s_waitcnt lgkmcnt(2)`
lines and lift it with `--hazards error`; the compile fails:

```
RegionError: a compiler="check" region needs a wait or nop that is not written: kernel lift_test_kernel_0 ...
region "frag" (<file>:<line>) (check, bb.0):
  the compiler needs 's_waitcnt lgkmcnt(2)' for pos 8 (k 25): v_mfma_f32_16x16x16_f16 v[44:47], v[100:101], v[88:89], v[44:47], not added; write fx.rocdl.wait(lgkmcnt=2) to own it
  the compiler needs 's_waitcnt lgkmcnt(2)' for pos 14 (k 39): v_mfma_f32_16x16x16_f16 v[24:27], v[104:105], v[88:89], v[24:27], not added; write fx.rocdl.wait(lgkmcnt=2) to own it
fix: write the call each line names in the region, or change the order or the registers so that none is needed; or accept: write hazards="fix" on the region, and the compiler adds them.
```

Lifted without `--hazards`, the same source compiles and gives a `flydsl.RegionWarning` with the same lines, then
`The code was built without them: on the device it can read a value before it has arrived.` Do not run such a
region on a device until no line `not added` is left. In pytest, `-W error::flydsl.RegionWarning` makes the warning
an error; `warnings.simplefilter("error", flydsl.RegionWarning)` does it in a script.

## Two things a listing does not carry

- **Alias scopes.** Without them the compiler needs `s_waitcnt vmcnt(0)` in front of every LDS access behind a load
  into LDS. `--lds-alias apart` declares one scope for the region's loads into LDS and one for its LDS reads and
  writes. This is a promise that nothing checks: an LDS read of the region must not read what a load into LDS wrote
  unless one of the region's own waits is in between.
- **The wait state behind a write of M0** (gfx942 and gfx950). A listing taken from inline assembly can have the load
  into LDS directly behind the write of its M0, one wait state short of what the compiler's hazard rule wants.
  Under `"warn"` the region warns, under `"error"` it is refused, and `--m0-nop` writes the `s_nop 0` into the
  region (they are in the report and in `NAME.expected.lst`, so the region emits the listing plus the nops).

## A load into LDS written without `alias=`

A lifted region loads into LDS with `fx.rocdl.mir`. Written without `alias=`, it is waited for by every later LDS
read: the compiler adds `s_waitcnt vmcnt` in front of the first one, whichever LDS variable it reads.
`alias=(scopes, noalias)` narrows that. A later read then waits for the load only where its own scopes say it may
alias the load. The lifter writes such scopes with `--lds-alias apart`, which is the promise above.

The load into LDS that has no scope is an `fx.copy` or rocdl load whose LDS address is made from an integer or
written by `write_m0`: a later read that has a scope of its own, as LLVM gives each LDS variable of a kernel that
has two or more, is not waited for. In a manual region of such a kernel the first kind is a `RegionWarning` (`a
load into LDS written in a manual region has no alias scope`, cause `"integer"` in the report); the second gets a
line of the report and no warning (cause `"m0"`), and its wait is the author's.
