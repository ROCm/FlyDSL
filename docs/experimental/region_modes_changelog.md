---
orphan: true
---

<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 FlyDSL Project Contributors -->

# Region modes: change log (experimental)

What each version of the region modes brought, newest first; inside a version the main changes and additions,
most important first. A version is the tag `region-v0.N` of this repository. The feature is described in
[`region_modes.md`](region_modes.md); every name in it is experimental and may change.

## region-v0.6

Loop-invariant arithmetic may leave the loop of a manual region; a value is held in a register class without a
register chosen.

1. **`hoist=True` on a manual region lets its loop-invariant arithmetic leave the loop** (experimental):
   `fx.region(name, mode="manual", hoist=True)`, at the assist level only. Arithmetic that is the same in every
   iteration and constants that the compiler made may leave; memory accesses, MMAs, waits, nops, barriers,
   `fx.rocdl.mir`, calls, the region markers, register placements and the instruction that defines a placed
   register stay (what that instruction reads may leave). A nested region does not inherit it, and there is no
   spelling for a whole kernel. On an auto, check or none region it is a `ValueError` at the `with` line that
   says why; a value that is not a bool is a `TypeError`. The default, `False`, compiles as in `region-v0.5`.
   New extension `fly-region-manual-hoist.patch` with the hidden LLVM option `-amdgpu-fly-manual-hoist`: 0 (the
   default) gives the output of `region-v0.5`, 1 honours the regions that ask, 2 treats all manual-mode code
   outside check and none regions as asking, for tests and A/B measurement only. An LLVM without the extension
   gives a `RuntimeError` that names the option.
2. **The region report lists what left the loop**: the key `order.hoisted` with the block each instruction is in
   now, a `hoisted` column in the summary, one `hoisted` line per instruction, and `[by hoisted]` under `created`
   where a hoisted instruction lands in manual-mode code. An ask that reaches LLVM on a region that is not a
   manual region at the assist level is the violation `hoist` and is ignored. The list is a lower bound: a
   constant the compiler made that no statement wrote, and an instruction merged or deleted after it left, are not
   listed (the second is counted in `N instructions folded or merged away (allowed)`). The lock of a region fails
   once when something left the loop, by `removed` and `operands changed`; rewrite it with
   `FLYDSL_REGION_LOCK=update`.
3. **`reg.anchor(v, reg.rocdl.VGPR32)` holds a value in a register of the class** without choosing the
   register; a list or a tuple gives the same shape back, and the class is VGPR32 only. In auto code and in a
   manual region at the assist level it is the empty inline assembly with a tied operand that kernels wrote by
   hand; in a check region, where inline assembly is refused, it is no instruction but a placement by class per
   32-bit word. Two errors at the end of the `with`: a value that an `fx.rocdl.mir` without `out=` made in the
   region ("an anchor is not a placement"), and the value read again behind the anchor without it.
4. **The report says what its order check covers**: the order of the instruction-level ops only; arithmetic
   between them is not checked and can be merged or emitted behind an op written after it. The summary prints
   this as one line under its table when a row has an order.
5. Documents and skill: `reg.anchor` and its errors; `hoist=True` with what leaves and what stays, what it costs
   (registers held across the loop, the lock written once more, a copy per iteration for a value anchored in
   the loop) and how to anchor or place such a value in front of the loop; `order.hoisted` and what it does not
   list; the scope of the order check. Five gaps that a migration of a kernel from hints to a manual region
   showed are closed: the host wrapper of a kernel built in a closure, a subclass that defers to its base under
   `"auto"`, hoisting a pointer by hand, lock lines that depend on the code in front of the region, and the scope
   of the kernel default. The tuning reference gains a row for `hoist=True`: on a paged-attention decode loop on
   gfx942, one measurement, 2.9 % faster than the same manual-mode code without it, output bit-identical.
6. Limits: `hoist=True` is measured on one kernel; hoisting holds registers across the loop; hoisted constants
   can make arithmetic that stays in the loop identical, and it is then merged; the `hoisted` list is a lower
   bound; the anchor takes VGPR32 only. No kernel of the repository uses `hoist=True` or `reg.anchor`. Compiled
   on gfx942 and gfx950; the repository's tests of both compile only.

## region-v0.5 (`bb7681f7f6c8`)

M0 between regions and the written block order; `--check` accepts what the compiler lists at the edges.

1. **A none region may read `m0` as the regions in front of it left it**: where they write M0 on every way to
   it, per end and per exit of a region with exits; the region report lists `"m0"` under `read_first`. An
   instruction of the compiler that writes M0 anywhere in the kernel refuses it, a call of a function and
   inline assembly that names `m0` among them (the check of the emitted code, per kernel, not per path). New
   extension `fly-mir-raw-region-m0-order.patch`.
2. **A kernel with a region with exits keeps the written block order**, with no option to set: block
   placement does not run for it and the branch folder moves no block in it, so a region that only an exit
   reaches stays where it is written. The compiled code of such a kernel is laid out as written too (where it
   has control flow, a branch more; on gfx950 a loop loses its alignment). The hidden `llc` switch
   `-amdgpu-fly-mir-raw-region-m0-order` (on by default) turns this rule and item 1 off together, as in
   `region-v0.4`: for A/B measurement only.
3. **`tools/asm2raw.py --split --check` accepts the waits, nops and branches the compiler adds at the edges
   of the regions** where each is listed under `edge` and nothing is lifted: exit status 0 and the file kept,
   with `instruction identity: DIFFERENT` and a line that says the difference is those instructions.
   Anything else still fails the check.
4. **A value written on one way in only is taken over** (bound to the undefined value on a way that holds
   none) and named in the report line `written on one way in only:`, no longer refused; a write of a region
   that the tool's instruction list and LLVM's `written` do not agree on refuses the split. A region that
   falls into a loop's first region and has another way on is cut once more behind its last branch, so that
   such a split compiles.
5. `tools/asm2region.py --func <kernel>` on a code object takes the kernel from its function symbol to its
   end, the labels inside it included.
6. Documents and skill: "M0 from region to region", "The written block order", "What the compiler adds at
   the edges of the regions", and the cut rules of `--split`.
7. Limits: the compiler still adds a wait, and in some kernels a nop, at an edge between regions (listed, not
   stopped); the M0 check is per kernel; nothing checks the order of the emitted blocks; the price of the
   written order for larger compiled control flow is not measured. Not in the form, as in `region-v0.4`:
   `r.read` in a region with an exit, a `compiler="check"` region with exits, `--lift` beside exits.
   Compiled on gfx942 and gfx950; the repository's tests run no kernel with exits on a device.

## region-v0.4 (`2c2891bca99f`)

A `compiler="none"` region with exits (experimental).

1. **LLVM and MLIR carry a none region whose branches leave it**: the op `rocdl.fly.mir.raw.region.br` and the
   extension `fly-mir-raw-region-exits.patch` (`-amdgpu-fly-mir-raw-region-exits`). Where a region binds a
   value to the register it was read from, the written instructions come out with nothing between the
   regions; a read behind an exit is accepted by rule or refused with a text.
2. **Python writes the form**: `fx.place(name)`, `place.read(register, type)`, `r.exit(name)`. A refusal
   carries the Python line; a read behind a loop of regions with two entries or two exit blocks is refused
   with a note that names the class. A kernel without a place gives the same module text as in `region-v0.3`.
3. **`tools/asm2raw.py --split` cuts where a branch crosses a cut** and writes exits; `--ranges` says `can be
   cut with exits`. Refused in one line: `two entries`, `two exit blocks`, `a value written on one way in only`.
4. Documents and skill: "A region with exits: places", its messages and its limits.
5. Limits: a small loop comes back instruction for instruction; cut at its hot loop, a larger kernel is in
   most cases still refused or fails the check (a region reads `m0` before it writes it; a value written on
   one way in only; an instruction the compiler adds at the edge of a region with exits). Not in the form:
   `r.read` in a region with an exit, a `compiler="check"` region with exits, `--lift` beside a cut with
   exits. Compiled on gfx942 and gfx950; the repository's tests run no kernel with exits on a device.

## region-v0.3 (`42f67ec1aa2d`)

Corrections to what `region-v0.2` accepts, emits and reports; no new form.

1. **Accepted before, wrong without a notice; refused or kept now**: a bind to a register the function
   reserves (stack pointer, frame pointer) or above its register limit; a read of `v1` / `v2` at launch on
   targets that pack the ids into `v0`; inline assembly in a `compiler="check"` region; `fx.rocdl.s_barrier()`
   in a work-group of one wave, now kept in manual-mode code (new extension `fly-region-written.patch`);
   loads on one base, now kept in the written order, a move reported under `moved` (a lock with the old
   order is rewritten with `FLYDSL_REGION_LOCK=update`); a written `S_WAITCNT` at a counter's maximum, now
   read as no wait in a kernel on registers.
2. **No compiler abort, no false refusal**: `fx.memory_fence` in a check region is a `RegionError` (under
   `hazards="warn"` / `"error"`); an atomic in a region is emitted as written (in a `compiler="check"` region
   it is still refused); a move kept with `keep=True` beside a none region is not its edge copy.
3. **Gaps of the report closed**: the wait and the hazard nop in front of the copy into a bound register are
   listed under `edge`; the lock's counts are in the report under `FLYDSL_REGION_LOCK=update` and on a cache hit.
4. Messages say what happened: both causes of an access the front end merged; the line of a refused statement
   in a none region; what `preserves=` made of a region that ends the program; the wording of `--ranges` and
   `--split` for a range that can be lifted and for a result nothing uses.
5. Tools, tests, documents: `--ranges` / `--split` flags are checked before a kernel is read; a written
   `S_WAITCNT` is documented as the author's wait.

## region-v0.2 (`4f2ace3e3140`)

A lifted kernel cut at its loops.

1. **`tools/asm2raw.py --split`** cuts a lifted kernel into `compiler="none"` regions at loop ranges, each
   with `r.bind` / `r.read` as its interface; `--ranges` lists the ranges, `--check` compiles the written
   file and compares it with the original.
2. **`--lift`** writes a counted loop of a split kernel one level up, as a loop around one `compiler="check"`
   region (`--hazards warn|fix`).
3. LLVM: the report lists the registers a none region reads first (`read_first`); a none region may stand
   beside a check region that reports its hazards; a written wait count at its field maximum is read as no
   wait; the whole-function message names the kernel.
4. Lifters: a scaled MFMA with unused encoding bits set is lifted; the target of a code object is read from
   its ELF flags; a file that is no code object is refused in one line.
5. Examples: `examples/experimental/region_modes/`, eight examples from a written order to a GEMM hot loop,
   with their test.
6. The front end finds machine ops by a walk over the ops, not by printing the module.

## region-v0.1 (`dbc4fe1faf80`)

The first version: the levels, the instruments and the lifters.

1. **`fx.region(name, mode=..., compiler=..., hazards=..., lock=...)`**: `mode="auto"|"manual"`,
   `compiler="assist"|"check"|"none"`; the compiler checks after code generation that it kept what was
   written, and a compile that did not is a `flydsl.RegionError`.
2. **The LLVM extensions** behind it: the `fly-region-*.patch` files, `fly-regplan.patch`,
   `fly-machine-op.patch`, `fly-mir-fixes.patch`, `fly-mir-raw.patch`, `fly-mir-raw-region.patch`.
3. **`fx.rocdl.mir`**, one named machine instruction per call, with the lane ops and the kernel ABI ops.
4. The region report (`tools/region_report.py`) and the region lock.
5. Register groups and the placement of buffer resources (`reg.*`, `register_allocation.md`).
6. A kernel written on registers (`compiler="none"`), and such a region inside compiled code with values
   passed in and out (`r.bind`, `r.read`).
7. Lifters: `tools/asm2region.py` (disassembly into a check region), `tools/asm2kernel.py` (a whole kernel),
   `tools/asm2raw.py` (a code object one to one onto registers).
8. `region_modes.md`, `machine_instructions.md` and the repository skill.
