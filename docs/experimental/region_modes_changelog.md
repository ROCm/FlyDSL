---
orphan: true
---

<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 FlyDSL Project Contributors -->

# Region modes: change log (experimental)

What each version of the region modes brought, newest first; inside a version the main changes and additions,
most important first. A version is the tag `region-v0.N` of this repository. The feature is described in
[`region_modes.md`](region_modes.md); every name in it is experimental and may change.

## region-v0.4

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
