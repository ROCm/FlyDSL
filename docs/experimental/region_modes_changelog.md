---
orphan: true
---

<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 FlyDSL Project Contributors -->

# Region modes: change log (experimental)

What each version of the region modes brought, newest first; inside a version the main changes and additions,
most important first. A version is the tag `region-vM.N` of this repository. The feature is described in
[`region_modes.md`](region_modes.md); every name in it is experimental and may change.

## region-v1.1

Cases that passed without a word are reported: a `waves_per_eu` the registers do not allow, compile hints that change
nothing, and `fx.range(unroll=...)` in manual code; `CompiledFunction.assembly()` gives the text a code object was
assembled from; every report line and message names the file and line of its region; the lift tools generate
`live_ins()` and lose five wrong outputs; three reference kernels in region form; a features page and quick paths; one entry, `tools/region_tool.py`, for the lift and check tools.

1. **Cases that passed without a word.** The lower bound of the kernel's `rocdl.waves_per_eu` (hint or `value_attrs`)
   is set beside the waves per SIMD its registers allow: the occupancy line of the report ends `; waves_per_eu asks
   for N` (or `; waves_per_eu not set`), the report gains `waves_asked` (also for a cached report), and when the
   registers allow fewer, a `RegionWarning` starting `kernel <name> (<arch>): waves_per_eu asks for at least` says
   to ask for what they allow or to hold fewer registers. Compile hints that changed nothing: an unknown
   `compile_hints` key is a `ValueError` that names it and the nearest key the compiler reads; a bare `passthrough`
   value attribute is a warning (only `llvm.passthrough` reaches the code generator); a strict `sched_vgpr`,
   `sched_sgpr` or `sched_agpr` pin past the last register of the file of the target, or in AGPRs of a target
   without them, is a `ValueError` (checked in a compile, for the targets the table lists); a set
   `FLYDSL_COMPILE_OPT_LEVEL` warns once that it "is set and has no effect" and is no longer part of the cache key.
   `fx.range(unroll=N)` (N of 2 or more) or `unroll_full=True` in manual code gives a `RegionWarning` at the loop's
   line: manual code emits a loop as written, so the request has no effect.
2. **`assembly()` and the ISA dump.** `CompiledFunction.assembly()` returns, per `gpu.binary`, the text its code
   object was assembled from. On a build that links LLD in process, `fly-emit-gpu-binary` keeps that text with the
   object and the object's SHA-256, and the `*_final_isa.s` dump is that text. A build without it generates the dump
   as before, and `assembly()` raises `RuntimeError` (`no assembly text is kept for ...`), as it does for an object
   that was replaced after the compile.
3. **The region label.** Every report line and message names a region `region "body" (gemm.py:120) part 1`: the
   file and the line of its `with` statement (`regions[].src` in the report). A region whose line is not known is
   named by its name alone. The place is not part of the lock key: an edit above a locked region moves it and
   keeps the lock.
4. **Messages.** The kernel line of the report says `kernel mode auto`, not `mode auto`, which read as the mode of
   its one region. An overlap that only the widened place of a part makes (a 64-bit part of a 128-bit register) gets
   a cure that starts `fix: v166-v167 is words 2-3 of a 128-bit register`, names the whole register and says to
   place it whole; before, the cure moved places that were already apart. `fx.rocdl.write_m0` is accepted in a
   kernel with the compile hint `region_mode="manual"` outside its regions and writes M0 where it is written; an
   auto kernel still refuses it.
5. **Lift tools.** The `<name>_region.py` that `tools/asm2region.py` writes has `live_ins()`: call
   `<name>(**live_ins(...))`, naming the kernel value of each live-in; a value of any type whose bits fill the
   registers is placed there (the bits are reinterpreted, not converted), a value of the wrong size is a
   `ValueError` starting `live-in <name> is <regs>`, `unplaced=` passes a live-in without a placement, and `--name
   live_ins` is refused. The limit, as the docs state it: nothing checks which value is bound to which live-in; the
   lock holds registers and instruction order, so two live-ins of one size bound the wrong way round pass it. Smaller
   cures: `tools/asm2raw.py` lifts `s_bitset1_b32 s7, 13` with the read of `s7` (a tied register the assembler wrote
   as 0) and adds a `warning:` line for the `hidden_*` arguments the caller must fill; `tools/region_outside.py`
   prints `differences: <m> moved, <c> changed, <a> added, <r> removed` and one row per such instruction, and counts
   the edits inside the region by the same words; `run_arm.py --json` with an `--out` that an earlier run made
   renames it `<out>.earlier-<n>` instead of deleting it, and `replaced` is the last key of the result;
   `asm2region.py --slice` says that both ends count, and the head of the generated file says that lifting again
   rewrites it; `hotloop.py` lists one loop per head, ending at its last backward branch, not one per branch.
6. **Reference kernels.** In `examples/experimental/region_kernels/`, each with its lock and a case in `cases.py`:
   `pa_decode_tile_qk_region.py`, the paged-attention decode kernel with the Q.K chain of its KV loop (47 MFMA, BF16
   KV, one head_dim and block size) kept one to one as a `compiler="check"` region, for gfx942 and gfx950;
   `moe_gemm2_lift_region.py`, MoE stage 2 with the epilogue math of one fragment lifted from the kernel's own listing
   as a `compiler="check"` region, two pairs of independent instructions in another order (the walk-through in
   `region_modes_lift_in_place.md`); `flash_attn_generic_region.py`, flash attention with the body of the KV loop as
   one manual region (the N32 tile without DMA, gfx942 and gfx950). They are compile-level references, not
   production kernels.
7. **Documentation.** [`region_modes_features.md`](region_modes_features.md): which feature works, warns or is
   refused at each level, linked from the guide. Four quick-path pages in the skill (`quick-write`, `quick-migrate`,
   `quick-assembly`, `quick-lift-in-place`). Corrected: a wait the author writes stays as written, and a strict one
   can serialize loads (it was said to only add); `sched_barrier(0)` is accepted with no effect in manual code. The
   limits page gains rows on runtime loops and `compiler="none"` regions; the pages describe the label, the new
   warnings and errors, `live_ins()`, `assembly()` and the hint checks.
8. **One entry for the lift and check tools.** `tools/region_tool.py <subcommand> ARGS` runs the lift, verify and report tools by task: `lift-region`, `lift-kernel`, `lift-structured`, `verify`, `compare`, `report` and `oplist` (the table is in `region_modes.md`, "One entry"). The scripts stay runnable and behave as before. The entry gives `lift-structured` an op list when `--oplist` is absent, and its exit status is 0 when what was asked was done and every check asked for passed, 1 for a refusal, a failed check or a difference, and 2 for a usage error. `lift-structured` prints that it is experimental: the compiler regenerates the control flow and the identity of the instructions is not guaranteed.

## region-v1.0

Two more cases that passed without a word are reported; the lock names what changed in its key; FlyDSL's own LLVM
switches are refused in the `llvm_options` compile hint; three tools say whether the code outside a region is
unchanged, give a compile as one JSON result and count waits and nops; a region form of the implicit-GEMM FP8
conv3d; documentation pages for the one to one lift, the lift in place, the limits and the install.

1. **Cases that passed without a word.** A synchronous load into LDS of a `mode="manual"` region (assist and
   check) whose LDS address is made from an integer has no alias scope; in a kernel that uses two or more LDS
   variables a later LDS read is then not waited for by the compiler. It is a `RegionWarning` with its cure (make
   the address an offset of its variable), and the report gains `regions[].unscoped_lds_loads` (`{"src", "loads",
   "lds_variables", "cause"}`, `cause` `"integer"` or `"m0"`). A load that takes its address from
   `fx.rocdl.write_m0` (`fx.copy(..., m0=m0)`) does not warn, as no scope reaches it: the report says in one line
   that the wait is the author's to write. A buffer resource made in the traced kernel without
   `num_records_bytes=` and read by a `fx.rocdl.mir` of a manual region is a `RegionWarning` that names where it
   is made and used; the report gains `regions[].unbounded_resources` (`{"src", "made", "uses"}`).
2. **The lock.** When no section of a lock file has the key of this build, the error and the note of a written
   section end with `what changed in the key:` and one entry per input: the arch, the digest of the kernel's
   signature, a constant that changed, is new or is gone. `no longer matches` says that the key is the same, so
   the difference comes from the region's source, the compile hints or the compiler.
3. **`llvm_options`.** `compile_hints["llvm_options"]` that names an `amdgpu-fly-` switch is a `ValueError` that
   says, per name, what sets the switch instead (a region, a register group, `region_mode="manual"`,
   `fx.region(..., hoist=True)`, a kernel that uses `fx.rocdl.mir`, `tools/asm2region.py`).
4. **Tools.** `tools/region_compare.py --outside ORIG.lst NEW.lst --orig-slice A:B (--new-slice C:D | --report
   R.json --region NAME) [--waits]` compares the code outside one region of two whole-function listings: `EQUAL`,
   `REORDERED`, `REGISTERS` or `DIFFERENT`, exit 0 only for `EQUAL`, which needs the same instructions in the same
   order in front of the region and behind it. An instruction that crossed the region is named; every verdict but
   `EQUAL` prints how many instructions outside were added or removed, by mnemonic. Skill scripts: `run_arm.py
   --json` compiles only and gives one JSON result (code objects, listing, report, lock verdict, warnings, why it
   failed), also in `<out>/compile.json`; `waitnop.py`, and `hotloop.py --json` under `waits_nops`, count nops by
   the instruction behind them and waits by counter, per loop and per region part: counts, not causes.
5. **Reference kernels.** `examples/experimental/region_kernels/conv3d_implicit_fp8_region.py`: the K pipeline of
   the implicit-GEMM FP8 conv3d as one manual region, with its lock (gfx950; compile only).
6. **Documentation.** Four pages beside `region_modes.md`: [`region_modes_one_to_one.md`](region_modes_one_to_one.md)
   (what a lifted `compiler="check"` region promises and which check shows it),
   [`region_modes_lift_in_place.md`](region_modes_lift_in_place.md) (lift a stretch of a kernel's own listing in
   place, edit it, compare the rest, lock it), [`region_modes_limits.md`](region_modes_limits.md) (the known
   limits, by what you are doing) and [`region_modes_install.md`](region_modes_install.md) (a wheel built at a
   tag, installed and checked). The skill says when a migration off hints is done: the counts of MMA, LDS read,
   buffer load and buffer store instructions equal the hinted build's. Two LDS reads that auto code gets as one
   `ds_read2_b64` stay two in manual code; the skill and the limits page show the `fx.rocdl.mir` form that reads
   them as one.
7. **Corrections.** Item 7 of `region-v0.10` said that a load into LDS written without `alias=` is not waited
   for. That holds for an `fx.copy` or rocdl load whose LDS address is made from an integer or written by
   `write_m0`; a load written by `fx.rocdl.mir` without `alias=` is waited for by every later LDS read, and
   `alias=` narrows that. The item and the texts that repeated it are corrected.

## region-v0.10

The names a user reads are settled; cases that passed without a word are reported; the lock gains a compare-only
mode; every message of the region core ends with its cure; the tools share one meaning of their exit status; two
valid shapes of register memory across blocks are no longer refused.

1. **Cases that passed without a word.** A `fx.rocdl.mir` whose result nothing reads, or that the compiler merged
   with an identical one, is in no emitted instruction: the report has a `removed:` line for it, with a
   `RegionWarning` in a `compiler="assist"` region and a `RegionError` in a `compiler="check"` region. One
   `fx.copy` or tiled `fx.gemm` of a manual region that expands into several atom calls is a `RegionWarning`
   (assist) or a `RegionError` (check) with the count and the cure, one call per atom; the warning repeats on a
   disk-cache hit and the report gains `regions[].atom_calls` (`{"op", "src", "ops", "calls"}` per such line). A
   `fx.copy(..., m0=m0)` that is several atom calls over the `dst` of its `fx.rocdl.write_m0(dst)` is refused at
   the copy's line: M0 holds one address. A `fx.gemm` of one atom whose C or D holds another number of values than
   the atom's accumulator is refused at the call with both counts.
2. **The lock.** `FLYDSL_REGION_LOCK=compare` never writes: a missing lock file or section is an error, which is
   the setting for a CI run. Without it, a lock file that has no section for a region of this build takes it and
   says so on stderr (`region lock: <path> had no section for <k> region[s] of this build; added <n> lines.`),
   naming the sections the file holds for the region under other keys. A `lock="digest"` line keeps the counts of
   the lines the compiler added, `= digest sha256:<64 hex> lines=<n> waits=<n> nops=<n> copies=<n>`; a changed
   count is a `RegionWarning` that gives the locked and the present count; a line without counts is still read and
   gains them on an update, and a build of `region-v0.9` reads a line with counts as changed. Two neighbouring
   instructions that changed places are reported first, as `swapped: positions i and i+1`. An invalid value of
   `FLYDSL_REGION_LOCK` names the allowed ones.
3. **Names.** Region report (JSON): `padding`, `entry_padding` and `padding_changes` are `added_lines`,
   `entry_added_lines` and `added_changes`; `action` is `"none"`, `"switch"` or `"edit"`. Lift and census reports:
   `loop_control[].why` is `detail`, `written` is `lifted`, `can_be_written` and `written_by_opcode` are `liftable`
   and `liftable_by_opcode`. `tools/asm2region.py --keep` is `--only`. A saved report with a retired key and the
   retired option are usage errors that name the new spelling. Every text says "none region" for a
   `compiler="none"` region, "section" for a part of a lock file and `level` for the column of the `compiler=`
   values. `fx.rocdl.mir` and `fx.rocdl.write_m0` are in `rocdl.__all__`; `RegionError` and `RegionWarning` are
   in `flydsl.__all__`.
4. **Messages.** Every error and warning of the region core (region, machine instructions, register plan, report)
   ends with a sentence that starts `fix:` or `accept:`. A refusal the report relays from the back end gets its
   cure there. `keep=True` is documented as what holds a result nothing reads; `side_effects=True` keeps its
   meaning.
5. **Tools.** `tools/asm2region.py`, `tools/region_report.py` and `tools/region_compare.py` exit 0 when all is
   well, 1 for a finding, a difference or an input that cannot be read, and 2 for a usage error only. An option
   combination that did nothing is a usage error; a bad `--addr` or `--slice` and a missing input give one line.
   Skill scripts: `hotloop.py --json` counts `lds_loads` and `lds_loads_with_nop_in_front`; `run_arm.py` puts the
   folder of a `--case file:` case on `sys.path`.
6. **Register memory across blocks.** After an `scf.if`, `scf.for` or `scf.while`, an allocation the op only reads
   keeps the value from in front of the op, and the blocks of a loop are collected up to its own header: a read
   inside such an op and a loop inside a loop were refused as paths without a write.
7. **Corrections.** A load into LDS whose LDS address is made from an integer or written by `write_m0` is not
   waited for by a read that has alias information of its own (the scope LLVM gives each LDS variable of a kernel
   that has two or more, or scopes the author wrote). This item first said so of every load written without
   `alias=`; `region-v1.0` corrects it: a load written by `fx.rocdl.mir` without `alias=` is waited for by every
   later LDS read. Example `04-lock.py` writes its store region as one
   `fx.copy` per atom, with the same code objects and lock file. Example `08-gemm_hot_loop.py` no longer imports
   from `tests/` and runs from an installed package. `scripts/list_stable_apis.py` no longer recurses without end
   on a module that exports its own name.

## region-v0.9

M0 of a load into LDS written where the author puts it; a first build writes the lock file, and a lock can hold
digests; raw regions pass M0 by path; register memory across the blocks of a raw region with an exit; a schedule
text from a listing; the region forms of an 8-wave FP8 GEMM and of the preshuffle GEMM with their locks.

1. **`m0 = fx.rocdl.write_m0(dst)` and `fx.copy(atom, src, dst, m0=m0)`** write M0 for a load into LDS
   (`fx.rocdl.BufferCopyLDS32b()` / `BufferCopyLDS128b()`) at its place in a `mode="manual"` region, in place of
   the `s_mov_b32 m0` (and on gfx942 and gfx950 the `s_nop 0`) the compiler writes in front of each load; an
   instruction of the author's between the write and the load fills its wait state. `dst` is the view of LDS the
   copy writes to, the same object in both calls. A call outside a manual region, a `dst` that is not a view of
   LDS, `m0=` on another atom, another `dst` and a value not returned by `write_m0` are errors with their cure; a
   write no copy reads is a `RegionWarning` and is dropped. A region that a switch makes `"auto"` writes the
   load as without `m0=`. The report line `m0: <n> written by write_m0(), <k> copied again by the compiler` and
   `regions[].m0 = {"written": n, "recopied": k}` count the writes and the copies the compiler had to add (a
   write of M0 between, or the write and the load in different blocks). In a lock the compiler's `s_mov_b32 m0`
   in front of an LDS load is a `~` line. Example `10-lds_dma_m0.py` builds both forms and counts their `s_nop`.
2. **The lock.** A build whose lock file does not exist writes it and says so on stderr; a lock file this process
   wrote on a first build takes the sections later builds of the process lack. A lock file the process found, or
   one put in its place since, that has no section for the region fails. `lock="digest"` keeps one line
   per part, `= digest sha256:<64 hex> lines=<n>`, and a difference names the part and says to lock with
   `lock=True` to see the lines; a change of a `~` line is not reported for a digest part. Lock format 4 (format 3
   is still read); the occupancy comment gains `lds_waves=`, never compared. The key of a section covers the plain
   constants the kernel function reads from its factory (numbers, strings, booleans, `None` and containers of
   them); a value in a module-level table is not part of it, so an edit of the table is compared. `has no entry`
   lists the sections of the region for that arch, with the key rule, when the file locks it under other names
   only. `tools/region_report.py --lock` and the lock texts end with their cure.
3. **Raw regions and M0.** M0 read before a raw region writes it is refused with `M0 cannot be passed into a raw
   region. fix: write M0 inside the region before this instruction`. A raw region may read M0 as the raw regions
   in front of it left it unless an instruction outside them writes M0 on a way between the two; the error names
   that instruction and its cure. The property `def<k>=m0` makes a kept `S_MOV_B32` the write of M0 that a load
   into LDS reads; on another instruction it is refused with its cure.
4. **Register memory across blocks.** A kernel with more than one block (a raw region with an exit makes one) and
   register memory kept in registers compiles; register memory read, or written in part, where paths with
   different values meet is refused with its cure (`write the whole register memory after the place and before
   this access`), and so is a branch back into a loop with more than one way in.
5. **Manual code stays where it is written.** Partial redundancy elimination of LLVM's machine CSE leaves the
   instructions of a manual region in their blocks. Alias scopes that `noalias` pointer arguments put on an
   `fx.rocdl.mir` that touches no memory are dropped and the instruction is kept. A call with no result whose
   instruction names no effect (`V_NOP_e32`) stays without `keep=True` or `side_effects=True`.
6. **`tools/asm2region.py LISTING --steps` prints a schedule text** behind its step table: the steps in the words
   of the skill's schedule table (`R`, `RB`, `RO`, `W`, `LA`, `LB`, `S`, `BAR`, `M`), one string per pipeline stage
   (`--stages N`), in a block `SCHEDULE_TEXT = ( ... )` to paste; `--out DIR --name NAME` also writes it. A stage
   ends at its last MMA or in front of the first `s_barrier` between it and the next stage's first MMA, so a load
   issued before that barrier stays in its stage. `--slice A:B` of asm2region.py and of the skill's `hotloop.py`
   keeps the waits and nops in front of A, and the slice is named on stderr or in the source note; `hotloop.py
   --whole` ends at `s_endpgm`, without the padding behind it.
7. **The report and the messages.** `hints dropped in manual code: <n> (<op> <n>, ...)` and
   `regions[].dropped_hints` count the scheduling hints dropped inside `fx.region.drop_hints_in_manual()`. A
   written `fx.rocdl.mir` with `side_effects=True` that is deleted as dead code is the line `removed: ...` under
   the findings. The cure of a pin on a word of a value that its own pin places says to drop the placement of the
   word. The rank error of `fx.gemm` names the rank and layout of each operand and the cure for the call meant: A
   and B both of rank 2 or both of rank 3 for a tile, or a one-atom operand made rank 1 (a view of a contiguous
   slice through `fx.coalesce`; a tuple index where the dropped part has one element); the warning on `and` / `or`
   with an operand decided at trace time says to decide it with `fx.const_expr` outside the chain.
8. **The skill's scripts.** `tools/region_compare.py` takes a `run_arm.py` case in one command:
   `run_arm.py --out` is optional, and without it each run makes a new directory; a failed run is printed with
   its cure. `run.sh` on a busy GPU and `run_arm.py` under a `FLYDSL_REGION_REPORT` set from outside print a cure
   (`REGION_BUSY_OK=1`; where the reports go). The head of `run.sh` says to set a variable inside the quotes.
   The scripts that read their arguments by hand answer `-h` / `--help` with their usage line.
9. **`examples/experimental/region_kernels/`**: reference kernels, not production ones. `fp8_gemm_8wave_region.py`
   is the 8-wave FP8 GEMM of `kernels/gemm/` with its K pipeline as one manual region, with `write_m0` one stage
   ahead and its lock (one configuration as lines, the others as digests). `preshuffle_gemm_region.py` is the
   preshuffle GEMM of `kernels/gemm/` with each pipeline stage of its K loop, on gfx950 with FP8 input and
   `use_async_copy=True`, a manual region in the order of a schedule table, with its lock; for the benchmark shape
   the immediate offsets of its LDS reads differ from the hinted build, and equal output on a device is not shown.
   `compile_all.py --check` compiles every case of `cases.py` and compares the counts of its code object with
   `numbers.json`. Under `FLYDSL_REGION_MODE=auto` the helpers of `loaders.py` build the hinted form. Not in the
   default test run.
10. **The documents** describe the calls, options and texts above, and say which tools are in `tools/` and which
    in the skill's `scripts/`, where `write_m0` goes in a loader that issues several loads into LDS per call, and
    how a spill shows in a manual region (a reload that can stand right in front of its use, with a `vmcnt(0)`
    wait).

## region-v0.8

One wait call for every target; the default of `hazards=` follows the target; region messages and findings say
what to write; the report marks what each region needs; a step table of a listing; a first example and a short
skill card.

1. **`fx.rocdl.wait(*, load=None, lds=None, **counters)`** writes a wait by counter on every target. `load=` and
   `lds=` exist everywhere; any other keyword is a counter of the target by its own name (`vmcnt`, `lgkmcnt`,
   `expcnt` on gfx942, gfx950 and gfx11; `loadcnt`, `storecnt`, `dscnt`, `kmcnt` on gfx120x; these and `xcnt`,
   `asynccnt`, `tensorcnt` on gfx1250). On gfx942 and gfx950 its code object is byte-equal to that of
   `fx.rocdl.s_waitcnt`, which stays. A counter the target lacks, one counter named twice, no counter and a count
   out of range are errors that name the target's counters and end with their cure. The messages that name a
   wait the compiler needs name it as `fx.rocdl.wait(...)`.
2. **`hazards=` left out on a `compiler="check"` region is `"warn"` on gfx942 and gfx950 and `"fix"` on any other
   target**, where most waits and nops the compiler needs are ones no call writes. A written value is kept on
   every target. The report prints the value each check region was compiled with under the region table
   (`region "clamp": hazards="error"`), and its entry in `report["regions"]` has the key `"hazards"`.
3. **Messages and findings end with their cure** (`fix:` or `accept:`). Each kind of region check finding gets
   one sentence behind its first line; a `bad-start` placement names the two nearest places that fit; the line on
   an op that is not an instruction-level op is printed `check: ... a compiler="check" region holds ...` with its
   cure; a scalar word of a fused value says to place the whole value; a carried value that changes its structure
   says to write `fx.range_constexpr`; a scheduling hint refused in manual code names the call as written and the
   block `with fx.region.drop_hints_in_manual():`; `tools/region_report.py --lock` names the cure of a key the
   lock file lacks. A test checks every raise and warning text of the region code for a cure.
4. **The report says what each region needs**: each entry of `report["regions"]` has `"action"` (`"none"`,
   `"accept"`, `"fix"`), the report has `"action_needed"`. What the checks allow (code folded or merged away,
   arithmetic emitted outside its region) stands in one block, `allowed, no action:`, apart from the findings.
   The column `moved` of the region table is `relocated`, the listing marks a copy the compiler added with `c`,
   and the occupancy line says `(static LDS only)`. `compiled.region_report_text()` returns the printed report.
5. **`tools/asm2region.py LISTING --steps`** lifts nothing and prints the step table of a listing: per
   instruction its position (as `--slice` counts), its kind, the position of the instruction that wrote each
   register it reads or `live-in`, the offset of an LDS access, and in a loop body the registers carried from
   the iteration before; head lines say how to name a step and where the table is less sure. The listing may be
   the `hotloop.py` listing of one's own build. `--out DIR --name NAME` also writes `NAME_steps.txt` and
   `NAME_steps.json`.
6. **`lock=` on a region that the kernel's own mode makes `"auto"` is a `RegionError`** naming the `with` line.
   A region that `FLYDSL_REGION_MODE` switches is reported on stderr, not as a warning, so a build that makes
   warnings errors still runs the experiment: `region "hot": lock not compared: FLYDSL_REGION_MODE ("*=auto")
   makes the region auto. fix: ...`, and the same for a `compiler="check"` region compiled as auto. Under the
   `region_mode` hint both stay a `RegionWarning`.
7. **The region helpers are reached from `fx.region` and `fx.rocdl`**: `fx.region.current_mode()`,
   `fx.region.current_compiler()`, `with fx.region.drop_hints_in_manual():` and `fx.rocdl.kept_as_written`.
   The import paths of `flydsl.expr.region` stay.
8. **The lift tools name the instruction list `--oplist`**: `tools/asm2region.py` and `tools/asm2raw.py` both
   take it, `--list` is refused with its cure, and without `--oplist` asm2region.py has llc of `$MLIR_PATH` or
   `$REF_LLVM` write the list. `asm2region.py --hazards warn` writes `hazards="warn"`; `asm2raw.py` takes
   `--hazards warn|error|fix`. `tools/region_compare.py` says that its command runs twice and must be one that
   can be repeated. The skill's `hotloop.py --slice` prints the slice it took, and a function with no loop names
   `--whole`.
9. **Example 00** (`00-starter.py`): the smallest whole kernel with a region, its MMA written as `fx.gemm` and as
   `fx.rocdl.mir(...)`, with the report and listing of both builds.
10. **The region-modes skill is a short card** with its detail in references; the documents describe the calls,
    options and texts above, the first build of a locked region (`FLYDSL_REGION_LOCK=update`), how to make a
    `RegionWarning` an error (`python3 -W error::RuntimeWarning`; `-W error::flydsl.RegionWarning` in pytest),
    and the placement of a live-in that is part of a wider value in a lifted region.

## region-v0.7

A lock change of what the compiler added is a warning; one switch to `"auto"` covers regions written manual; a
buffer pointer of an element wider than a byte carries a byte offset; a tool compares a manual build with the
compiler's own.

1. **The region lock warns where only the compiler's additions change**: a change of the `~` lines (the waits,
   nops and copies the compiler added) is a `RegionWarning`, `region lock: what the compiler added changed; the
   instructions, their order and the waves per SIMD are as locked`, and the compile goes on; it was a
   `RegionError`. The author's instructions, their order and operands, a missing section and the waves per SIMD
   stay a `RegionError`, and when one fails the `~` changes are part of the error. Code in front of a region can
   change what the compiler adds inside it: on a flash-attention kernel migrated to manual regions (gfx942,
   compile level), a wait written in front of the loop or in front of the region kept the `~` lines as locked.
   To make the warning an error, use Python's warning filter (pytest `-W error::flydsl.RegionWarning`).
   `examples/experimental/region_modes/04-lock.py` shows an added nop between two regions.
2. **`FLYDSL_REGION_MODE="*=auto"` (or `"auto"`) also switches a region written `mode="manual"`**; it left such
   a region as it was. The mode of a region is the first that applies of: its name in a switch, `*=auto`, the
   mode written on the region, the kernel default. The `region_mode` compile hint follows the same rule. A check
   region becomes auto with a warning; a none region is left as it is, and naming one is an error. A locked
   region that a switch makes auto is not compared with its lock (`region "qk": lock not compared:
   FLYDSL_REGION_MODE ("*=auto") makes the region auto`); `FLYDSL_REGION_LOCK=update` under such a switch is a
   `RegionError` and leaves the lock file. New context manager `flydsl.expr.region.drop_hints_in_manual()`:
   scheduling hints of a helper shared with auto code are dropped in manual code and emitted in auto code.
   The region-modes skill gains the script `record_launch`, which records the launch and the compile hints of a
   host wrapper.
3. **A buffer pointer of an element wider than one byte carries a byte offset**: the step is scaled once where it
   is added, not at every access. Generated code of existing kernels changes: every buffer access of an element
   wider than one byte, f32 included, has one shift less. Of 21 code objects of the repository's kernels compiled
   for gfx942 and gfx950, 6 change: the hot loop of the bf16 GEMM is 6 instructions shorter on both targets, and
   the other four keep the length of theirs. On gfx950 the evidence is compile level only; on gfx942 a device
   run showed no change beyond noise (bf16 GEMM -0.06 %, fp8 GEMM +0.02 %, both inside the A/A band) and
   bit-identical outputs. A recast toward a wider element keeps the byte address also where it is not a multiple
   of the element (`i8` to `f32` at byte 5); it was rounded down. A committed lock of a region with such accesses
   at a runtime index no longer matches: rewrite it with `FLYDSL_REGION_LOCK=update` (the lock of example 04 is
   rewritten).
4. **Under `hoist=True` the instruction that makes an anchored value stays in the loop when the anchor is the
   value's only reader**, as the producer of a placed value does; what it reads can leave. With a second reader
   the value is copied into the anchor's register in the loop and its producer can leave; of a value that reaches
   the anchor through a copy, the copy stays. Example 09: the anchor in the loop costs its producer instead of a
   copy (copies 3 -> 2, 13 instructions in the loop body). An instruction that left the loop and was then merged,
   folded into its reader or deleted is a `removed` item with `"by": "hoisted"`, counted on its own line of the
   text report. New hook `TargetInstrInfo::noteHoisted` (default: nothing); `fly-region-manual-hoist.patch`
   replaced. With `-amdgpu-fly-manual-hoist` at 0, the default, the compiled code is unchanged.
5. **`tools/region_compare.py`** compares, per region and instruction class, the manual build with the compiler's
   auto build of the same source (`-- COMMAND` or two report directories; `--switch`, `--keep`); a locked region
   can be compared. On a flash-attention kernel migrated to manual regions (gfx942, two head-size variants) the
   manual build had 21 and 17 instructions more and 4 and 2 wide reads fewer.
6. **The report names an address emitted away from where it was written**: a relocated item whose IR forms an
   address is printed `address:`, and the head says how many of the relocated form an address. A lock error that
   misses a locked instruction of a region where `hoist=True` took instructions out of the loop begins with their
   count.
7. **A packed instruction in a none region reads only the half of a 64-bit source that its `op_sel` and
   `op_sel_hi` name** when both name the same half; the mix and matrix forms read the whole register. New
   extension `fly-mir-raw-packed-reads.patch`, hidden `llc` switch `-amdgpu-fly-mir-raw-packed-reads` (on).
8. **Example 09** (`09-hints_to_manual.py`): a loop with scheduler hints migrated to a manual region, then
   `hoist=True` and `reg.anchor`; the five forms compared at compile level, and on a device each checked against
   torch.
9. Documents and skill: the lock sections (the warning, its cure, a change of LLVM or FlyDSL that fails a lock),
   the switch rule, the helper, `region_compare.py`, the address lines, when the producer of an anchored value
   stays under `hoist=True`, packed reads at launch.
10. Limits: the lock has no strict spelling of its own; the warning filter makes the warning an error. The
    `hoisted` count is a lower bound. Device runs: gfx942 only; `hoist=True` and `reg.anchor` are in no kernel of
    the repository.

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

## region-v0.5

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

## region-v0.3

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

## region-v0.2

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

## region-v0.1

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
