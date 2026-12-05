---
name: region-modes
description: >
  Write, migrate, lock and tune the instruction order and register placement of a FlyDSL hot loop
  with region modes (experimental): `fx.region(name, mode="auto"|"manual",
  compiler="assist"|"check"|"none", hazards="warn"|"error"|"fix", lock=...)`, register placement
  (`reg.*`), one machine instruction per `fx.rocdl.mir(...)`, the region report, the region
  lock, `tools/asm2region.py`, which lifts assembly into a `compiler="check"` region, and
  `tools/asm2raw.py`, which lifts a whole kernel of a code object one to one into a kernel
  written on registers (`compiler="none"`), and a `compiler="none"` region inside a kernel
  with values passed in and out (`r.bind`, `r.read`), also with exits to places of the kernel
  (`fx.place`, `r.exit`; experimental, the form `tools/asm2raw.py --split` writes).
  Use when asked to write a hot loop as a manual region, to migrate a kernel
  off scheduler hints, fences or inline asm, to keep an assembly sequence in a kernel, to place
  values in fixed registers and have it checked, to lock a hot loop against compiler changes,
  to tune a kernel from a thread trace and A/B timing, or to read a `RegionError`, a region
  report or a `.regions.lock` file. Covers the build requirement, a run wrapper with a fresh
  JIT cache, choosing the level, what the compiler stops doing in manual code, writing and
  migrating a region, registers and occupancy, messages, the lock, verification, tuning from
  the saturated resource, lifting, and gfx950 / gfx1250. For kernel structure use
  `/flydsl-kernel-authoring` and `/gemm-optimization`; for LLVM knobs `/llvm`; for traces
  `/capture-kernel-trace` and `/kernel-trace-analysis`.
  Usage: /region-modes <kernel, region or question>
allowed-tools: Read Write Edit Bash Grep Glob
---

# Region Modes: Written Instruction Order and Register Placement

Region modes let the kernel author decide what LLVM's schedulers and register allocator
otherwise decide, and have the compiler check after code generation that it kept what was
written: a compile that did not is a `flydsl.RegionError` naming the instruction, and no
binary is returned or cached.

**Experimental.** The feature is a proof of concept: gfx942 on the device, where the
repository gate runs one `fx.region` test per level (`assist`, `check`), a kernel-level
manual add and a `mir` compare, and the lifted and tuned kernels are from acceptance runs
recorded outside the repository; gfx950 compile-only, gfx1250 partly and not on hardware
(§15). The API names are provisional and may change without a deprecation period; the
user documents are authoritative: `docs/experimental/region_modes.md`,
`docs/experimental/register_allocation.md`, `docs/experimental/machine_instructions.md`.

**Stating a result.** A tuning or migration result is stated against a kernel from
`kernels/`, built as it is, with the configurations its own test or benchmark uses
(`tests/kernels/`, `scripts/run_benchmark.sh`). Results on `examples/` show the method,
not a headline number. Say which part of a gain came from the order, which needs no
region, and which from the instruction form (§12).

**Hard rule: prove the instrument before reading it** (§3). A check that cannot fail tells
nothing, and a timing without a positive control is not a result.

## Pick the right skill first

| Question | Skill |
|---|---|
| How do I write, migrate, lock or tune a *written* instruction order or register placement? | **this skill** |
| Layouts, tiled copy and MMA, loops, LDS: how to write the kernel at all | `/flydsl-kernel-authoring` |
| GEMM tiling, LDS pipeline, what the scheduler hints of a GEMM are for | `/gemm-optimization` |
| Compile hints, LLVM flags, reading the IR and ISA dumps | `/llvm` |
| Did registers, spills or LDS move between two builds? | `/isa-resource-diff` |
| Capturing a thread trace; ranking stalls in one | `/capture-kernel-trace`, `/kernel-trace-analysis` |
| Wrong results, NaN, stale cache | `/debug-flydsl-kernel` |
| Building LLVM and FlyDSL | `/build-flydsl` |

## References

| File | Load when |
|---|---|
| `references/tuning.md` | before the first A/B run or thread trace: the method, the instruments, the levers |
| `references/messages.md` | a compile stops, or a report line is unclear |
| `references/api.md` | you need a signature, the lock file format, a placement or `mir` pattern |
| `references/schedule-table.md` | you write a hot loop as a table with a dependency model |
| `references/tools.md` | a tool's options, case files for bf16 / fp8 kernels, kernels without a loop |
| `references/lifting.md` | an assembly sequence has to be kept, or a whole kernel of a code object lifted onto registers (`tools/asm2raw.py`) |
| `references/architectures.md` | the target is not gfx942 |

## 1. Is the feature in your build?

Region modes need the LLVM extension patches listed under `extensions` in
`thirdparty/llvm-build-info.json` (`fly-region-modes`, `fly-region-check`, `fly-regplan`,
`fly-region-plan`, `fly-machine-op`, `fly-region-spans`, `fly-region-vopd`,
`fly-region-access`, `fly-mir-fixes`, `fly-region-anchor`, `fly-mir-raw`, `fly-region-report`,
`fly-mir-raw-region`, `fly-region-written`, `fly-mir-raw-region-exits`, `fly-region-manual-hoist`;
`compiler="none"`, §13a,
is in `fly-mir-raw`, such a region inside other code in `fly-mir-raw-region`, and one with exits
in `fly-mir-raw-region-exits`).
`bash scripts/build_llvm.sh` applies them unless `FLYDSL_LLVM_NO_EXT=1` is set; then
`bash scripts/build.sh` (see `/build-flydsl`). A build on an LLVM without them fails at the
first region with an `AttributeError`: module `flydsl.expr.rocdl` has no attribute
`fly_region_begin`.

Nothing is switched on by hand. For a kernel with manual-mode code, an `fx.region`, a
register group or a cap FlyDSL passes `-amdgpu-fly-region-modes`, `-amdgpu-fly-regplan`,
`-amdgpu-fly-region-plan`, `-amdgpu-fly-region-spans`, `-amdgpu-fly-region-accesses` and a
report path; for a kernel that uses `fx.rocdl.mir`, `-amdgpu-fly-machine-op`,
`-amdgpu-fly-machine-op-warn` and `-amdgpu-fly-mir-fixes`; for a region written `hoist=True`,
`-amdgpu-fly-manual-hoist=1` (an LLVM without `fly-region-manual-hoist` refuses that compile with a
`RuntimeError` that names the switch). A kernel that uses none of this compiles to
the same bytes as on an LLVM without the extensions.

Check (compile only, no device):

```bash
REGION_GPU=none ${CLAUDE_SKILL_DIR}/scripts/run.sh 300 'python3 $TOOLS/example_min.py'
REGION_GPU=none ${CLAUDE_SKILL_DIR}/scripts/run.sh 300 'EXAMPLE_BREAK=1 python3 $TOOLS/example_min.py'
```

The first prints the region report of three small kernels (`status ok`); the second makes
each fail in its own way (a trace-time `ValueError`, a `plan:` violation, a wait the
`compiler="check"` region with `hazards="error"` does not write).

## 2. Setting up a run

Work in a scratch directory of your own, outside the repository (case files and outputs are
not part of the tree) and not in a `/tmp` that other users share. Everything goes through the
wrapper `.claude/skills/region-modes/scripts/run.sh`:

```bash
RUN=${CLAUDE_SKILL_DIR}/scripts/run.sh          # run.sh <timeout seconds> '<command>'
REGION_GPU=0 $RUN 600 'python3 $TOOLS/run_arm.py --case file:$PWD/mine_case.py --out $PWD/try1'
```

- The command is in single quotes: `$REPO` (the repository root), `$TOOLS` (the tools of
  this skill, also on `PYTHONPATH`) and `$PWD` expand inside the wrapper, which puts the
  build (`build-fly`; `REGION_BUILD` for another) on `PYTHONPATH`.
- **A fresh JIT cache for every compile.** A warm cache compiles nothing and hands back an
  older binary. The wrapper replaces `FLYDSL_RUNTIME_CACHE_DIR` by a new empty directory on
  every call; `run_arm.py` makes one per run and asserts exactly one compile.
- **One GPU, idle.** `REGION_GPU=<n>` makes the command see GPU n alone and, where
  `rocm-smi` is on `PATH`, refuses to run unless it shows 0 % use and 0 % VRAM: a shared
  GPU makes timings worthless. `REGION_GPU=none`: no device, `COMPILE_ONLY=1`, for cases
  with host buffers. **Every run under a timeout** (the first argument).
- A *case file* is the kernel plus `JIT` (the launcher), `make_inputs(seed)` and
  `output(inputs)`, built from the kernel's own test: its inputs, seed, configuration and
  tolerance. bf16 and fp8 tensors need integer views, the output is named `C`, a host
  wrapper's arguments are recorded, not retyped (`references/tools.md`). `example04:hints`
  and `example04:nohints` are built-in cases made from `examples/04-preshuffle_gemm.py`.
- **Freeze the sources of an A/B run**: every process imports the case and the kernel
  again, so an edit while a run is going changes an arm or ends the run.

## 3. Prove the instrument before reading it

- **Timing**: every `ab.py` run carries a positive control **of the kernel under test**:
  its own hint switch off, or its fences removed. First compare the code object's sha256 of that build with the shipped
  one: the hints can all be inactive in the configuration (then the ratio is 1 by
  construction; take another shape or a control variant). An added `s_nop` can be
  absorbed: put the control on the resource the trace shows saturated. The pair
  `example04:nohints` against `example04:hints` (clearly above 1 on gfx942) proves the
  instrument on a new machine, not your kernel.
- **"Equal" comparisons**: for bit-identity, a deliberately different kernel once (a
  reordered accumulation, `--case example04:reorder`, must give `DIFFERENT`); for the lock,
  a swap inside the region must fail; for a report, `EXAMPLE_BREAK=1`; for a trace, the
  no-hints build against the shipped one.

## 4. Choosing the level

| Level | You write | Checked | Stays the compiler's |
|---|---|---|---|
| `auto` (kernel default, or a region) | a name | nothing; the region's two ends are scheduling boundaries, so the code differs from the kernel without it | everything |
| `manual` region (level `compiler="assist"`, the default), or kernel (`FLYDSL_REGION_MODE=manual`, compile hint `region_mode`) | the order of everything in it: instruction-level ops are guaranteed; arithmetic is not checked, and two independent steps can be merged (see below) | each instruction-level op is emitted once, in the block it was written in, in the written order | unplaced registers; waits and nops; *which* instructions compute arithmetic; branches, loop control, block layout |
| `compiler="check"` region (`mode="manual", compiler="check"`) | order, every register, every encoding; straight-line code | on top: every defined register is placed; only instruction-level ops; `fx.rocdl.mir` ops kept as written; a wait or nop the compiler needs and you did not write is a finding, which `hazards=` makes a warning (default), an error or an accepted addition | what is added in front of the region for the first instruction (a warning, also under `hazards="error"`, except in a block that branches back to itself with other code in front of the region, where it follows `hazards=`) |
| `compiler="none"` region (`mode="manual", compiler="none"`): the whole kernel, or a region inside other code | every instruction on registers, with labels and branches; for the whole kernel the launch state (compile hints), for a region inside other code the values bound in front (`r.bind`) and read behind (`r.read`) | only that LLVM can encode it as written and that what the code reads is loaded at launch (whole kernel) or bound or written (region); nothing is added inside: what the compiler would have added is a finding in the report, never a warning or an error | the whole kernel: nothing, it encodes; a region: the code around it, which puts the bound values into their registers and keeps its own values out of the ones the region writes (§13a) |

Everything but the name is a keyword argument. `compiler=` is written in the source only,
together with `mode="manual"`. Left out it is `assist` everywhere: a region does not take
the level of the region around it, and a kernel has no default level. Written, also
`assist` needs `mode="manual"`; `None` is refused. `hazards=` is written only on a
`compiler="check"` region:

| `hazards=` | A wait or nop the compiler needs and you did not write |
|---|---|
| `"warn"` (left out) | `flydsl.RegionWarning` naming the instruction and the call to write; the compile passes. On gfx942 and gfx950 nothing is added: the binary is the region as written, and on the device it can read a value before it has arrived. On other targets the compiler adds it and the warning names what it added |
| `"error"` | `flydsl.RegionError` with the same lines; on gfx942 and gfx950 nothing is added |
| `"fix"` | added by the compiler, listed in the report as the compiler's, no warning |

Writing the call the warning names makes the wait yours. `hazards=` covers waits and nops
only: any other instruction the compiler inserts in a `compiler="check"` region (an `s_setreg`
mode change, say) is an `exact:` error. Under `"fix"` the compiler may merge or tighten written
waits (the report lists each place under `rewritten`: `pos`, `written`, `emitted`; the text
report has a line for it), and two waits written next to each other with `fx.rocdl.mir` are then
a compile error; under `"warn"` / `"error"` on gfx942 / gfx950 written waits are emitted as
written, and one too weak for the next instruction is a finding with the wait to write in its
place (`written`, `merged` in the JSON): replace your line or lines by it, do not add it, and
the code is that of `"fix"` there. A count at the maximum of its field (`vmcnt(63)`,
`lgkmcnt(15)`, `expcnt(7)` on gfx942 / gfx950) waits for nothing and is not counted as a wait.
With every finding written back the code can still differ from the `"fix"` build where `"fix"`
merges two waits you wrote as two lines (same waits, one instruction less); `rewritten` of the
`"fix"` report lists those places. Writing findings back can take one more compile round (two
waits replaced by one can leave a hazard nop needed behind them, which the next compile
reports), and a too-weak wait written in front of the first instruction of the region shows as
the entry line, not as such a finding. A region that spans several blocks gets what a later part
needs between the parts (a warning), so its code is not only what is written.
The switches (`FLYDSL_REGION_MODE`, the compile hint `region_mode`, one grammar) set only
`auto` or `manual`, never the level or `hazards`: a `compiler="check"` region switched to
`auto` is an auto region for that compile, with one `flydsl.RegionWarning`: the checks of
its level are off and its instructions are not kept as written (order and encodings are
the compiler's); placements and the register plan still apply. Switched to
`manual` it stays a `compiler="check"` region. A
switch that names no region is an error in the hint, a warning in the variable. First
match decides a region's mode: its name in a switch; `*=auto` (also over a region written
`mode="manual"`: one switch gives the compiler's build of a migrated kernel); the mode
written on the region; the kernel default (`*=manual` among them). A locked region a
switch makes `auto` is not compared with its lock (one `RegionWarning`), and
`FLYDSL_REGION_LOCK=update` under that switch is a `RegionError`.
`compiler="none"` (the raw level) is the whole kernel written on registers, or a region on
registers inside an `auto` kernel with values bound in and read out (§13a); a
switch that names it, `hazards=` and `lock=` are errors. Kernels from earlier builds (each old spelling is an
error that gives the line to write): `mode="exact"` is `mode="manual", compiler="check"`;
there `padding="report"` is `hazards="fix"`, `padding="error"` is `hazards="error"`;
`region_modes={"mma": "manual"}` is `region_mode="mma=manual"`;
`fx.rocdl.mi` is `fx.rocdl.mir`. <!-- api-check: ignore -->

An **instruction-level op** is what you write as one instruction: a memory access
(`fx.copy` of one atom, a load or store of a pointer or tensor), one MMA (`fx.gemm` on one
atom), a wait, nop or barrier, an `fx.rocdl.mir` op. Arithmetic is not one, unless written
as `fx.rocdl.mir`.

- **Default: `manual` regions around the stretches of the hot loop where the order of
  memory accesses and MMAs matters, in an `auto` kernel.** Not the whole loop body when it
  holds an arithmetic-heavy stretch: end the region in front of it and begin another behind
  it; the code between regions is `auto` code and the region ends are scheduling boundaries
  (one region around a loop body with a softmax can be slower than regions around the memory
  and MMA stretches with the softmax left between them). Put a region *inside* the loop: around a `for` loop it keeps the loop's test at
  the top. A `manual` kernel is refused on real kernels (fused loads).
- **Arithmetic in manual-mode code: the scheduler does not move it, its content is still
  the compiler's.** It may still be folded, merged,
  selected in another form, and partly moved out of the loop (an address that depends on
  the loop counter; the report counts it as `moved`). §5 lists what follows. **Its place
  between the instruction-level ops is not checked**: the IR vectorizer can merge two
  independent steps into `v_pk_*` instructions at the later step (gfx942: MFMA, softmax
  step 0, MFMA, step 1 came out MFMA, MFMA, steps 0 and 1), and the report still says
  `order ok`, the order of the instruction-level ops (the line under the report table says
  so). A dependent chain came out as written (gfx942). Read the listing when the place
  matters.
- **Waits and hazard padding are computed by the compiler** at every level but
  `compiler="none"`, by design: recomputed for the final order; a wait you write can only
  add; none can be switched off. In a `compiler="none"` region nothing is added and nothing
  is a warning or an error: the waits and nops you write are the only ones in it, and the
  report lists what the compiler would have added (§13a); in front of a region inside other
  code the compiler adds what the code in front makes necessary, and lists it (`edge`).
  In `auto` and `assist` code the compiler adds them; in a `compiler="check"` region each
  one it needs that you did not write is a finding of `hazards=`, naming the instruction
  (on gfx9, for `s_waitcnt` / `s_nop`, also the call to write): write it, or change the
  order or the registers. **Write a wait with `fx.rocdl.s_waitcnt(...)` and a nop with
  `fx.rocdl.s_nop(...)`**: the checker tells yours from the compiler's by the op, and
  `fx.rocdl.mir("S_WAITCNT", ...)` counts as yours too, but under `hazards="fix"` two such
  waits next to each other are a compile error. *Padding* is what the
  compiler adds (`s_waitcnt`, `s_nop`); reports count it as `written+added`. What the first
  instruction needs because of the code before the region is added in front of the region
  under every `hazards=`; write the wait as the first instruction to own it. A need that was
  not added is a line `the compiler needs '...' ..., not added; write ... to own it`.
  A written wait that is too weak is a line `the compiler needs '...' ... where '...' is
  written, not changed; write ... in its place to own it`.
- **A region changes code outside itself**: registers you fix are held, its fences stop
  passes, and its end is a scheduling boundary (an epilogue no longer interleaves with the
  last MFMAs). Guaranteed: the region is as written. So time the whole kernel.
- **`compiler="check"` is the wrong tool** for a span with a branch or loop and for
  arithmetic you will not hoist or rewrite as named instructions. On gfx1250 it compiles
  (compile only), and each padding instruction the compiler adds there (`s_delay_alu`,
  `s_set_vgpr_msb`, a split-counter wait) is a line of the `hazards=` warning or error with
  no call to write: use `hazards="fix"` there. Use it
  for a straight-line stretch that must come out register for register, typically lifted
  from assembly, nested in a `manual` region of level `assist`.

## 5. What the compiler no longer does in manual-mode code, and you now do yourself

The shipped order copied into a `manual` region is slower than the shipped kernel until this
list is worked off. Read the loop's mnemonic
histogram against the reference (`v_mul_lo`, `v_lshl_add`, `v_add_u32`, `s_mov_b32`,
`v_mov`) and the wait and nop counts. `tools/region_compare.py -- <command that compiles
the kernel>` prints them per region, the manual build against the same region switched to
`auto`, by class (wide reads, constants set up, address arithmetic, waits, nops; last
column manual minus auto); `references/api.md` has its forms and limits.

| The compiler no longer | You | What forgetting it looks like |
|---|---|---|
| hoists loop invariants; **every loop that holds manual-mode code is fenced, the outer ones too** | compute them before the loop, or write `hoist=True` on the region (below) | more instructions in the loop than in the shipped kernel |
| keeps a constant in a register across the loop: it is materialised in front of each use, also when written before the loop | a placed named move before the loop: `fx.rocdl.mir("S_MOV_B32", bits, type=fx.Int32, out=reg.rocdl.SGPR32[n])`, or `hoist=True` | a move per constant in every iteration |
| merges arithmetic shared by branch arms | compute it once before the first branch and pass it in | the same product computed in every arm |
| fuses neighbouring LDS reads or writes into wide ones (no error) | name the wide instruction (`fx.rocdl.mir("DS_READ2_B64_gfx9", ...)`) | `ds_read_b64` pairs where one `ds_read2_b64` was meant |
| orders arithmetic: the written order is the emitted order, except that two independent steps can be merged into packed instructions (§4) | reorder the statements (producers apart from their readers: all compares, then all selects), or keep the stretch between two regions | a hazard `s_nop` behind every `v_exp` written in front of its reader; a softmax inside the region can be slower |
| issues loads ahead of the arithmetic between them | write the loads first; compare the skeleton of memory instructions, barriers and waits with the `auto` build (`skeleton.py`, §11) | "load, arithmetic, load, arithmetic": every load waited for before the next is issued |
| refines a wait the kernel wrote into what each consumer needs: a written wait stays as written and the compiler adds its own | delete the kernel's own pipeline waits in the region; keep only those that carry a promise of yours (in front of a barrier; in front of reads an alias scope declared apart from a load) | the old wait blocks longer than before; with none written the compiler emits exact per-consumer waits (more lines, no loss) |
| computes load addresses outside the loop when the tile index is dynamic | slice the atoms of tile 0 before the loop, pass the tile as `soffset=` (**needs no region**: try it on the shipped kernel first) | `v_add_u32` for the load addresses in every iteration |

A VALU instruction between two matrix instructions is not free (only waits, LDS reads and
scalar instructions hide), so every arithmetic instruction left in the loop counts.

**`hoist=True`** (`with fx.region("pa", mode="manual", hoist=True):`, level `assist` only; a
nested region does not inherit it; no kernel-level spelling) lets the compiler take the
region's loop-invariant arithmetic and its constants out of the loop. Memory accesses, MMAs,
waits, `fx.rocdl.mir` ops, placements and the instruction that defines a placed register
stay. It is an arm of its own, with costs:

- **Registers**: what left holds its register across the whole loop. Read the occupancy
  line (§8, §9) of both arms.
- **The lock** fails once when something left the loop (`removed: position N ... is locked
  but was not emitted`, and `operands changed` behind it; the error begins `hoist=True took
  N instructions of the region out of its loop ...`): read the diff, then
  `FLYDSL_REGION_LOCK=update`. With nothing invariant, the listing and the lock stay.
- **Anchor in front of the loop**: the instruction that makes a placed value, or a value
  that nothing but its `reg.anchor` reads, stays in the loop with it; what it reads can leave.
  So an anchor in the loop keeps its producer in every iteration (example 09: 13 instructions
  in the loop body against 12 with the anchor in front). The producer of an anchored value
  with a second reader, or of one that reaches the anchor through a copy, can leave, and a
  copy into the anchor's register stays. Anchored, or placed, in front of the loop, the value is
  computed there; a placed value holds its register across the loop.
- **The `hoisted` count is a lower bound** (§9): a constant the compiler made that no
  statement wrote (in the loop it was a `created ... [by compiler]` line) is in no list
  when it leaves. Count the loop's instructions in the listing, not the `hoisted` lines.

## 6. Writing the region

1. **Take the order from a listing** of the best existing build (`hotloop.py`, §11; with
   nested loops list them and pick, `--loop N`), after the no-region gains are in. The
   compiler's own order is no regular table: it moves MFMAs across barriers and loads two
   tiles ahead; lift it by data flow.
2. **Make every op one instruction.** Slice one-atom views once, before the loop, in plain
   Python; then `fx.copy(atom, src, dst)` is one `ds_read` / `ds_write` / `buffer_load` and
   `fx.gemm(tiled_mma, c, a, b, c)` on rank-1 slices one MFMA. A fragment whose first mode
   is nested, such as C's `(4, 1)`, is indexed `frag[(None, 0), m, n]`. Write each access
   once and use its value (an access the front end merges or deletes is a counted `removed`);
   create buffer tensors before the region.
3. **Write the schedule as a table**: a string or list of steps (`R(m,kb)` LDS read,
   `M(m,n,k)` MFMA, `LA(i)` / `LB(j)` global load, `W(i)` LDS write, `BAR`), and one
   emitter that makes one call per step. A reorder is an edit of the table. Keep the walker
   and its caches at module level (a plain-Python helper nested in a traced helper breaks).
   Pattern with code: `references/schedule-table.md`.
4. **Check the table with a dependency model at import**, so that a reorder cannot
   silently break the data flow: no MFMA before its operand is read; per accumulator the K
   atoms in the original order (that keeps the output bit-identical); no register
   overwritten while still needed; LDS read only between the right barriers. Register
   fragments are values, not memory: give the model a buffer count per fragment kind. A
   dependency model refuses a wrong table before any compile.
5. **Check the listing against the table by data flow**, not only the report. A read that
   instruction selection builds again at its first use (for example the first LDS read of a
   loop body whose fragment is carried around the loop) is a `moved` violation that ends
   in "is selected behind it": reported, not prevented, so that table cannot be had as
   written (`references/messages.md` section 4). The check pairs accesses by kind, part
   and written order, not by value.
6. **Control flow**: a `manual` region may hold `if`, `if` / `else`, loops with one exit
   and other regions. It is then checked, reported and locked as its **parts**, one per
   basic block, named by the source structure: `0`, `1` along a sequence; `0.then.0`,
   `0.else.0` the arms of the branch that ends part `0`; `1.loop.0` (test), `1.loop.1`
   (body); `<name>+1` the stretch behind a nested region. Every `if` also yields parts
   where its paths join, often empty, and identical tails of two arms are merged before
   the check: consecutive numbers are not consecutive stretches of code. Write a shared
   tail once, behind the branch; write an intrinsic where it is read, not in front of the
   `if`. A `compiler="check"` region inside an `assist` one is the intended nesting;
   `auto` inside is refused.
7. **A kernel without a loop** (a pipeline unrolled at trace time): one `manual` region
   around the whole unrolled pipeline, the step list generated from a per-tile template,
   the whole list checked by the model; the lock then has thousands of lines.
8. **Library code inside a region** (`fx.coop.BlockReduce`: scalar LDS reads that the
   compiler merges) fails with `removed`: write the wide access yourself, or end the region
   around the call.
9. **No scheduling hint in manual-mode code** (refused while tracing; `sched_barrier(0)`
   is allowed). A helper shared with `auto` code that emits hints: call it inside
   `with flydsl.expr.region.drop_hints_in_manual():` (hints dropped in manual code, emitted
   in auto code); keep the block around that call only, so a stray hint elsewhere in the
   region is still refused. The API on one page: `references/api.md`.

## 7. Migrating an existing kernel

For a kernel that has fences, written waits, inline asm and helpers shared between the hot
loop and other paths. Work on a copy; compile, compare with the reference listing and
output, and time each step before the next.

1. **Reference and controls first**: the kernel as it is (output saved, listing of the hot
   loop), and one `ab.py` run with its fences or hints removed as the positive control.
2. **Make the helpers mode-aware instead of forking them**:
   `from flydsl.expr.region import current_mode` (`"auto"` or `"manual"`; `"manual"` in a
   `compiler="check"` region too; `current_compiler()` beside it gives the level of the
   innermost region); a fence helper emits `sched_barrier(0)` only for
   `"auto"`, so the original path stays byte for byte what it was outside the region and
   on other targets. A helper in a shared module that a migration of one kernel must not
   change: subclass it in the copy, and let each overridden method call the original
   (`super()`) when `current_mode() == "auto"`.
3. **Fences out, region in, order from the listing.** With the fences deleted the code
   comes out in *source* order, which is not what the fenced build emitted (and can be slower).
   Decode the reference listing into a step table, one emitter, a dependency
   check; compare with `compare_listing.py` (§11; add `s_setprio` to `--only` where the
   kernel sets priorities) until only waits and nops differ.
4. **Work off the table of §5**: the kernel's own waits out, invariants and shared
   arithmetic hoisted by hand, constants placed, arithmetic-heavy stretches left between
   regions. Hoist the pointer, not only the index: with the index hoisted, the shift from
   element to byte offset stays in the fenced loop, for every pointer in every iteration.
5. **Inline asm to `fx.rocdl.mir`**, with an alias scope on every LDS access of the loop
   (`references/api.md`, "Patterns from production kernels").
6. **Lock, then the survival test** (§10): an edit outside the regions, one between two
   regions of the same loop, and a swap inside.

A region around a whole body that holds an arithmetic-heavy stretch (a softmax) can be slower
than regions around the memory and MMA stretches with that stretch left between them.

## 8. Registers and occupancy

`from flydsl.experimental import register_allocation as reg`. A **placement** asks for a
value at given register numbers. In a kernel with a region it is validated before
allocation and checked after it; a placement that is not met is a `RegionError`.

- **Occupancy first: the VGPR count sets the waves per SIMD, the written order and the
  number of register buffers change it, and without a lock no check stops it.** On gfx942
  `floor(512 / vgpr_count)` waves, capped by LDS: 148 VGPRs three waves, 176 two. Losing a
  wave costs throughput; a version with one register buffer per fragment kind (the order
  makes the single buffer legal, the buffer saves the registers) can reach another wave.
  **Read the occupancy line of
  the report (§9) for every variant.** Placing fragments whole raises the count: free only
  where LDS limits occupancy anyway.
- **Place only what has to stay put.** The default lock compares a register nobody planned
  as a *value* (`v%3`), so an edit elsewhere that renumbers registers does not fail it.
- **Worth placing**: MMA accumulators, so that every MFMA accumulates in place:
  `reg.register_place(frag, reg.rocdl.VGPR32, start_idx=n)` on the fragment itself, in the
  block that creates it. **All loaded fragments or none**: a placed fragment holds its
  registers only while it is live, and unplaced values move into the gap. A value:
  `x = reg.rocdl.VGPR32[40](x)`; use only what is returned. A buffer resource:
  `gA = reg.rocdl.SGPR32[36:40](fx.rocdl.make_buffer_tensor(A))`. The result of a named
  instruction: `out=`. A constant: the placed named move of §5.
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

## 9. Reading the report and fixing violations

```bash
REGION_GPU=none ${CLAUDE_SKILL_DIR}/scripts/run.sh 120 'python3 $REPO/tools/region_report.py $PWD/try1/regions --listing --plan'
```

(`run_arm.py` keeps the reports in `<out>/regions/`.) The second line is the occupancy of
the whole kernel, `registers .. VGPRs, .. AGPRs, .. SGPRs, LDS .. bytes: N waves per SIMD`
(`occupancy` in the JSON). Then one row per part: mode, status, instructions, waits and
nops as `written+added` (added is 0 where the compiler adds nothing; a line under the table,
`needs, not added: ...`, and `findings` in the JSON list the needs), compiler copies, register
footprint, `moved`, the order check.
**A compile can pass every check and be worse.** Each time: the listing against your
table by data flow; the added waits against the reference (a read through
`fx.inttoptr` of a placed address can lose its LDS buffer and add `s_waitcnt vmcnt(0)`
lines, status `ok`); nops; `moved`; `created ... s_mov_b32 ... [by compiler]` lines (constants in
the loop); the waves per SIMD.
With a `hoist=True` region the table has a `hoisted` column, and a part lists
`hoisted  s_mov_b32 s12, 0x4000 (k 7) now in bb.3` (left the loop; the source line is
printed before `now` when the compile has one) and, where it landed in manual-mode code,
`created ... [by hoisted]`: asked for, never a violation.

| Message starts with | Meaning | Change |
|---|---|---|
| `plan: pin of ... : past-budget / past-file / reserved / bad-start / two-places / overlap / pin-not-met` | a placement that cannot be met; the text gives request, result, reason | another register; `bad-start` on a scalar "held as word N of a wider register": place the wider value, an even register, or leave it unplaced |
| `unassigned: ... defines %N, which has no placement` | `compiler="check"`: a result without a register | `out=` on that instruction |
| `exact: ... is not an instruction-level op` / `check: ... is a copy the register plan added` | arithmetic in a `compiler="check"` region / a placed value's original is still used | write it before the region or as `fx.rocdl.mir` / place the value where it is made |
| `a compiler="check" region needs a wait or nop that is not written` (a `RegionWarning` under `hazards="warn"`, a `RegionError` under `"error"`) | the compiler needs a wait or nop in a `compiler="check"` region that you did not write (on gfx942 / gfx950 it is not added; elsewhere the line says what it added); the line names the instruction and, on gfx9, the call to write (`write fx.rocdl.s_waitcnt(vmcnt=0) to own it`) | write that call there, or reorder |
| `added:` / `written-wait:` in a `compiler="check"` region | a pass added a wait or nop there, or changed or dropped one you wrote: a defect of the compiler, not of the source; or the wait of an `fx.memory_fence` written there, which is the compiler's | report it; for the fence, `hazards="fix"` or `compiler="assist"` |
| `region lock check failed`: `operands changed`, `removed: ... is locked but was not emitted`, `added:`, `swapped`, `moved` | the region differs from its lock | undo, or if intended `FLYDSL_REGION_LOCK=update` |
| `region lock: what the compiler added changed; the instructions, their order and the waves per SIMD are as locked` (a `RegionWarning`; the compile goes on) | the compiler's waits, nops or copies in a locked region (`~` lines) changed, for example after an edit in front of the region | a wait written in front of the loop or the region (§10), or if intended `FLYDSL_REGION_LOCK=update`; strict: the warning filter |
| `... has no entry in ...lock`; `is a region lock of format 2` (or 1) | no section yet (new region, arch, **shape, table or factory parameter**; a copied kernel); an old file | `FLYDSL_REGION_LOCK=update` |
| `removed: ... is in no emitted instruction` | a written op was merged, deleted or fused: the same access twice, neighbouring stores, library code | use its value; write the wide access |
| `removed: 'load.as1': 2 written in region "body", 1 reached code generation` | an access the front end merged with another (two identical ones; two stores in the arms of an `if` / `else`), or deleted because nothing reads it, before code generation; counted per region and kind, no line | write the access once (behind the branch for the arms) and use its value |
| `moved: ... is outside it` | an op was taken to another block: an intrinsic read only behind an `if`, a buffer tensor made in the region | write it where it is read; make buffer tensors before the region |
| `moved: ... was written in front of '...' and is selected behind it` | instruction selection built a read again at the instruction that uses its value, behind an op written after it | write the read at its first use, or another table (§6 item 5) |
| `shape:` | control flow other than `if` / `else` and one-exit loops | end the region before it |

"N instructions folded or merged away (allowed)" and "N instructions taken out of the loop by hoist=True, then
merged with an identical one or deleted there" in a part with status `ok` are no error.
A `compiler="check"` region reads `check` in the report table, in the region headings
(`region "sum" (check, bb.0):`) and in the lock (`= check`). LLVM's findings keep their
names: a line starting `exact:` (or `unassigned:`) is about a `compiler="check"` region.
To make every `RegionWarning` an error: `warnings.simplefilter("error",
flydsl.RegionWarning)` or pytest `-W error::flydsl.RegionWarning` (`python -W` and
`PYTHONWARNINGS` cannot name the category). `hazards="error"` in the source does it for
the waits and nops behind the first instruction of that region only.
Every message with its full text and cure: `references/messages.md`.

## 10. The lock

`fx.region(..., lock=True)` stores the region's emitted instructions in
`<file>.regions.lock`, beside the source file that contains the `with fx.region(...)`
statement, and compares them on a compile and on a disk-cache hit. A locked region that a
switch makes `auto` is a trial: not compared, one `RegionWarning` (`region "qk": lock not
compared: ...`), and `FLYDSL_REGION_LOCK=update` under the switch is a `RegionError` that
leaves the file as it is. A later call in the same process
is checked again, with its warnings and its `FLYDSL_REGION_REPORT` file, only when the
lock file, `FLYDSL_REGION_LOCK`, `FLYDSL_REGION_REPORT`, the warning filters or what the
kernel declares changed since its last check that passed; a failed check is repeated on
every call, and `update` records on every call. `lock=` on a region
written `mode="auto"` is an error.

```bash
RUN=${CLAUDE_SKILL_DIR}/scripts/run.sh
FLYDSL_REGION_LOCK=update REGION_GPU=0 $RUN 600 'python3 $TOOLS/run_arm.py --case file:$PWD/mine_case.py --out $PWD/try1'   # write
REGION_GPU=0 $RUN 600 'python3 $TOOLS/run_arm.py --case file:$PWD/mine_case.py --out $PWD/try2'                             # check
```

- **Write it only with `FLYDSL_REGION_LOCK=update`, never by hand**: the file is the
  compiler's statement of what it emitted. A copied kernel needs its lock copied or
  rewritten.
- It compares (*lock format 3*): order, opcodes, immediates, the waits and nops you wrote,
  and planned registers literally; unplanned registers as values, per part; what the
  compiler added (`~` lines): a change is one `RegionWarning` and the compile goes on,
  whatever `hazards=` of the region says (part of the error when the check fails for
  another reason; for a strict check, the warning filter of §9). `lock="literal"` compares every
  register. A lock holds what the build that wrote it emitted: where `hazards="fix"`
  merges or tightens waits you wrote, the same source under `"warn"` / `"error"` does not
  match it (and the other way round), so write the lock under the `hazards=` value the
  region is compiled with. In a region that is mostly arithmetic it locks every arithmetic instruction
  the compiler chose.
- **One section per kernel, region, arch, argument types and every closure constant of the
  kernel factory**: another problem shape, an edited schedule table the kernel captures, or
  a new factory parameter is "no entry", not a diff. A kernel needs one section per shape
  it is compiled for; a new shape fails to compile until the lock is updated.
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
  lock once too when something left the loop, by `removed` and `operands changed` (§5).
  So does a change of LLVM or of FlyDSL that changes the region's instructions: read the
  diff, then `FLYDSL_REGION_LOCK=update`.
- **Occupancy is recorded, the waves the registers allow are compared**: each section
  keeps the comment `# occupancy: vgprs=.. agprs=.. sgprs=.. lds=.. waves=..` of the whole
  kernel, and a compile whose registers allow another number of waves per SIMD fails the
  lock check. The limit the LDS of a launch sets is not in the lock; a lock whose `waves=`
  is a number the LDS limited fails once and is rewritten with `update`.
- `FLYDSL_REGION_LOCK=update` records the locks instead of checking them, and the compile
  says so in one line on stderr.

## 11. Verifying

```bash
RUN=${CLAUDE_SKILL_DIR}/scripts/run.sh
REGION_GPU=0 $RUN 600 'python3 $TOOLS/run_arm.py --case file:$PWD/orig_case.py --out $PWD/orig --save-output'   # the reference, once
REGION_GPU=none $RUN 120 'python3 $TOOLS/bitident.py $PWD/orig $PWD/try2'                                      # IDENTICAL, exit 0
REGION_GPU=none $RUN 120 'python3 $TOOLS/hotloop.py $PWD/try2/kernels.hsaco --out $PWD/try2.lst'
REGION_GPU=none $RUN 120 'python3 $TOOLS/compare_listing.py --expected $PWD/orig/hotloop.lst --got $PWD/try2/kernels.hsaco --only "v_mfma|ds_read|ds_write|buffer_load|s_barrier" --mnemonics-only'
REGION_GPU=none $RUN 120 'python3 $TOOLS/skeleton.py $PWD/orig/hotloop.lst $PWD/try2/hotloop.lst'
```

- **No device run or timing (§12) of a `compiler="check"` region that compiled with a `RegionWarning`
  line `not added`**: on gfx942 / gfx950 its binary lacks each wait or nop such a line names, and it can
  still pass a bit-identity run and time faster. Write them, or use `hazards="fix"`, first. `run_arm.py`
  and `ab.py` set no warning filter: put `warnings.simplefilter("error", flydsl.RegionWarning)` into the
  case file (in pytest `-W error::flydsl.RegionWarning`).
- **Bit-identity against the shipped kernel** for every variant: a reorder that keeps the
  floating-point order per accumulator keeps the bits. It is weak evidence for that order,
  though: with fp8 inputs most products add exactly in f32 (a reversed-order control
  differs in very few words). **The accumulation order is guaranteed by the
  dependency model's static check, not by the output comparison.** A kernel whose
  reductions are fast-math is not bit-identical after a restructuring: run
  `ab.py --allow-output-diff`, use the kernel's own test tolerance, and report the number
  of differing elements.
- The listing's head shows what the order did: `waits=`, `nop_cycles=`, `mfma_in_place=`,
  `vgpr_count=`. For a kernel without a loop the listing is the whole function.
- **Ten fresh processes whenever a wait or a barrier changed** (written, removed, or moved
  relative to its load or write), each with its own cache, every output hash equal:

  ```bash
  REGION_GPU=0 ${CLAUDE_SKILL_DIR}/scripts/run.sh 900 'for i in 1 2 3 4 5 6 7 8 9 10; do python3 $TOOLS/run_arm.py --case file:$PWD/mine_case.py --out $PWD/fresh/$i --no-listing | tail -1 || break; done; cat $PWD/fresh/*/output.sha256 | sort | uniq -c'
  ```

  Repeats inside one process prove nothing: waits removed from a GEMM loop by hand can give
  identical output in every launch of one process and wrong output in fresh processes.
- **The no-device tests of the feature** run with `COMPILE_ONLY` unset (not under
  `REGION_GPU=none`, which sets it): tests that read the compiled kernel get `None` and
  fail when it is set, hence `env -u COMPILE_ONLY`:

  ```bash
  env -u COMPILE_ONLY python3 -m pytest -q tests/unit/test_region.py tests/unit/test_region_mode.py tests/unit/test_region_report.py tests/unit/test_rocdl_mir.py tests/python/experimental/register_allocation tests/unit/test_while_condition_assign.py tests/unit/test_kernel_entry.py tests/unit/test_while_dispatch_paths.py tests/unit/test_region_return.py tests/unit/test_dynamic_controlflow_list_carry.py tests/unit/test_rocdl_lanes.py tests/unit/test_kernel_abi.py tests/unit/test_asm2region.py tests/unit/test_asm2kernel.py tests/unit/test_external_llvm_codegen.py
  ```

  The strict form, where every `flydsl.RegionWarning` is an error:

  ```bash
  env -u COMPILE_ONLY python3 -m pytest -q -W error::flydsl.RegionWarning tests/unit/test_region.py tests/unit/test_region_report.py tests/unit/test_asm2region.py
  ```
- **Comparing code objects**: a build that links in process (LLD) and one that links with
  ROCm's `ld.lld` give code objects that differ only in the `.comment` section. Compare per
  section (for example the `.text` bytes), not whole files.

## 12. Tuning

Method, instruments and levers: `references/tuning.md`. The levers below are those of gfx942.

1. **Find the saturated resource first, from a thread trace of the shipped kernel**
   (`/capture-kernel-trace`). It gives the stop condition, and only then the levers. The
   waves per SIMD and the matrix unit's idle share of a decoded dispatch directory:

   ```bash
   REGION_GPU=none ${CLAUDE_SKILL_DIR}/scripts/run.sh 120 'python3 $TOOLS/mfma_idle.py $PWD/trace_out/ui_output_agent_<pid>_dispatch_<n>'
   ```

   | Saturated | Sign | What gains | No room when |
   |---|---|---|---|
   | the matrix unit, two waves per SIMD | the unit idles while every wave of the SIMD is blocked in the loop | the order of loads, LDS reads and writes, barriers around the MFMAs | what is idle has a wave outside the loop, or all waves at loads that stall at their own issue |
   | the matrix unit, three waves per SIMD | the unit is almost fully busy as shipped | not order: fewer VALU instructions in the loop, the VGPR count under the next threshold | from the start |
   | the vector ALU (no matrix instructions, many waves) | a VALU instruction executes nearly all the time | the instruction form through `fx.rocdl.mir` (one-register instructions share a slot, packed ones do not) | the order of loads, stores and barriers: from the start |
   | wave waiting | waits, barriers and stalled loads are a large share of an iteration | loads earlier and spread, loads where the wave waits anyway, fewer instructions | an iteration takes (waves per SIMD) x its issue time |
   | memory | many waves, the unit mostly idle, loads stall at their issue | nothing in the order | from the start |

   Two waves on a SIMD compete for its matrix unit: short instructions between two MFMAs
   hide (a wait that does not block, an LDS read, a scalar instruction), long ones do not
   (loads, LDS writes, barriers, VALU instructions).
2. **Take the gains that are not order, and name them as such**: occupancy (the VGPR count
   of every variant); address arithmetic out of the loop through `soffset=` (no region
   needed); the instruction form through `fx.rocdl.mir`; `hoist=True` on the region (§5),
   as an arm of its own, with the waves per SIMD of both arms.
3. **Then the order, one change per arm**, each timed:

   ```bash
   REGION_GPU=0 ${CLAUDE_SKILL_DIR}/scripts/run.sh 1800 'python3 $TOOLS/ab.py --out $PWD/ab1 --rounds 5 --aa orig --arm orig=file:$PWD/orig_case.py --arm mine=file:$PWD/mine_case.py --arm nohints=file:$PWD/nohints_case.py'
   ```

   - **Two timing states**: consecutive GPU processes can alternate between two states of
     the same binary, a small step apart; `ab.py` runs two processes per arm per round and
     repeats one arm (`--aa`) as the noise floor. Never compare single runs. **A gain
     counts only beyond the A/A band**; three rounds are a *screen*, a reported number is
     from five. Do not pipe `ab.py` through `tail` if you rely on its exit status. Repeat a
     disturbed run (one outlying round, a wide A/A band).
   - **Levers that recurred** on matrix-bound kernels with two waves: global loads spread
     apart (a train of close loads costs, one close pair does not); LDS reads kept out from
     between and behind the LDS writes; LDS writes earlier before the barrier; the next
     stage's first reads issued ahead. With three waves none of them applied and one hurt.
   - **What never gained**: fewer wait lines (a wait that does not block is free); bunching
     memory instructions; removing compiler padding.
   - **Time every shape the kernel is used with**: an order that is fastest at one size
     can be slower at another (the waves of a SIMD take unequal turns).
4. **A thread trace** shows which instruction stalls and for how long, and it is the only
   way to the stop condition; it does not replace timing (a suggestion of
   the trace can be slower, and the traced CU can predict a gain where the launch loses). Scripts for loops,
   loops with branches, unrolled pipelines and kernels without matrix instructions:
   `references/tuning.md` section 6. Without a trace: one `fx.rocdl.s_nop(15)` per stage in
   front of one instruction, one arm per place plus a control; it says *that* the wave is
   blocked, not on what.
5. **Write down why**: the gains are spacing properties, the table states positions, the
   lock records positions and not reasons. Put the reason and its measurement beside the
   table and assert it in the model. A rule is an envelope of what was measured, not a
   cause.
6. **Report, for every result**: the kernel from `kernels/` and its configuration (which
   test or benchmark row), build and arch, the case file and the code object with their
   sha256, the `ab.py` ratio line with its A/A band and the positive control, `vgpr_count`
   and waves per SIMD, the split of the gain into "no region needed", "instruction form"
   and "order", whether the output is bit-identical, and what was not verified.

## 13. Keeping an assembly sequence

`tools/asm2region.py` writes the source of a `compiler="check"` region from a listing:
one `fx.rocdl.mir` call per instruction with every register, and the waits, nops and
barriers as written. The level is fixed when the file is written: `--compiler check`
(default) or `assist` (a manual region with every `fx.rocdl.mir` kept as written, the
fallback), and `--hazards warn|error|fix` for a check region (`warn` is not written; on gfx942 / gfx950 a default lift emits the waits and nops of the listing only, apart from what is added in front of the region for its first instruction, and each warning line `not added` names a wait or nop the binary lacks: no device run until none is left; `--hazards fix` has the compiler add them). The five commands (instruction list, fragment, lift, compile, compare) are in
`references/lifting.md`; the lift itself:

```bash
REGION_GPU=none ${CLAUDE_SKILL_DIR}/scripts/run.sh 300 'python3 $REPO/tools/asm2region.py $PWD/frag.lst --arch gfx942 --oplist $PWD/oplist/mi-list-gfx942.tsv --out $PWD/lift --name frag --test-kernel'
```

- **You still write** the binding of every live-in (which kernel value is in which
  register at entry), the loop control around
  a lifted body, and the meaning of the registers.
- **A listing taken from inline asm can lack a hazard nop** (gfx950: one wait state between
  the write of M0 and a load into LDS): a `compiler="check"` region warns about it, or with
  `--hazards error` refuses it; `--m0-nop` writes the nops. **Alias scopes (`--lds-alias`)
  are an unchecked promise.** A listing is for one target.
- **A whole kernel** (`tools/asm2kernel.py`) is experimental and not maintained;
  a whole kernel is reversed at the raw level by `tools/asm2raw.py` (§13a). Use
  `tools/asm2region.py` for hot loops; the whole-kernel lifter and its limits:
  `references/lifting.md`.

## 13a. Written on registers: `compiler="none"`

When a kernel has to stay exactly as an assembler or another compiler made it, write it as
one `compiler="none"` region: every instruction an `fx.rocdl.mir` call on register names,
labels with `r.label`, branches to them; LLVM encodes it and adds nothing. Such a kernel is
its region and nothing else: its arguments are declared and never used in Python, and the
code loads them itself.

```python
with fx.region("shift", mode="manual", compiler="none") as r:
    fx.rocdl.mir("S_LOAD_DWORD_IMM", "s6", "s[0:1]", 12, 0)   # an argument, from the segment
    fx.rocdl.mir("S_WAITCNT", 0xC07F)                        # s_waitcnt lgkmcnt(0): yours to write
    r.label("again")
    fx.rocdl.mir("S_SUB_U32", "s6", "s6", 1)
    fx.rocdl.mir("S_CMP_LG_U32", "s6", 0)
    fx.rocdl.mir("S_CBRANCH_SCC1", "again")
    fx.rocdl.mir("S_ENDPGM", 0)
```

- **What the hardware loads at launch is a compile hint**, not code: `launch_ids` (work-group
  and work-item id axes, `dispatch_ptr`, `queue_ptr`, `dispatch_id`) and the register counts
  of the descriptor (`descriptor_vgprs` / `_agprs` / `_sgprs`). A read of a register the
  launch does not load is a compile error that names the hint (`references/messages.md` §10).
  The work-item ids are packed into `v0`; no id is loaded into `v1` or `v2`, and a read of
  either at launch is refused. A `v_pk_*` instruction whose `op_sel` and `op_sel_hi` name
  the same half of a 64-bit source reads only that half (`s[4:5]` with `op_sel_hi:[1,0]` on
  it: `s4`); the mix and matrix forms read the whole register.
- **Nothing is checked against hazards.** A wait or nop the compiler would have added is a
  finding of the report (`findings, what the compiler would have added and did not: N`),
  never a warning: read it for every kernel you write by hand. In a whole kernel EXEC and
  the mode register are the kernel's; nothing restores them.
- **Lift instead of typing**: `tools/asm2raw.py <code object> --out <dir> --check` writes the
  kernel as `<kernel>.py` and `<kernel>.ll` and says `instruction identity: same` or
  `DIFFERENT`. Without `--check` it verifies nothing (`references/lifting.md`). With `--func`,
  `--ranges` lists the loops and `--split A:B --emit py` cuts the kernel into none regions, the
  loop one of its own with `r.bind` / `r.read` as its interface; only `--check` compiles the
  written file and compares it. Where a branch crosses a cut the regions get exits (`--ranges`:
  `can be cut with exits`; the written file uses `fx.place` / `r.exit`, experimental, below).
  Waits, nops and branches the compiler adds at region edges, each listed under `edge`, pass
  `--check` (exit 0, file kept) while `instruction identity:` still says `DIFFERENT`; read the
  exit status and the line `the instructions differ only by the N instructions the compiler
  added at the edges of the regions` (`references/lifting.md`). `--lift range1` writes a counted
  loop (compare of SCC, branch on SCC back to its top, no other branch) as a loop around one
  `compiler="check"` region;
  `--hazards warn` (default) adds nothing and reports what it needs, `--hazards fix` adds it
  and the check passes where those added instructions are the only difference.
- gfx942 and gfx950 only. Signature and hints: `references/api.md`; the full rules and the
  report: `docs/experimental/region_modes.md`.

**A region on registers inside a kernel.** The same region can stand in an `auto` kernel,
between ordinary code, in a loop body or a branch arm; values go in through registers in
front of it and come out behind it:

```python
x = A[i]                                                      # ordinary code
with fx.region("scale", mode="manual", compiler="none") as r:
    r.bind("v100", x)                                         # in: a value per lane
    r.bind("s80", k)                                          # in: one value for the wave
    fx.rocdl.mir("V_MUL_LO_U32_e64", "v101", "v100", "s80")
    fx.rocdl.mir("V_ADD_U32_e32", "v102", 7, "v101")
    y = r.read("v102", fx.Int32)                              # out: the last thing in the region
C[i] = y
```

- **Which form.** The whole-kernel form when every instruction of the kernel is fixed (a
  lifted code object, `tools/asm2raw.py`). The region form when a stretch has to be these
  instructions on these registers, branches included, and the rest of the kernel is
  ordinary code. `compiler="check"` instead when the stretch is straight-line, its values
  can stay FlyDSL values placed by the register plan, and you want the compiler's hazard
  findings (`hazards=`) and a lock; a none region has neither and is checked against nothing.
- **Order**: binds first, then instructions and labels, reads last; each register bound once
  and read once. `v` / `a` registers hold a value per lane, `s` registers one value for the
  wave: a value per lane bound to an `s` register is an LLVM error. Compute every bound
  value in front of the `with`: any other statement in the region is an error.
- **Around it the compiler** puts the bound values into their registers, adds in front of
  the region what the code in front makes necessary for its instructions (a wait, a nop, a
  fix-up, a copy into a bound register), and keeps its own values out of the registers the
  region writes; inside it adds nothing, and what it cannot place outside stays a finding of
  the region, the author's to write. In a loop, a load the region leaves unwaited gets its
  wait in front of the region for the next round, listed under `edge` (write the wait in the
  region to make it yours). The registers named count for the kernel's occupancy
  (the highest register named, `v102`, makes 103 VGPRs).
- **EXEC and the mode register**: a region may write them. The compiler saves EXEC
  (`s_mov_b64`) and each `S_SETREG` field of the mode register (`s_getreg_b32` /
  `s_setreg_b32`) in front of the region and restores them behind, so the code behind runs
  on the lanes and in the mode it had. Write `preserves=("exec",)`, `("mode",)` or both only
  when the region restores them itself (or does not write them): then the compiler adds
  nothing, and nothing checks the promise. Bound values are put into their registers on the
  lanes that are on in front of the region, and reads take the lanes that are on behind it:
  a region that turns on lanes that were off finds no bound value on them, and what it
  writes on them is not read.
- **Refused**: inside another region, in a kernel that a switch makes `manual`;
  in the region an instruction that ends the program or branches through a register
  (`S_ENDPGM`, `S_SETPC_B64`), a flag (`scc`, `vcc`) read before the region writes it, `m0`
  read so where the regions in front do not write it (next bullet), the indexed-register mode; a value of SCC of kept code across a region that writes
  SCC; the compile hints of the whole-kernel form (`launch_ids`, `descriptor_*`).
- **M0 from region to region**: a none region may read `m0` before it writes it where the
  none regions in front write `m0` on every way to it (per exit and end of a region with
  exits; a call or inline asm between them ends it); `read_first` lists `"m0"`. The check of
  the emitted code refuses it when any instruction of the compiler in the kernel writes M0,
  per kernel, not per path; a call of a function anywhere in the kernel and inline asm that
  names `m0` count as such a write (`'SI_CALL'` / `'INLINEASM'` in the text): `raw region N:
  reads m0 as the raw regions in front of it left it, and '<OPC>' in this function, outside
  the raw regions, writes m0 (...): write m0 in the raw region that reads it, or take that
  code out of the kernel`.
- The report has each such region under `raw_regions` with `bound`, `read`, `saved` and
  `edge`: what the compiler added at the region's edge, kind `save`, `restore`, `copy`,
  `wait`, `nop` or `fixup`, printed as `added by the compiler in front of the region:
  s_waitcnt vmcnt(0) [wait, si-insert-waitcnts]`. The messages are in
  `references/messages.md` §10a, the device tests in
  `tests/unit/test_region_none_mixed_device.py`; a region that writes a mode field
  (`S_SETREG_IMM32_B32`) is compiled there, not run on the device.

**A region with exits: places (experimental).** A branch of a none region goes to a label of
that region. With three more words a branch can leave its region for a named point of the
kernel between regions. The form is what `tools/asm2raw.py --split` writes for a kernel in
which a branch crosses a cut; read it there first, write it by hand second. Its words may
change.

```python
with fx.region("front", mode="manual", compiler="none") as r:
    r.bind("s60", n)
    fx.rocdl.mir("S_MOV_B32", "s61", "s60")
head = fx.place("head")                               # a place: top level, outside every region
count, total = head.read("s60", fx.Int32), head.read("s61", fx.Int32)   # reads first at the place
with fx.region("test", mode="manual", compiler="none") as r:
    r.bind("s60", count)
    r.bind("s61", total)
    fx.rocdl.mir("S_CMP_EQ_U32", "s60", 0)
    fx.rocdl.mir("S_CBRANCH_SCC1", r.exit("done"))    # the branch leaves the region for "done"
body = fx.place("body")
count, total = body.read("s60", fx.Int32), body.read("s61", fx.Int32)
with fx.region("body", mode="manual", compiler="none") as r:
    r.bind("s60", count)
    r.bind("s61", total)
    fx.rocdl.mir("S_SUB_U32", "s60", "s60", 1)
    fx.rocdl.mir("S_ADD_U32", "s61", "s61", "s60")
    fx.rocdl.mir("S_BRANCH", r.exit("head"))          # back to the test
done = fx.place("done")
total = done.read("s61", fx.Int32)
C[i] = total                                          # compiled code
```

- **Rules**: `fx.place(name)` is a top-level statement (not in a region, under an `if` or in
  a loop), its name used once; `p.read(register, type)` stands directly behind its place, a
  register once per place; `r.exit(name)` is an operand where a label may stand, in the
  region whose `r` made it. A region with an exit is a top-level statement and has no
  `r.read`: its values leave it at its places. A region whose last entry is `S_BRANCH`
  never reaches its end.
- **A read at a place** needs every region that arrives there, by an exit or by its end, to
  leave the register: written on every path to that exit or end, or bound. Only none
  regions arrive at a place with reads; compiled code may fall into a place without reads.
- **Nothing between the regions** when each region binds a value to the register it was read
  from: the example compiles on gfx942 and gfx950 to the written instructions with one
  `edge` record, the wait for the load of `n` in front of "front".
- **Where that wait stands**: in front of the first region that *reads* the bound register.
  If "front" only bound `s60` and did not read it, the wait would stand in front of "test",
  inside the loop, once per trip (listed under `edge` of "test"). Read the register in the
  region in front of the loop, or write the wait there.
- **Refused**: a loop of regions that is entered at two of its regions (`two entries`) or
  leaves for two places (`two exit blocks`), named in a note of the error; a region with
  exits that writes EXEC or the mode register without naming them in `preserves=`; such a
  region under a branch taken per lane; a `compiler="check"` region with exits. Messages:
  `references/messages.md` §10b; the full rules: `docs/experimental/region_modes.md`, "A
  region with exits: places".
- **Written block order**: a kernel with a region that names an exit keeps its blocks in
  the written order, automatically (block placement does not run, the branch folder moves
  no block). Its compiled code is laid out as written too: where it has control flow, a
  branch more can come; on gfx950 a compiled loop loses its alignment. Nothing checks the
  emitted order. Developer switch only: hidden `llc` `-amdgpu-fly-mir-raw-region-m0-order`
  (`=false` = region-v0.4 for this rule and M0 from region to region).

## 14. `fx.rocdl.mir`: one named machine instruction

Use it when an instruction has no op of its own, when its operands must be registers you
own, when the *form* of an arithmetic instruction matters, or in a `compiler="check"`
region; otherwise keep `fx.copy` / `fx.gemm`. Signature, the instruction list and the
patterns: `references/api.md`.

- `fx.rocdl.mir("V_ADD_U32_e64", a, b, type=fx.Int32, out=reg.rocdl.VGPR32[20])`: the LLVM
  name with its form, operands in the instruction's order, constants for immediates. A
  register name (a string) as an operand is an error outside a `compiler="none"` region
  (§13a), and so is `keep=False` in a `compiler="check"` region.
  `side_effects=True` for a load, a store, or whenever the position among memory accesses
  matters.
- **Implicit operands by keyword**: `scc=`, `vcc=`, `m0=`; a flag an instruction writes is
  one more entry of `type=`. The write of M0 is your instruction (`S_MOV_B32` with
  `side_effects=True`), and the load takes `m0=m0`.
- `alias=(scopes, noalias)` on an instruction that reads or writes LDS: one scope per kind
  of LDS traffic that never overlaps, and **every** LDS access of the loop gets one, or it
  waits for every pending load into LDS.

## 15. Architectures

| | gfx942 | gfx950 | gfx1250 |
|---|---|---|---|
| Verified | on the device: in the repository gate one `fx.region` test per level (`assist`, `check`), a manual add and a `mir` compare; the lifted and tuned kernels in acceptance runs recorded outside the repository | compile only | compile only; not validated on hardware |
| `manual` region | yes | yes | yes, except a branch on a per-lane value (`if tid < n:`); one on a wave-uniform value (`if wave == w:`) compiles |
| `compiler="check"` region | yes | yes | compiles; each `s_delay_alu`, `s_clause`, `s_set_vgpr_msb` the compiler adds is a line of the `hazards=` warning or error, with no call to write |
| Lock | yes | yes | compiles and checks; the compiler's `s_delay_alu`, `s_set_vgpr_msb` are `~` lines, its other insertions compared lines |
| `compiler="none"` kernel | yes (two small kernels in `tests/unit/test_region_none_device.py`) | compiles; output not checked | refused when the kernel is compiled |
| `compiler="none"` region inside other code | device tests in `tests/unit/test_region_none_mixed_device.py` (four kernels, one of which writes EXEC, compared with ordinary kernels) | compiles; output not checked | refused when the kernel is compiled |

- gfx950: `FLYDSL_GPU_ARCH=gfx950` and `run_arm.py --compile-only --expect-arch gfx950` (a
  case that builds its inputs on a device still needs one to compile). It needs one wait
  state more than gfx942 in places. Without a gfx950 device the output is not checked: say
  so in the result.
- Details and limits per target: `references/architectures.md`.

## Verified environment

| Thing | Value |
|---|---|
| LLVM | the pin of `thirdparty/llvm-build-info.json` (`e2ce52c885`) with the thirteen `fly-*` extension patches |
| Device runs | gfx942: order, registers, lock, bit-identity, timing, thread trace |
| Compile only | gfx950; gfx1250 (limits in §15) |
| Not run on a build with the feature | the kernel tests (`tests/kernels`) |
| Commands of this file | `example_min.py` in both modes, a lock write and a lock check |

## Keeping this skill current

This file ships with the feature: change it in the same change that changes the feature.

- A renamed or removed API name, option, report column or message text: fix it here and in
  `references/`, and run the command that shows it once.
  `python3 scripts/check_docs_api.py --all` checks that the `fx.*` names and repository
  paths of this file still resolve (`python3 scripts/check_repo.py` runs it on the files a
  change touches).
- A new message, limit or lever: `references/messages.md`, `references/architectures.md`,
  `references/tuning.md`. State kernel, shape and arch with every number, and ratios
  rather than absolute times.
- Keep this file a procedure (a rule with its reason, a command that runs); detail and
  per-kernel tables go to `references/`.
