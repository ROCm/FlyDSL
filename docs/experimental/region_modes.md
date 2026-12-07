---
orphan: true
---

<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 FlyDSL Project Contributors -->

# Region modes (experimental)

A kernel, or a span of it, can say how much of the emitted code the author decides. The compiler checks
after code generation that it kept what was declared, and a compile that did not is an error that names the
instruction. The feature is a proof of concept on gfx942 (device) and gfx950 (compile only); it needs the
LLVM extensions `fly-region-*.patch`, `fly-regplan.patch`, `fly-machine-op.patch`, `fly-mir-fixes.patch`,
`fly-mir-raw.patch`, `fly-mir-raw-region.patch` and `fly-mir-raw-region-exits.patch`, and it may change or be
removed without a deprecation period.

| Piece | Where |
| --- | --- |
| `fx.region(name, *, mode=..., compiler=..., hazards=..., preserves=..., lock=False, hoist=False)` | `python/flydsl/expr/region.py` |
| compile hint `region_mode`; `FLYDSL_REGION_MODE` | the same module |
| the region report, `flydsl.RegionError`, `flydsl.RegionWarning`, the region lock | `python/flydsl/compiler/region_report.py` |
| `tools/region_report.py` | prints reports, compares them with a lock file |
| `tools/region_compare.py` | compiles a kernel as written and with its manual regions switched to `"auto"`, and counts the instructions of each region of both builds side by side, by class; `--outside ORIG.lst NEW.lst --orig-slice A:B (--new-slice C:D \| --report R.json --region NAME) [--waits]`: compares the code outside one region of two whole-function listings |
| `.claude/skills/region-modes/scripts/run_arm.py` | `--json`: compile only, one JSON result on stdout and in `<out>/compile.json`; `failed` is "compile", "lock", "warning" or "arch"; `--fail-on-warning` makes a RegionWarning fail it |
| `.claude/skills/region-modes/scripts/hotloop.py` | `--json` holds `waits_nops`: `nops_by_next`, `waits_by_counter`, `per_loop`, `per_region` (with `--report`); counts by neighbour, not causes |
| `tools/asm2region.py` | writes the source of a `compiler="check"` region from a fragment of disassembly |
| register placement, groups, caps | [`register_allocation.md`](register_allocation.md) |
| `fx.rocdl.mir`: one named machine instruction | `python/flydsl/expr/rocdl/mir.py` |
| `r.label`, `r.bind`, `r.read` of a `compiler="none"` region (`with fx.region(...) as r`) | `python/flydsl/expr/region.py` |
| `fx.place`, `place.read`, `r.exit`: a `compiler="none"` region with exits (experimental; the form `tools/asm2raw.py --split` writes) | the same module |
| compile hints `launch_ids`, `descriptor_vgprs`, `descriptor_agprs`, `descriptor_sgprs` of a `compiler="none"` kernel | `python/flydsl/compiler/backends/rocm.py` |
| `tools/asm2raw.py` | lifts every kernel of a code object one to one into a `compiler="none"` kernel; `--split` cuts one at its loops into `compiler="none"` regions, with exits where a branch crosses a cut, `--lift` writes a loop among them as a `compiler="check"` region |
| what each version changed | [`region_modes_changelog.md`](region_modes_changelog.md) |

`region_report.py`, `region_compare.py` and `asm2region.py` exit 0 when all is well, 1 on a finding, a difference or an input they cannot read (one line, no traceback), and 2 only on a usage error, which includes an option that does nothing with the others given.

Pages beside this reference:

- [`region_modes_one_to_one.md`](region_modes_one_to_one.md): lift assembly one to one into a `compiler="check"` region
  with `tools/asm2region.py`.
- [`region_modes_lift_in_place.md`](region_modes_lift_in_place.md): lift a stretch of a kernel's own listing in place,
  edit it and lock it.
- [`region_modes_limits.md`](region_modes_limits.md): the known limits, by what you are doing.
- [`region_modes_features.md`](region_modes_features.md): which FlyDSL feature works, warns or is refused at each level.
- [`region_modes_install.md`](region_modes_install.md): install from a wheel built at a tag, and check it.

## Modes

| Mode | Of | What the author decides | What is checked |
| --- | --- | --- | --- |
| `"auto"` | kernel, region | nothing; the region is only named in the report | nothing. The two ends of the region are scheduling boundaries, so the code differs from the same kernel without it |
| `"manual"` | kernel, region | the order of the instructions | every instruction-level op is emitted once, in the block it was written in, in the written order |

An instruction-level op is what the author wrote as one instruction: a memory access (`fx.copy` of one atom, a
load or store of a pointer or tensor), an MMA (`fx.gemm` of one atom), a wait or nop, an `fx.rocdl.mir` op.
Arithmetic is not (see below). A `fx.copy` or `fx.gemm` over several atoms is several instructions in the
order the compiler expands it, which a manual region does not place: the region report has a line for it
(below). Write one per atom, on slices of one atom (`src[None, i]`).

Everything but the name is given by keyword. Leave `mode=`, `compiler=` and `hazards=` out for their
defaults: `None` is refused there.

A region written `mode="manual"` says with `compiler=` what the compiler still does in it. `compiler=` is
written in the source, together with a written `mode="manual"`, and nowhere else. Not written it is
`"assist"`, wherever the region is: a region does not take the level of the region around it, and a kernel
has no default level. Manual-mode code outside regions is `"assist"` code. Written, also `"assist"` needs the
written `mode="manual"`.

| Level | What the author decides | What is checked | A wait or nop the compiler needs |
| --- | --- | --- | --- |
| `"assist"` (not written) | the order of the instructions | as `"manual"` above | added, and listed in the report |
| `"check"` | the order, the registers and the encodings: nothing is added, removed or changed, only checked | on top of `"assist"`: every register an instruction of the region defines is placed; every instruction is an instruction-level op; `fx.rocdl.mir` ops are emitted as written | what `hazards=` says (below) |
| `"none"` | instruction by instruction on registers, with labels and branches: the whole kernel, or a region inside a kernel with other code that takes values in and gives values out through registers; the compiler changes nothing and adds nothing inside, and it reports what it would have added (below) | that LLVM can encode every instruction as written, and that what the code reads is loaded at launch (the whole kernel) or bound or written in the region (a region inside other code) | not added: listed in the report as a finding |

`hazards=` of a `compiler="check"` region says what a wait or nop the compiler needs, and the region does not
hold, becomes. It is written only together with `mode="manual", compiler="check"`; left out there it is
`"warn"` on gfx942 and gfx950 and `"fix"` on any other target: there the wait or nop is often one that no call
writes, so a warning would name something the author cannot do. Written on any other region it is an error (an `"assist"` region always gets what it needs, and in `"auto"` code the
compiler decides everything). No switch sets it.

| `hazards=` | A wait or nop the compiler needs and the region does not hold |
| --- | --- |
| `"warn"` (not written, on gfx942 and gfx950) | a `flydsl.RegionWarning` that names the instruction it is for and the call to write; the compile passes. On gfx942 and gfx950 the compiler does not add it: the binary is the region as written, without the wait or nop, and on the device it can read a value before it has arrived. On any other target the compiler adds it, and the warning names what it added |
| `"error"` | a `flydsl.RegionError` with the same lines; no binary. On gfx942 and gfx950 nothing is added; on any other target the error names what the compiler added |
| `"fix"` (not written, on any other target) | the compiler adds it, and the report lists it as the compiler's; no warning |

Writing the call that the warning names makes the wait the author's. `hazards=` covers waits and nops only:
any other instruction the compiler inserts inside a `compiler="check"` region (a mode change with `s_setreg`, for
example) is an `exact:` error, whatever `hazards=` says. Under `"fix"` the compiler may merge or tighten written
waits: the report lists each such place under `rewritten` (`pos`, `written`, `emitted`), and the text report
has a line for it. Two waits written next to each other with `fx.rocdl.mir` are then a compile error ("kept as
written but is not in the emitted code"). Under `"warn"` and `"error"` on gfx942 and gfx950 written waits are
emitted as written, and one that is too weak for the instruction behind it is a finding that names the written
line and the one wait to write in its place. A count written at the maximum of its field (`vmcnt(63)`,
`lgkmcnt(15)`, `expcnt(7)` on gfx942 and gfx950) waits for nothing, and the compiler does not count it as a wait.
With every finding written back, the code can still differ from the `"fix"` build where `"fix"` merges two
waits the author wrote as two lines (the same waits, one instruction less): `rewritten` of the `"fix"` report
lists those places. Writing the findings back can take one more compile round: where two written waits are
replaced by one, the instruction behind them can then need a hazard nop, which the next compile reports. A
written wait that is too weak in front of the first instruction of the region shows as the entry line (the
compiler adds the stronger wait in front of the region), not as such a finding.
A region that spans several blocks gets what the first instruction of a later part needs between the parts (a
warning, `added between the parts of the region`), so its emitted code is not only what is written.

The kernel's default mode is the compile hint `region_mode` (`"auto"` unless set). `fx.region` overrides it
for the code in the block. Without editing the kernel, the compile hint `region_mode` and the environment
variable `FLYDSL_REGION_MODE` override both, in one grammar: `"manual"` sets the kernel default,
`"*=auto,mma=manual"` the default and single regions by name. The environment wins over the hint, the hint
over the source. The mode of a region is the first that applies of:

1. its name in a switch (`FLYDSL_REGION_MODE=qk=manual`);
2. `*=auto` (or the bare `"auto"`): every region is `"auto"`, also one written `mode="manual"`, so one switch
   gives the compiler's build of a migrated kernel;
3. the mode written on the region;
4. the kernel default, `*=manual` (or the bare `"manual"`) among them, for a region written without `mode=`.

A `compiler="none"` region is machine instructions: `*` leaves it as it is, and a switch that names it is an
error. The switches set the mode only, `"auto"` or `"manual"`; any other value is an error. A
switch that names no region is an error in the hint and a `flydsl.RegionWarning` in
`FLYDSL_REGION_MODE`. A `compiler="check"` region that a switch sets to `"auto"` is an auto region for that
compile: the checks of its level are off and its instructions are not kept as written (order and encodings are
the compiler's); placements and the register plan still apply. The compile says so in one line that ends `fix:
run the checks of the region on a build without FLYDSL_REGION_MODE.`: on stderr for the variable, not a warning,
so a build that makes warnings errors still runs the experiment, and a `flydsl.RegionWarning` for the hint. Set
to `"manual"` it stays a `compiler="check"` region.
A locked region that a switch sets to `"auto"` is not compared with its lock: the switch is an experiment, and the
lock holds the region as written. `FLYDSL_REGION_MODE` says so in one line on stderr per such region, not a
warning, so a build that makes warnings errors still runs the experiment: `region "qk": lock not compared:
FLYDSL_REGION_MODE ("*=auto") makes the region auto. fix: compare the lock on a build without
FLYDSL_REGION_MODE.` The `region_mode` hint, written in the code, gives a `flydsl.RegionWarning` that ends `fix:
compare the lock on a build without the region_mode hint.` `FLYDSL_REGION_LOCK=update` under such a switch is a
`RegionError` and leaves the lock file as it is.

Kernels written for earlier builds change their spelling (each old spelling is an error that gives the line to
write): `mode="exact"` is `mode="manual", compiler="check"`; on such a region `padding="report"` is
`hazards="fix"` and `padding="error"` is `hazards="error"`; the hint `region_modes={"mma": "manual"}` is
`region_mode="mma=manual"`; `fx.rocdl.mi` is `fx.rocdl.mir`. <!-- api-check: ignore -->

## Regions

```python
for k in range(0, n, 2):
    with fx.region("hot", mode="manual"):
        fx.copy(...)                               # emitted in the order written here
        if wave == w:                              # a branch on a device value
            fx.copy(...)
        with fx.region("mma", mode="manual", compiler="check"):   # the inner region overrides the outer one
            ...
```

- An `"auto"` or `"manual"` region may hold branches (`if`, `if` / `else`), loops and other regions. A
  `compiler="check"` region is straight-line code and holds none of them, and no inline asm; it may itself be
  inside a `"manual"` region. An `"auto"` region inside manual-mode code, a kernel or a region, is rejected at
  trace time.
- Such a region is checked, reported and locked as its **parts**: one per basic block, named by its place in
  the structure of the source and not by a compiler block number.

  | Name | Part |
  | --- | --- |
  | `0`, `1`, ... | the blocks of a sequence, in order |
  | `<n>.then.<m>`, `<n>.else.<m>` | the arms of the branch that ends part `<n>` |
  | `<n>.loop.<m>` | the blocks of a loop that is element `<n>` of a sequence; for a loop with its test at the top `<n>.loop.0` is the test and `<n>.loop.1` the body |
  | `<name>+<k>` | the k-th stretch of a block after a region nested in it |

- Inside a part the instruction-level ops are emitted in the written order (arithmetic: "What the compiler still
  does in manual-mode code"). Between parts the compiler lays out the blocks and writes the branch and
  lane-mask instructions; those are in no listing. Every part is emitted once.
- A loop is emitted in the shape it is written. `for i in range(...)` has its test at the top and keeps
  it there: one compare, and one branch back per iteration more than the rotated loop the compiler makes
  outside a region. `fx.range(unroll=...)` and `unroll_full=True` have no effect in manual code, and a
  `RegionWarning` says so. In an `"auto"` region, and on a loop whose body is a region, they have no effect
  either, and nothing warns.
- The control flow has to be made of `if` / `else` and loops with one exit. Anything else is the violation
  `shape`, which names the block.
- A scheduling hint (`fx.rocdl.sched_group_barrier`, `sched_barrier` with a mask, `sched_mfma` and the like) in
  manual-mode code is a `ValueError` while tracing. A helper shared with `"auto"` code that emits hints is called
  inside `with fx.region.drop_hints_in_manual():` (experimental; also `from flydsl.expr.region import
  drop_hints_in_manual`): in the block a hint traced in manual-mode
  code is dropped, one traced in `"auto"` code is emitted as without the block, and `sched_barrier(0)` is emitted
  either way; in manual-mode code it has no effect, and a migration off hints drops it as well. Put the block around the call of the helper only: a hint written elsewhere in the region is still
  refused.

  ```python
  with fx.region("hot", mode="manual"):
      with fx.region.drop_hints_in_manual():
          shared_load_step(...)                  # its sched_group_barrier calls are dropped here
  ```

## What the compiler still does in manual-mode code

- **The schedulers do not move arithmetic, but its content is the compiler's.** In manual-mode code an
  index or address computation, a compare, a select is not moved by the schedulers. Its place relative to the instruction-level ops is not checked: the IR
  vectorizer can merge the arithmetic of two independent steps into packed instructions (`v_pk_mul_f32`,
  `v_pk_add_f32`) and emit them at the later step, behind an instruction-level op written between the two.
  Seen on gfx942: MFMA, softmax step 0, MFMA, step 1 is emitted as MFMA, MFMA, steps 0 and 1; the report
  still says `ok` in its `order` column, which is the order of the instruction-level ops. A dependent chain
  came out as written, also on gfx942. What the compiler may still do to it: fold it, merge two identical ones, rewrite it into other
  instructions, and move a rewritten part out of the region (an address that depends on the loop counter is
  split into a part computed before the loop and an increment in it; cheap arithmetic of a branch arm may
  be computed before the branch). This also holds for the address arithmetic inside a single-atom
  `fx.copy`: it is emitted at the copy, in the region. Arithmetic that ends up outside the part it was
  written in is counted per region (`relocated` in the summary row and in the report) and listed; it
  is never an error. Only a `compiler="check"` region, written with `fx.rocdl.mir`, fixes every instruction.
- **What the compiler does not do in manual-mode code**, and the author does:

  | The compiler does not | Write instead |
  | --- | --- |
  | hoists loop-invariant arithmetic out of a loop that holds manual-mode code (the outer loops too) | compute it before the loop, or write `hoist=True` on the region (below) |
  | keeps a constant in a register across the loop: it is materialised in front of each use | a placed named move before the loop, `fx.rocdl.mir("S_MOV_B32", bits, type=fx.Int32, out=reg.rocdl.SGPR32[n])`, or `hoist=True` on the region |
  | merges arithmetic that two branch arms share | compute it once before the branch |
  | fuses neighbouring LDS reads or writes into a wide one (`ds_read2_b64`), or neighbouring stores | name the wide instruction with `fx.rocdl.mir`, or write the wide access |
  | reorders arithmetic and loads for the wait counters | write the loads first, and producers apart from their readers |
- **`hoist=True`** on a `mode="manual"` region of level `assist` lets the compiler move the region's
  loop-invariant arithmetic out of its loop: `with fx.region("pa", mode="manual", hoist=True):`. Memory
  accesses, MMAs and the other instruction-level ops stay where they are written, and so do a `reg.anchor`,
  the instruction that makes a placed value, and the instruction that makes an anchored value that nothing but
  the anchor reads; what that instruction reads can leave. An anchor written in the loop thus keeps its
  producer in every iteration (example 09: 13 instructions in the loop body against 12 with the anchor in
  front of the loop): anchor such a value in front of the loop. An anchored value with a second reader is
  copied into the anchor's register in the loop, and its producer can leave. What left the loop is listed in
  the report (`hoisted`, below); it is never
  an error. A nested region does not inherit it: write it on each region. `hoist=True` on an `"auto"` region
  (the compiler hoists there anyway), on a `compiler="check"` or a `compiler="none"` region (emitted as written)
  is an error at the `with` line. A switch that makes the region `"auto"` makes it auto code. The listing changes
  with it when something leaves the loop, so a locked region then fails its lock once (`removed` and
  `operands changed`): rewrite it with `FLYDSL_REGION_LOCK=update`. Such an error begins with `hoist=True took N
  instructions of the region out of its loop (the hoisted column of the report); if the lock was written without
  hoist=True, they are among the changes below`; a lock written with `hoist=True` matches that compile. There is no
  kernel-level spelling: put the loop into a region.
- **What `hoist=True` moves, and what it costs.** What may leave the loop is the region's loop-invariant
  arithmetic and the constants instruction selection made for it. What stays: a memory access, an MMA, a wait, nop or barrier, an
  `fx.rocdl.mir` op, a call, the region's markers, a placement and the instruction that defines a placed
  register; what that instruction reads can leave. A value that left the loop holds its register across the
  whole loop: read the occupancy line of the report with and without `hoist=True`. To make a block in front of
  the loop the compiler may split an edge, so `now in bb.N` can name a block the code without `hoist=True` does
  not have. The move is made after instruction selection; the IR passes still hoist nothing out of such a loop.
  FlyDSL asks for it through the hidden LLVM option `-amdgpu-fly-manual-hoist=1`, which it sets for a
  kernel with a `hoist=True` region. An LLVM without `fly-region-manual-hoist.patch` refuses that compile with
  a `RuntimeError` that names the switch. For a developer, `=0` (the default) moves nothing, and the code and
  the report are those of an LLVM without the patch; `=2` treats all manual-mode code that is not a
  `compiler="check"` or `compiler="none"` region as asking, for lit tests and A/B measurement. FlyDSL has no option for `=2`.
- **What is written is emitted.** A memory access, a wait, nop or barrier, an MMA or an `fx.rocdl.mir` op of
  manual-mode code that the compiler merges with an identical one, deletes because its value is unused, or
  fuses with a neighbour into a wider access is the violation `removed`. A memory access or target intrinsic
  that is in another block than it was written in is the violation `moved`. Both name the instruction and
  the part. A pointer load or store that the front end merges or deletes before the code generator sees it
  (two identical accesses, two stores in the arms of an `if` / `else`, a load whose value nothing reads) is
  counted instead of named: `removed: 'load.as1': 2 written in region "body", 1 reached code generation`.
  A read that instruction selection builds again at the instruction that uses its value, and emits there
  behind an op written after it, is `moved: 'load.as3' was written in front of '...' and is selected behind
  it`, for example the first LDS read of a loop body whose register fragment is carried around the
  loop. Other target intrinsics (a thread index, a register placement, a math function) are arithmetic
  to the first check: two identical ones may become one. Not detected: such an intrinsic that a pass moves
  to another block while losing track of where it was written.
  An instruction-level op that instruction selection puts in front of one written before it is `moved:
  '<op>' (<file>:<line>) was written behind '<op2>' and is selected in front of it (<OPC> in front of
  <OPC2>)`, which for two loads goes on `: instruction selection put loads on one base together. In
  manual-mode code an access is emitted where it is written`.
  Instruction selection puts loads on one base whose offsets are close beside each other, but not a load
  written in manual-mode code: such a load is emitted where it is written, and the `moved` text above is a
  defect of the compiler. The loads of the kernel's arguments are the compiler's and stand where it places
  them, also in a kernel that is `"manual"` as a whole.
- **Waits and nops are added.** LLVM adds the `s_waitcnt` and `s_nop` the final order needs. The report lists
  them apart from the instructions, with `origin: "compiler"`; one the author wrote has `origin: "author"`.
  A wait the author writes stays as written, and LLVM adds what is still needed after it; a strict one, such as
  `vmcnt(0)` in front of the readers of two staggered loads, replaces the per-consumer waits LLVM would have added
  (`vmcnt(2)`, then `vmcnt(0)`) and serializes the loads. Write a wait with `fx.rocdl.wait(...)`
  (`load=`, `lds=` on every target, or a counter of the target by its name; on gfx942 and gfx950 one call is one
  `s_waitcnt`, as `fx.rocdl.s_waitcnt(...)` writes it) and a nop with `fx.rocdl.s_nop(...)`: the checker tells the author's from the compiler's by the op it came
  from; a wait written as `fx.rocdl.mir("S_WAITCNT", ...)` counts as the author's too, but under
  `hazards="fix"` two such waits next to each other are a compile error. In `"auto"` and
  `"assist"` code the compiler's stay and are reported. In a `compiler="check"` region `hazards=` decides
  (above): each one is a line that names the instruction it was added for and, for an `s_waitcnt` or `s_nop`
  on a gfx9 target, the call to write (`write fx.rocdl.wait(vmcnt=0) to own it`); a need that was not
  added reads `the compiler needs '...' for pos 1 (k 3): ..., not added; write ... to own it`, and a need
  behind the last instruction reads `behind the last instruction of the region`. The warning ends with
  `The code was built without them: on the device it can read a value before it has arrived.` A wait
  written directly in front of an instruction that needs a stronger one is one line, `the compiler needs
  's_waitcnt vmcnt(62)' for pos 4 (k 4): ... where 's_waitcnt vmcnt(63) expcnt(7) lgkmcnt(15)' is written,
  not changed; write fx.rocdl.wait(vmcnt=62) in its place to own it` (two written next to each other:
  `where '...' and '...' are written, not changed; write ... in their place to own it`): replace the written
  line or lines by that call instead of adding it, and the code is that of `hazards="fix"` there. What the
  compiler needs for the first instruction of the region because of the code before the region (a load still
  in flight, a hazard with the instruction in front), which the region's author did not order, it adds under
  every value of `hazards=` in front of the region, outside it (`the compiler added '...' in front of the
  region, for the code before the region` on gfx942 and gfx950 under `"warn"` and `"error"`; on any other
  target `the compiler added '...' for pos 0 (k ...): ... (in front of the first instruction of the region,
  for the code before the region)`): it is a warning, also under `hazards="error"`, and the report has
  it as `entry_added_lines` and, from the compiler, as `entry_added`. Writing the wait as the first instruction of
  the region makes it the author's, and nothing is added. Where the block of the region branches back to itself
  (a loop of one block, `loop_block` in the report) and the region begins the block, nothing is added on gfx942
  and gfx950 under `"warn"` and `"error"`: what its
  first instruction needs is a need like any other, and its line says `(pending from the end of the same
  block, on every iteration)`; under `"fix"` and on any other target the compiler adds it. Where other code of
  that block stands in front of the region, the compiler adds
  the wait in front of the region (`... in front of the region (in a block that branches back to itself: paid
  on every iteration)`), and that follows `hazards=`: an error under `"error"`. On any other target both lines
  end `(in front of the first instruction of the region, in a block that branches back to itself: paid on
  every iteration)`. A loop whose body is several
  blocks is not recognised this way: there a wait in front of the region is a warning.
- **Registers** nobody placed are the allocator's choice and change when anything else in the kernel
  changes. The report lists them per part.

## The report

Every kernel that has manual-mode code, a region or a register group gets a report. It is on the compiled
function (`compiled.region_reports()`; `compiled.region_report_text(listing=False, plan=False)` prints it as
`tools/region_report.py` does), and a compile keeps it as JSON when `FLYDSL_REGION_REPORT` names a
directory. A call that a cache answers keeps it when the stored report is checked ("The lock"): a file deleted
between two calls of one process is written again only with such a check.

```
python3 tools/region_report.py /tmp/regions                 # every report in the directory
python3 tools/region_report.py report.json --listing --plan --lock my_kernel.py.regions.lock
```

What the manual build of a region has more or fewer of than the compiler's own build of the same region is
printed by `tools/region_compare.py`:

```bash
python3 tools/region_compare.py -- python3 my_kernel_test.py   # compiles twice: as written, then <region>=auto
python3 tools/region_compare.py /tmp/manual /tmp/auto          # two kept FLYDSL_REGION_REPORT directories
```

The command is yours: it compiles the kernel and exits. The tool runs it once as written and once with
`FLYDSL_REGION_MODE` set to `<region>=auto` for every region the first run reported as manual (`--switch SPEC`
gives another switch), each with a JIT cache of its own and without `FLYDSL_REGION_LOCK=update`. The command
runs twice with the same arguments, so it must be one that can be repeated: a command that makes an output
directory which has to be new (a fixed `--out`) fails in its second run, and the tool ends with `fix: the command
ran a second time with the same arguments and the regions switched to auto: give a command that can be repeated
(no output path that its first run made); if it repeats by itself, the kernel does not compile with these regions as
auto and the lines of its output say why`; a first run that fails ends with `fix: run the command by itself
until it compiles the kernel and exits with 0`. When the output shows that the skill's `run_arm.py` found its
`--out` directory there already, either line ends with `fix: leave --out out of the run_arm.py command: each run
then makes a new directory, so the command can be repeated`: without `--out`, `run_arm.py` makes a new directory
per run, so `region_compare.py -- python3 <skill>/scripts/run_arm.py --case file:<case> --compile-only` compares a
case in one command. A failed run is printed as that line, the last 25 lines of its output, then the line again. For each manual
region it prints one table: instructions, matrix multiplies, wide reads (12 or 16 bytes, or two accesses in one,
`ds_read2*`), other reads, writes, paired math (`v_pk_*`), single multiplies and FMAs, constants set up, register
copies, address arithmetic, other, the waits the compiler added and the ones written, nops (lines and cycles), the
VGPR and AGPR footprint; the last column is manual minus auto. Under it, one line of the mnemonics that differ and
one of what the manual build moved out of the region or removed. A region with `compiler="none"` has no table.
The counts are of what each report lists for the region: arithmetic one build emitted outside the region is not
counted, and code between the regions is not compared. Measured on a flash-attention kernel migrated to manual
regions (gfx942, compile level): the tables gave +21 (two subtiles) and +17 (one subtile) instructions without
waits and nops, and 4 and 2 `ds_read2_b64` split into two `ds_read_b64`, the numbers of a count by hand.

One row per part: mode, status, instructions, waits and nops as `written+added` (added is 0 in a part the
compiler adds nothing to), the compiler's copies
between unplanned registers, the register footprint, how many arithmetic instructions written there were
emitted elsewhere, and the result of the order check. Under it, per part: the order findings; the
instructions folded away, as a count per kind; the arithmetic that moved, one line each (a line whose
instruction was selected from a `getelementptr` begins `address:`, and the head of the list ends
`; 3 of the 11 form an address:`); the registers nobody planned;
what the compiler added against the lock; the register plan. The kernel's placements are summed up in one
line, and the ones that were not met are printed; `--plan` prints all, `--listing` the instructions.
When a row has an order result, the line `order: of the instruction-level ops only; arithmetic between them is
not checked and can be merged or emitted behind an op written after it` stands under the table.

In a kernel with a `hoist=True` region, the `order` of a part can hold the key `hoisted`, and the summary has
the column `hoisted` (`-` for a part without the key); any other report has neither. Each item is an instruction that
left the loop: `asm`, `k`, `ir`, `src` and `by`, where it went (`"now in bb.3"`); `pos` is -1. It can be a
constant that instruction selection made for the arithmetic. The text report lists them under the part,
`hoisted  s_mov_b32 s12, 0x4000 (k 7) now in bb.3`, with the source line in front of `now` when the compile
has one. They are never a violation. Where a hoisted instruction
lands in manual-mode code (the block in front of the loop is in a `manual` kernel or region), that part lists it
under `created` with `by` `"hoisted"` (`[by hoisted]` in the text), also never a violation. The count of `hoisted` is a
lower bound. A constant the compiler made that no statement wrote (in the loop it was a `created ...
[by compiler]` line) is in no list when it leaves. One that is merged with an identical instruction in front of
the loop, or folded into its reader or deleted there later, is a `removed` item with `by` `"hoisted"`: the text report gives such items a line of
their own, `  region "<name>": N instructions taken out of the loop by hoist=True, then merged with an identical
one or deleted there: ...`, and the column `hoisted` counts them with the `hoisted` items. Arithmetic in the loop that constants which
left made identical and the compiler then merged is in the line `  region "<name>": N instructions folded or
merged away: ...`. Both lines stand in the block `allowed, no action:` behind the regions, by region name (with
`--listing` each instruction under its line); neither is the violation `removed` of an instruction-level op, and
the status stays `ok`. A `fx.rocdl.mir` written in a manual region that is in no emitted instruction is said apart,
in front of that block. With `side_effects=True`, deleted as dead code: `<region>: removed: the fx.rocdl.mir at <where> (<ir>) is in no emitted instruction: nothing that is kept read its result, so it was deleted as dead code, with what only it read. fix: use its result in code that is kept, such as a store`. Without it, deleted or merged
with an identical one before LLVM got it: `<region>: removed: the fx.rocdl.mir("<opcode>") at <file>:<line> is in no emitted instruction: nothing read its result, so the compiler deleted it before code generation, or it was identical to one written before it and became that one. fix: use its result in code that is kept, such as a store; write two identical ones once and use the value twice` (`at <file>:<line>` where the trace has one). A `RegionWarning` repeats these lines (a `RegionError` in a `compiler="check"` region); an auto region gets none, and the status is unchanged.

Then one line for each `fx.copy` or `fx.gemm` of a manual region that the compiler expands into more atom calls than were written at its line: `<region>: the fx.copy at <file>:<line> is <n> atom calls, emitted in the order the expansion takes, which the region does not place. fix: write one fx.copy per atom, on slices that hold the values of one atom (`src[None, i]`, `dst[None, i]`), and place each one` (`<k> fx.copy at ... are` where one line holds k of them; for `fx.gemm` the cure names rank-1 slices of the fragments (`d[None, m, n]`, `a[None, m, k]`, `b[None, n, k]`, `c[None, m, n]`)). JSON `regions[].atom_calls = [{"op": "fx.copy", "src": "k.py:41", "ops": 1, "calls": 8}]` on the region's first part: `ops` ops written at that line, `calls` atom calls the compiler made of them. A `RegionWarning` repeats these lines (a `RegionError` in a `compiler="check"` region), a cache hit too; an auto region gets none, and the status is unchanged.

Two lines under a part, each only where it has something to count: `<region>: m0: <n> written by write_m0(), <k>
copied again by the compiler` (JSON `regions[].m0 = {"written": n, "recopied": k}`, both counts of the emitted
code), and `<region>: hints dropped in manual code: <sum> (<op> <n>, ...)`, the scheduling hints a helper issued
inside `fx.region.drop_hints_in_manual()` in that region (JSON `regions[].dropped_hints`, on the region's first
part only). A cache hit gives the counts of its own trace; hints dropped outside every `fx.region` are counted
nowhere.

For a part the compiler adds nothing to (gfx942 and gfx950, `hazards="warn"` or `"error"`) the text report has
one line under the table, `region "mma" (<file>:<line>): needs, not added: s_waitcnt lgkmcnt(0), s_nop 15, s_nop 2`, and the
JSON has `"compiler_adds": false` and `"findings"`: one record per need with `pass`, `kind` (`wait` or `nop`),
`pos` (the index in `listing` of the instruction it would stand in front of; the instruction count means
behind the last one), `asm` and `would_add` (and `hazard`, `nops` for a nop). `"entry_added"` holds records
with `pass`, `kind` and `asm`; the kernel level has `"finding_count"`; the front end adds `needed`
(`{"waits": n, "nops": n}`) beside `added`. A part without these keys is read from `added_lines`: there the
compiler added what it needed.

A finding about waits written directly in front of the instruction at `pos` that are too weak for it has two
more keys: `written`, those waits in order, and `merged`, the one wait to write in their place. Replace the
written lines by `merged`; then the code is that of `hazards="fix"` at that place, where `would_add` beside
them would be one instruction more. The text report lists such a need as `s_waitcnt vmcnt(62) in place of
s_waitcnt vmcnt(63) expcnt(7) lgkmcnt(15)` (two written waits are joined by ` + `), and `needed` counts it as
one wait. A part the compiler adds to (`hazards="fix"`) has `"rewritten"` when the compiler merged or tightened
written waits: one record per place with `pos` (the index in `listing` of the instruction the emitted wait
stands in front of), `written` and `emitted`, and a line for each in the text report, `region "mma" (<file>:<line>): waits you
wrote, changed by the compiler: s_waitcnt vmcnt(56) + s_waitcnt lgkmcnt(0) -> s_waitcnt vmcnt(56) lgkmcnt(0)`.
It is no warning and no error.

The second line of the report is the occupancy of the whole kernel: `registers 150 VGPRs, 0 AGPRs, 20
SGPRs, LDS 16384 bytes (static LDS only): 3 waves per SIMD (registers allow 3, LDS allows 4; waves_per_eu not set)`. The number of waves a SIMD
holds follows from the highest register the kernel uses, anywhere in it (on gfx942: 512 registers per SIMD,
in steps of 8 per wave, AGPRs counted with the VGPRs) and from its LDS. One register past a threshold costs
a whole wave on every SIMD, which no line of a region shows; `occupancy` in the JSON has the same numbers,
and a region lock records them (below). The LDS in that line is the static LDS of the kernel only.

A script asks the JSON whether anything is to be done: `"action_needed"` at the top level is `true` when a
region or the kernel's register plan asks for an action, and every entry of `"regions"` has `"action"`: `"none"`;
`"switch"` (a wait or nop the compiler added in a `compiler="check"` region: write it, or write
`hazards="fix"`); `"edit"` (a violation, a wait or nop the code was built without, a placement nothing verified
in a kernel with a `compiler="check"` region).

Under the table each `compiler="check"` region has a line with the `hazards=` it was compiled with, `region
"clamp": hazards="error"`, and its entry the key `"hazards"`: the value written, or where `hazards=` is left out
the default of the target, `"warn"` on gfx942 and gfx950 and `"fix"` on any other.

A region in the text of the report and of its messages is named `region "<name>" (<file>:<line>)`: the file name and
the line of its `with` statement (`(<file>:<line>)` in the quotes of this page stands for it). A region whose line is
unknown is named by its name alone. The line is no part of a lock: an edit above the region keeps the lock.

A `compiler="check"` region is `"mode": "manual", "compiler": "check"` in the JSON, `check` in the level column
of the table and in the region headings of messages (`region "sum" (<file>:<line>) (check, bb.0):`). LLVM's own findings
inside a message keep their names `exact:` and `unassigned:`: a finding that starts with `exact:` is about a
`compiler="check"` region. The finding on an op that is not an instruction-level op is printed with the name of the
level, `check: 'v_add_u32_e32 v0, v2, v0' (add) is not an instruction-level op: a compiler="check" region holds
only ops that are one instruction. fix: compute the value in front of the region and read it there, or keep its
parts in registers of their own (`reg.rocdl.SGPR32[n]`, `reg.rocdl.VGPR32[n]`) and read the parts in the region,
not a value built of them.`

## `compiler="check"` regions and `fx.rocdl.mir`

`fx.rocdl.mir(opcode, *operands, type=..., out=...)` emits one named machine instruction; `out=` places its
result. In a `compiler="check"` region such ops are kept as written: not shrunk, folded, commuted or merged;
`keep=False` on one there is an error.

- `keep=True` on `fx.rocdl.mir` outside a region keeps the encoding, not the order: a compare and the select
  that uses it can come out in another order. The order is kept by a `"manual"` region.
- A `compiler="check"` region holds no inline asm (`llvm.inline_asm`, also the one `fx.rocdl.cvt_off_f32_i4` and
  `fx.rocdl.cvt_pk_bf16_f32` emit): the compiler does not look into its text. Under every `hazards=` it is a
  `ValueError` at the end of the `with` block, which names the inline asm by its text (the first 60 characters):
  `region "body" is compiler="check" and holds no inline asm: the compiler does not look into its text, so its
  instructions, registers and waits would not be checked ("s_nop 0"). Write each instruction as
  fx.rocdl.mir(..., out=...), or write the inline asm in front of or behind the region`. Under a switch that
  makes the region `"auto"` for one compile it compiles, with the `flydsl.RegionWarning` that the checks of its
  level are off.
- When inline asm becomes `fx.rocdl.mir` in `"assist"` code or in a check region under `hazards="fix"`, remove
  the hazard nops that were written by hand: the compiler now sees the instructions and adds its own, on top of
  the written ones. In a `compiler="check"` region under `"warn"` or `"error"` on gfx942 and gfx950 the compiler
  adds none: keep the written nops, or write the ones the warning names. In a `compiler="none"` region nothing
  is added and nothing is a warning or an error: the author writes every wait and nop.
- `fx.rocdl.s_barrier()` is deleted by LLVM when the work-group has one wave, except in manual-mode code, where
  it is emitted; `fx.rocdl.mir("S_BARRIER")` is emitted.
- An instruction that reads SCC, VCC or M0 takes the value by keyword (`scc=`, `vcc=`, `m0=`; see
  [`machine_instructions.md`](machine_instructions.md)). The write of M0 for a load into LDS is then an
  instruction of the author's, where the author puts it: `m0 = fx.rocdl.mir("S_MOV_B32", destination,
  type=fx.Int32, side_effects=True)`, then the load with `m0=m0`. The compiler wants one wait state between
  the two, on gfx942 and on gfx950; put an instruction of your own there, or it adds an `s_nop`, which the
  report counts (in a `compiler="check"` region under `"warn"` or `"error"` it is a finding, and the `s_nop`
  is not added).
- `fx.rocdl.write_m0` is accepted in manual code: in a `mode="manual"` region, and in a kernel with the compile
  hint `region_mode="manual"` outside its regions. Where a switch makes that code `"auto"`, nothing is written
  and each load writes M0 itself.
- A result that nothing reads (the carry of `v_mad_u64_u32`) gets its register from `out=` like any other:
  `out=(reg.rocdl.VGPR32[20:22], reg.rocdl.SGPR32[20:22])`.
- A value that is placed (`register_value`, `register_class[a:b](value)`) and used again where it was made
  costs a copy at the placement; the report shows it with the plan (`copy_of`). In a `compiler="check"` region that
  copy is an instruction nobody wrote, and an error: place the value where it is made (`out=`), or before
  the region. A buffer resource can be placed (`reg.rocdl.SGPR32[36:40](fx.rocdl.make_buffer_tensor(A))`,
  see [`register_allocation.md`](register_allocation.md)); the addresses that `fx.copy` computes inside
  itself cannot, and under the lock rule below they do not have to be.
- A value anchor (an empty inline asm that only holds a value in a register class) is written
  `reg.anchor(v, reg.rocdl.VGPR32)`; in a `compiler="check"` region, which refuses inline asm, it adds no
  instruction ([`register_allocation.md`](register_allocation.md), "`reg.anchor`").
- Open: a compiler-added wait for one given load cannot be switched off; placing one word of an already placed four-word value somewhere else is
  refused (`two-places`), the way round is a named move.

## `compiler="none"`: a kernel written on registers

A region written `mode="manual", compiler="none"` is machine instructions on registers, with labels and
branches. LLVM encodes them in the written order with the written registers and does nothing else: it
schedules nothing, allocates no register, and adds no wait, nop or other instruction. What it would have
added is listed in the region report. Such a region has two forms. A kernel that is one such region and
nothing else is the whole kernel: this section. A region that stands inside a kernel with other code takes
values in and gives values out through registers: "A region inside other code", below. It needs the LLVM
extension `fly-mir-raw.patch` (which builds on `fly-machine-op.patch`, `fly-mir-fixes.patch` and
`fly-region-check.patch`), for a region inside other code also `fly-mir-raw-region.patch` (the ops
`rocdl.fly.mir.raw.region`), for a region with exits ("A region with exits: places", below) also
`fly-mir-raw-region-exits.patch` (the op `rocdl.fly.mir.raw.region.br`), and a gfx942 or gfx950 target.

```python
import torch

import flydsl.compiler as flyc
import flydsl.expr as fx


@flyc.kernel
def shift_kernel(C: fx.Tensor, n: fx.Int32):
    # C is its base pointer (kernarg offset 0) and its size (8); n is at 12. Out: C[i] = i << n.
    with fx.region("shift", mode="manual", compiler="none") as r:
        fx.rocdl.mir("S_LOAD_DWORDX2_IMM", "s[4:5]", "s[0:1]", 0, 0)  # s_load_dwordx2 s[4:5], s[0:1], 0x0
        fx.rocdl.mir("S_LOAD_DWORD_IMM", "s6", "s[0:1]", 12, 0)  # s_load_dword s6, s[0:1], 0xc
        fx.rocdl.mir("V_LSHL_OR_B32_e64", "v1", "s2", 6, "v0")  # v1 = work-group id x * 64 + work-item id x
        fx.rocdl.mir("V_MOV_B32_e32", "v2", "v1")
        fx.rocdl.mir("S_WAITCNT", 0xC07F)  # s_waitcnt lgkmcnt(0)
        fx.rocdl.mir("S_CMP_EQ_U32", "s6", 0)
        fx.rocdl.mir("S_CBRANCH_SCC1", "store")  # n == 0: nothing to shift
        r.label("again")
        fx.rocdl.mir("V_ADD_U32_e32", "v2", "v2", "v2")
        fx.rocdl.mir("S_SUB_U32", "s6", "s6", 1)
        fx.rocdl.mir("S_CMP_LG_U32", "s6", 0)
        fx.rocdl.mir("S_CBRANCH_SCC1", "again")
        r.label("store")
        fx.rocdl.mir("V_LSHLREV_B32_e32", "v1", 2, "v1")  # byte offset of C[i]
        fx.rocdl.mir("GLOBAL_STORE_DWORD_SADDR", "v1", "v2", "s[4:5]", 0, 0)
        fx.rocdl.mir("S_ENDPGM", 0)


@flyc.jit
def launch(C: fx.Tensor, n: fx.Int32, stream: fx.Stream = fx.Stream(None)):
    shift_kernel(C, n).launch(grid=(4, 1, 1), block=(64, 1, 1), stream=stream)


c = torch.zeros(256, dtype=torch.int32)
hints = {"launch_ids": {"workgroup": "x", "workitem": "x"}}  # s2 and v0 are loaded at launch
compiled = flyc.compile[hints](launch, c, 5, compile_only=True)
```

The code of the kernel is the 14 instructions as written, with the two branches to their labels, and
nothing else (behind `s_endpgm` the section is padded as for any kernel).
The shift by 6 is the block size of the launch: the code is written for it, and nothing checks the launch
against it.

The rules:

- The region is the whole kernel when it is the kernel's only region and only statement and has no
  `r.bind`, no `r.read` and no name in `preserves=`. A statement in front of it or behind it, another
  region in the kernel, a bind, a read or a name in `preserves=` make it a region inside other code
  (below), with other rules: the registers the code reads at its start are then not loaded at launch but
  bound. A region inside it is an error that names its line. Inside a whole kernel only `fx.rocdl.mir`
  calls and `r.label` are written; any other statement is an error.
- The kernel declares its arguments with their types, and the Python code never uses them: they lay out the
  argument segment (the offsets are those of any kernel with the same signature; a `fx.Tensor` is its 8-byte
  base pointer and a 4-byte size), and the code loads them from there. A use of an argument is a statement
  outside the region: the region is then one inside other code, and its `S_ENDPGM` is refused (the end of
  the paragraph "Other texts" of "A region inside other code").
- `compiler="none"` is written with `mode="manual"`, like every level. `hazards=` is refused: nothing is
  added, and what the compiler would have added is in the report. `lock=` is refused: the code is emitted as
  written, and there is nothing a lock could keep. A switch (`FLYDSL_REGION_MODE`, the hint `region_mode`)
  that names the region is an error; a switch for the whole kernel (`manual`, `*=auto`) leaves it as it is
  (a region inside other code is refused in a kernel that a switch makes `"manual"`: below).
- `fx.rocdl.mir` there takes the instruction name and its operands, and no keyword (`type=`, `out=`,
  `side_effects=`, `keep=`, `scc=`, `vcc=`, `m0=`, `alias=`); it returns nothing.

The operands are every explicit operand of the instruction in the order of its description in the list of
`-amdgpu-fly-machine-op-list`, definitions first:

- a register is a string: `"v5"`, `"s[4:5]"`, `"a3"`, `"ttmp2"`, and the named registers `"vcc"`, `"vcc_lo"`,
  `"vcc_hi"`, `"exec"`, `"exec_lo"`, `"exec_hi"`, `"m0"`, `"scc"`, `"src_shared_base"`, `"sgpr_null"`. Python
  checks the spelling; whether the target has the register and the instruction takes it, LLVM checks;
- a label is a string too: `r.label(name)` of the region object (`with fx.region(...) as r`) puts the label
  in front of the next instruction, and a branch names it, in front of the label or behind it. Python does
  not know which instruction branches: every string that is not a register must be a label of the region;
- an immediate is an `int`, as its 64-bit pattern. A wait is its encoded field:
  `fx.rocdl.mir("S_WAITCNT", 0xC07F)` is `s_waitcnt lgkmcnt(0)`. The source-modifier, clamp and
  output-modifier immediates may be left out all together and are then 0.

### What the hardware loads at launch

A register the code reads before it writes it holds what the hardware loaded at launch. LLVM finds these
registers itself (`launch registers` in the report). The compile hints of the kernel say what the hardware
loads and what the kernel descriptor declares; on a compile without a `compiler="none"` kernel each of them
is an error, and so is each on a kernel whose none region stands inside other code (below).

| Compile hint | Effect |
| --- | --- |
| `launch_ids={"workgroup": "x", "workitem": "x"}` | the work-group id axes the hardware loads into SGPRs (a subset of `"xyz"` in that order, `""` for none) and the work-item id axes it loads (`"x"`, `"xy"` or `"xyz"`; `""` is the same as `"x"`); a key left out is `""` and `"x"`. gfx942 and gfx950 pack the work-item ids into `v0`, x in bits 0 to 9, y in bits 10 to 19, z in bits 20 to 29, and load no id into `v1` or `v2`. Without the hint the kernel gets the work-group id x and the work-item id x |
| `launch_ids={..., "dispatch_ptr": True, "queue_ptr": True, "dispatch_id": True}` | the other inputs, `False` when left out. Each one turned on takes SGPRs at launch and moves the registers of the inputs behind it |
| `descriptor_vgprs=<n>`, `descriptor_agprs=<n>`, `descriptor_sgprs=<n>` | the registers the kernel descriptor declares. Without one LLVM derives the count from the highest register the code names; the report says which (`from the hint`, `from the code`). A register beyond a declared count is a compile error |

With only the ids on, the argument pointer is in `s[0:1]` and the work-group ids follow it (`s2` for x).
With the dispatch pointer and the dispatch id on, the dispatch pointer is in `s[0:1]`, the argument pointer
in `s[2:3]` and the dispatch id in `s[4:5]`. A read at launch of a register that only an input that is off
would load is an error that says where each input is (below). A read of `v1` or `v2` at launch is an error
under every value of `"workitem"`: `reads v1 at launch: this target packs the work-item ids into v0 and loads
no id into v1`. A packed instruction (`v_pk_*`) whose `op_sel` and `op_sel_hi` bits name the same half of a
64-bit source reads only that half: `v_pk_mul_f32 v[6:7], v[8:9], s[4:5] op_sel_hi:[1,0]` reads `s4` at launch,
not `s5`. The mixed-precision and matrix forms read the whole register. With y or z enabled `v0` holds more than the id x: take x with the mask `0x3ff`. The
floating-point mode the kernel starts in is that of the compile hints `float_denorm_mode_32`,
`float_denorm_mode_16_64`, `ieee_mode` and `dx10_clamp`, as for any kernel.

**EXEC and the mode register belong to the kernel.** The wave starts with the EXEC and mode the launch gives
it; an instruction of the region may change either, and nothing saves, restores or sets them again, also not
at the end of the kernel.

### What LLVM refuses

Every refusal is a `flydsl.RegionError` with LLVM's text (`fly.mir.raw: none region <id>: ...`, in which the
error says none region where LLVM says raw region), the Python
line of the instruction it names (of the `with` statement when it names none), a `note:` line that names
the region, and for a refusal about the launch or the descriptor a `note:` line that names the compile hint
to change; the same when code generation
runs in an external LLVM (`FLYDSL_COMPILE_LLVM_DIR`). No code object is returned or cached. The classes:

- an instruction name the list of `-amdgpu-fly-machine-op-list` does not have, an operand of another
  register class, a register the target does not have, an immediate with bits its field does not hold or
  with a value its field does not define;
- a name of an encoding the target does not use: a `*_gfx12_format` name on gfx942 or gfx950 (`...
  'BUFFER_LOAD_DWORD_VBUFFER_OFFSET_gfx12_format' is not an encoding of gfx942: no code generation
  instruction has it in an encoding family that gfx942 uses`), a name that `is not available on gfx942`;
- a read at launch of a register that the hardware loads only with an input that is off, or of `v1` or `v2`,
  into which no work-item id is loaded; a register beyond a count the descriptor declares, or a count the
  target cannot have;
- an instruction whose meaning depends on state the compiler would not see: a register named by the index
  in M0 (`S_MOVRELS_B32`), the fork and join branches, a read of a launch register through an indexed
  operand;
- a branch whose label is out of the reach of its encoding.

The list grows with the LLVM in use. For example, the kernel above with `"s9"` in place of `"s2"`, compiled
with `{"launch_ids": {"workgroup": "", "dispatch_ptr": True, "dispatch_id": True}}`:

```
in function shift_kernel_0 void (ptr addrspace(1), <{ <{ i32 }> }>, i32): fly.mir.raw: none region 1: pos 2 ('V_LSHL_OR_B32_e64'): reads s9 at launch: the hardware loads the dispatch pointer in s[0:1], the kernel argument pointer in s[2:3], the dispatch id in s[4:5], and a register behind them only with another input enabled; off: the queue pointer, the private segment size, the work-group id x, the work-group id y, the work-group id z, the work-group info
  note: none region 1 is the region "shift"
  note: compile hint launch_ids: what the hardware loads into registers at launch (keys "workgroup", "workitem", "dispatch_ptr", "queue_ptr", "dispatch_id"). Turn on the input the instruction reads, as in flyc.compile[{"launch_ids": {"workgroup": "xyz", "workitem": "x"}}]
```

### Findings: what the compiler would have added

Where the compiler's passes would have added an instruction (a wait the counters need, a nop for a hazard,
...), LLVM writes a finding into the region report and adds nothing. A finding is in the report only: never
a warning, never an error. Each names the pass, the kind, the instruction (`pos`, its text and its Python
line) and what would have been added. The kinds seen so far are `wait`, `nop`, `vccz`, `dcache`, `mode`,
`fixup` and `tail`; it is an open set, and a reader of the report counts whatever kinds there are. `tail`
is the one finding whose instruction is in the code object: the region does not end the program, and the
compiler's end is emitted behind it. In a kernel that is one none region a count written at the maximum of
its field waits for nothing, as in a `compiler="check"` region: an instruction that needs an event which was
outstanding there is a `wait` finding.

### The report of a `compiler="none"` kernel

Such a kernel has no entry under `"regions"` in the JSON; the region is under `"raw"`. The example above:

```
kernel shift_kernel_0  arch gfx942  llvm 24.0.0git+fly  kernel mode auto  VGPR budget 256
registers 3 VGPRs, 0 AGPRs, 7 SGPRs, LDS 0 bytes (static LDS only): 8 waves per SIMD (registers allow 8, LDS allows 8; waves_per_eu not set)

region "shift" (<file>:<line>): none, 14 instructions, 72 bytes, emitted as written
  launch registers: s[0:2] v0 exec
  undefined reads: none
  registers written: s[4:6] v[1:2] scc
  highest register: VGPR 2, AGPR -, SGPR 6
  descriptor: 3 VGPRs (from the code), 0 AGPRs (from the code), 13 SGPRs (from the code)
  occupancy: 8 waves per SIMD
  not applied: si-memory-legalizer si-pre-emit-peephole
  findings, what the compiler would have added and did not: 0
```

`undefined reads` are registers the code reads before it writes them and the hardware does not load
(outside the registers a launch can load): no error. `not applied` names the passes that do nothing to such
code. Without the `S_WAITCNT` the last line is `findings, what the compiler would have added and did not: 1
(wait 1)`, and `--listing` (`format_report(report, listing=True)`) adds the finding:

```
    pos 4: s_cmp_eq_u32 s6, 0 (<file>:15): would add 's_waitcnt lgkmcnt(0)' [wait, si-insert-waitcnts]
```

(`<file>` is the path of the source file.)

### A region inside other code

A `compiler="none"` region can stand inside a kernel that the compiler compiles: in front of and behind
ordinary code, in a loop body or a branch arm, beside other regions. Values pass in and out through
registers:

```python
import torch

import flydsl.compiler as flyc
import flydsl.expr as fx


@flyc.kernel
def scale_kernel(A: fx.Tensor, C: fx.Tensor, k: fx.Int32):
    i = fx.block_idx.x * 64 + fx.thread_idx.x
    x = A[i]  # ordinary code: the compiler compiles it
    with fx.region("scale", mode="manual", compiler="none") as r:
        r.bind("v100", x)  # a value per lane
        r.bind("s80", k)  # one value for the wave
        fx.rocdl.mir("V_MUL_LO_U32_e64", "v101", "v100", "s80")
        fx.rocdl.mir("V_ADD_U32_e32", "v102", 7, "v101")
        y = r.read("v102", fx.Int32)
    C[i] = y  # C[i] = A[i] * k + 7


@flyc.jit
def launch(A: fx.Tensor, C: fx.Tensor, k: fx.Int32, stream: fx.Stream = fx.Stream(None)):
    scale_kernel(A, C, k).launch(grid=(4, 1, 1), block=(64, 1, 1), stream=stream)


a = torch.arange(256, dtype=torch.int32)
compiled = flyc.compile(launch, a, torch.zeros_like(a), 3, compile_only=True)
```

The code object holds the compiler's code for the load, then `v_mul_lo_u32 v101, v100, s80` and
`v_add_u32_e32 v102, 7, v101` as written, then the compiler's code for the store, which reads `v102`.

What the author writes in the region, in this order:

- `r.bind(register, value)`, one per value that goes in, in front of the first instruction and label. The
  register is one register or a range of the vector, scalar or accumulation file (`"v100"`, `"s[80:81]"`,
  `"a60"`); a register that has a name (`vcc`, `exec`, `m0`, `scc`, a trap register) is not one: bind the
  value to an `s` register and copy it with an instruction of the region, or compute it in the region. The
  value is a FlyDSL value whose
  bits are the bits of the register or range, 32 per register (`fx.Int32` into `"s80"`, `fx.Int64` into
  `"s[80:81]"`), or a Python `int`, the constant of one
  register or of a pair. A value is computed in front of the `with` statement: a statement in the region,
  also one inside the parentheses of a bind (`r.bind("s80", k + 1)`), is an error. A register is bound
  once.
- the instructions (`fx.rocdl.mir`) and labels (`r.label`), as in the whole kernel. A register the code
  reads before it writes it has a value bound to it; a branch goes to a label of the region.
- `x = r.read(register, type)`, one per value that comes out, behind the last instruction: the first read
  ends the body, and only reads follow it. The register is spelled as for a bind; `type` is what `type=` of
  `fx.rocdl.mir` takes, of the size of the register (`fx.Int32` for `"v102"`, `fx.Int64` for `"s[82:83]"`),
  and the read gives a value of that type. The region writes the register on every path to its end, or
  binds it. A register is read once.

An `s` register holds one value for the wave, a `v` or `a` register one value per lane. A value that differs
between lanes (`A[i]` above) goes into a `v` or `a` register; a value the same on every lane (a kernel
argument, a loop counter, a value read from an `s` register) goes into any. A value read from an `s` register
is one value for the wave in the code behind the region.

What the compiler does around the region: in front of it, it puts each bound value into its register (the
load above loads into `v100`, the argument `k` is loaded into `s80`; a value that stands in another register,
such as the value read from an earlier region, is copied), and it adds in front what the code in front makes
necessary for the region's instructions (the wait for the load of `v100` above); it keeps its own values out
of the registers the region writes, `scc` among them; behind it, the value of each read is in its register.
It adds nothing inside the region, and the report lists what it added in front and behind (below). The
region is emitted once, where it is written; in a loop body it runs once per trip. A region in a loop of
compiled code that leaves a load of its own unwaited gets the wait for it in front of the region, for the
next round: outside the region and listed under `edge`, with the region's bytes as written (what an
instruction needs because of the region's own code within one round stays a finding); the same for a later
region that needs what an earlier one left unwaited. A wait
written in the region makes it the author's, and the `edge` entry is gone. Behind a region with a wait or
nop finding, the compiled code gets the wait or nop it needs itself. The registers the region
names are registers of the kernel: the highest register named, `v102`, makes the kernel use 103 VGPRs, and
that sets the waves per SIMD (the second line of the report below).

Errors. Python refuses, at the call, a register that is not a vector, scalar or accumulation register, a
register bound or read twice, a bind behind an instruction or label, anything but a read behind a read, a
value that is not a FlyDSL value or `int` (an index too: bind `fx.Int32(i)`, computed in front of the
region), an `int` that does not fit, and a type that `fx.rocdl.mir` does not take:

```
ValueError: bind: 'm0' is not a register a value passes through, in region "k": r.bind and r.read take a vector, scalar or accumulation register or range ("v100", "s[80:81]", "a60"). Bind the value to one and copy it in the region: r.bind("s80", value), then fx.rocdl.mir("S_MOV_B32", "m0", "s80")
```

A statement in the region is an error with its line. The example with `r.bind("s80", k + 1)` on line 13:

```
DSLCompileError: region "scale" is compiler="none" and holds machine instructions (fx.rocdl.mir), labels, r.bind and r.read only: this statement is none of them (arith.constant, arith.addi). Write it as machine instructions, or in front of or behind the region

DSL Traceback (most recent operation last):
  File "<file>", line 13
    r.bind("s80", k + 1)  # one value for the wave
    ^
```

A statement whose op has no line of its own (`fx.rocdl.s_nop(...)`, `fx.rocdl.s_barrier()`,
`fx.rocdl.s_setprio`, `llvm.inline_asm`: its place is the kernel's) is refused at the instruction, label,
`r.bind` or `r.read` written behind it, with that line and the text `the statement in front of this line is
none of them (rocdl.s.nop)`. Several such statements in front of one line are refused together (`the
statements in front of this line are none of them (rocdl.s.nop, rocdl.s.barrier)`), and of statements in front
of different lines the first one written is refused first. When what is written behind the statement is in a
helper function, the error shows the helper's line and then the line of the call in the region's body. As the
last statement of the region it is `this statement is none of them`, with the line of `@flyc.kernel`.

LLVM refuses what depends on the registers the region writes and on the values: a value per lane bound to an
`s` register (`value 0 is a value per lane and cannot be passed in the scalar register s80`), a value or a read type whose size is not that of its register, a read of a register the region
does not write on every path and no bind gives, a register the code reads before it writes it and no bind
gives, a flag (`scc`, `vcc`, `m0`) the code reads before it writes it (for `m0`: unless the regions in front
leave it, below), an instruction that ends the program or
branches through a register, the indexed-register mode (`S_SET_GPR_IDX_ON`, and a write of a field of the
mode register in which LLVM places the bit that enables the indexed-register mode), a write of the mode
register that the compiler cannot save, and a write of, or a bind to, a register the kernel keeps for itself
(its stack pointer `s32` in a kernel with a call, its frame pointer `s33` in a kernel that has one). Each
refusal is a `flydsl.RegionError` with LLVM's text, a note that names the region, and the line
of the bind, the instruction or the read it is about; a text about a bound value names the value by its
position among the binds, counted from 0 as in the report. The example with `"v103"` in the `r.read` on
line 16:

```
RegionError: in function scale_kernel_0 void (ptr addrspace(1), <{ <{ i32 }> }>, ptr addrspace(1), <{ <{ i32 }> }>, i32): fly.mir.raw: none region 1: the value read from v103 is neither written by the none region on every path nor bound
  note: none region 1 is the region "scale"

DSL Traceback (most recent operation last):
  File "<file>", line 16
    y = r.read("v103", fx.Int32)
    ^
```

Other texts: `the read of s[82:83]: the type i32 has 32 bits and the register s[82:83] has 64`, `reads s80
before the none region writes it (first at pos 0 ('V_MUL_LO_U32_e64')), and no value is bound to it`, `reads scc
before the none region writes it (first at pos 0 ('S_CSELECT_B32')): a flag cannot be passed into a none region`,
`pos 1 ('S_ENDPGM'): a none region inside other code cannot end the program or branch through a register` (also
for `S_SETPC_B64`), `pos 0 ('S_SET_GPR_IDX_ON'): the indexed-register mode is not supported in a none region
inside other code yet`. A flag does not go out either: `r.read` takes no named register. A value of SCC
that kept code computes in front of a region that writes SCC and reads behind it is refused too, as a
`DSLCompileError` whose text names the none region and whose notes name both regions: `fly.mir:
'S_ADDC_U32' is kept as written, but the value of SCC needs an instruction in front of it that is not
written: none region 2 writes SCC between the instruction that computes the value and the one that reads
it`. A value the register plan placed in a register that a region writes while the value is still used
behind it fails the region check (`region check failed`): the line of the plan ends `none region 1 writes
s85, where a placed value is live across it`, and the line under it names the region (`none region 1 is the
region "step"`). The kernel of the first section with
`fx.rocdl.s_waitcnt(vmcnt=0)` in front of its region is a region inside other code, and its `S_ENDPGM` is
refused: `pos 13 ('S_ENDPGM'): a none region inside other code cannot end the program or branch through a
register`. When the kernel's only region has no bind and no read and is written with `preserves=`, that
refusal of its `S_ENDPGM` has one more note: `note: region "k" is a region inside other code because it is
written with preserves=("exec",). If the region is meant to be the whole kernel, leave preserves= out and write
nothing outside it; otherwise end the region in front of S_ENDPGM`.

**M0 from region to region.** M0 is a register the kernel reserves: the compiler holds no value of its own in
it and no value is bound to it, so what stands in it is what raw code wrote. A `compiler="none"` region may
read `m0` before it writes it where the regions in front of it write `m0` on every way to it: it reads M0 as
they left it. Over a region with exits this holds per way: over the end of a region or one of its exits,
`m0` stands where the region writes it on every path to that end or to the branches that name that exit. A
call of a function or inline assembly between them ends it. The region report lists `"m0"` under
`read_first` of such a region. Any other read of `m0` before a write is refused with the text of a flag
above (`reads m0 before the none region writes it (first at pos 1 ('S_ADD_U32')): M0 cannot be passed into a raw
region. fix: write M0 inside the region before this instruction`). An instruction of the compiler that writes M0 (instruction selection lowers some
operations, a message or a load into LDS among them, to a write of M0) is not seen by that analysis; a call
of a function anywhere in the kernel, and inline assembly that names `m0` among what it writes (`~{m0}`),
count as such a write (the text then names `'SI_CALL'` / `'INLINEASM'`). The check of the emitted code
refuses the kernel instead where such an instruction stands on a way from the none region that writes M0 to
the one that reads it: `none region 10: reads m0 as the none regions in front of it left it, and 'S_MOV_B32',
outside the none regions, writes m0 on a way to that read (an instruction selection made, a call, or inline
assembly that names m0). fix: write m0 in the none region that reads it, or move that code in front of the
none region that writes m0`.

**EXEC and the mode register.** A region inside other code may write EXEC and the fields of the mode register
that `S_SETREG` writes. The compiler then saves each in front of the region and restores it behind, so that
the code behind the region runs with the lanes and the mode it had in front: EXEC with `s_mov_b64`, a field of
the mode register with `s_getreg_b32` / `s_setreg_b32` of that field. The example with
`fx.rocdl.mir("S_MOV_B32", "exec_lo", 0)` in front of its first instruction compiles to

```
s_mov_b64 s[0:1], exec
s_waitcnt vmcnt(0)
s_mov_b32 exec_lo, 0
v_mul_lo_u32 v101, v100, s80
v_add_u32_e32 v102, 7, v101
s_mov_b64 exec, s[0:1]
```

and the store behind it runs on all 64 lanes (lanes 0 to 31 store what `v102` held, which the region did not
compute for them). The compiler puts a bound value into its register in front of the region, on the lanes that
are on there, and reads a value behind the region on the lanes that are on after the restore (under
`preserves=("exec",)`: on the lanes the region left on). A region that turns on lanes that were off therefore
finds no bound value on them, and what it writes on them is not read. `preserves=` names what the region
leaves as it found it itself: `preserves=("exec",)`, `("mode",)` or `("exec", "mode")`. For a name in it
the compiler adds nothing: write it when the region restores EXEC or the mode itself (its own `S_MOV_B64
"s[82:83]", "exec"` in front and `S_MOV_B64 "exec", "s[82:83]"` behind), so that the save and restore are
not there twice, or when the region does not write it. Nothing checks the promise: a region under
`preserves=("exec",)` that leaves lanes off leaves them off for the code behind it. Python refuses a
`preserves=` that is not a tuple or list of these names, and one on a region of another level:

```
TypeError: region "half": preserves='exec' is not a tuple of names: write preserves=("exec", "mode") with the names the region leaves as it found them, or leave it out to promise nothing
ValueError: region "half": preserves= takes the names "exec", "mode", got 'scc'
ValueError: region "half": preserves= goes with compiler="none", got mode='manual', compiler=not written: it names what a none region leaves as it found it. Leave preserves= out
```

The report: the JSON of a kernel with regions inside other code has the none regions under `"raw_regions"`, one
object per region in the order written, and no `"raw"`. An object has the keys of the whole-kernel form but
`launch_registers`, `undefined_reads`, `descriptor` and `occupancy`, and `bound` and `read`: one record per
`r.bind` and `r.read` in the order written, with `reg`, `value` (the number of the bind or the read, from 0) and
`src`. `read_first` lists the registers the region reads before it writes them, on some path from its start,
named as `written` names them: of the bound registers the ones whose value the region takes, `exec` when it
reads EXEC as the code in front left it, and `m0` when it reads M0 as the regions in front left it. The printed report of the example, with `--listing`
(`format_report(report, listing=True)`):

```
kernel scale_kernel_0  arch gfx942  llvm 24.0.0git+fly  kernel mode auto  VGPR budget 256
registers 103 VGPRs, 0 AGPRs, 81 SGPRs, LDS 0 bytes (static LDS only): 4 waves per SIMD (registers allow 4, LDS allows 8; waves_per_eu not set)

region "scale" (<file>:<line>): none, 2 instructions, 12 bytes, emitted as written
  registers a value is bound to: v100 s80
    v100 <- value 0 (<file>:12)
    s80 <- value 1 (<file>:13)
  registers a value is read from: v102
    v102 -> value 0 (<file>:16)
  registers written: v[101:102]
  highest register: VGPR 102, AGPR -, SGPR 80
  not applied: si-pre-emit-peephole
  findings, what the compiler would have added and did not: 0
  added by the compiler in front of the region: s_waitcnt vmcnt(0) [wait, si-insert-waitcnts]
```

Without `--listing` the lines under `registers a value is bound to` and `read from` are left out.

What the compiler added at the edge of the region is in the object too. The compiler adds nothing inside a
region. What the code in front makes necessary for the region's instructions it adds in front of the region,
and the restores behind it; the code behind gets its waits and nops as any code does. `edge` holds one
record per such instruction, in the order of the code, with `pass`, `kind`, `where` (`front`, `behind`)
and `asm`. The kinds:

| `kind` | What the compiler added | `pass` |
| --- | --- | --- |
| `save` | a copy of EXEC or of a field of the mode register the region writes, in front | `amdgpu-fly-mir-raw` |
| `restore` | the copy back, behind | `amdgpu-fly-mir-raw` |
| `copy` | a move of a bound value into its register, in front, or of a read register, behind | `amdgpu-fly-mir-raw` |
| `wait` | a wait in front of the region, or directly in front of a save, a restore or the copy of a bound value | `si-insert-waitcnts` |
| `nop` | the same for nops | `gcn-hazard-recognizer` |
| `fixup` | an instruction the hazard recognizer puts in front of the region's first instruction | `gcn-hazard-recognizer` |
| `branch` | a branch behind a region whose end leads to a block that is not written behind it ("A region with exits: places", below) | `amdgpu-fly-mir-raw` |

What the compiler cannot place outside the region stays a finding of the region (above): the author's to
write. `saved` names what was saved in front and restored behind (`"exec"`, `"mode"`); it is empty for a region
that writes neither or names what it writes in `preserves=`. `registers written` names `exec`, `exec_lo` or
`mode` when the region writes them. The example with `exec_lo` written, printed without `--listing`:

```
region "scale" (<file>:<line>): none, 3 instructions, 16 bytes, emitted as written
  registers a value is bound to: v100 s80
  registers a value is read from: v102
  registers written: v[101:102] exec_lo
  highest register: VGPR 102, AGPR -, SGPR 80
  not applied: si-pre-emit-peephole
  findings, what the compiler would have added and did not: 0
  saved in front of the region and restored behind it: exec
  added by the compiler in front of the region: s_mov_b64 s[0:1], exec [save, amdgpu-fly-mir-raw]
  added by the compiler in front of the region: s_waitcnt vmcnt(0) [wait, si-insert-waitcnts]
  added by the compiler behind the region: s_mov_b64 exec, s[0:1] [restore, amdgpu-fly-mir-raw]
```

The limits of this form:

- Not inside another region: `region "scale": compiler="none" inside the "manual" region "hot" is not
  supported yet: end "hot" in front of it and begin a new region behind it` (a `ValueError`). A
  `compiler="check"` region holds no none region either.
- Not in a kernel that a switch makes `"manual"`: such a region stands in `"auto"` code (a `RegionError` at
  the `with` line: `region "scale" is compiler="none" in a kernel with other code, and the region_mode hint
  sets the mode of the kernel to "manual": that is not supported yet: such a region stands in "auto" code.
  Leave the kernel "auto" and write mode="manual" on the regions that keep their order`). A region of its own
  beside it may be `"manual"`.
- gfx942 and gfx950 only, as the whole-kernel form; gfx1250 is refused in Python.
- No instruction that ends the program or branches through a register, no flag passed in (M0 that the
  regions in front leave aside, above), no indexed-register
  mode (`S_SET_GPR_IDX_ON`, or a write of a field of the mode register in which LLVM places the bit that
  enables the indexed-register mode), no write of the mode register that the compiler cannot save in the
  region (above). `S_ROUND_MODE` and `S_DENORM_MODE` are refused on gfx942 and gfx950 in either form, as
  instructions LLVM does not define for these targets (`item 0: 'S_ROUND_MODE' is not available on
  gfx942`).
- The compile hints of the whole-kernel form (`launch_ids`, `descriptor_vgprs`, `descriptor_agprs`,
  `descriptor_sgprs`) do not apply: the launch state and the descriptor are those of the compiled kernel, and
  such a hint is an error (`kernel scale_kernel_0: launch_ids: for a kernel that is one region written on
  registers (fx.region(name, mode="manual", compiler="none")), and region "scale" of this kernel stands
  inside other code: what the hardware loads and what the descriptor declares come from the compiled code.
  Drop the hint`). `keep_hidden_args` is accepted.

A `compiler="check"` region may stand in the same kernel, next to the region or with other code between the
two, under every value of `hazards=`. The compiler adds nothing inside either region, and what it adds between
the two belongs to the region it is added for. A wait, a nop or a fix-up that an instruction of the region
behind needs for the code before it belongs to the region behind. In front of a none region it stands behind
the end of the `compiler="check"` region and is listed under `edge` of the none region; when the none region
binds a value that the compiler has to copy into its register, a wait or nop that this copy needs stands in
front of the copy and is listed under `edge` in front of it (`kind` `wait` or `nop`, `where` `front`). A wait
written without `keep=True` directly in front of that copy is joined with the copy's wait into one
instruction and listed with it. In front of a `compiler="check"` region it is what that
region gets for the code before it (`entry_added` in the report), and it is not listed under `edge` of the
none region. What the compiler places behind a none region for that region itself (the restore of EXEC or of
a field of the mode register, the copies out of the registers of `r.read`) stays under `edge` of the none
region, `where` `behind`. What a region leaves unwaited at its end is not a finding of that region;
what an instruction needs because of its own region's code stays a finding of that region.

#### A region with exits: places (experimental)

A branch of a region goes to a label of that region. A region with exits has branches that leave it, each
for a *place* of the kernel: a named point between regions. Three words write the form:

- `p = fx.place(name)` is the place: a statement at the top level of the kernel, outside every region, not
  under an `if` and not in a loop. `name` is spelled as a label and used once in a kernel. The code in
  front of the place falls into it, and a `compiler="none"` region that stands directly in front of it ends
  in it.
- `r.exit(name)` is an operand of `fx.rocdl.mir` in a region, where a label may stand: the branch leaves the
  region for the place `name`, which is written in front of the region or behind it.
- `x = p.read(register, type)` is the value the register holds when the code arrives at the place, with the
  register and the type of `r.read`. The reads are the first statements at the place, and a register is
  read once at a place.

The form is experimental in a narrower sense than the rest of this page: it is what `tools/asm2raw.py
--split` writes for a kernel in which a branch crosses a cut ("A lifted kernel cut at its loops", below),
and its words may change. Written by hand it is the same form. A loop whose test and whose body are a
region each:

```python
import torch

import flydsl.compiler as flyc
import flydsl.expr as fx


@flyc.kernel
def sum_kernel(C: fx.Tensor, n: fx.Int32):
    i = fx.thread_idx.x
    with fx.region("front", mode="manual", compiler="none") as r:
        r.bind("s60", n)
        fx.rocdl.mir("S_MOV_B32", "s61", "s60")  # total = n
    head = fx.place("head")  # the loop's test: reached from "front" and from "body"
    count, total = head.read("s60", fx.Int32), head.read("s61", fx.Int32)
    with fx.region("test", mode="manual", compiler="none") as r:
        r.bind("s60", count)
        r.bind("s61", total)
        fx.rocdl.mir("S_CMP_EQ_U32", "s60", 0)
        fx.rocdl.mir("S_CBRANCH_SCC1", r.exit("done"))  # leaves the region for the place "done"
    body = fx.place("body")
    count, total = body.read("s60", fx.Int32), body.read("s61", fx.Int32)
    with fx.region("body", mode="manual", compiler="none") as r:
        r.bind("s60", count)
        r.bind("s61", total)
        fx.rocdl.mir("S_SUB_U32", "s60", "s60", 1)
        fx.rocdl.mir("S_ADD_U32", "s61", "s61", "s60")
        fx.rocdl.mir("S_BRANCH", r.exit("head"))  # back to the test
    done = fx.place("done")
    total = done.read("s61", fx.Int32)
    C[i] = total  # compiled code: n + (n - 1) + ... + 1


@flyc.jit
def launch(C: fx.Tensor, n: fx.Int32, stream: fx.Stream = fx.Stream(None)):
    sum_kernel(C, n).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)


compiled = flyc.compile(launch, torch.zeros(64, dtype=torch.int32), 5, compile_only=True)
```

On gfx942 and gfx950 the three regions are emitted as written, with nothing between them, behind the
compiler's load of `n` and its wait and in front of the compiler's code for the store:

```
s_load_dword s60, s[0:1], 0xc
s_waitcnt lgkmcnt(0)
s_mov_b32 s61, s60
.LBB0_3:
s_cmp_eq_u32 s60, 0
s_cbranch_scc1 .LBB0_8
s_sub_u32 s60, s60, 1
s_add_u32 s61, s61, s60
s_branch .LBB0_3
.LBB0_8:
```

What holds for a region with an exit, beside what holds for a region inside other code:

- It is a statement at the top level of the kernel, as its places are, and it has no `r.read`: its values
  leave it at its places. An exit is written in the region whose `r` made it.
- It ends in the code behind it: the place written directly behind it, where there is one. A region whose last entry is `S_BRANCH` never reaches
  its end; a statement behind it stands at a place.
- A read at a place needs every region that arrives there, by an exit or by its end, to leave the register:
  the region writes it on every path to that exit or end, or has a value bound to it. The code that arrives
  at a place with reads is a `compiler="none"` region; compiled code may fall into a place without reads.
- A value read at a place goes into a region with `r.bind`, or into compiled code (`total` above). Where a
  region binds a value to the register it was read from, as "test" and "body" do, the compiler puts nothing
  between the regions: no copy, no branch, no block.
- A region with exits that writes EXEC or the mode register names them in `preserves=`: the compiler does
  not save them around such a region.

The report lists under `registers a value is read from` the registers that are read at the places the
region reaches, without a source line. The example, printed without `--listing`; the one `edge` record is
the wait for the load of `n`, in front of the first region that reads `s60`:

```
kernel sum_kernel_0  arch gfx942  llvm 24.0.0git+fly  kernel mode auto  VGPR budget 256
registers 2 VGPRs, 0 AGPRs, 62 SGPRs, LDS 0 bytes (static LDS only): 8 waves per SIMD (registers allow 8, LDS allows 8; waves_per_eu not set)

region "front" (<file>:<line>): none, 1 instructions, 4 bytes, emitted as written
  registers a value is bound to: s60
  registers a value is read from: s60 s61
  registers written: s61
  highest register: VGPR -, AGPR -, SGPR 61
  not applied: si-pre-emit-peephole
  findings, what the compiler would have added and did not: 0
  added by the compiler in front of the region: s_waitcnt lgkmcnt(0) [wait, si-insert-waitcnts]

region "test" (<file>:<line>): none, 2 instructions, 8 bytes, emitted as written
  registers a value is bound to: s60 s61
  registers a value is read from: s60 s61
  registers written: scc
  highest register: VGPR -, AGPR -, SGPR 60
  not applied: si-pre-emit-peephole
  findings, what the compiler would have added and did not: 0

region "body" (<file>:<line>): none, 3 instructions, 12 bytes, emitted as written
  registers a value is bound to: s60 s61
  registers a value is read from: s60 s61
  registers written: s[60:61] scc
  highest register: VGPR -, AGPR -, SGPR 61
  not applied: si-pre-emit-peephole
  findings, what the compiler would have added and did not: 0
```

Errors. Python refuses at the call a place inside a region, under an `if` or in a loop, a place name used
twice, a read at a place behind another statement, a register read twice at a place, an `r.read` in a region
with an exit, and an exit used in another region than the one whose `r` made it:

```
ValueError: fx.place("head") is a statement at the top level of the kernel: it stands under an if or in a loop
ValueError: read("s61", ...) of place "done" stands behind another statement: the reads are the first statements at the place. Write it directly behind fx.place("done")
ValueError: r.read("s61", ...): region "test" has an exit, and the values of such a region leave it at its places: read the register at the place: p.read("s61", ...)
```

When the kernel is complete, with the line of the statement: an exit that names no place, a statement that
is never reached (both a `DSLCompileError`), a read at a place that compiled code falls into, and a read at a
place that no region reaches (both a `flydsl.RegionError`):

```
region "test" branches to the place "over", and the kernel has no such place (its places: body, done, head). Write fx.place("over") where the branch goes
this statement is never reached: region "body" ends in S_BRANCH and never reaches its end, and no place begins behind it. Write the statement at a place (fx.place), or in front of the region
read("s61", ...) of place "done": no region reaches the place: the code that arrives at a place with reads is the end or an exit of a compiler="none" region. Branch to it: r.exit("done")
```

LLVM refuses a read that a region does not serve, as a `flydsl.RegionError` with the line of the read. The
example with `done.read("s63", fx.Int32)` on line 29:

```
RegionError: in function sum_kernel_0 void (ptr addrspace(1), <{ <{ i32 }> }>, i32): fly.mir.raw: none region 2: the none region reaches the read of s63 in the block %9 over its exit 0 and does not leave s63 there: it neither writes it on every path nor has a value bound to it
  note: none region 2 is the region "test"

DSL Traceback (most recent operation last):
  File "<file>", line 29
    total = done.read("s63", fx.Int32)
    ^
```

Where the text fits the reads of two places, the line is the `with` of the region that leads to them and a
note names both (`the text does not say which read of s61 it is about: the one at place "body"
(<file>:<line>) or the one at place "done" (<file>:<line>)`). Other texts: `a none region with
exits that writes EXEC or the mode register preserves them ("exec", "mode"): the compiler does not save them
around a none region with exits yet`; `the none region with exits is not in the code that is selected: it
stands where the compiler builds the branches of the function anew (under a branch that is taken per lane),
or where no path leads`; `a pin of the register plan on s61 stands between the start of the block %tail and
the read of s61` (the same for a call, inline assembly and another region in front of a read).

Two shapes of a loop of regions are refused. LLVM's text is `the read of s60 stands in the block %over that
is also reached from code outside the none regions, the block %loop.exit.guard` (or `%irr.guard`), and behind
the note that names the region a second note names the class:

| Class | The loop of regions | The note |
| --- | --- | --- |
| `two exit blocks` | leaves for two places | `two exit blocks: a loop of regions leaves for two places; the compiler leaves such a loop through a block of its own (%loop.exit.guard), and a read cannot stand behind it` |
| `two entries` | is entered at two of its regions | `two entries: a loop of regions is entered at two of them; the compiler enters such a loop through a block of its own (%irr.guard), and a read cannot stand behind it` |

The block in the parentheses is the one LLVM's text ends in (a second such block of a kernel has a number
behind its name). Write the loop so that it leaves for one place and is entered at one region, or keep it in
one region. `tools/asm2raw.py --split` refuses the same two shapes under the same class names.

**The written block order.** For a kernel that has a region with one exit or more (an `r.exit` in it) the
compiler's block placement does not run and the branch folder moves no block (the rest of it runs): the blocks
stay in the order in which the code generator is given them; there is no option to set. That is the written
order unless a pass in front changes it: the optimizer and the code generator's own preparation merge a block
into the one that alone leads to it, and the passes that build the branches of a branch taken per lane order
the blocks themselves. Without the rule, block placement would move a region that only an exit reaches to the
end of the kernel, and the branch folder would move a block behind another that jumps to it. A kernel whose
regions name no exit is laid out as before. What else still changes blocks of such a kernel: the rest of the
branch folder (a block merged into the one in front of it, an empty block taken out, equal tails merged), tail
duplication, the splitting of a block or an edge, and branch relaxation. Nothing checks the order of the emitted blocks: a pass that moves a
block and is neither of the two is not held back; the comparison of `tools/asm2raw.py --check` sees it. Where
the end of a region leads to a block that is not written behind it, the compiler puts an `s_branch` behind
the region and lists it under `edge`.

The price is paid by the compiled code of such a kernel, which is laid out as written too. Where that code
has control flow of its own, a block the compiler would have made a fall-through stands where it is written,
and a branch to it and one back can be added (one more block and one more `s_branch`, inside a loop); on
gfx950 a loop of compiled code loses its alignment. No vector or memory instruction changed in the one kernel
measured (a scalar move came, two branches changed their condition); larger compiled control flow is not
measured. A kernel without a region with exits is not affected (the repository's examples compile as before).

For a developer, the hidden switch of `llc` `-amdgpu-fly-mir-raw-region-m0-order` (on by default) turns this
rule and the one of M0 from region to region ("A region inside other code") off together: with `=false` such
a kernel is laid out by both passes and every read of `m0` before a write is refused, as in `region-v0.4`.
It is for A/B measurement; FlyDSL has no option for it.

The limits of this form:

- The loops of regions above, with two entries or two exit blocks.
- No `compiler="check"` region has exits, and no value passes on an exit other than in a register.
- Not under a branch that is taken per lane, and no save of EXEC or of the mode register around the region
  (above).
- The wait for a compiled value that a region binds stands in front of the first region that *reads* the
  register. In the example that is "front". With `fx.rocdl.mir("S_MOV_B32", "s61", 0)` as the instruction of
  "front", the first region that reads `s60` is "test": the wait `s_waitcnt lgkmcnt(0)` is then emitted in
  front of "test", inside the loop, once per trip, and listed under `edge` of "test". Read the register in
  the region in front of the loop, or write the wait there.
- At an edge between two regions the compiler can still add a wait, and in some kernels a nop: each is
  listed under `edge`. Nothing stops it from adding one there.

## Lifting assembly into a region

### One entry: `tools/region_tool.py`

`tools/region_tool.py` is one entry with a subcommand for each task of lifting and checking assembly: `python3 tools/region_tool.py <subcommand> ARGS` runs the tool of the table with ARGS, and `--help` after the subcommand shows that tool's options. The scripts stay runnable, and a script called directly behaves as before.

| Subcommand | Tool | Input |
| --- | --- | --- |
| `lift-region` | `asm2region.py` | a listing, a code object or a hot-loop listing; writes a `compiler="check"` region |
| `lift-kernel` | `asm2raw.py` | a code object; writes every kernel one to one as a `compiler="none"` kernel |
| `lift-structured` | `asm2kernel.py` | a code object (or `llvm-objdump -d` text); writes a kernel of FlyDSL regions (experimental) |
| `verify` | `asm2raw.py` | a code object; lifts it, rebuilds it and compares the rebuilt kernel with it |
| `compare` | `region_compare.py` | a command that compiles a kernel, or two directories of kept region reports; counts instructions by class |
| `report` | `region_report.py` | a directory of region reports or report files, and optionally a lock file |
| `oplist` | `asm2raw.py` | an arch and an output file; writes the machine-instruction list of that arch |

- When `--oplist` is absent, the entry gives `lift-structured` an op list: it has the list written into `--out` and passes it on.
- The exit status of the entry is 0 when what was asked was done and every check asked for passed, 1 for a refusal, a failed check or a difference, and 2 for a usage error.
- `lift-structured` is experimental: the compiler regenerates the control flow, and the identity of the instructions is not guaranteed.

The command lines below keep the script names.

Two tools lift assembly. `tools/asm2region.py` lifts a fragment, such as a hot loop, into a
`compiler="check"` region of a kernel that FlyDSL compiles around it; the author binds the registers of the
fragment to the values of the kernel. `tools/asm2raw.py` lifts every kernel of a code object one to one
into a `compiler="none"` kernel: nothing is bound and nothing is interpreted, and it is the fallback that
keeps any assembly as it is (below, "A whole kernel on registers").

`tools/asm2region.py` turns a fragment of disassembly into the source of a `compiler="check"` region that emits
it again: one `fx.rocdl.mir(...)` call per instruction with every register given, the waits, nops and barriers
as `fx.rocdl.s_waitcnt` / `s_nop` / `s_barrier`.

```
python3 tools/asm2region.py <listing> --out <dir> --name <name> --arch <arch> [--oplist <list>]
        [--slice A:B] [--only REGEX] [--loop] [--compiler check|assist] [--hazards warn|error|fix]
        [--lds-alias auto|apart|none] [--m0-nop] [--test-kernel]
python3 tools/asm2region.py <listing> --steps [--stages N] [--slice A:B] [--loop] [--out <dir> --name <name>]
```

`<listing>` is `llvm-objdump -d` text, a code object, or a listing with one instruction per line and `~` in
front of waits and nops. `--func <kernel>` picks a function of objdump text (default: the largest) and
`--addr A:B` a range of addresses. Of a code object, `--func <kernel>` is the kernel from its function
symbol to its end, the labels inside it included; a label is no function there (`no function`): name the
kernel, and the fragment by `--addr`. `<list>` is the table of instruction names and operand classes of the LLVM in use,
which `llc` writes with `-amdgpu-fly-machine-op-list=<file>`; without an `llc`, the script
`.claude/skills/region-modes/scripts/write_oplist.py` of the repository writes it through a compile, for the arch in
`FLYDSL_GPU_ARCH`. Without `--oplist` the tool has `llc` of `$MLIR_PATH` or `$REF_LLVM`
write it into `--out` as `machine-op-list-<arch>.tsv`; when that LLVM cannot, the error is `asm2region: no
--oplist was given and <llc> wrote no instruction list for <arch> (<why>). fix: give --oplist FILE, or set
REF_LLVM to an LLVM install built with the fly-machine-op extension`. `--list` is refused with `error: --list is
spelled --oplist. fix: write --oplist FILE` (exit 2), here and in `tools/asm2raw.py`.

`--steps` lifts nothing: it prints the step table of the listing, the first thing to read before writing a hot
loop as a table. One row per instruction: its position (as `--slice` counts), its kind (`load`, `store`,
`lds-read`, `lds-write`, `mma`, `barrier`, `wait`, `nop`, `branch`, `other`), for every register it reads the
position of the instruction that wrote it, or `live-in`; the offset of an LDS read or write; and in a loop
body (the last line branches back to the first, or `--loop`) the registers carried from the iteration before.
The listing may be the hot loop of a build of your own (`hotloop.py CODE_OBJECT --out mine.lst`, then
`tools/asm2region.py mine.lst --steps`): its rows are the steps of that build in the order they run. With `--out`
the table is also written to `<name>_steps.txt` and `<name>_steps.json`; without `--out` and without `--steps`
the tool stops with `error: no --out: only --steps prints its result. fix: write --out DIR`, and `--steps` with
`--census` with `error: --steps and --census each print a table of their own. fix: give one of the two`.

Behind the table `--steps` prints the steps as a schedule text, one Python string per pipeline stage
(`--stages N`: the loop body holds N stages of the same number of MMAs; default 1), named from the data flow
only. Its header is `schedule: the steps as a schedule text in the words of the skill's references/schedule-table.md, N stage(s); rows without a word (waits and nops not counted): <kind n, ...>`, then the legend:

- `R(m,kb) an LDS read whose result only the MMAs M(m,..) of its stage take as A operand, kb its rank among those reads (by the first k it feeds); RB(n,kb) the same for B operands; RO(i) any other LDS read`
- `W(i) an LDS write, i the rank of its offset; W(i,g) when the stage writes through more than one address register, g that register in the order of first use`
- `LA(i) or LA(i,g) a load whose result W(i) or W(i,g) writes to LDS, LB(j) any other load, S(i) a store, each counted in the stage; BAR s_barrier`
- `M(m,n,k) an MMA: one m for the MMAs that share an A operand or an accumulator, one n for those that share a B operand or an accumulator (each numbered by the step that wrote the operand), k its place on its accumulator in the stage`

then `SCHEDULE_TEXT = (`, `    # stage s` and the quoted lines of each stage, `)`. A load is `LA(i)` (`LA(i,g)`) when `W(i)`
(`W(i,g)`) stores its result, else `LB(j)`; an MMA's `k` follows the C operand's producer, so a renamed accumulator stays one
chain; when the A and B operands do not tell the MMAs apart the note `stage s: the A and B operands do not tell the MMAs apart: they are named M(i), in their order` says so; LDS reads that feed MMAs of another stage are `RO(i)`, and the note `stage s: N LDS reads feed MMAs of another stage: they are named RO(i) (check --stages)` says so. The
JSON has `schedule` (the stage texts) and per row `step`. Refused: `--stages cuts the schedule text of --steps. fix: add --steps, or leave --stages out`; `--stages counts pipeline stages. fix: give 1 or more`; `asm2region: --stages N: the listing has M MMAs, which do not split into N stages of the same count. fix: give the number of pipeline stages of the loop body (a divisor of M), or leave --stages out`.

```
asm2region steps: frag.lst  (arch gfx942)
instructions N, waits and nops M: mma 128, lds-read 32, ...
a loop body (the last line branches back to @N)
producer: REG=POS the result of the instruction at POS, REG=POS+W from its word W on, REG=live-in no instruction in front writes it
lds: the offset of an LDS read or write as the line gives it (offset0,offset1 of a line with two count elements, not bytes); carried: the registers read from the iteration before (their producer stands behind the reader)
a row is one step: name it by its pos, an mma also by the steps its producer cells name, a load or an LDS read by its address register and offset
pos kind producer lds carried instruction
  1  lds-read  v66=live-in  2048  -  ds_read_b128 v[100:103], v66 offset:2048
  3  mma  v[96:97]=0 v[88:89]=128 v[60:63]=147  -  v[88:89] v[60:63]  v_mfma_f32_16x16x16_f16 v[60:63], v[96:97], v[88:89], v[60:63]
```

The third line is one of `a loop body (the last line branches back to @N)`, where N is the first line,
`a loop body (--loop)`, `not a loop body (the last line is no branch): nothing is carried`, `not a loop body
(the last line does not branch back to a line of the listing): nothing is carried` and `not a loop body (the last
line branches back to @N, behind the first line): nothing is carried; --slice N:LAST is the body` (also under
`--loop`). The sixth line says how to name a step: `a row is one step: name it by its pos, an mma also by the steps its producer cells name, a load or an LDS read by its address register and offset`. Behind it stand up to three more lines, each only where it holds: `not in the instruction list:
N lines (positions P, ...): every register such a line names is taken as read and the first one as written too,
so its result also stands as a read`; `branches in front of the last line: N (positions P, ...): a producer is
the last writer in the order of the lines, whichever path runs`; `the instruction list has no column of implicit
operands: SCC, VCC and M0 are followed only where a line names them`. In the table `~` is the position of a wait
or `s_nop` (a `v_nop` has a position, kind `nop`) and `-` an empty cell. The JSON has the keys `source`, `arch`, `instructions`, `kinds`, `loop`, `rows`; a row `pos`, `kind`,
`asm`, `reads`, `writes`, `lds`; a read `reg`, `producer`, `word`, `carried` (a live-in: `reg` and `producer:
"live-in"`).

The level is chosen when the source is written, and it stands literally in the generated `fx.region(...)`.
`--compiler check` (the default) writes `mode="manual", compiler="check"`, and `--hazards` the `hazards=` of
that region (without `--hazards` none is written, and the region has the default of its target;
`--hazards` with `--compiler assist` is refused). On gfx942 and gfx950 the default, `warn`, warns for each wait
or nop the compiler needs and the listing does not hold, and the compiler does not add it: a default lift emits the waits and nops of the listing only (what the first instruction needs
because of the code before the region is still added in front of the region), each line of the warning that
says `not added` names a wait or nop the binary lacks, and the compile passes: run it on a device only when no
such line is left. A check that a lift is faithful uses
`--hazards error` or the warning filter (`warnings.simplefilter("error", flydsl.RegionWarning)`, in pytest
`-W error::flydsl.RegionWarning`).
`--compiler assist` writes a `mode="manual"` region in which every `fx.rocdl.mir` is kept as written
(`kept_as_written()`): the fallback for a fragment that a `compiler="check"` region refuses.

What the tool gives:

- `<name>_region.py`: `def <name>(<live-ins>, *, name="<name>", lock=False)` (and `lds_scopes=None` with alias scopes,
  below), the region as a function. `LIVE_IN` and `LIVE_OUT` list, per value, the registers it is in at entry and at
  exit.
- `<name>_report.txt`: the live-in values with their first reader, the live-out values, the state of the
  wait counters the fragment was written for at its entry, and every line that cannot be written with the
  reason (control flow, a compare whose flag only a branch reads, a value of SCC, VCC or M0 whose writer is
  not in the fragment, ...). A line that cannot be written cuts the fragment into several regions; the
  author writes it between them.
- `<name>.expected.lst`: what the region has to emit.
- `<name>_test.py` (with `--test-kernel`): a kernel that puts a made-up value into every live-in register, for a
  compile-only check that the region emits the listing.

SCC, VCC and M0 are values to the tool. An instruction that reads one gets it by keyword (`scc=`, `vcc=`,
`m0=`); a flag that an instruction writes and a later one reads is one more item of `type=`; `s_mov_b32 m0,
s18` is a value without `out=`, and the load into LDS behind it has `m0=`. A lane mask in two scalar
registers is two placed words; a result nothing reads is placed through `out=`. A register carries a value
from its writer to its readers inside one block and one region, while nothing else writes it; where the
listing does not fit that (a carry across the back edge of a loop, a flag read behind a cut), the line is
reported and not written.

Two things the listing does not carry, and the options for them:

- **Alias scopes** (`--lds-alias apart`; `auto` picks it when the fragment loads into LDS). Without them
  the compiler needs `s_waitcnt vmcnt(0)` in front of every LDS access behind a load into LDS, each a
  `hazards=` finding of the region (added under `"fix"`; under `"warn"` and `"error"` on gfx942 and gfx950 a
  wait the binary lacks). The generated module declares one scope for the loads into LDS of the region
  and one for its LDS reads and writes, each apart from the other; `lds_scopes=` of the generated function
  takes the kernel's own scopes instead. This is a promise of the author's that nothing checks: an LDS
  read of the region does not read what a load into LDS wrote unless one of the region's own waits is in
  between.
- **The wait state behind a write of M0** (`--m0-nop`). A listing taken from inline assembly, where the load into LDS
  stands directly behind the write of its M0, is against the compiler's hazard rule for this generation, which wants
  one wait state between the two: `s_nop 0` (inline
  assembly is not seen by that rule). A `compiler="check"` region on gfx950 emits such a listing as written under
  `hazards="warn"`, with a warning that names the nop at each place and a binary without them; `"error"` refuses
  it; under `"fix"` the compiler adds the nops, and the listing is not reproduced as written. With `--m0-nop` the
  tool writes those nops into the region; they are counted in
  its report and are in `<name>.expected.lst`, so the region emits the listing plus the nops.

What the author still writes by hand: the kernel value of every live-in (`live_ins()` of the region file places it; which value of the kernel is in which
register at the entry of the region, usually a placement per value; a live-in that the region uses inside a
wider operand, such as two words of a buffer resource, is placed whole in front of the region and its words
passed; a float value is passed as `.bitcast(fx.Int32)`, as the generated calls are typed `fx.Int32`), the loop control around a lifted loop body (`--loop` leaves the branch, its compare and what only
they read to FlyDSL's loop), and the meaning of each register, which the listing does not carry. A listing
is for one target: a listing lifted for gfx942 may need further waits or nops on gfx950, so the
`compiler="check"` region warns, or with `--hazards error` fails, as it should.

The lock of a lifted region is written beside `<name>_region.py`.

### A whole kernel on registers: `tools/asm2raw.py`

`tools/asm2raw.py` lifts every kernel of a code object one to one into a `compiler="none"` kernel: its
machine instructions on the registers the code object uses, one `fx.rocdl.mir` call each, with its labels
and branches. Nothing is interpreted: LLVM disassembles each instruction and assembles its text again,
which gives the operands the way the encoder takes them and must give the bytes of the code object; the
instruction is written under the name of a code generation instruction with that encoding, from the list
that LLVM writes with `-amdgpu-fly-machine-op-list`.

```
usage: asm2raw.py [-h] --out OUT [--arch ARCH] [--func FUNC] [--llvm LLVM]
                  [--lld LLD] [--oplist OPLIST] [--emit EMIT] [--check]
                  [--built BUILT] [--compare BUILT] [--ranges]
                  [--split A:B[,C:D...]] [--lift range1[,range2...]]
                  [--hazards {warn,error,fix}]
                  code_object
```

| Option | Use |
| --- | --- |
| `code_object` | a code object (`.co`, `.hsaco`) |
| `--out OUT` | the directory for the generated files |
| `--func FUNC` | the kernel to lift; without it every kernel of the code object |
| `--llvm LLVM` | the LLVM install with the extension; `--lld LLD` the linker for `--check` (default: `bin/ld.lld` of `--llvm`, else `ld.lld` on `PATH`) |
| `--oplist OPLIST` | the list LLVM writes with `-amdgpu-fly-machine-op-list`; without it the list is written to `--out` |
| `--emit EMIT` | what to write: `ll`, `py`, or both (the default, `ll,py`) |
| `--check` | compile the kernel into a code object (`--built`, default `--out`: `<kernel>.hsaco`) and compare it with the original: the IR with `llc` and `ld.lld`, or, where `--emit` names `py` and not `ll`, the FlyDSL kernel by running `<kernel>.py` |
| `--compare BUILT` | compare the kernel `--func` with the one in a code object built another way |
| `--ranges` | list the loop ranges of the kernel `--func` and whether each can be cut and lifted (below) |
| `--split A:B[,C:D...]` | with `--emit py`: write the kernel `--func` cut at these ranges, `<kernel>.split.py` (below) |
| `--lift range1[,range2...]` | with `--split`: write these ranges as loops whose body is a `compiler="check"` region (below) |
| `--hazards warn\|error\|fix` | with `--lift`: the `hazards=` of the lifted regions, default `warn`: a wait or nop the region needs and does not hold is a warning, a compile error, or added by the compiler (below) |

What it writes into `--out`:

- `<kernel>.py`: the kernel as a FlyDSL kernel, one `compiler="none"` region, with the compile hints the
  kernel descriptor asks for (`launch_ids`, `descriptor_vgprs`, `descriptor_agprs`, `descriptor_sgprs`) in
  `COMPILE_HINTS`, the work-group size as `known_block_size`, and the assembly of each instruction as a
  comment. Run as a script, it writes the compiled code object to the path it is given.
- `<kernel>.ll`: the kernel as LLVM IR, one call of `llvm.amdgcn.fly.mir.raw`, for `llc -amdgpu-fly-machine-op`.
- `<kernel>.report.txt`: what was lifted and what was not, and with `--check` the comparison;
  `<kernel>.region.json`: with `--check`, the region report of that compile.

**A lift without `--check` verifies nothing**: the files are written and the exit status is 0 whether or not
they give the kernel back. Only `--check` and `--compare` compare. The report of the example kernel above,
compiled and lifted again with `--emit py --check` (the generated FlyDSL kernel compiled and compared):

```
shift_kernel_0: 14 instructions, 72 bytes at 0x1600
instruction identity: same
launch state: same
check: bytes same; descriptor same; note same; note counts differ (3)
other fields (reference):
  note counts: .vgpr_count: 3 -> 8
  note counts: .sgpr_count: 13 -> 16
  note counts: .agpr_count: 0 -> 4
  note: left out: 2 differences that every rebuilt kernel has
findings: 0
launch registers: s[0:2] v0 exec
undefined reads: -
```

- `instruction identity:` `same` is the same instruction bytes, the same number of instructions, and no `tail`
  finding in the region report; otherwise `DIFFERENT` with what differs.
- `launch state:` what the kernel descriptor asks the hardware for at launch: every enable bit, the user SGPR
  count, the segment sizes, the register counts, the float modes, the entry. `DIFFERENT` names the fields.
- `check:` `same` when nothing differs, else the four comparisons in one line: the instruction bytes, the
  descriptor, the metadata note and the register counts of the note, each `same` or with the number of
  differences; or why the check failed (`the FlyDSL kernel did not compile`, with its error lines).
- `other fields (reference):` every other difference of the descriptor and of the metadata note, one line
  `field: original -> rebuilt` each; what every rebuilt kernel's note says differently is left out and
  counted. Not a verdict.
- `findings:` what LLVM would have added to the kernel, with a count per kind; `launch registers:` and
  `undefined reads:` as in the region report.

The exit status of `--check` and `--compare` is 0 only if every kernel was lifted and its instruction
identity is `same`; a launch state that differs does not change it.

The parameters of the generated kernel lay the argument segment out and are read by no code. The metadata
gives an argument an offset and a size and no type the file could use, so a parameter is typed by its size:
8 bytes at a multiple of 8 are an `fx.Int64` (a pointer too), 4 bytes at a multiple of 4 an `fx.Int32`; an
argument of another size or at another offset, a gap and the rest of the segment are `fx.Int32` and `fx.Int8`
parameters named `<argument>_<offset>` and `pad_<offset>`. The example's `C: fx.Tensor, n: fx.Int32` comes
back as `arg0: fx.Int64, arg1: fx.Int32, arg2: fx.Int32`, the labels as `L_<address>`.

Not lifted, with the reason in the report: a relocatable object, an instruction that LLVM does not assemble
back to its bytes, a branch out of the kernel or through a register, a kernel whose last instruction does
not end the program, a kernel whose arguments the hardware preloads into registers, and a kernel whose
descriptor enters it elsewhere than at its symbol. A function without a kernel descriptor is not a kernel
and is only named. Lifted, with `launch state: DIFFERENT`, because no compile hint says it: the work-group
info SGPR, a private segment, and a float round mode other than 0. Lifted, and counted in a `note:` line: a
`v_mfma_scale_f32_16x16x128_f8f6f4` with bit 13 or 14 of its first word set, bits that LLVM's encoding of it
does not use and writes as 0, so that the comparison says `same (N words differ only in unused bits)`.

#### A lifted kernel cut at its loops: `--ranges`, `--split` and `--lift`

The first step of moving a lifted kernel off the none level piece by piece: a range of its instructions,
typically the hot loop, becomes a region of its own, whose binds and reads are its interface, and the code
around it stays none. The instructions stay as they are and in their order. `--ranges` lists the loop ranges
of the kernel `--func`, from the target of a backward branch to the branch, one line each with the number of
instructions and `can be cut`, `can be cut with exits: <n> regions, <k> exits` (a branch crosses a cut:
"exits", below) or the reason it cannot; a range that can be cut without exits also says `a counted loop the
lifter can write` or `not lifted: <reason>` (`--lift`, below):

```
$ python3 tools/asm2raw.py my_kernel.co --out out/ --func my_kernel --ranges
my_kernel: 28 instructions, 128 bytes at 0x1500
0x1520:0x1534  6 instructions  can be cut  not lifted: 0x152c: 's_cbranch_scc1 L_1538' leaves the loop: a region of the check level holds no branch, and a lifted loop none but its back branch
0x1538:0x1544  4 instructions  can be cut  a counted loop the lifter can write
```

`can be cut` is the verdict of the tool's own cut rules (below) but one: `the instruction list and the
compiler do not agree on what <region> writes` shows in the compile of `--split`, which can still refuse the
range for it. LLVM can still
refuse the split too, a flag read across the cut for one.

`--split A:B[,C:D...]` with `--emit py` writes `<kernel>.split.py`: the kernel cut in front of and behind each
range into the regions `part0`, `range1`, `part1`, `range2`, ... (a part without an instruction is left out),
each a `compiler="none"` region inside other code (above), values passed with `r.bind` and `r.read`.
**Without `--check` the file is written and neither compiled as it stands nor compared**; the exit status is
0 whether or not it gives the kernel back. With `--check` it compiles that file into `<kernel>.split.hsaco`,
keeps the region report as `<kernel>.split.region.json`, compares the kernel with the original as for the
whole kernel, and writes the report to `<kernel>.split.report.txt` and stdout:

```
$ python3 tools/asm2raw.py my_kernel.co --out out/ --func my_kernel --emit py --split 0x1520:0x1534 --check
my_kernel: 28 instructions, 128 bytes at 0x1500
regions: part0 (6 instructions), range1 0x1520:0x1534 (6 instructions), part1 (15 instructions)
instruction identity: same
launch state: same
register counts (reference): accum_offset 31 -> 26, granulated_workitem_vgpr_count 23 -> 21
check: bytes same; descriptor differs (2); note same; note counts differ (3)
other fields (reference):
  descriptor: accum_offset: 31 -> 26
  descriptor: granulated_workitem_vgpr_count: 23 -> 21
  note counts: .vgpr_count: 192 -> 169
  note counts: .sgpr_count: 96 -> 99
  note counts: .agpr_count: <absent> -> 61
  note: left out: 10 differences that every rebuilt kernel has
findings: 0
edge: 0
undefined reads: part1: s92 v104 a60
```

`edge: N` counts the `edge` records of the region report, instructions the compiler added in front of or
behind a region (a wait in front of the copy of a bound value is one), and lists each under it;
`undefined reads:`, there only when a register is bound to the undefined value (rule 4), names those
registers per region; `written on one way in only:` names the registers a region takes over that only some
ways into it write ("exits", below). The check fails, with `SPLIT FAILED: <why>` and exit status 1, if an
instruction differs (but for what the compiler added at the edges of the regions, or in a lifted region under
`--hazards fix`, below), or if the launch state differs (the register counts aside: `SPLIT FAILED: the launch
state differs (<fields>)`). A failed check removes `<kernel>.split.py` and
`<kernel>.split.hsaco` (a provisional rule) and keeps the report and, where the compile wrote one, the region
report; the line
ends with `; <kernel>.split.py and its code object are not kept`. The generated file states the four rules it
is written by, meant to keep the compiler from adding an instruction in a region or in front of or behind
one. They are needed and prove nothing: only `--check` shows what the compiler added.

1. What the hardware loads at launch is bound in the region that reads it first, else in the first region,
   so that the compiled kernel has the hardware load what the original has it load (an id that is enabled
   and never read, for one).
2. The kernel's last `s_endpgm` is not written: the compiler ends the kernel.
3. Every region is written with `preserves=("exec", "mode")`: the compiler saves neither around it.
4. A register the code reads that nothing wrote is bound to an undefined value, `_unwritten()`.

**What the compiler adds at the edges of the regions.** Where nothing is lifted, a split whose only
differences from the original are waits, nops and branches the compiler added in front of or behind a region,
each listed under `edge`, passes the check: exit status 0, the file and its code object are kept. The line
`instruction identity:` still says `DIFFERENT`, beside exit status 0; a line `the instructions differ only by
the N instructions the compiler added at the edges of the regions` says that the difference is those
instructions alone: read the exit status and that line. On a kernel whose loop reads a scalar its load in
front of it writes, with no wait between them:

```
instruction identity: DIFFERENT (22 bytes of 32; 8 instructions for 7)
...
edge: 1 instructions of the compiler in front of or behind a region
  edge: range1: front wait [si-insert-waitcnts]: s_waitcnt lgkmcnt(0)
the instructions differ only by the 1 instructions the compiler added at the edges of the regions
```

The comparison is strict: the rebuilt kernel must be, in the kernel's order, per region the instructions the
report lists in front of it, the region's own instructions and those listed behind it, then what stands in
no region. Each listed instruction must be of its kind (a wait an `s_waitcnt`, a nop an `s_nop`, a branch an
`s_branch`), and an added branch may only skip such additions. An instruction of the original must be the
same but for unused bits, its branch landing on its target's place. An addition that is not listed, a
listed one that is missing, one inside a region, a region moved, or another instruction fails the check with
the texts above (`the instructions differ`; `the compiler added N instructions at the edges of the regions`).
With `--lift` any `edge` record still fails it.

Which registers a region reads before it writes them, and which it writes, LLVM says: the region report of
one compile with a placeholder bound to every register the region's instructions name lists both,
`read_first` and `written` per region. In a none region the tool follows no value through the code; for a
lifted range (`--lift`, below) the lifter's value flow says what its body takes. A value a region reads is read out of
the last earlier region that writes its register. Where a region reads one half of the argument pointer
from the launch and an earlier region wrote the other half, that half alone is bound, computed from the
pointer in front of the first region.

Refused in one line, `NOT SPLIT: <why>` with exit status 1, and nothing written: a cut with exits that the
compiler cannot take ("exits", below); an instruction that ends the program in front of the kernel's last one; an instruction of
the indexed-register mode; a launch state with anything the descriptor has the hardware load besides the
argument pointer in `s[0:1]`, the work-group ids x / x, y / x, y, z and the work-item id x, or with a
rounding mode or a private segment, which no compile hint sets (`NOT SPLIT: the launch state cannot be
reproduced: ...`, naming each with its descriptor field, and the reason on every line of `--ranges`); and
what LLVM refuses in a region inside other code, in LLVM's words, such as a flag read across a cut: `NOT
SPLIT: range1: LLVM refuses: reads scc before the none region writes it (first at pos 0 ('S_ADDC_U32')): a
flag cannot be passed into a none region`. An empty or malformed `--split` argument is a usage error, exit
status 2. A kernel with a branch through a register is not lifted at all. A register that a region writes
on one path only and a later region reads is refused by LLVM when the written file is compiled: `--check`
then reports `check: the FlyDSL kernel did not compile`, `detail: range1: LLVM refuses: the value read from
s85 is neither written by the none region on every path nor bound` and `SPLIT FAILED: it did not compile;
my_kernel.split.py and its code object are not kept`.

The compile hints `launch_ids` and `descriptor_*` are not written in a split kernel (a region inside other
code refuses them): the register counts of its descriptor are the compiler's, and the report shows them
under `register counts (reference)`, not as a difference of `launch state:`.

**A cut that a branch crosses: exits (experimental).** A branch that goes to an instruction of its own region,
or to the first instruction behind it, stays a branch to a label. Any other branch is an exit of its region
(in a kernel with exits, also a branch to the first instruction behind a region that ends in an unconditional
branch): the tool cuts the regions again in front of its target until nothing changes (a piece cut again is `range1`,
`range1_2`, ... or `part1`, `part1_2`, ...) and writes the kernel in the form of "A region with exits:
places" above. `--ranges` says `can be cut with exits` of such a range, with the number of regions and of
exits, and nothing about a lift. On a kernel whose loop branches over the first instruction behind it:

```
$ python3 tools/asm2raw.py my_skip_kernel.co --out out/ --func my_skip_kernel --ranges
my_skip_kernel: 11 instructions, 48 bytes at 0x1500
0x1510:0x1520  5 instructions  can be cut with exits: 4 regions, 1 exits
$ python3 tools/asm2raw.py my_skip_kernel.co --out out/ --func my_skip_kernel --emit py --split 0x1510:0x1520 --check
my_skip_kernel: 11 instructions, 48 bytes at 0x1500
regions: part0 (3 instructions), range1 0x1510:0x1520 (5 instructions), part1 (1 instructions), part1_2 (1 instructions)
instruction identity: same
launch state: same
register counts (reference): granulated_wavefront_sgpr_count 10 -> 11
check: bytes same; descriptor differs (1); note same; note counts differ (3)
other fields (reference):
  descriptor: granulated_wavefront_sgpr_count: 10 -> 11
  note counts: .vgpr_count: 104 -> 102
  note counts: .sgpr_count: 80 -> 90
  note counts: .agpr_count: <absent> -> 0
  note: left out: 10 differences that every rebuilt kernel has
findings: 0
edge: 0
```

In the written file every region but the first stands behind a place named as the region, reads there the
registers it takes over and binds them; a branch that leaves its region is written `r.exit(place)`; an exit
to the kernel's end names the place `end`, the kernel's last statement; and no region has an `r.read`. The
loop and the region its exit goes to:

```python
    at_range1 = fx.place("range1")
    range1_s82 = at_range1.read("s82", fx.Int32)
    range1_s83 = at_range1.read("s83", fx.Int32)
    with fx.region("range1", mode="manual", compiler="none", preserves=("exec", "mode")) as r:
        mir = fx.rocdl.mir
        r.bind("s82", range1_s82)
        r.bind("s83", range1_s83)
        r.label("L_1510")
        mir("S_ADD_U32", "s83", "s83", 1)  # s_add_u32 s83, s83, 1
        mir("S_CMP_EQ_U32", "s83", 7)  # s_cmp_eq_u32 s83, 7
        mir("S_CBRANCH_SCC1", r.exit("part1_2"))  # s_cbranch_scc1 L_1528
        mir("S_CMP_LT_U32", "s83", "s82")  # s_cmp_lt_u32 s83, s82
        mir("S_CBRANCH_SCC1", "L_1510")  # s_cbranch_scc1 L_1510
    ...
    at_part1_2 = fx.place("part1_2")
    part1_2_s82 = at_part1_2.read("s82", fx.Int32)
    with fx.region("part1_2", mode="manual", compiler="none", preserves=("exec", "mode")) as r:
        mir = fx.rocdl.mir
        r.bind("s82", part1_2_s82)
        mir("V_MOV_B32_e32", "v101", "s82")  # v_mov_b32_e32 v101, s82
```

A region takes a register over where a region on a way to it wrote it. Rule 1 reads for such a kernel: what
the hardware loads at launch is bound in every region that reads it or passes it on before anything wrote
it, else in the first one. Rule 4 binds the undefined value to a register that nothing wrote on any way to
the region. A kernel whose cut has no exit is written without places, with `r.read`, as above.

A register that one way into a region leaves written and another does not (a value written on one way in
only) is taken over all the same: the region reads it at its place, and on a way that holds no value it is
bound to the undefined value, also where a region only passes it on. Only such registers are written so;
every other kernel is written as before. The report names them, `written on one way in only: range1: s85;
part2: s85`. That is right only if no write of a region is missed, so the tool checks it: in the compile
that asks LLVM what the regions read and write, the registers the instructions of a region write by the
instruction list and the ones LLVM lists under `written` must be the same, else the split is refused (`NOT
SPLIT: the instruction list and the compiler do not agree on what range1 writes: ...`).

A region that falls into the first region of a loop, where that is the only way into the loop from outside
and the region has another way on, is cut once more behind its last branch (the piece behind is `part1_2`,
...), so that the way into the loop has a region of its own: the compiler can otherwise put a block of its
own on that way, in front of the place, and the split does not compile. Not covered: a region in front whose
exit is its last instruction, and a loop entered from outside at its first region by two ways.

Refused in one line behind `NOT SPLIT:`, with nothing written:

| Refusal | The cut | Example |
| --- | --- | --- |
| `two entries` | a loop of regions is entered at two of them | `0x1508: 's_cbranch_scc1 L_1514' cannot be an exit: two entries: the loop range1, range2 is entered at range1 and at range2` |
| `two exit blocks` | a loop of regions leaves for two places | `0x1514: 's_cbranch_scc1 L_1520' cannot be an exit: two exit blocks: the loop range1, range2 leaves for part2 and for part2_2` |

and an exit to the kernel's first instruction, a region that no way reaches, a region with no way out
(`0x1018: 's_branch L_1018' ends part1, which has no way out: where the kernel has exits, every region needs a way on`), and `--lift` beside a cut with exits (`range1 0x1510:0x1520 cannot be lifted: the kernel is
cut with exits (a lifted range and exits do not go together yet)`). The first two are the loops of regions
that the compiler refuses ("A region with exits: places").

What `--check` finds beside a clean split: the compiler adds a wait at the edge of a region with exits, in
some kernels a nop or a branch. Each is listed under `edge`, and the check passes with `instruction identity:
DIFFERENT` beside exit status 0 ("What the compiler adds at the edges of the regions", above). A piece that
only an exit reaches stays where it is written (the written block order of a kernel with exits, "A region
with exits: places").

What the cut with exits gives, stated plainly: a small loop comes back instruction for instruction (a loop
tested at its top, cut as its test and its body, on gfx942 and gfx950). Cut at its hot loop, a larger kernel
now passes where the stops of the previous version were all it met: a region may read `m0` that the piece in
front writes on every way to it (unless compiled code of the kernel writes M0, "M0 from region to region"), a
value written on one way in only is taken over, a piece that only an exit reaches keeps its place, and what
the compiler adds at an edge is listed and accepted. What stays: the two loops of regions above and the
ranges that `--ranges` gives a reason for. Besides, a split still fails its check with `SPLIT FAILED: the
instructions differ` where the compiler adds an `s_dcache_wb` at the end of the program, which the region
report does not list, and a kernel the lifter reports as `NOT LIFTED: ...` (its descriptor has the hardware
preload arguments into scalar registers, `kernarg_preload_length`; an instruction branches to an address in a
register or out of the kernel) is not cut at all.

**A loop lifted to the check level: `--lift`.** `--lift range1[,range2...]` beside `--split` writes the named
ranges one level up: each becomes a loop of compiled code (`range1_goes_on = fx.Boolean(True)`, `while
range1_goes_on:`) whose body is one `compiler="check"` region, the range's instructions without its back
branch as `tools/asm2region.py` writes them, on values placed in the registers the original has them in. The
loop's condition is the result of the range's compare; the parts around it stay
`compiler="none"`, and the interface is the split's, register by register.

A range can be lifted when it is a counted loop: its last instructions are a compare of SCC and a conditional
branch on SCC back to its first instruction, and it holds no other branch; nothing behind the loop reads the
compare's flag; and `asm2region.py` can write every instruction of the body. For a range that can be cut,
`--ranges` checks two things: that it is a counted loop and that the lifter can write every instruction of its
body. Whether the lifted kernel compiles to the original's instructions is what `--split A:B --lift range1
--check` says. A range named in `--lift` that is not such a loop is refused in one line that names the instruction, before anything is written (`NOT SPLIT:
range2 0x1554:0x1564 cannot be lifted: 0x1564: 's_branch L_1554' goes back unconditionally, ...`, exit status
1). On a kernel whose first loop writes M0 directly in front of the load into LDS that reads it:

```
$ python3 tools/asm2raw.py my_loop_kernel.co --out out/ --func my_loop_kernel --ranges
my_loop_kernel: 25 instructions, 124 bytes at 0x1500
0x1524:0x154c  8 instructions  can be cut  a counted loop the lifter can write
0x1554:0x1564  5 instructions  can be cut  not lifted: 0x1564: 's_branch L_1554' goes back unconditionally, so the loop's test is at its top: a lifted loop ends in a compare of SCC and a conditional branch on SCC back to its first instruction
$ python3 tools/asm2raw.py my_loop_kernel.co --out out/ --func my_loop_kernel --emit py --split 0x1524:0x154c,0x1554:0x1564 --lift range1 --check
my_loop_kernel: 25 instructions, 124 bytes at 0x1500
regions: part0 (7 instructions), range1 0x1524:0x154c (8 instructions, lifted), part1 (1 instructions), range2 0x1554:0x1564 (5 instructions), part2 (3 instructions)
instruction identity: same
launch state: same
register counts (reference): granulated_wavefront_sgpr_count 12 -> 11
check: bytes same; descriptor differs (1); note same; note counts differ (2)
other fields (reference):
  descriptor: granulated_wavefront_sgpr_count: 12 -> 11
  note counts: .sgpr_count: 96 -> 94
  note counts: .agpr_count: <absent> -> 0
  note: left out: 10 differences that every rebuilt kernel has
findings: 0
edge: 0
lifted: range1: check, status ok, violations 0; added by the compiler: 0 waits, 0 nops, 0 copies; reported and not added: 0 waits, 1 nops
```

`--hazards warn|error|fix`, default `warn`, is the `hazards=` of the lifted regions. Under `error` the compile
is refused for a wait or nop a lifted region needs and does not hold. Under `warn` the compiler adds
nothing in a lifted region, the `lifted:` line says what the region needs (here the wait state behind the
write of M0), and `--check` wants the original instruction for instruction, as without `--lift`. Under `fix`
the compiler adds the waits and nops, `instruction identity:` is `DIFFERENT (83 bytes of 124; 26 instructions
for 25)`, and the last lines of the report name what was added:

```
lifted: range1: check, status ok, violations 0; added by the compiler: 0 waits, 1 nops, 0 copies; reported and not added: 0 waits, 0 nops
  added: range1: s_nop 0
the instructions differ only by the 1 instructions the compiler added in the lifted regions
```

Where the instructions differ only by what the compiler added in the lifted regions (nothing removed, and the
added instructions exactly those the `added:` lines name), the check says so in a line `the instructions
differ only by the N instructions the compiler added in the lifted regions`, passes (exit
status 0) and keeps `<kernel>.split.py` and the code object; any other difference, a launch state that
differs or an `edge` record fails it. `--lift` or `--hazards` without `--split`, and `--hazards` without
`--lift`, is a usage error, exit status 2. Limits:

- Only counted loops are lifted: a loop tested at its top, or one whose condition is a per-lane mask, is not.
- A result of the body that nothing uses shows only at `--check`: the instruction is kept as written, and the
  compile fails with `... is kept as written, but no result of it is used and the instruction would be removed`.
- A lifted region beside none regions needs a build whose LLVM extensions accept a check region that reports
  its hazards (`hazards="warn"`) beside `compiler="none"` regions.

### The kernel around lifted regions (provisional names)

`tools/asm2kernel.py lift` lifts a whole kernel from its code object into a FlyDSL kernel of lifted regions
(`compare` and `kernarg` check the rebuilt kernel against the original). It writes every piece as
`compiler="check", hazards="fix"`. Where the compile of the kernel fails because a check region holds
register copies the compiler added, the error ends with the option to lift again with: `--piece-mode
<piece>=assist` makes that piece a manual region with every instruction kept as written, and the listing
then differs by the copies (`manual-keep` is refused with the line to write);
`--manual BLOCK:FIRST:LAST` makes a stretch of a block a manual region of its
own. The whole-kernel lifter is experimental: reversing a whole kernel is done at the none level
(`compiler="none"`) by `tools/asm2raw.py`, above. The supported tool is `tools/asm2region.py`, a fragment lifted
into a `compiler="check"` region, for hot loops. Known limits of the whole-kernel lifter:

- A listing alone can merge two functions without a message: when the front function ends in `s_trap`, a
  `s_swappc_b64` that does not return or a branch that is always taken, and the next function starts at the
  address its own branch goes to, the second is read as a label of the first, and `--func` then fails with a
  wrong text. A code object, or a listing with `--meta` (the function symbols come from the ELF), is not
  affected. In a listing alone a tail jump between two functions also reads the second as dead code.
- An ELF given as `--meta` that does not belong to the listing renames the function.
- `lift -` (the listing from standard input) without `--meta` fails with a bare `FileNotFoundError`.
- Kernels it does not handle fail with an error of the lift or of the compile: a dead value that LLVM merges
  between a kill and a later loop, dispatch arm or loop latch; kernels that name `s32` or `s100`-`s101`
  beyond what the build places; a register asked to be in two places (`two-places`).

Apart from the first, each of these fails with an error or changes nothing in the output.

A whole kernel lifted from its listing reads its arguments and its LDS by offset. Three things give it the
entry the listing assumes; their names are provisional:

- `fx.rocdl.kernarg_segment_ptr()`: the argument segment's address as an `fx.Int64`, the SGPR pair the
  kernel descriptor loads (`s[0:1]` when no other user SGPR comes first); no instruction of its own. As a
  2-register live-in: `fx.Vector.from_elements([kp.to(fx.Int32), (kp >> 32).to(fx.Int32)], fx.Int32)`.
- The compile hint `keep_hidden_args=True`: the hidden arguments (block counts, group sizes, remainders,
  global offsets, grid dimensions) are in the segment and in the metadata, so the runtime fills them, also
  when no IR reads them. Without it LLVM leaves them out of such a kernel, and a lifted `s_load` of
  `hidden_block_count_x` reads past the segment: wrong output, and every region check passes. Only the
  segment size and the metadata change, no instruction.
- The compile hint `static_lds_size=<bytes>`: the kernel's static LDS (`group_segment_fixed_size`), instead
  of dynamic `launch(smem=)`. Refused for a kernel that allocates LDS with `SharedAllocator`, whose
  allocations LLVM would place over the declared bytes.

A loop whose test is computed at the end of its body (a do-while, the shape LLVM emits) is written with the
body in the condition: `while (state := trip(state))["more"]: pass`, where `trip` runs one trip and returns
the carried values and the test, which may be the `Boolean` of an `fx.rocdl.mir` compare. The loop then keeps
its own counter, with no guard in front and no counter of FlyDSL's. A name the condition assigns with `:=`
needs a value before the loop. A branch on the SCC result of an `fx.rocdl.mir` compare that is in the same block as the
branch (the loop test above) is a branch on that SCC (`s_cmp_lg_u32 s3, 0` then `s_cbranch_scc0` / `s_cbranch_scc1`),
with no lane mask in between; with other control flow between the compare and the branch it is the lane mask form
(`s_cselect_b64`, `s_and_b64 ..., exec`, `s_cbranch_scc1`).

### EXEC, lanes that are off, the FP mode and the rest of the ABI (provisional names)

LLVM owns EXEC; these give a lifted kernel what the listing does with it. All names are provisional:

- `if fx.rocdl.lane_in_mask(m):` runs the block on the lanes of the 64-bit mask `m` that are on
  (`s_and_saveexec_b64`, EXEC & `m`): an `fx.Int64` from `fx.rocdl.mir`, the two words of an SGPR pair as an
  `fx.Vector[fx.Int32, 2]`, or a Python `int`. An explicit `s_mov_b64 exec, m` ... restore is this `if` when
  `m` has no lane that is off, which holds at the top level of a kernel launched with whole waves;
  `s_mov_b64 exec, -1` there is the end of the `if`. `fx.rocdl.exec_mask()` is EXEC as an `fx.Int64`.
- Lanes that are off: outside whole-wave mode LLVM defines a value only on the lanes that computed it. Inside
  `fx.rocdl.strict_wwm(v)` every instruction that computes `v` runs with all lanes on, and a lane that is off
  recomputes its own value. What it held before the branch, which a listing's `v_readlane`, DPP or
  `v_writelane` on such a lane relies on, is `fx.rocdl.set_inactive(new, old)` inside that `strict_wwm`;
  `fx.rocdl.writelane(value, lane, old)` writes one lane. A store on lanes that are off has no form.
- FP mode, compile hints named as the descriptor fields: `float_denorm_mode_32`, `float_denorm_mode_16_64`
  (0 to 3), `ieee_mode`, `dx10_clamp` (bools). FlyDSL's default is `3`, `True`, `True`; a listing written for other
  values computes other results under it, so set the hints that the listing's kernel descriptor has.
- User SGPRs: `fx.rocdl.dispatch_ptr()`, `queue_ptr()`, `dispatch_id()` (each enables its SGPR, used or not);
  `fx.rocdl.workitem_id_packed()` is `v0` with x, y, z packed; `fx.block_idx.y` / `.z` enable the
  work-group ids. Scratch: `seg = fx.rocdl.private_segment(nbytes)`, then `seg.load(offset, type)` /
  `seg.store(value, offset)` (`fx.rocdl.mir` cannot name a `scratch_*` instruction). Data in the code object:
  `fx.rocdl.global_constant(data)` is the address of the bytes, reached with `s_getpc_b64`.
- VGPR indexing (`s_set_gpr_idx_on s, gpr_idx(SRC0)` / `gpr_idx(DST)`) is a dynamic index of an `fx.Vector`
  with a uniform index: `v[n]`, and `vector.insert` with a dynamic position.

## The lock

A build of a locked region whose lock file does not exist yet writes the file and goes on, with one line on
stderr (no warning): `region lock: <path> did not exist; wrote it with <n> lines for <k> region[s]. Later builds are compared with it.` A lock file
that has no section for the region (another arch, shape or configuration) takes it the same way; its present
sections are compared as always. The line on stderr: `region lock: <path> had no section for <k> region[s] of this build; added <n> lines. Later builds are compared with it.` When the file locks the region under other names
only, the line names them and says where a value that changes from build to build belongs (below).
`FLYDSL_REGION_LOCK=compare` writes nothing, for a build that must not change the checkout, such as a CI run:
a missing file or section fails (`region lock check failed`, `has no section`), and the section is made by a
build without it. `tools/region_report.py --lock` says the same of a report: `[key] not in the lock file.
fix: give --lock the lock of the kernel this report is of, or write the section with a build under
FLYDSL_REGION_LOCK=update.`

`fx.region(..., lock=True)` keeps the region in a lock file and compares it on a compile, on a disk-cache
hit, and on a later call in the same process when something the check of the stored report reads changed
since its last check that passed: the lock file, `FLYDSL_REGION_LOCK`, `FLYDSL_REGION_REPORT`, the warning
filters, what the kernel declares. A later call with none of them changed is not checked again, and gives no
`RegionWarning` again; a check that failed is repeated on every call. The file is `<source file>.regions.lock`,
beside the source file that contains the `with fx.region(...)` statement: for a region written in a helper
module that is the helper module, not the file of the kernel. `FLYDSL_REGION_LOCK=update` rewrites the file;
a file that would not change is left untouched, so a lock file that says at its head that a change of the `~` lines
fails the check keeps that sentence until an update changes one of its sections; the check follows the table
below, not the comment. Under `update` the locks are recorded, not checked, and the
compile says so in one line on stderr: `FLYDSL_REGION_LOCK=update is set: the region locks of this compile
were recorded in <source file>.regions.lock, not checked`. The line comes once per compile request that has a
locked region, so once per call of the jitted function under `update`. Never edit a lock file by hand. A
change of LLVM or of FlyDSL that changes the instructions of a locked region fails its lock as an edit of the
region does: read the diff, then rewrite the lock with `FLYDSL_REGION_LOCK=update`.

What a lock compares:

| | |
| --- | --- |
| compared as emitted | the order, opcodes, immediates; the waits and nops the author wrote; the registers the author planned (`register_place`, `register_value`, `out=`); every register of a `compiler="check"` region |
| compared as values | a register nobody planned. It is written `v%3`, `s%0`: the value with that number, by first appearance in the part. The lock holds which value feeds which instruction, not the register number, so an edit elsewhere that only renumbers registers does not fail it |
| compared as added | what the compiler added: its waits and nops, and its copies between unplanned registers (`~` lines). A copy is compared without its register numbers. When they differ from the locked ones the compile goes on and one `flydsl.RegionWarning` names each change, whatever `hazards=` of the region says; when the lock check fails for another reason, the changes are part of its error. In a part whose instructions are not the locked ones they are compared without their places. The `~` lines of a region locked under `"fix"` are gone when it is compiled under `"warn"` or `"error"` on gfx942 and gfx950: that is such a difference, and a warning (under `"error"` a need inside the region is the error before it). Needs that were not added are not written into the lock |

A lock holds what the build that wrote it emitted. Where `hazards="fix"` merges or tightens waits the author
wrote, the lock holds the rewritten line, and the same source compiled under `"warn"` or `"error"` (which emit
them as written) does not match it, and the other way round: write the lock under the `hazards=` value the
region is compiled with.

The `~` lines can change with the code in front of the region. A load that is still pending when the region
begins (a scalar load in front of the loop, say) is waited for inside the region, where its value is first
read, so an edit outside the region that changes what is pending changes them. The compile goes on with one
`flydsl.RegionWarning`: `region lock: what the compiler added changed; the instructions, their order and the
waves per SIMD are as locked`, then per section `[<section>] what the compiler added changed (41 locked, 42
now):` and `+ s_waitcnt lgkmcnt(0) after position 8 (...)`. To make it an error, use the warning filter
(section "Errors"). A wait written in front of the loop or in front of the region kept the `~` lines as
locked on the kernel measured here, a flash-attention kernel migrated to two manual regions (gfx942, compile
level):

| written in front of the loop | `fx.rocdl.s_nop(0)` written in front of the loop too |
| --- | --- |
| nothing | the warning: one wait more in region `qk` (`+ s_waitcnt lgkmcnt(0) after position 8`) |
| `fx.rocdl.s_waitcnt(lgkmcnt=0)`, lock rewritten with it | no warning; the added wait is in region `qk` with and without the `s_nop` |
| `fx.rocdl.s_waitcnt(lgkmcnt=0)` in the loop, in front of the region, lock rewritten with it | no warning; the `~` lines of `qk` are those of the build without either edit |

A wait written in the loop runs in every iteration. If the change is intended, rewrite the lock with
`FLYDSL_REGION_LOCK=update`.

`lock="literal"` compares every register and every copy as emitted. `lock="digest"` keeps one line per part,
`= digest sha256:<64 hex> lines=<n> waits=<w> nops=<p> copies=<c>`, the sha256 of the lines a `lock=True` part compares and the counts
of its `~` lines: a difference names
the part (`part <p>: differs from the digest the lock holds (<n> lines locked, <m> now), and a digest keeps no
lines. fix: to see the lines, lock the region with lock=True and rewrite the lock with
FLYDSL_REGION_LOCK=update`), and a failed check of such a lock shows every part as a digest (`a digest lock
keeps no lines, so the parts are shown as digests. fix: to see the lines, lock the region with lock=True and
rewrite the lock with FLYDSL_REGION_LOCK=update`). A changed count of the `~` lines is the `RegionWarning` of what the
compiler added, with the counts instead of the lines (`nops: 1 locked, 0 now`); a `~` line that only moved is
not seen. A digest line without the counts is read, its counts are not compared, and an update adds them. `lock=True` and `lock="digest"` of the same code are no change. Format 4 is format 3
with digest parts and `lds_waves=`; a format 3 file is read as it is.

```
# FlyDSL region lock, format 4. ...

[gemm_kernel_0/hot@gfx942#339c3ec5-8d1f02aa]
# b_preshuffled=True
: 0
ds_read_b128 v%[1:4], v%0 offset:16384
: 0.then.0
~ s_waitcnt lgkmcnt(0)
v_mfma_f32_16x16x16_f16 v[64:67], v%[0:1], v%[2:3], v[64:67]
: 1
global_store_dwordx4 v%0, v[64:67], s%[0:1]
@ mma
: 1+1
s_barrier
```

- A section is `<kernel>/<region>@<arch>#<signature digest>-<configuration digest>`. The second digest
  covers every plain constant (numbers, strings, booleans, `None`, and tuples, lists and dicts of them) the
  kernel function reads from the function that makes it, so two kernels made by one factory with
  different arguments have a section each; the comment line lists them. This means one section per shape
  when the shape is such a constant: a lock written for one problem size does not cover another, and a
  compile for a size without a section adds one (with `FLYDSL_REGION_LOCK=compare` it fails). A constant that only a
  helper captures is not seen: give such builds different region names. A value that changes from build
  to build, such as an instruction order, goes in a module-level table: it is not part of the name, so an
  edit of it is compared with the lock. When the file locks the region under other names only, the
  stderr line of the added section, and with `FLYDSL_REGION_LOCK=compare` the `has no section` error, list
  them and say this. Both, and the error for a section whose arch alone changed, say `what changed in the key:
  <change>; <change>`, each change one of `the arch (locked A, now B)`, `the kernel's signature (digest locked a,
  now b)`, `the constant N (locked o, now n)`, `a new constant N=v` and `the constant N is gone (locked v)` (a value of over 40 characters by name only;
  without the text of the locked constants, `the constants (digest locked a, now b)`). A
  `no longer matches` error whose key did not change says `the key is the same (signature, constants and arch did
  not change), so the difference comes from the region's source, the compile hints or the compiler`.
- A second comment line, `# occupancy: vgprs=.. agprs=.. sgprs=.. lds=.. waves=.. lds_waves=..`, records the registers
  and the LDS of the whole kernel and the waves per SIMD that its registers allow when the lock was written.
  Only the waves are compared: a compile whose registers allow another number fails the lock check with a
  line that names both: the register count of the kernel crossed a threshold, which changes throughput
  although no locked line changed. The limit that the LDS of one launch sets is not in the lock: one lock
  holds for every work-group size the kernel is launched with; `lds_waves=` records what the LDS of the
  compile that wrote it allowed, and is never compared. A lock whose `waves=` is a number the LDS
  limited fails this check once; rewrite it with `FLYDSL_REGION_LOCK=update`.
- Two neighbouring instructions that changed places, and nothing else, are reported as `swapped:
  positions 17 and 18`; where unplanned registers make the values behind them numbered anew, the line
  says that nothing else changed. Without planned registers the value names of the part shift with any
  other change, which then reads `operands changed` at each position, or `removed` and `added`.
- `: <name>` begins a part; `@ <name>` marks a nested region; `= check` (the section of a `compiler="check"`
  region) or `= literal` says that every register of the section is compared as emitted.
- The value names are per part: that a value entering a part is the one another part defined is not locked.
- A lock file of another format is a `RegionError` that says to rewrite it with `FLYDSL_REGION_LOCK=update`.
- `lock=True` or `lock="literal"` on a region written `mode="auto"` is an error. So is a lock on a region without
  `mode=` that the kernel's own mode makes `"auto"`: a `flydsl.RegionError` that names the line of the `with`,
  `region "qk": lock=True on a region that is "auto" in this kernel: mode= is not written and the kernel's mode is
  "auto", so the compiler orders this code and the lock has nothing to keep. fix: write mode="manual" on the
  region, or leave lock= out.` A locked region that a switch
  (the `region_mode` hint or `FLYDSL_REGION_MODE`) sets to `"auto"` is not compared with its lock: one line per
  region, `region "qk": lock not compared: FLYDSL_REGION_MODE ("*=auto") makes the region auto. fix: compare the
  lock on a build without FLYDSL_REGION_MODE.`, on stderr for the variable and a `flydsl.RegionWarning` for the hint. `FLYDSL_REGION_LOCK=update` under such a switch is a `RegionError`; the lock file is left as it is.

## Environment variables

| Variable | Effect |
| --- | --- |
| `FLYDSL_REGION_MODE` | overrides the modes: `manual`, or `*=auto,mma=manual`; the values are `auto` and `manual`; `*=auto` also switches regions written `mode="manual"` (section "Modes") |
| `FLYDSL_REGION_LOCK` | `update` rewrites the region locks instead of checking them; `compare` checks them and writes none: a missing file or section is an error |
| `FLYDSL_REGION_REPORT` | a directory that keeps the region report of every compile |
| `FLYDSL_DUMP_IR=1`, `FLYDSL_DUMP_DIR` | not of region modes, used with them: the IR and ISA dumps (`17_final_isa.s` is written also when the region check fails); dumping bypasses the disk cache |
| `FLYDSL_GPU_ARCH`, `COMPILE_ONLY=1` | not of region modes, used with them: compile for another target (`gfx950`), launch nothing |
| `FLYDSL_RUNTIME_CACHE_DIR` | not of region modes, used with them: the JIT cache; a new directory makes every kernel compile again |

## Errors

Every one is a `flydsl.RegionError` (a `DSLCompileError`) raised by the compile; no binary is returned or
cached. One error carries every finding of the kernel. An `fx.rocdl.mir` op that LLVM refuses is a plain
`DSLCompileError` with LLVM's text, also on the external code-generation path (`FLYDSL_COMPILE_LLVM_DIR`). A
register-plan item with the result `unchecked` (nothing verified the placement after allocation) is not passed:
in a kernel with at least one `compiler="check"` region it is a finding of the `RegionError`; otherwise the
report lists it apart from the passed items. A finding that lets the compile pass is a
`flydsl.RegionWarning` (a `RuntimeWarning`, exported next to `flydsl.RegionError`): a wait or nop under
`hazards="warn"`, a `compiler="check"` region that the `region_mode` hint sets to `"auto"`, a name in `FLYDSL_REGION_MODE`
that is no region, a locked region that the `region_mode` hint sets to `"auto"` (its lock is not compared), a change of what
the compiler added against a lock (the instructions as locked), a note of a lock update. To make it an error:
`warnings.simplefilter("error", flydsl.RegionWarning)`, in pytest `-W error::flydsl.RegionWarning` or
`filterwarnings`, or, for a wait or nop, `hazards="error"` in the source. `python -W` and `PYTHONWARNINGS` cannot name the category:
Python resolves it before the package can be imported, prints `Invalid -W option ignored: invalid module name:
'flydsl'` and goes on. There `-W error::RuntimeWarning` makes an error of every `RuntimeWarning`, a `RegionWarning`
among them, and `PYTHONWARNINGS=error:region:RuntimeWarning` makes an
error of every `RuntimeWarning` whose text begins with `region` (a `RegionWarning` is a `RuntimeWarning`), the lock
warnings among them; a warning whose text begins `the region_mode hint:` does not match (`FLYDSL_REGION_MODE`
gives no warning for a region it switches: its lines go to stderr). A compile that fails with a `RegionError` gives no wait or
nop warning, also across the kernels of one launch (the errors of all its kernels come before any warning): that
warning comes only when the compile passes, so making the wait or nop warning an error cannot hide a `RegionError`. A
`RegionWarning` given before code generation (a switch that sets a `compiler="check"` region to `"auto"`, a
switch name that is no region) comes before any check: made an error, it stops the compile there.

| Check | Meaning |
| --- | --- |
| `order: reordered` / `duplicated` / `created` / `moved out of the region` | the emitted order of a part is not the written one |
| `moved` | an instruction-level op is in another block, loop or region than it was written in, or instruction selection put it in front of one written before it |
| `removed` | an instruction-level op of manual-mode code is in no emitted instruction |
| `shape` | the region holds control flow other than `if` / `else` and loops with one exit |
| `one-block` | a region begins and ends in different blocks and the LLVM in use has no `fly-region-spans.patch` |
| `sched-hint` | a scheduling hint reached the code generator in manual-mode code (one written through the DSL is stopped earlier, see below) |
| `loop-fence` | a loop that holds manual-mode code lost the metadata that keeps code motion off it |
| `hoist` | the flag of `hoist=True` stands on a region that is not `mode="manual"` at level `assist` (`region 1 has the flag 8 (its arithmetic may leave a loop), which is for a manual region that is not exact: the flag is ignored`). FlyDSL refuses such a region at the `with` line, so it comes from IR written by hand; nothing leaves the region |
| `exact` | an instruction of a `compiler="check"` region is arithmetic, was added by the compiler, or is the copy of a placement |
| `added:` | a pass added a wait or nop in a `compiler="check"` region it should have left alone: a defect of the compiler, not of the source. One case comes from the source: on gfx942 and gfx950 a 64-bit shift by a register (`V_LSHLREV_B64_e64`, `V_LSHRREV_B64_e64`, `V_ASHRREV_I64_e64`) whose amount is in the last register of a block of eight (`v7`, `v15`, ...) with the next register unused gets a fix-up from the compiler (a wait and two `v_swap_b32`), and under `"warn"` / `"error"` that wait is this violation: put the amount in another register. A second: the wait of an `fx.memory_fence` in the region is the compiler's, and under `"warn"` / `"error"` on gfx942 and gfx950 it is this violation (`added: 's_waitcnt lgkmcnt(0)' was added by the compiler in a region that is emitted as written` for an acquire fence of the work-group; a `Release`, `AcqRel` or `SeqCst` fence of the work-group has a second violation behind it, `added: 's_waitcnt_lds_direct' was added by the compiler in a region that is emitted as written`: `s_waitcnt_lds_direct` is a wait inside the compiler without an encoding (the point where the wave waits for the loads into LDS; the compiler turns it into a `s_waitcnt vmcnt` or drops it), not an instruction that can be written); under `hazards="fix"` or in `compiler="assist"` code the region compiles and the report lists that wait as the compiler's |
| `written-wait:` | a wait the author wrote was changed or is gone; the message gives the written and the emitted text: a defect of the compiler, not of the source |
| `unassigned` | a register defined in a `compiler="check"` region has no placement |
| `plan: ...` | a placement, group or cap of the register plan was not met |
| `a compiler="check" region needs a wait or nop that is not written` | under `hazards="error"`: the compiler needed a wait or nop in the region that the author did not write (on gfx942 and gfx950 none is added) |
| `region lock check failed` | a locked region differs from its lock in what it compares as emitted or as values, or in the waves per SIMD; the instructions are named and a diff follows, and a change of what the compiler added is listed with them |
| `fly.mir.raw: none region <id>: ...` | LLVM refused an instruction of a `compiler="none"` region, what a whole kernel of that level reads at launch or declares, or a value bound to or read from a region inside other code (section `compiler="none"`) |
| `fly.mir.raw: none region <id>: the read of <register> stands in the block ... that is also reached from code outside the none regions, the block %loop.exit.guard` (or `%irr.guard`), with the note `two exit blocks: ...` (or `two entries: ...`) | a loop of `compiler="none"` regions with exits leaves for two places (`two exit blocks`) or is entered at two of its regions (`two entries`): the compiler leaves or enters such a loop through a block of its own, and a read at a place cannot stand behind it. Write the loop with one place it leaves for and one region it is entered at, or as one region ("A region with exits: places") |

Trace-time errors (before anything is compiled) follow Python's rule: an unknown or removed keyword, or an argument of
the wrong type, is a `TypeError`; a wrong value is a `ValueError`. They are: a region name that does not match `[A-Za-z_][A-Za-z0-9_-]*`;
a `mode` other than `"auto"` or `"manual"`; a `compiler` other than `"assist"`, `"check"` or `"none"`, or one written
without `mode="manual"`; a `hazards` other than `"warn"`, `"error"` or `"fix"`, or one written without `mode="manual",
compiler="check"`; `None` for `mode`, `compiler` or `hazards`; a `lock` that is not `False`, `True`, `"literal"` or `"digest"` (`region lock must be False, True, "literal" or "digest", got <v>. fix: pass one of them, or leave lock= out`), or `lock=True` / `lock="literal"`
on a region written `mode="auto"` (on a region without `mode=` that the kernel's own mode makes `"auto"` a
`flydsl.RegionError`); a switch value other than `auto` or `manual`; an `"auto"` region inside manual-mode
code; a region, branch, loop or inline asm inside a `compiler="check"` region; a scheduling hint (`fx.rocdl.sched_group_barrier`,
`sched_barrier` with a mask, `sched_mfma` and the like) written in manual-mode code outside
`drop_hints_in_manual()` (section "Regions"); a string as an operand of
`fx.rocdl.mir` outside a `compiler="none"` region, or `keep=False` on one inside a `compiler="check"` region;
a `hoist` other than `True` or `False`, or `hoist=True` on a region that is not `mode="manual"` at level
`"assist"`. A spelling of earlier builds
(`mode="exact"`, `padding=`, the hint `region_modes`, the old name of `fx.rocdl.mir`) is an error that gives the line
to write instead. The errors of a `compiler="none"` region follow.

A `compiler="none"` region has errors of its own. While it is traced: `hazards=` or `lock=` on the region, a
switch that names it, a region inside it, the region inside another region, a label defined twice (each a
`ValueError`); a keyword of `fx.rocdl.mir` there, an operand that is neither a `str` nor an `int` (a
`TypeError`); an `int` that does not fit 64 bits (a `ValueError`); the errors of `r.bind` and `r.read` (a
`TypeError` or `ValueError` at the call; section "A region inside other code"); the errors of `fx.place`,
`place.read` and `r.exit` (a `TypeError` or `ValueError` at the call; "A region with exits: places"). When the region ends or a
value is bound or read, with the line of the statement: a statement in it other than `fx.rocdl.mir`,
`r.label`, `r.bind` and `r.read` (also at the next instruction or label; one whose op has no line of its own
with the line written behind it), a string operand that is neither a register nor a label of the region (a
`DSLCompileError`). When the kernel is complete, with the line: an exit that names no place and a statement
that is never reached (a `DSLCompileError`), a read at a place that compiled code falls into or that no region
reaches (a `flydsl.RegionError`). When the kernel is compiled, with the line: a region inside other code in a kernel that a
switch makes `"manual"`, and every refusal of LLVM (a `flydsl.RegionError`). A `ValueError`: a target other
than gfx942 and gfx950; the compile hint `keep_hidden_args` on a kernel that is one region, which it would add
code in front of; a hint of the whole-kernel form (`launch_ids`, `descriptor_vgprs`, `descriptor_agprs`,
`descriptor_sgprs`) with a wrong value (a `TypeError` when its type is wrong: not a dict, not a string of axis
letters, not a bool, not an int), on a compile without such a kernel, or on a kernel whose none region
stands inside other code.

## Limits

- Targets: gfx942 on the device, gfx950 compile only. On a device the repository gate runs four tests: one
  `fx.region` per level (`"assist"` with a register plan, `"check"` of `fx.rocdl.mir` lines with a written
  wait; `tests/unit/test_region_mode.py`), a kernel-level manual add (the same file) and a loop driven by an
  `fx.rocdl.mir` compare (`tests/unit/test_rocdl_mir.py`). The larger device evidence, the lifted and tuned
  kernels, is from acceptance runs recorded outside the repository. On gfx1250 a `"manual"` region keeps its
  order and dual-issue pairing is kept out of it, and the padding instructions of that target (`s_delay_alu`,
  `s_clause`, `s_set_vgpr_msb`, the `v_nop` of WMMA co-execution) are the compiler's padding to the checker:
  in a `compiler="check"` region each one the compiler adds is a line of the `hazards=` warning or error, with
  no call to write.
- gfx1250: a `"manual"` region with a branch on a per-lane value (`if tid < n:`) is refused with `order:
  moved out of the region: ... s_wait_xcnt 0x0` and `... v_cmpx_gt_i32_e32 ...`. The emitted code is in the
  written order; the checker does not yet know the compare that is fused with the write of the lane mask.
  A branch on a wave-uniform value (`if wave == w:`) works there.
- A region fixes its own instructions, not the `auto` code around it: a placement, the fences and the
  region's own ops are part of the same function, so the code outside a region can come out differently
  with the region than without it.
- A loop with a second exit cannot be inside a region.
- `hoist=True`: experimental; compiled on gfx942 and gfx950, and the repository's tests do not run it on a
  device. Only the instruction that defines a placed value, or an anchored value that only the anchor reads,
  is held in the loop, not what it reads. The producer of an anchored value with a second reader, or of one
  that reaches the anchor through a copy, is not held: it can leave, and a copy into the anchor's register
  stays in the loop. Anchor or place such a value in front of the loop. Manual-mode
  code outside a region (a `manual` kernel) cannot ask for it. Not every instruction that left is listed
  (section "The report").
- The check that a placed value lives exactly as long as planned is not implemented.
- `compiler="none"`: on gfx942 and gfx950 only; any other target is refused when the kernel is compiled. On
  the device, `tests/unit/test_region_none_device.py` runs two small kernels on gfx942;
  `tests/unit/test_region_none_mixed_device.py` holds four kernels with regions inside other code (one
  writes EXEC, with and without `preserves=`), each compared on the device with an ordinary kernel. On gfx950
  a kernel compiles, and no output was checked. The same file compiles for gfx942 a region that writes a
  field of the mode register with `S_SETREG_IMM32_B32`, with and without `preserves=("mode",)`, and checks
  `saved` and `edge` (`save`, `wait` in front, `nop`, `restore` behind; only the `wait` under `preserves=`):
  compiled, not run on the device.
- `compiler="none"` inside other code: not inside another region, not in a kernel that a switch makes
  `"manual"`; no instruction that ends the
  program or branches through a register, no flag passed in and no indexed-register mode in the region, no
  write of, or bind to, the stack or frame pointer the kernel keeps for itself, no value of SCC of kept code
  across a region that writes SCC (section "A region inside other code").
- `compiler="none"` with exits (`fx.place`, `place.read`, `r.exit`): experimental, the form `tools/asm2raw.py
  --split` writes, compiled on gfx942 and gfx950 and not run on a device by the repository's tests. No loop
  of regions with two entries or two exit blocks, no `compiler="check"` region with exits, no `--lift` beside
  exits, no save of EXEC or the mode register around the region, not under a branch taken per lane. The
  compiler can still add a wait, a branch or a nop at the edge of such a region (listed under `edge`). The
  kernel keeps the written block order, also for its compiled code (a branch more where that code has
  control flow, the loop alignment on gfx950), and nothing checks the emitted order.
- M0 passes from region to region only in a kernel whose compiled code writes no M0 anywhere: the check is
  per kernel, not per path ("M0 from region to region").
- `compiler="none"`: the code is not checked against the hazards and waits the hardware needs: what the
  compiler would have added is in the report, and nothing makes it an error. Nothing checks the code against
  the launch either (the work-group size, the arguments it loads).
- `compiler="none"`: no compile hint turns on the work-group info SGPR or a private segment, and none sets a
  float round mode; there is no argument preload (`tools/asm2raw.py` does not lift a kernel that uses it).
