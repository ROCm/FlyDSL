---
orphan: true
---

<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 FlyDSL Project Contributors -->

# Region modes (experimental)

A kernel, or a span of it, can say that the order of its instructions is the author's. In such
**manual-mode code** the instruction order written in the source is the emitted order; the compiler still
adds the waits and nops the code needs and allocates the registers nobody placed. The compiler checks after
code generation that it kept the written order, and a compile that did not is an error that names the
instruction. The feature is a proof of concept on gfx942 and gfx950, and
section "gfx1250" says what compiles there; it needs the LLVM extensions listed in
`thirdparty/llvm-build-info.json`, and it may change or be removed without a deprecation period.

| Piece | Where |
| --- | --- |
| `ScheduleRegion(name, *, mode="auto" \| "manual")` | `flydsl.expr.rocdl.experimental.inst` |
| `ScheduleRegion.drop_hints_in_manual()`, `ScheduleRegion.current_mode()` | the same module |
| compile hint `region_mode`; `FLYDSL_REGION_MODE` | `python/flydsl/expr/region.py` |
| the region report, `flydsl.RegionError`, `flydsl.RegionWarning` | `python/flydsl/compiler/region_report.py` |
| `tools/region_report.py` | prints kept reports as tables |
| register placement (`reg.register_place`, `reg.register_value`) | [`register_allocation.md`](register_allocation.md) |
| examples | `examples/experimental/region_modes/` |

`tools/region_report.py` exits 0 when every region is ok, 1 on a violation or a report it cannot read (one
line, no traceback), and 2 only on a usage error.

Which FlyDSL feature works, warns or is refused in manual-mode code: section
[FlyDSL features in manual-mode code](#flydsl-features-in-manual-mode-code).

## Modes

| Mode | Of | What the author decides | What is checked |
| --- | --- | --- | --- |
| `"auto"` | kernel, region | nothing; the region is only named in the report | nothing. The two ends of the region are scheduling boundaries, so the code differs from the same kernel without it |
| `"manual"` | kernel, region | the order of the instructions | every instruction-level op is emitted once, in the block it was written in, in the written order |

An instruction-level op is what the author wrote as one instruction: a memory access (`fx.copy` of one atom, a
load or store of a pointer or tensor), an MMA (`fx.gemm` of one atom, or the ROCDL MMA op it lowers to), a
wait, a nop or a barrier. Arithmetic is not (section "What the compiler still does in manual-mode code"). A
`fx.copy` or `fx.gemm` over several atoms is several instructions in the order the compiler expands it, which a
manual region does not place. Write one per atom, on slices of one atom (`src[None, i]`).

```python
from flydsl.expr.rocdl.experimental.inst import ScheduleRegion

with ScheduleRegion("hot", mode="manual"):
    ...
```

Supplying a name selects region modes. Without a name, `ScheduleRegion()` uses
instruction scheduling with its existing `priority`, `max_priority` and `force` arguments.
Use the two forms in separate blocks. Mixing their arguments or nesting one form
inside the other is an error.

The name matches `[A-Za-z_][A-Za-z0-9_-]*`. Leave `mode=` out for the kernel's
mode: `None` is refused there. A helper traced twice declares its region twice; the second is named
`<name>.2`, the third `<name>.3`, and so on.

The kernel's default mode is the compile hint `region_mode` (`"auto"` unless set). `ScheduleRegion` overrides it
for the code in the block. A kernel compiled with `region_mode="manual"` is manual-mode code as a whole,
outside its regions too; the loads of the kernel's arguments stay the compiler's there.

### Switching modes without editing the kernel

The compile hint `region_mode` and the environment variable `FLYDSL_REGION_MODE` override the modes in one
grammar: `"manual"` sets the kernel default, `"*=auto,mma=manual"` the default and single regions by name.
A `region_mode` hint passed to `flyc.compile[hints](launch, *args)` applies only to that compilation.
The deferred form `flyc.compile[hints](launch)` still sets defaults on the launch.
`FLYDSL_REGION_MODE=*=auto` overrides even named hints. Names in the same environment setting
still win, so `*=auto,mma=manual` keeps `mma` manual. After these overrides, the first match wins:

1. its name in a switch (`FLYDSL_REGION_MODE=qk=manual`);
2. `*=auto` (or the bare `"auto"`): every region is `"auto"`, also one written `mode="manual"`, so one switch
   gives the compiler's build of a migrated kernel;
3. the mode written on the region;
4. the kernel default, `*=manual` (or the bare `"manual"`) among them, for a region written without `mode=`.

The values are `auto` and `manual`; any other value is a `ValueError`. A switch that names no region of the
compile is a `ValueError` in the hint and a `flydsl.RegionWarning` in `FLYDSL_REGION_MODE`, which every kernel
of the process sees:

```
FLYDSL_REGION_MODE: no region is named 'qk'; the regions of this compile are: hot, tail. fix: name one of them, or drop 'qk' from FLYDSL_REGION_MODE
```

The mode is part of the JIT cache key: a switch compiles the kernel again.

## Regions

```python
for k in range(0, n, 2):
    with ScheduleRegion("hot", mode="manual"):
        fx.copy(...)                               # emitted in the order written here
        if wave == w:                              # a branch on a device value
            fx.copy(...)
        with ScheduleRegion("mma", mode="manual"):      # a region of its own, inside "hot"
            ...
```

- An `"auto"` or `"manual"` region may hold branches (`if`, `if` / `else`), loops and other regions. An
  `"auto"` region inside manual-mode code, a kernel or a region, is rejected at trace time:

  ```
  region "mma" is "auto" inside the "manual" region "hot", which is not supported: make the outer code "auto" and its hand-ordered parts "manual" regions
  ```

- Such a region is checked and reported as its **parts**: one per basic block, named by its place in the
  structure of the source and not by a compiler block number.

  | Name | Part |
  | --- | --- |
  | `0`, `1`, ... | the blocks of a sequence, in order |
  | `<n>.then.<m>`, `<n>.else.<m>` | the arms of the branch that ends part `<n>` |
  | `<n>.loop.<m>` | the blocks of a loop that is element `<n>` of a sequence; for a loop with its test at the top `<n>.loop.0` is the test and `<n>.loop.1` the body |
  | `<name>+<k>` | the k-th stretch of a block after a region nested in it |

  Every `if` also makes parts where its paths join, often empty, and identical tails of two arms are merged
  before the check: consecutive numbers are not always consecutive stretches of code. Write a shared tail
  once, behind the branch.
- Inside a part the instruction-level ops are emitted in the written order. Between parts the compiler lays
  out the blocks and writes the branch and lane-mask instructions; those are in no listing. Every part is
  emitted once.
- A loop is emitted in the shape it is written. `for i in range(...)` has its test at the top and keeps it
  there: one compare, and one branch back per iteration more than the rotated loop the compiler makes outside
  a region. `fx.range(unroll=...)` and `unroll_full=True` have no effect in manual code, and a
  `flydsl.RegionWarning` at the loop's line says so:

  ```
  fx.range(unroll=4) is written in "manual" code (the kernel's region_mode, or the enclosing ScheduleRegion), where loops are emitted as written: the loop is not unrolled and unroll=4 has no effect. fix: drop unroll=4, or write the copies of the body yourself, for example with range_constexpr
  ```

  In an `"auto"` region, and on a loop whose body is a region, they have no effect either, and nothing warns.
  To repeat a body at trace time, write `fx.range_constexpr`: then the loop variable is a Python int and the
  body is straight-line code of one part.
- The control flow has to be made of `if` / `else` and loops with one exit. Anything else is the violation
  `shape`, which names the block.
- A region that is the body of a loop, rather than the loop, keeps the loop's control out of the region: the
  usual form for a hot loop (example `02-gemm_hot_loop.py`).

### Scheduler hints in manual-mode code

A scheduling hint (`fx.rocdl.sched_group_barrier`, `fx.rocdl.sched_barrier` with a mask, `fx.rocdl.sched_mfma`,
`sched_vmem`, `sched_dsrd`, `sched_dswr`) asks the compiler to move instructions, and in manual-mode code the
written order is final. Such a call there is a `ValueError` while tracing:

```
fx.rocdl.sched_mfma is a scheduling hint, and it is written in "manual" code (the kernel's region_mode, or the enclosing ScheduleRegion), where the written instruction order is final. fix: drop the hint and write the instructions in the order you want; for a helper shared with "auto" code, wrap its call in "with ScheduleRegion.drop_hints_in_manual():".
```

`fx.rocdl.sched_barrier(0)`, a plain scheduling boundary, is accepted in manual-mode code and has no effect
there.

A helper shared with `"auto"` code that emits hints is called inside `with ScheduleRegion.drop_hints_in_manual():`
(also `from flydsl.expr.region import drop_hints_in_manual`). In the block a hint traced in manual-mode code is
dropped, and one traced in `"auto"` code is emitted as without the block, so the helper's other callers get the
same code. Put the block around the call of the helper only: a hint written elsewhere in the region is still
refused.

```python
with ScheduleRegion("hot", mode="manual"):
    with ScheduleRegion.drop_hints_in_manual():
        shared_load_step(...)                  # its sched_group_barrier calls are dropped here
```

A helper can also ask for the mode of the code it is traced in: `ScheduleRegion.current_mode()` is `"auto"` or
`"manual"`, the mode of the innermost region, else the kernel's.

## What the compiler still does in manual-mode code

- **The schedulers do not move arithmetic, but its content is the compiler's.** In manual-mode code an index
  or address computation, a compare or a select is not moved by the schedulers. Its place relative to the
  instruction-level ops is not checked: the IR vectorizer can merge the arithmetic of two independent steps
  into packed instructions (`v_pk_mul_f32`, `v_pk_add_f32`) and emit them at the later step, behind an
  instruction-level op written between the two. Seen on gfx942: MFMA, softmax step 0, MFMA, step 1 is emitted
  as MFMA, MFMA, steps 0 and 1; the report still says `ok` in its `order` column, which is the order of the
  instruction-level ops. A dependent chain came out as written, also on gfx942. What the compiler may still do
  to arithmetic: fold it, merge two identical ones, rewrite it into other instructions, and move a rewritten
  part out of the region (an address that depends on the loop counter is split into a part computed before the
  loop and an increment in it; cheap arithmetic of a branch arm may be computed before the branch). This also
  holds for the address arithmetic inside a single-atom `fx.copy`: it is emitted at the copy, in the region.
  Arithmetic that ends up outside the part it was written in is counted per region (`relocated` in the summary
  row and in the report) and listed; it is never an error.
- **What the compiler does not do in manual-mode code**, and the author does:

  | The compiler does not | Write instead |
  | --- | --- |
  | hoist loop-invariant arithmetic out of a loop that holds manual-mode code (the outer loops too) | compute it before the loop |
  | keep a constant in a register across the loop: it is materialised in front of each use | count the moves in the listing; a constant that costs too much is a reason to end the region in front of its use |
  | merge arithmetic that two branch arms share | compute it once before the branch |
  | fuse neighbouring LDS reads or writes into a wide one (`ds_read2_b64`), or neighbouring stores | write the wide access |
  | reorder arithmetic and loads for the wait counters | write the loads first, and producers apart from their readers (all compares, then all selects) |

  A loop that holds manual-mode code is fenced: the kernel line of the report names it (`fenced loops bb.5`),
  and the compiler moves nothing out of it.
- **What is written is emitted.** A memory access, a wait, nop or barrier, or an MMA of manual-mode code that
  the compiler merges with an identical one, deletes because its value is unused, or fuses with a neighbour
  into a wider access is the violation `removed`. A memory access or target intrinsic that is in another block
  than it was written in is the violation `moved`. Both name the instruction and the part. A pointer load or
  store, or a read through a buffer resource or a transposing read (made by a copy atom or written as a
  `fx.rocdl` op), that the front end merges or deletes before the code generator sees it (two identical
  accesses, two accesses in the arms of an `if` / `else`, a load whose value nothing reads) is counted instead
  of named; such a read is counted under its op name (`'rocdl.raw.ptr.buffer.load'`):

  ```
  removed: 'load.as1': 2 written in region "body", 1 reached code generation: the front end merged two into one (two accesses in the arms of an if / else become one behind the branch, at a selected address and, for a store, with a selected value; two identical accesses become one), or deleted one whose value nothing reads. fix: write a merged access once (behind the branch for the arms of an if / else); use the value of a deleted one, or leave that access out.
  ```

  A read that instruction selection builds again at the instruction that uses its value, and emits there behind
  an op written after it, is the violation `moved`, for example the first LDS read of a loop body whose
  register fragment is carried around the loop. Other target intrinsics (a thread index, a register placement,
  a math function) are arithmetic to this check: two identical ones may become one. Not detected: such an
  intrinsic that a pass moves to another block while losing track of where it was written. Instruction
  selection puts loads on one base whose offsets are close beside each other, but not a load written in
  manual-mode code: such a load is emitted where it is written.
- **Waits and nops are added.** LLVM adds the `s_waitcnt` and `s_nop` the final order needs. The report lists
  them apart from the instructions, with `origin: "compiler"`; one the author wrote (`fx.rocdl.s_waitcnt(...)`)
  has `origin: "author"`. A wait the author writes stays as written, and LLVM adds what is still needed after
  it; a strict one, such as `vmcnt(0)` in front of the readers of two staggered loads, replaces the
  per-consumer waits LLVM would have added (`vmcnt(2)`, then `vmcnt(0)`) and serializes the loads. In a
  migrated kernel delete the pipeline waits the kernel wrote for the scheduler's order; keep only those that
  carry a promise of yours, such as the wait in front of a barrier.
- **Barriers are kept.** `fx.rocdl.s_barrier()` is deleted by LLVM when the work-group has one wave, except in
  manual-mode code, where it is emitted.
- **Registers** nobody placed are the allocator's choice and change when anything else in the kernel changes.
  The report gives the register footprint of each part (`vgprs`, `agprs`); the listing shows the registers
  each instruction uses.

### Placements in manual-mode code

A value or fragment placed with `reg.register_place` or `reg.register_value` (from
`flydsl.experimental.register_allocation`; see [`register_allocation.md`](register_allocation.md)) inside
manual-mode code stays where it is written, in the written order of the region, like any instruction-level op
around it. What a placement asks for is described in `register_allocation.md`; the listing of the report shows
the registers each instruction got. Example `02-gemm_hot_loop.py` places the accumulators, the A and B
fragments and the copy fragment. The gfx950 unit test checks the registers used by memory accesses
and the A and B operands of each MFMA in the listing.

```python
reg.register_place(mma_frag_C, reg.rocdl.VGPR32, start_idx=0)
reg.register_place(mma_frag_A, reg.rocdl.VGPR32, start_idx=64)
```

A placed value carried around a loop, such as an accumulator in VGPRs, can be in other registers across the
back edge, in manual-mode code as outside it (see the limitations in `register_allocation.md`): in example 02
the last MFMA of the loop body writes one accumulator to other registers, and the first one reads it there. A
placed value that is used again where it was made costs a copy at the placement, as it does outside a
region. The occupancy line of the report shows what the placed registers cost.

## The report

Every kernel that has manual-mode code or a region gets a report. It is on the compiled function:
`compiled.region_reports()` gives `{kernel symbol: report}`, and `compiled.region_report_text()` prints each
report as `tools/region_report.py` does (`listing=True` adds the instructions).

```python
compiled = flyc.compile(launch, a, b, c, compile_only=True)
(report,) = compiled.region_reports().values()
print(compiled.region_report_text(listing=True))
```

A compile also keeps it as JSON, `<kernel>.<arch>.regions.json`, when `FLYDSL_REGION_REPORT` names a
directory. Compiles of the same kernel name and target share this exported filename, so the last write
wins. Use `compiled.region_reports()` for the report of a particular build. Each compilation checks its own
temporary reports before exporting them. A compile that fails a region check keeps its report too,
with what failed. A check that only the front
end makes is an item of `violations` of the region part or of the kernel,
`{"check": "removed", "message": "..."}` (an access the front end merged or deleted) or
`{"check": "complete", ...}` (a report that does not cover the source, or no report at all), and the status is
`"violation"`. A call that the JIT cache answers compiles nothing: it checks the report stored with the
compiled kernel again, with the same errors and warnings as a compile, and keeps it in that directory too.
`flydsl.compiler.region_report` reads and prints the files (`load_report`, `format_report`).

```bash
FLYDSL_REGION_REPORT=/tmp/regions python3 my_kernel_test.py
python3 tools/region_report.py /tmp/regions                 # every report in the directory
python3 tools/region_report.py /tmp/regions/gemm_kernel_0.gfx942.regions.json --listing
```

A directory that holds no `*.regions.json` is an error of the tool, which says where the reports are or why
the compile wrote none: a compile writes one only for a kernel with manual-mode code or a region, and none
when it stops before code generation.

### The text

The first line names the kernel, the target, the LLVM, the kernel's mode and the fenced loops. The second line is the occupancy of the whole kernel:

```
registers 150 VGPRs, 0 AGPRs, 20 SGPRs, LDS 16384 bytes (static LDS only): 3 waves per SIMD (registers allow 3, LDS allows 4)
```

The number of waves a SIMD holds follows from the highest register the kernel uses, anywhere in it (on
gfx942: 512 registers per SIMD, in steps of 8 per wave, AGPRs counted with the VGPRs), and from its LDS. One
register past a threshold costs a whole wave on every SIMD, which no line of a region shows; `occupancy` in the
JSON has the same numbers. The LDS in that line is the static LDS of the kernel only.

Then one row per part:

| Column | What it holds |
| --- | --- |
| `region` | `region "<name>" (<file>:<line>)`, with `part <name>` for a region of several parts; a manual-mode block outside regions is `block bb.N` |
| `mode` | `auto` or `manual` |
| `block` | the compiler's block that holds the part |
| `status` | `ok`, or `VIOLATION` |
| `insts` | the instructions of the part |
| `waits`, `nops` | `written+added`: by the kernel source, by the compiler |
| `copies` | the compiler's copies between registers |
| `vgprs`, `agprs` | the register footprint of the part |
| `relocated` | arithmetic written in the part and emitted elsewhere |
| `order` | the result of the order check |

A region in the text of the report and of its messages is named `region "<name>" (<file>:<line>)`: the file
name and the line of its `with` statement (`(<file>:<line>)` in the quotes of this page stands for it). A
region whose line is unknown is named by its name alone. When a row has an order result, the line `order: of
the instruction-level ops only; arithmetic between them is not checked and can be merged or emitted behind an
op written after it` stands under the table.

Under the table, each only where it has something to say:

- the block `allowed, no action:` lists the number of folded or merged instructions per part and the
  arithmetic emitted outside its original part. These changes leave the status `ok`.
- per part, the order findings (`moved out of the region`, `reordered`, `duplicated`), each with the
  instruction, and the instructions the compiler added to the part (`created`), which are listed and are never
  a violation;
- with `--listing` (or `listing=True`), the instructions of each part with their source lines, where `~` marks
  a wait or nop the compiler added. The summary counts register copies.

### Lines that warn

Each of these is printed with the report and repeated as a `flydsl.RegionWarning`; the status of the region
is unchanged, and an auto region gets none.

- A load into LDS in manual-mode code (including a whole kernel) with an integer address, in a kernel with two or
  more LDS variables: a later LDS read that has an alias scope of its own, as LLVM gives each LDS variable, does
  not wait for it. The warning begins `a load into LDS written in a manual region has no alias scope` and ends
  `fix: give the load a scope: make its LDS address an offset of its variable (fx.add_offset on the variable's
  pointer, not inttoptr); the compiler then adds the wait a read needs, and none where your own s_waitcnt vmcnt
  already covers it`. JSON: `regions[].unscoped_lds_loads`.

### The JSON

One object per kernel: `kernel`, `arch`, `llvm`, `kernel_mode`, `fenced_loops`, `status`, `violations`,
`relocated`, `occupancy`, and `regions`, one entry per part:

```json
{"id": 3, "name": "hot", "part": "0.then.0", "parent": 2, "mode": "manual", "block": "bb.5",
 "status": "ok",
 "order": {"result": "ok", "removed": [], "moved_out": [], "reordered": [], "duplicated": [], "created": []},
 "violations": [],
 "listing": [{"pos": 0, "k": 7, "asm": "ds_read_b128 v[30:33], v2", "src": "...", "ir": "..."}],
 "added_lines": [{"after_pos": 9, "asm": "s_waitcnt lgkmcnt(0)", "origin": "compiler", "for_pos": 10}],
 "added": {"waits": 1, "nops": 0, "copies": 0}}
```

`status` decides: any value but `"ok"` is a violation, and the items whose `result` is not `"ok"` say why. A
nested region has entries of its own, with `parent`. A manual-mode block of a kernel without regions is an
entry without `id`. `added_lines` holds the waits and nops of a part, each with `origin` `"author"` or
`"compiler"`; one the compiler added has `for_pos`, the index in `listing` of the instruction it was added for.

Two more keys are at the top level:

- `tagged` is `true` when the instructions of the kernel carry the tags the order check reads; with `false` the
  order of a manual region cannot be checked, and the region is a violation.
- `accesses` counts the loads and stores through a pointer that reached the code generator, one entry per
  region and kind: `{"region": 1, "kind": "load.as3", "count": 32}`. A kind is `load.as<address space>` or
  `store.as<address space>`; region 0, where it appears, is the code outside every region. A read or write
  through a buffer resource is not counted here, so the list can be empty; the front end counts such reads
  itself, in the module it hands to LLVM.

## Migrating a kernel off scheduler hints

A kernel that orders its hot loop with scheduler hints (`sched_group_barrier`, `sched_mfma` and the like, or
`sched_barrier` fences) asks the compiler for an order and gets one close to it. A manual region writes the
order in the source instead: the emitted order is the written one, checked on every compile.

The examples show the steps on small kernels:

| Example | Shows |
| --- | --- |
| `01-written_order.py` | on gfx950, move the A1 load across the first CDNA4 BF16 MFMA. Compare both manual orders with one auto baseline and check all three against FP32 |
| `02-gemm_hot_loop.py` | `hot` and `tail` share the same two-stage GEMM loop. The last stage skips eight global loads |

### The steps

1. **Keep a reference.** Compile the kernel as it is, keep its output, and keep the listing of the hot loop
   (put an `"auto"` region around the loop body to have it in the report, or read the ISA dump of
   `FLYDSL_DUMP_IR=1`).
2. **Make every op one instruction.** Slice one-atom views once, before the loop; then `fx.copy(atom, src, dst)`
   on a one-atom slice is one `ds_read`, `ds_write` or `buffer_load`, and `fx.gemm` on rank-1 slices one MFMA.
   A fragment whose first mode is nested, such as the accumulator's `(4, 1)`, is indexed `frag[(None, 0), m,
   n]`. Write each access once and use its value.
3. **Write the order.** Put each instruction-level call on its own line. Example 02 prepares the views and
   offsets before each region, then interleaves `fx.copy`, `fx.gemm` and `fx.gpu.barrier()` in issue order.
   The Python loops in `tile_pair` expand at trace time. Only the outer K loop in the kernel runs on the GPU.
   The example checks load and MFMA counts. The gfx950 unit test checks operand registers, LDS read
   dependencies and K order for each accumulator.
4. **Hints out, region in.** Delete the hints and fences of the loop body, and write the body in a
   `with ScheduleRegion(name, mode="manual"):` block. A helper that the loop shares with other code keeps its hints
   for the other callers: call it inside `ScheduleRegion.drop_hints_in_manual()`, or let it ask
   `ScheduleRegion.current_mode()`.
5. **Work off what the compiler does not do in manual-mode code** (the table above): compute loop invariants
   before the loop, compute arithmetic that branch arms share once, write wide LDS accesses yourself, delete the
   pipeline waits the kernel wrote for the scheduler and keep only those that carry a promise of yours.
6. **Compare.** The report of the region says `manual`, status `ok`, order `ok`. `FLYDSL_REGION_MODE='*=auto'`
   compiles the same source with every region `"auto"`: the compiler's build of the migrated kernel, for the
   instruction count, the waits and the run time. Compare the output with the reference on a device.

## Environment variables

| Variable | Effect |
| --- | --- |
| `FLYDSL_REGION_MODE` | overrides the modes: `manual`, or `*=auto,mma=manual`; the values are `auto` and `manual`; `*=auto` also switches regions written `mode="manual"` (section "Modes") |
| `FLYDSL_REGION_REPORT` | a directory that keeps the region report of every compile, and of every call the JIT cache answers |
| `FLYDSL_DUMP_IR=1`, `FLYDSL_DUMP_DIR` | not of region modes, used with them: the IR and ISA dumps (`17_final_isa.s` is written also when the region check fails); dumping bypasses the disk cache |
| `FLYDSL_GPU_ARCH`, `COMPILE_ONLY=1` | not of region modes, used with them: compile for another target (`gfx950`), launch nothing |
| `FLYDSL_RUNTIME_CACHE_DIR` | not of region modes, used with them: the JIT cache; a new directory makes every kernel compile again |

## Errors

A kernel whose manual-mode code does not keep what the source declares is a `flydsl.RegionError` (a
`DSLCompileError`) raised by the compile; no binary is returned or cached. One error carries every finding of
the kernel. It begins with `region check failed: ` and the kernel line of the report, then one block per region
part, `region "<name>" (<file>:<line>) (manual, bb.5):`, with one line per finding. The error has the report as
`exc.report`.

| Check | Meaning |
| --- | --- |
| `order: reordered` / `duplicated` / `moved out of the region` | the emitted order of a part is not the written one; an instruction the compiler added to a part (`created`) is listed in the report and is never a finding |
| `moved` | an instruction-level op is in another block, loop or region than it was written in, or instruction selection put it in front of one written before it |
| `removed` | an instruction-level op of manual-mode code is in no emitted instruction |
| `shape` | the region holds control flow other than `if` / `else` and loops with one exit |
| `one-block` | the begin and the end of a region do not pair up in one block: the region begins inside another region, ends without its begin, or begins in a block and does not end there (an op the compiler turns into a loop of its own, such as reading the element of a vector at an index that is not a constant, splits the block) |
| `sched-hint` | a scheduling hint reached the code generator in manual-mode code (one written through the DSL is stopped earlier, section "Scheduler hints in manual-mode code") |
| `loop-fence` | a loop that holds manual-mode code lost the metadata that keeps code motion off it |

A report that lacks a region the source declared, or has it with another mode, was written for other code: a
`RegionError` that says to compile with the LLVM build that goes with this FlyDSL.

A missing region report raises `RegionError`. Check that the LLVM build includes the matching FlyDSL
extensions. FlyDSL configures these extensions per compilation and rejects `amdgpu-fly-*` switches in
`llvm_options`. Use `region_mode` or `ScheduleRegion` to select scheduling modes.

### Warnings

A finding that lets the compile pass is a `flydsl.RegionWarning` (a `RuntimeWarning`, exported next to
`flydsl.RegionError`): an unroll request in manual code, a name in `FLYDSL_REGION_MODE` that is no region, and
the lines of section "Lines that warn". The JIT checks every kernel report in a launch before issuing LDS
warnings. Treating these warnings as errors cannot hide a region violation from another kernel in the launch.

To make it an error: `warnings.simplefilter("error", flydsl.RegionWarning)`, in pytest `-W
error::flydsl.RegionWarning` or `filterwarnings`. `python -W` and `PYTHONWARNINGS` cannot name the category:
Python resolves it before the package can be imported, prints `Invalid -W option ignored: invalid module name:
'flydsl'` and goes on. There `-W error::RuntimeWarning` makes an error of every `RuntimeWarning`, a
`RegionWarning` among them.

### Trace-time errors

Before anything is compiled, Python's rule applies: an unknown keyword, or an argument of the wrong type, is a
`TypeError`; a wrong value is a `ValueError`. They are:

| Error | Message |
| --- | --- |
| a region name that does not match `[A-Za-z_][A-Za-z0-9_-]*` | `region name must match ^[A-Za-z_][A-Za-z0-9_-]*$, got '1st'` |
| a `mode` other than `"auto"` or `"manual"` | `region mode must be one of auto, manual, got 'fast'` |
| `mode=None` (a `TypeError`) | `region "hot": mode=None is not a mode: leave it out for the kernel's mode` |
| an `"auto"` region inside manual-mode code | `region "mma" is "auto" inside the "manual" region "hot", which is not supported: ...` (in a manual kernel: `inside a "manual" kernel`) |
| a scheduling hint written in manual-mode code outside `drop_hints_in_manual()` | `fx.rocdl.sched_mfma is a scheduling hint, and it is written in "manual" code ...`; for `sched_barrier` with a mask the head is `fx.rocdl.sched_barrier with a mask` |
| a switch value other than `auto` or `manual` | `FLYDSL_REGION_MODE: the mode of region 'mma' must be "auto" or "manual", got 'fast'`; for the kernel default `a kernel's mode must be "auto" or "manual"`; a part without `=` in a list `expected name=mode, got 'mma'` |
| a switch that is not a string (a `TypeError`) | `the region_mode hint: expected a string such as "manual" or "*=auto,mma=manual", got ...` |
| a name in the `region_mode` hint that is no region of the compile | `the region_mode hint: no region is named 'qk'; ...` (in `FLYDSL_REGION_MODE` a `RegionWarning`) |

## gfx1250

Everything in this section was checked by compiling for gfx1250.

What works in a `"manual"` region on gfx1250:

- WMMA through `fx.gemm`, with one `fx.copy` per atom (a bf16 fragment of 16 values is two 128-bit loads).
- TDM loads into LDS, LDS loads, and buffer and global loads and stores.
- Runtime loops (`fx.range`) and loops written with `fx.range_constexpr`.
- VGPR placement (`reg.rocdl.VGPR32`) with `reg.register_place` and `reg.register_value`.
- The padding the compiler adds there (`s_delay_alu`, `s_clause`, `s_set_vgpr_msb`, `v_nop`, `s_wait_alu` and the
  waits) is listed like the waits and nops on gfx942 (`added_lines`), not as `created` instructions. Where it
  stands outside the region it is not reported as moved out of it.
- A barrier in a work-group of one wave is kept: `s_barrier_signal` and `s_barrier_wait`.
- A per-lane branch such as `if tid < n:` can end a region part. When the integer comparison fuses with
  the update of the EXEC mask, the checker accepts the fused compare immediately before the branch outside
  the part's end marker in the same block. It still checks the loads and stores in each part.

Known limits:

- The checker does not report a `ds_load_tr*`, an async load into LDS or a cluster load that the code generator
  merges or deletes (`removed`), or that instruction selection puts out of the written order (`moved`). A
  `ds_load_tr*` that the front end merges or deletes is counted like any read.
- VOPD dual issue is not formed in manual code.
- `02-gemm_hot_loop.py` uses MFMA and requires a CDNA target.

## Limits

- Targets: gfx942 and gfx950 on device; for gfx1250 see section "gfx1250".
  `tests/unit/test_region.py` checks the GEMM hot loop on gfx950 at compile time.
  `scripts/run_tests.sh` runs example 01 on gfx950 and example 02 on gfx942.
- A region fixes its own instructions, not the `"auto"` code around it: a placement, the fences and the region's
  own ops are part of the same function, so the code outside a region can come out differently with the region
  than without it. Compare the build with and without the region (`FLYDSL_REGION_MODE='*=auto'`).
- A loop with a second exit cannot be inside a region.
- A kernel that is manual as a whole (the compile hint `region_mode="manual"`, not a region) is refused on
  kernels with loads the front end fuses or with a divergent branch: write regions around the hot loops instead.
- The content and the place of arithmetic stay the compiler's in manual-mode code, and the `order` column does
  not see them (section "What the compiler still does in manual-mode code").
- Library code inside a manual region (`fx.coop.BlockReduce`, whose scalar LDS reads LLVM merges) fails with
  `removed`: write the wide access yourself, or end the region around the call.
- On gfx1250 the written order costs registers: the VGPR count rises against a build with scheduler hints.
- A wait the compiler adds for a given load cannot be switched off.
- The addresses `fx.copy` computes inside itself cannot be placed.
- A copy atom state carried through a runtime loop (`a = a.set_value(...)` in `for k in range(n)`) does not
  compile: it is a `DSLCompileError`.
- The limits of register placement itself: [`register_allocation.md`](register_allocation.md#limitations).

## FlyDSL features in manual-mode code

What happens when code that uses a FlyDSL feature sits in a region: one row per feature, one column per kind of
code (no region at all, a `mode="auto"` region, a `mode="manual"` region). Every cell was compiled; none ran on
a device. The cells were compiled for gfx942, and seven groups (LDS, loads into LDS, copy atoms, MFMA,
scheduling hints, waits written by the author, the one-wave barrier) were compiled again for gfx950 with the
same result.

The words in a cell:

| Word | Meaning |
| --- | --- |
| works | It compiles and the code is what it is outside a region. Instructions may differ in order, and a few `s_nop`, `s_mov` or `s_waitcnt` may appear or go at the edges of a region. A written order is not a difference. |
| differs | It compiles, and the code has one difference an author needs to know; see the note. |
| no effect | It is accepted and does nothing: the code is the same with and without it. |
| warns | It compiles with a `RegionWarning`. |
| RegionError | The compile reaches machine code and the region check fails. |
| error | A trace-time error (`ValueError`, `TypeError`, `DSLCompileError` or `NotImplementedError`). |

| Group | Feature | No region | auto | manual |
| --- | --- | --- | --- | --- |
| memory | pointer load and store `A[i]`, integer address arithmetic | works | works | works |
| memory | `fx.copy`, one atom (`BufferCopy32b`) | works | works | works |
| memory | `fx.copy`, several atoms | works | works | differs [1] |
| memory | tiled copy from `make_tiled_copy_tv`, no `pred=` | works | works | works |
| memory | tiled copy with `pred=` | works | differs [2] | differs [2] |
| memory | `make_layout`, `make_view`, slice made inside the region (no load) | works | works | works |
| memory | `atomic_add` | works | works | works |
| memory | LDS reads and writes through `SharedAllocator` | works | works | differs [3] |
| memory | load into LDS (`fx.copy` with `BufferCopyLDS32b`), LDS address from `fx.add_offset` | works | works | works |
| memory | load into LDS, LDS address an integer | works | works | warns [4] |
| arithmetic | `maxnumf`, `exp2` with fast math, `select`, `.to()`, `shuffle_xor` | works | works | works |
| arithmetic | lane ops: `readfirstlane`, `ballot`, `ds_bpermute` | works | works | works |
| arithmetic | `fx.gemm`, one MFMA (16x16x4 f32) | works | works | works |
| arithmetic | `fx.gemm`, several atoms | works | works | differs [1] |
| control flow | `range_constexpr`, `const_expr` (unrolled while tracing) | works | works | works |
| control flow | runtime `for` inside the region | works | differs [5] | differs [5] |
| control flow | region written inside the body of a runtime `for` | works | differs [5] | differs [5] |
| control flow | runtime `while` | works | differs [5] | differs [5] |
| control flow | `fx.range(..., unroll=4)` | works | no effect [6] | warns [6] |
| control flow | runtime `if` on a lane value | works | works | works |
| control flow | `return` inside a runtime `if` | error [7] | error [7] | error [7] |
| control flow | `return` that is decided while tracing | works | works | works |
| control flow | plain Python helper function | works | works | works |
| control flow | calling another `@flyc.kernel` from a kernel | no effect [8] | no effect [8] | no effect [8] |
| synchronization | `fx.barrier` | works | works | works |
| synchronization | `memory_fence` | works | works | works |
| synchronization | `s_waitcnt`, `s_nop`, `s_barrier` written by the author (128 threads) | works | works | works |
| synchronization | `s_barrier` in a work-group of one wave | works | works | differs [9] |
| synchronization | `s_setprio` | works | works | works |
| scheduling | `sched_group_barrier`, `sched_barrier` with a mask, `sched_mfma` | works | works | error [10] |
| scheduling | `sched_barrier(0)` | works | works | no effect [11] |
| scheduling | a hint inside a helper, the call wrapped in `ScheduleRegion.drop_hints_in_manual()` | works | works | works |
| scheduling | inline asm (`v_cvt_off_f32_i4`) | works | works | works |
| registers | `reg.register_value(..., start_idx=)` | works | works | works |
| compile hints | `waves_per_eu` | works | works [12] | works [12] |
| compile hints | `llvm_options` | works | works [13] | works [13] |
| debugging | `fx.printf` | works | works | RegionError [14] |
| nesting | a region written inside a manual region (the column is the inner mode) | works | error [15] | works |
| nesting | a region written inside an auto region (the column is the inner mode) | works | works | works |

Notes:

1. Section [Modes](#modes): one `fx.copy` per atom on `src[None, i]` and `dst[None, i]`, one `fx.gemm` on a
   rank-1 slice such as `d[None, m, n]`.
2. With `pred=` the address arithmetic moves from the VALU (`v_mad_u64_u32`, `v_lshl_add_u64`) to the SALU
   (`s_mul_i32`, `s_add_u32`). The result is the same.
3. Section [What the compiler still does in manual-mode code](#what-the-compiler-still-does-in-manual-mode-code):
   two LDS writes and two LDS reads stay four instructions (`ds_write_b32`, `ds_read_b32`).
4. Section [Lines that warn](#lines-that-warn).
5. Section [Regions](#regions): a loop is emitted in the shape it is written. Without a region LLVM unrolls it
   (in the kernel measured: 19 loads for a `for`, 18 for a `while`; in a region 1 load).
6. Section [Regions](#regions): `unroll=` has no effect in a region; manual code warns, except for `unroll=1`.
7. NotImplementedError: `return` inside an `if` whose condition is a runtime value is not supported. It is the same
   outside a region.
8. The kernel that is called compiles to an empty kernel (`s_endpgm` only), its stores are gone, and nothing is
   printed. It is the same outside a region. To reuse code, write a plain Python function.
9. Section [What the compiler still does in manual-mode code](#what-the-compiler-still-does-in-manual-mode-code):
   barriers are kept in a work-group of one wave (block 64).
10. Section [Scheduler hints in manual-mode code](#scheduler-hints-in-manual-mode-code).
11. Section [Scheduler hints in manual-mode code](#scheduler-hints-in-manual-mode-code): the LLVM IR holds the
    call, the final code is the same with and without it.
12. Accepted. In the kernel measured the code was the same with and without it, so its effect on generated code is
    not shown here.
13. Accepted. Whether the option (`enable-post-misched=false` in the kernel measured) changes the code is not shown
    here.
14. RegionError: the code that `fx.printf` calls was written in the region and a pass moved it out. Move the
    `fx.printf` outside the manual region.
15. Section [Regions](#regions).

**A kernel that is manual as a whole** (`region_mode="manual"` and no region) behaves as the manual column, except:
the kernel arguments are read with two `s_load_dwordx2` where the other code uses one `s_load_dwordx4`; a runtime
`if` is a RegionError (`order: moved out of the region`; write the operations that use a value inside the `if`);
`fx.printf` is a RegionError (`order: duplicated`); and the warning of note 4 does not appear.

**The override `FLYDSL_REGION_MODE=*=auto`** compiles every manual region as auto, and every cell that compiles in
the auto column gives code identical to it. The cells that are errors in the manual column (hints [10], an auto
region inside a manual one [15]) compile under the override, and the differences of notes 3 and 9 do not appear.
