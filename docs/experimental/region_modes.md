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
instruction. The feature is a proof of concept on gfx942 (device) and gfx950 (compile only); it needs the
LLVM extensions listed in `thirdparty/llvm-build-info.json`, and it may change or be removed without a
deprecation period.

| Piece | Where |
| --- | --- |
| `fx.region(name, *, mode="auto" \| "manual")` | `python/flydsl/expr/region.py` |
| `fx.region.drop_hints_in_manual()`, `fx.region.current_mode()` | the same module |
| compile hint `region_mode`; `FLYDSL_REGION_MODE` | the same module |
| the region report, `flydsl.RegionError`, `flydsl.RegionWarning` | `python/flydsl/compiler/region_report.py` |
| `tools/region_report.py` | prints kept reports as tables |
| register placement (`reg.register_place`, `reg.register_value`) | [`register_allocation.md`](register_allocation.md) |
| examples | `examples/experimental/region_modes/` |

`tools/region_report.py` exits 0 when every region is ok, 1 on a violation or a report it cannot read (one
line, no traceback), and 2 only on a usage error.

Pages beside this reference:

- [`region_modes_limits.md`](region_modes_limits.md): the known limits, by what you are doing.
- [`region_modes_features.md`](region_modes_features.md): which FlyDSL feature works, warns or is refused in
  manual-mode code.
- [`register_allocation.md`](register_allocation.md): placing values and fragments in given registers.

## Modes

| Mode | Of | What the author decides | What is checked |
| --- | --- | --- | --- |
| `"auto"` | kernel, region | nothing; the region is only named in the report | nothing. The two ends of the region are scheduling boundaries, so the code differs from the same kernel without it |
| `"manual"` | kernel, region | the order of the instructions | every instruction-level op is emitted once, in the block it was written in, in the written order |

An instruction-level op is what the author wrote as one instruction: a memory access (`fx.copy` of one atom, a
load or store of a pointer or tensor), an MMA (`fx.gemm` of one atom, or the ROCDL MMA op it lowers to), a
wait, a nop or a barrier. Arithmetic is not (section "What the compiler still does in manual-mode code"). A
`fx.copy` or `fx.gemm` over several atoms is several instructions in the order the compiler expands it, which a
manual region does not place: the report has a line for it (section "The report"). Write one per atom, on
slices of one atom (`src[None, i]`).

```python
with fx.region("hot", mode="manual"):
    ...
```

`fx.region` takes the name and, by keyword, `mode=`; it has no other parameter, and any other keyword is
Python's own `TypeError`. The name matches `[A-Za-z_][A-Za-z0-9_-]*`. Leave `mode=` out for the kernel's
mode: `None` is refused there. A helper traced twice declares its region twice; the second is named
`<name>.2`, the third `<name>.3`, and so on.

The kernel's default mode is the compile hint `region_mode` (`"auto"` unless set). `fx.region` overrides it
for the code in the block. A kernel compiled with `region_mode="manual"` is manual-mode code as a whole,
outside its regions too; the loads of the kernel's arguments stay the compiler's there.

### Switching modes without editing the kernel

The compile hint `region_mode` and the environment variable `FLYDSL_REGION_MODE` override the modes in one
grammar: `"manual"` sets the kernel default, `"*=auto,mma=manual"` the default and single regions by name.
The environment wins over the hint, the hint over the source. The mode of a region is the first that applies
of:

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
    with fx.region("hot", mode="manual"):
        fx.copy(...)                               # emitted in the order written here
        if wave == w:                              # a branch on a device value
            fx.copy(...)
        with fx.region("mma", mode="manual"):      # a region of its own, inside "hot"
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
  fx.range(unroll=4) is written in "manual" code (the kernel's region_mode, or the enclosing fx.region), where loops are emitted as written: the loop is not unrolled and unroll=4 has no effect. fix: drop unroll=4, or write the copies of the body yourself, for example with range_constexpr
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
fx.rocdl.sched_mfma is a scheduling hint, and it is written in "manual" code (the kernel's region_mode, or the enclosing fx.region), where the written instruction order is final. fix: drop the hint and write the instructions in the order you want; for a helper shared with "auto" code, wrap its call in "with fx.region.drop_hints_in_manual():".
```

`fx.rocdl.sched_barrier(0)`, a plain scheduling boundary, is accepted in manual-mode code and has no effect
there.

A helper shared with `"auto"` code that emits hints is called inside `with fx.region.drop_hints_in_manual():`
(also `from flydsl.expr.region import drop_hints_in_manual`). In the block a hint traced in manual-mode code is
dropped, and one traced in `"auto"` code is emitted as without the block, so the helper's other callers get the
same code. Put the block around the call of the helper only: a hint written elsewhere in the region is still
refused. The report counts the hints dropped per region (section "The report").

```python
with fx.region("hot", mode="manual"):
    with fx.region.drop_hints_in_manual():
        shared_load_step(...)                  # its sched_group_barrier calls are dropped here
```

A helper can also ask for the mode of the code it is traced in: `fx.region.current_mode()` is `"auto"` or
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
  store that the front end merges or deletes before the code generator sees it (two identical accesses, two
  stores in the arms of an `if` / `else`, a load whose value nothing reads) is counted instead of named:

  ```
  removed: 'load.as1': 2 written in region "body", 1 reached code generation: the front end merged two into one (two stores in the arms of an if / else become one behind the branch, at a selected address and with a selected value; two identical accesses become one), or deleted one whose value nothing reads. fix: write a merged access once (behind the branch for the arms of an if / else); use the value of a deleted one, or leave that access out.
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
fragments and the copy fragment, so that the listing of the region names the memory accesses of its schedule
table, and the A and B operands of its MFMAs, by their registers:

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
directory. A call that the JIT cache answers compiles nothing: it checks the report stored with the compiled
kernel again, with the same errors and warnings as a compile, and keeps it in that directory too.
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
registers 150 VGPRs, 0 AGPRs, 20 SGPRs, LDS 16384 bytes (static LDS only): 3 waves per SIMD (registers allow 3, LDS allows 4; waves_per_eu not set)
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

- the block `allowed, no action:`, by region: the instructions folded or merged away, as a count per kind
  (`region "<name>": N instructions folded or merged away: ...`), and the arithmetic that was emitted in
  another place than it was written, one line each; a line whose instruction was selected from a
  `getelementptr` begins `address:`, and the head of the list ends `; 3 of the 11 form an address:`. None of
  it is a violation, and the status stays `ok`;
- per part, the order findings (`moved out of the region`, `reordered`, `duplicated`), each with the
  instruction, and the instructions the compiler added to the part (`created`), which are listed and are never
  a violation;
- `region "<name>" (<file>:<line>): hints dropped in manual code: 6 (sched_group_barrier 6)`: the scheduling
  hints a helper issued inside `fx.region.drop_hints_in_manual()` in that region (JSON
  `regions[].dropped_hints`, on the region's first part only). A cache hit gives the counts of its own trace;
  hints dropped outside every `fx.region` are counted nowhere;
- with `--listing` (or `listing=True`), the instructions of each part with their source lines, where `~` marks
  a wait or nop the compiler added and `c` a copy it added.

### Lines that warn

Each of these is printed with the report and repeated as a `flydsl.RegionWarning`; the status of the region
is unchanged, and an auto region gets none.

- A `fx.copy` or `fx.gemm` of a manual region that the compiler expands into more atom calls than were written
  at its line:

  ```
  a fx.copy or fx.gemm in a manual region is several atom calls: kernel ...
    region "hot" (k.py:30): the fx.copy at k.py:41 is 8 atom calls, emitted in the order the expansion takes, which the region does not place. fix: write one fx.copy per atom, on slices that hold the values of one atom (`src[None, i]`, `dst[None, i]`), and place each one
  ```

  For `fx.gemm` the cure names rank-1 slices of the fragments (`d[None, m, n]`, `a[None, m, k]`,
  `b[None, n, k]`, `c[None, m, n]`). JSON: `regions[].atom_calls = [{"op": "fx.copy", "src": "k.py:41",
  "ops": 1, "calls": 8}]` on the region's first part.
- A load into LDS written in a manual region whose LDS address is made from an integer, in a kernel with two or
  more LDS variables: a later LDS read that has an alias scope of its own, as LLVM gives each LDS variable, does
  not wait for it. The warning begins `a load into LDS written in a manual region has no alias scope` and ends
  `fix: give the load a scope: make its LDS address an offset of its variable (fx.add_offset on the variable's
  pointer, not inttoptr); the compiler then adds the wait a read needs, and none where your own s_waitcnt vmcnt
  already covers it`. JSON: `regions[].unscoped_lds_loads`.
- A kernel that asks for more waves per SIMD (`waves_per_eu`) than the registers it ended with allow: every
  check passes at the lower number, and the warning names both numbers and the cure, `waves_per_eu=<allowed>`
  or fewer registers held. The occupancy line then ends `waves_per_eu asks for <n>`.

### The JSON

One object per kernel: `kernel`, `arch`, `llvm`, `kernel_mode`, `fenced_loops`, `status`, `violations`,
`relocated`, `occupancy`, and `regions`, one entry per part:

```json
{"id": 3, "name": "hot", "part": "0.then.0", "parent": 2, "mode": "manual", "block": "bb.5",
 "status": "ok",
 "order": {"result": "ok", "removed": [], "moved_out": [], "reordered": [], "duplicated": [], "created": []},
 "violations": [],
 "listing": [{"pos": 0, "k": 7, "asm": "ds_read_b128 v[30:33], v2", "defs": ["v[30:33]"], "src": "...", "ir": "..."}],
 "added_lines": [{"after_pos": 9, "asm": "s_waitcnt lgkmcnt(0)", "origin": "compiler", "for_pos": 10}],
 "added": {"waits": 1, "nops": 0, "copies": 0},
 "action": "none"}
```

`status` decides: any value but `"ok"` is a violation, and the items whose `result` is not `"ok"` say why. A
nested region has entries of its own, with `parent`. A manual-mode block of a kernel without regions is an
entry without `id`. `added_lines` holds the waits and nops of a part, each with `origin` `"author"` or
`"compiler"`; one the compiler added has `for_pos`, the index in `listing` of the instruction it was added for.

Three more keys are at the top level:

- `tagged` is `true` when the instructions of the kernel carry the tags the order check reads; with `false` the
  order of a manual region cannot be checked, and the region is a violation.
- `accesses` counts the loads and stores through a pointer that reached the code generator, one entry per
  region and kind: `{"region": 1, "kind": "load.as3", "count": 32}`. A kind is `load.as<address space>` or
  `store.as<address space>`; region 0, where it appears, is the code outside every region. A read or write
  through a buffer resource is not counted, so the list can be empty.
- `waves_asked` is the lower bound of the kernel's `waves_per_eu`, 0 when the kernel has none.

A script asks the JSON whether anything is to be done: `"action_needed"` at the top level is `true` when a
region or the kernel asks for a change, and every entry of `"regions"` has `"action"`: `"none"`, or `"edit"`
for a violation.

## Migrating a kernel off scheduler hints

A kernel that orders its hot loop with scheduler hints (`sched_group_barrier`, `sched_mfma` and the like, or
`sched_barrier` fences) asks the compiler for an order and gets one close to it. A manual region writes the
order in the source instead: the emitted order is the written one, checked on every compile.

The examples show the steps on small kernels:

| Example | Shows |
| --- | --- |
| `00-starter.py` | the smallest whole kernel with a manual region: loads, an MFMA per K step and a store; the listing is the written order; the report printed |
| `01-written_order.py` | direct `fx.copy` and `fx.gemm` calls in a manual region; moving an independent load across an MFMA changes the reported order; an `"auto"` build shows the compiler's order |
| `02-gemm_hot_loop.py` | the hot loop of `examples/04-preshuffle_gemm.py` (ordered there by `hot_loop_scheduler()`) as a schedule table in a manual region, on placed fragments, with the last two stages behind the loop as a second manual region |
| `03-hints_to_manual.py` | one loop body in two forms, `hints` and `manual`, compiled and compared side by side |

### The steps

1. **Keep a reference.** Compile the kernel as it is, keep its output, and keep the listing of the hot loop
   (put an `"auto"` region around the loop body to have it in the report, or read the ISA dump of
   `FLYDSL_DUMP_IR=1`).
2. **Make every op one instruction.** Slice one-atom views once, before the loop; then `fx.copy(atom, src, dst)`
   on a one-atom slice is one `ds_read`, `ds_write` or `buffer_load`, and `fx.gemm` on rank-1 slices one MFMA.
   A fragment whose first mode is nested, such as the accumulator's `(4, 1)`, is indexed `frag[(None, 0), m,
   n]`. Write each access once and use its value.
3. **Write the order.** Put each instruction-level call on its own line for a short region, as in example 01.
   For a longer schedule, example 02 uses a table of steps (`R(m,kb)` for an LDS read, `M(m,n,k)` for an MFMA,
   `W(i)` for an LDS write, `BAR` for a barrier) and emits one call per step. Take the order from the reference
   listing, not from the source: with the hints deleted, the code of an `"auto"` build comes out in source
   order, which is not the order the hinted build emitted. Check the table at import with a model of the data
   flow (no MFMA before the read of its operands, no register overwritten while still needed), so that a
   reorder cannot break it silently.
4. **Hints out, region in.** Delete the hints and fences of the loop body, and write the body in a
   `with fx.region(name, mode="manual"):` block. A helper that the loop shares with other code keeps its hints
   for the other callers: call it inside `fx.region.drop_hints_in_manual()`, or let it ask
   `fx.region.current_mode()`.
5. **Work off what the compiler does not do in manual-mode code** (the table above): compute loop invariants
   before the loop, compute arithmetic that branch arms share once, write wide LDS accesses yourself, delete the
   pipeline waits the kernel wrote for the scheduler and keep only those that carry a promise of yours.
6. **Compare.** The report of the region says `manual`, status `ok`, order `ok`. `FLYDSL_REGION_MODE='*=auto'`
   compiles the same source with every region `"auto"`: the compiler's build of the migrated kernel, for the
   instruction count, the waits and the run time. Compare the output with the reference on a device.

### What example 03 shows

`03-hints_to_manual.py` accumulates `C += (scale * A_k) @ B_k^T` over the K tiles, with `scale = alpha *
LOG2E` and `alpha` a kernel argument. Its loop body has four loads, the two multiplies by the scale and four
MFMAs, in the order of a table. The form `hints` writes the body with one scheduler hint per step of the table
(in an `"auto"` region, so that the report counts the body); the form `manual` writes the same calls in a
`mode="manual"` region and no hint.

The script prints one line per form: the instructions of the loop body, the waits and nops the compiler added,
its copies, and the VGPRs of the kernel. The manual loop body is longer than the hinted one: the scale and the
per-lane part of the four load addresses do not change across the loop, and in the `hints` form the compiler
moves them in front of the loop, while in the manual form they run in every iteration. That is the first row
of the table of section "What the compiler still does in manual-mode code"; the cure is to compute them before
the loop. On a device both forms then run, and their output is compared with torch.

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
| `shape` | the region holds control flow other than `if` / `else` and loops with one exit (`fix: end the region in front of the control flow it cannot hold (a loop with a second exit, a switch) and begin a new region behind it.`) |
| `one-block` | the begin and the end of a region do not pair up in one block: the region begins inside another region, ends without its begin, or begins in a block and does not end there (an op the compiler turns into a loop of its own, such as reading the element of a vector at an index that is not a constant, splits the block) |
| `sched-hint` | a scheduling hint reached the code generator in manual-mode code (one written through the DSL is stopped earlier, section "Scheduler hints in manual-mode code") |
| `loop-fence` | a loop that holds manual-mode code lost the metadata that keeps code motion off it |

A report that lacks a region the source declared, or has it with another mode, was written for other code: a
`RegionError` that says to compile with the LLVM build that goes with this FlyDSL.

A compile of a kernel with manual-mode code or a region on an LLVM without the extensions this feature needs
is a `RuntimeError` that names the LLVM option and ends `This compile depends on it; the LLVM that FlyDSL was
built with does not carry the extension that registers it.`: the kernel is not compiled in the compiler's
order instead.

### Warnings

A finding that lets the compile pass is a `flydsl.RegionWarning` (a `RuntimeWarning`, exported next to
`flydsl.RegionError`): an unroll request in manual code, a name in `FLYDSL_REGION_MODE` that is no region, and
the lines of section "Lines that warn". A compile that fails with a `RegionError` gives no warning, also across
the kernels of one launch (the errors of all its kernels come before any warning), so making a warning an error
cannot hide a `RegionError`.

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

gfx1250 is wave32 and uses WMMA instead of MFMA, so the CDNA examples need a port; `01-written_order.py` has
a gfx1250 form (16x16x32 bf16 `fx.rocdl.WMMA`, one wave32, `fx.rocdl.BufferCopy128b` loads), picked from the
resolved target. Device runs on gfx1250 so far are for that example and for experiments, not a full suite.

What works in a `"manual"` region on gfx1250:

- WMMA through `fx.gemm`, with one `fx.copy` per atom (a 16-value bf16 fragment is two 128-bit loads).
- TDM copies, buffer loads and stores, and global loads.
- Runtime loops (`fx.range(...)`, not unrolled) and loops written with `fx.range_constexpr`.
- VGPR placement (`reg.rocdl.VGPR32`) with `reg.register_place` and `reg.register_value`.
- The hot-loop pattern of the bf16 GEMM (TDM loads into LDS, barriers, WMMA) as a region around the loop body.
- Compiler-inserted padding (`s_delay_alu`, `s_clause`, `s_set_vgpr_msb`, `v_nop`, `s_wait_alu`) is classified as
  padding, not as a created instruction. Padding that carries the tag of a region instruction and stands outside
  the region (such as `s_wait_xcnt`, which was already padding) is not reported as moved out of the region.
- A single-wave workgroup keeps its split barriers in manual code.
- The bf16 GEMM has an opt-in `manual_k_loop=1`, which writes the steady-state K-tile body as the manual region
  `"k_loop"`.

Known limits, none of them fixed by region modes:

- A branch on a per-lane value inside a manual region is refused (the `v_cmpx` that fuses the compare with the
  lane mask is not recognised); a wave-uniform branch works.
- The checker does not yet cover the gfx1250-specific memory instructions (`ds_load_tr*`, async and cluster
  loads): the checker does not know them yet.
- VOPD dual issue is not formed in manual code.
- gfx1250 has no AGPRs: placing a value in `reg.rocdl.AGPR32` is a `ValueError` at trace time.
- The whole bf16 GEMM kernel in manual mode is refused: the workgroup-id instructions the compiler builds
  without a tag (`s_add_co_i32` and others) can be reported as `moved out of the region ... lost its tag on the
  way` when an address add of the same opcode was folded. Write the region around the steady-state K loop
  (`manual_k_loop=1`), which is the supported pattern.
- Examples 00, 02 and 03 are not ported; they stay gfx942 only.

## Limits

- Targets: gfx942 on the device, gfx950 compile only, gfx1250 on the device for the cases in section "gfx1250".
  `tests/unit/test_region_examples.py` compiles the examples for gfx942 and gfx950, and the ones with a gfx1250
  form (`01-written_order.py`) also for gfx1250; with a gfx942 device the examples also run their kernels and
  compare the output with torch.
  On gfx1250 a `"manual"` region keeps its order, and dual-issue pairing is kept out of it.
- gfx1250: a `"manual"` region with a branch on a per-lane value (`if tid < n:`) is refused with `order: moved
  out of the region: ... v_cmpx_gt_i32_e32 ...`. The emitted code is in the written
  order; the checker does not recognise the compare that is fused with the write of the lane mask. A branch on a
  wave-uniform value (`if wave == w:`) works there.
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
