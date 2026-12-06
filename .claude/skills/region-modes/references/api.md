# The API on one page

Load this for a signature, an option, the lock file format, or one of the placement patterns. The user
documents are authoritative and longer: `docs/experimental/region_modes.md`,
`docs/experimental/register_allocation.md`, `docs/experimental/machine_instructions.md`.

**Experimental: every name here is provisional** (`lock="literal"`, `reg.RegisterRange`, the keywords `scc=` /
`vcc=` / `m0=`, `alias=`, the report fields, the message texts). Check the user documents and the sources
(`python/flydsl/expr/region.py`, `python/flydsl/expr/rocdl/mir.py`,
`python/flydsl/experimental/register_allocation/register.py`, `python/flydsl/compiler/region_report.py`) before
relying on one.

```python
import flydsl
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.experimental import register_allocation as reg
```

## Regions

`with fx.region(name, *, mode=..., compiler=..., hazards=..., preserves=..., lock=False, hoist=False):` (everything but the
name by keyword; leave an argument out for its default)

| Argument | Values | |
|---|---|---|
| `name` | an identifier (`[A-Za-z_][A-Za-z0-9_-]*`) | the name in the report, the lock key and mode overrides |
| `mode` | `"auto"`, `"manual"`; left out: the kernel's default | `references/levels.md` |
| `compiler` | `"assist"` (also when left out), `"check"`, `"none"`; written only with `mode="manual"`; `None` is refused | `"check"`: nothing is added, removed or changed, only checked. `"none"`: the whole kernel, or a region inside other code, written on registers and emitted as written (below, "A kernel written on registers") |
| `hazards` | `"warn"` (left out on gfx942 and gfx950), `"error"`, `"fix"` (left out on any other target); written only with `mode="manual", compiler="check"`; `None` is refused | what a wait or nop the compiler needs and the region does not write becomes. `"warn"`: a `flydsl.RegionWarning` and the compile passes (on gfx942 and gfx950 the compiler does not add it and the binary is the region as written; on any other target it adds it and the warning names what it added). `"error"`: a `flydsl.RegionError` with the same lines (nothing added on gfx942 and gfx950). `"fix"`: added and listed as the compiler's, no warning. Waits and nops only: any other inserted instruction (an `s_setreg`, say) is an `exact:` error under every value. A region that spans several blocks gets what a later part needs between the parts (a warning) |
| `preserves` | a tuple or list of `"exec"`, `"mode"`; left out or empty: nothing is promised; written only with `compiler="none"` | what a region inside other code leaves as it found it itself: the compiler does not save and restore it around the region. A name makes the region one inside other code. Nothing checks the promise |
| `lock` | `False`, `True` (planned registers literal, the others as values), `"literal"` (every register and copy as emitted); an error on a region written `mode="auto"`, and a `flydsl.RegionError` on one without `mode=` that the kernel's own mode makes `"auto"` | "The lock file" below |
| `hoist` | `False` (also when left out), `True`; `True` only with `mode="manual"` at level `"assist"` (a `ValueError` otherwise, a `TypeError` for a value that is not a `bool`); not inherited by a nested region | the region's invariant arithmetic and constants may leave the loop; the instruction-level ops, placements and the instruction that defines a placed register stay. Listed under `hoisted` in the report. Needs `fly-region-manual-hoist` (`references/setup.md`, `references/levels.md`) |

Left out, `compiler` is `"assist"` wherever the region is: no level comes from the region around it or from
the kernel. `fx.region.current_mode()`, `fx.region.current_compiler()` (also `from flydsl.expr.region import
current_mode, current_compiler`): the mode of the code being traced, and the level of the innermost region
(`"assist"` outside every region). Kernels from earlier builds (each old
spelling is an error that gives the line to write): `mode="exact"` is `mode="manual", compiler="check"`; there
`padding="report"` is `hazards="fix"` and `padding="error"` is `hazards="error"`; `region_modes={"mma": "manual"}`
is `region_mode="mma=manual"`; `fx.rocdl.mi` is `fx.rocdl.mir`. <!-- api-check: ignore -->

Kernel default and overrides, strongest first:

| | |
|---|---|
| `FLYDSL_REGION_MODE=manual` / `=hot=auto` / `="*=auto,mma=manual"` | environment: the kernel default (`*`), single regions by name |
| `flyc.compile[{"region_mode": "manual"}](launcher, ...)` / `{"region_mode": "*=auto,mma=manual"}` | compile hint, the same grammar |
| `fx.region(..., mode=...)` | in the source |

An override sets the mode only, `"auto"` or `"manual"` (any other value is an error); `compiler` and `hazards`
are written in the source only. A `compiler="check"` region overridden to `"auto"` is an auto region for that
compile: the checks of its level are off and its instructions are not kept as written (order and encodings are the
compiler's); placements and the register plan still apply. The compile says so in one line, on stderr for
`FLYDSL_REGION_MODE` and as a `flydsl.RegionWarning` for the hint;
overridden to `"manual"` it stays a `compiler="check"` region. An override that names no region is an error in the hint and a
`flydsl.RegionWarning` in `FLYDSL_REGION_MODE`. First match decides a region's mode: its name in an override;
`*=auto` (or the bare `auto`), which also switches a region written `mode="manual"`; the mode written on the region;
the kernel default (`*=manual`, the bare `manual`). `*` leaves a `compiler="none"` region as it is; naming one is an
error. A locked region an override makes `"auto"` is not compared with its lock (one `flydsl.RegionWarning`), and
`FLYDSL_REGION_LOCK=update` under that override is a `RegionError`. An `"auto"` region is
not transparent: its two ends are scheduling boundaries.

`with fx.region.drop_hints_in_manual():` (experimental; also `from flydsl.expr.region import
drop_hints_in_manual`), a context manager: inside it a scheduling hint traced
in manual-mode code is dropped instead of refused, one traced in `"auto"` code is emitted, and `sched_barrier(0)` is
emitted either way (in manual-mode code it has no effect). For a helper shared with auto code; keep the block around the helper's call.

**Instruction-level ops** (what a `manual` region orders and a `compiler="check"` region may hold): `fx.copy` of
one atom; a load or store of a pointer or tensor (`A[i]`, `C[i] = x`, `view.load()` of one atom); `fx.gemm` on one
atom and the raw MMA ops; `fx.rocdl.wait(load=n, lds=n)` and `fx.rocdl.s_waitcnt(vmcnt=n, lgkmcnt=n)`, `fx.rocdl.s_nop(n)`, `fx.rocdl.s_barrier()`,
`fx.gpu.barrier()`, `fx.rocdl.s_setprio`; `fx.rocdl.mir(...)`. `fx.rocdl.s_barrier()` is deleted by LLVM when the
work-group has one wave, except in manual-mode code, where it is emitted; `fx.rocdl.mir("S_BARRIER")` is emitted.
Scheduling hints are refused in manual-mode code,
except `sched_barrier(0)`. Inline asm (`llvm.inline_asm`, also from `fx.rocdl.cvt_off_f32_i4` /
`cvt_pk_bf16_f32`) is refused in a `compiler="check"` region under every `hazards=`, a `ValueError` at the end of
the `with`: write each instruction as `fx.rocdl.mir(..., out=...)`, or the inline asm in front of or behind the
region. Under a switch that makes the region `"auto"` for one compile it compiles, with the warning above.

**Parts** of a region with control flow, as named in reports and locks:

| Name | Part |
|---|---|
| `0`, `1`, ... | the blocks of a sequence, in order |
| `<n>.then.<m>`, `<n>.else.<m>` | the arms of the branch that ends part `<n>` |
| `<n>.loop.<m>` | the blocks of a loop that is element `<n>` of a sequence; for a `for` loop `<n>.loop.0` is the test, `<n>.loop.1` the body |
| `<name>+<k>` | the k-th stretch of a block behind a region nested in it |

The names come from the source structure, not from compiler block numbers. In the report the parts are in the
order the compiler laid the blocks out.

## The report

| | |
|---|---|
| `compiled.region_reports()` | `{kernel symbol: report}` of a compiled function (`flyc.compile(launcher, *args)` returns it) |
| `compiled.region_report_text(listing=False, plan=False)` | those reports as text, as `tools/region_report.py` prints them, one kernel after the other |
| `flydsl.compiler.region_report.format_report(report, listing=True)` | the report as text |
| `FLYDSL_REGION_REPORT=<dir>` | keeps every report as `<kernel>.<arch>.regions.json`, also of a failing compile and on a cache hit (in one process: on the calls whose stored report is checked, `references/lock.md`); `run_arm.py` sets `<out>/regions` |
| `python3 tools/region_report.py <dir or json> [--listing] [--plan] [--lock <file>]` | tables; `--plan` every placement, `--listing` the instructions, `--lock` compares with a lock file |
| `python3 tools/region_compare.py -- <command> [args]`, or `tools/region_compare.py <manual report or dir> <auto report or dir>` | per manual region, one table of the manual build against the same region switched to `auto` (`FLYDSL_REGION_MODE=<region>=auto`, or `--switch SPEC`), by class; last column manual minus auto; then the mnemonics that differ and what the manual build moved out or removed. Own JIT cache per compile, never rewrites a lock (`--keep DIR` keeps the two report directories). Counts only what each report lists in the region: code between regions and arithmetic emitted outside a region are not compared; no table for `compiler="none"` |

A kernel gets a report when it has manual-mode code, a region, a register group or a cap; a `manual` kernel
without regions is reported block by block (`block bb.0`). JSON fields that scripts use: top level `status`,
`kernel_mode`, `arch`, `vgpr_budget` / `sgpr_budget` / `agpr_budget`, `occupancy` (`vgprs`, `agprs`, `sgprs`,
`lds_bytes`, `waves_per_simd`, `waves_by_registers`, `waves_by_lds`: the whole kernel; the second line of the
text report), `accesses` (the loads and stores the code generator was given per region), `plan` (per placement
`kind`, `want`, `got`, `result`, `why`, `copy_of`), `relocated`, `violations`, `regions`, `action_needed` (`true` when a region or the kernel's plan asks for an action); per region entry `name`, `mode`, `block`, `hazards` (a check region only: the value written, else the target's default), `action` (`"none"`; `"switch"`: a wait or nop the compiler added in a check region, write it or write `hazards="fix"`; `"edit"`: a violation, a wait or nop the code was built without, a placement nothing verified in a kernel with a check region),
`status`, `instructions`, `waits`, `nops`, `vgpr_footprint`, `order`, `violations`, `listing` (`pos`, `k`, `asm`,
`defs`, `ir`), `added_lines` (`asm`, `origin`: `author` or `compiler`, `after_pos`, `for_pos`), `relocated`,
`order.hoisted` (only in a compile with a `hoist=True` region: `pos` -1, `k`, `asm`, `ir`, `src`, `by` `"now in
bb.N"`; the text report adds the summary column `hoisted`),
`unplanned_registers`, `loop_block`, `lock_key`, `lock_kind`. A region of several parts has one entry per part
with `part` (and `parent` for a nested one), `mode` (`"auto"` / `"manual"`) and `compiler` (`"assist"` /
`"check"`; an auto region is `"assist"`). LLVM's findings inside a message keep their names: a line starting
`exact:` or `unassigned:` is about a `compiler="check"` region.

A part the compiler adds nothing to has `compiler_adds: false` and `findings` (`kind`, `pos`, `asm`,
`would_add`; for waits written in front of the instruction that are too weak also `written` and `merged`:
replace the written lines by `merged`, and the code is that of `hazards="fix"` at that place). A part of a
`"fix"` build in which the compiler merged or tightened written waits has `rewritten` (`pos`, `written`,
`emitted`); the text report has a line for each.

## The lock file

`<source file>.regions.lock`, beside the file that contains the `with fx.region(...)` statement. Written and
rewritten only by a compile with `FLYDSL_REGION_LOCK=update` (it says which sections it replaced; a file that
would not change is left untouched):

```
# FlyDSL region lock, format 4. ...

[locked_kernel_0/pair@gfx942#1f4172c4]
# occupancy: vgprs=3 agprs=0 sgprs=4 lds=0 waves=8
: 0
v_lshlrev_b32_e32 v%1, 2, v%0
~ s_waitcnt lgkmcnt(0)
global_load_dword v%2, v%1, s%[0:1]
global_load_dword v%3, v%1, s%[0:1] offset:256
~ s_waitcnt vmcnt(1)
global_store_dword v%1, v%2, s%[2:3]
```

| Element | Meaning |
|---|---|
| `[<kernel>/<region>@<arch>#<digest>]` | one section per kernel, region, arch and argument types (the digest), **and per set of plain constants the kernel function reads from its factory** (a module-level table is not one): a captured schedule table, an added factory parameter, another problem shape each make another section (`messages.md` section 6). A kernel built by a factory with different closure constants gets `#<signature digest>-<configuration digest>` and a comment line listing the constants; a constant that only a helper captures is not seen: give such builds different region names |
| `# occupancy: vgprs=.. agprs=.. sgprs=.. lds=.. waves=.. lds_waves=..` | a comment: the registers and LDS of the whole kernel and the waves per SIMD its registers allow when the lock was written (`lds_waves=`: what its LDS allowed, never compared). Only the waves are compared: a compile whose registers allow another number fails the lock check (`messages.md` section 6); the limit the LDS of a launch sets is not in the lock |
| `: <part>` | begins a part; parts are in the order of their names |
| `v%3`, `s%[0:1]` | a register nobody planned: the value with that number, by first appearance in the part. Compared up to renaming, so "which value feeds which instruction" is locked, not the register number. The names are per part |
| `v[64:67]`, `s44` | a planned register (`register_place`, `register_value`, `out=`), or any register of a section marked `= check` (a `compiler="check"` region) or `= literal`: compared as emitted |
| `~ ...` | what the compiler added when the lock was written: waits, nops, copies between unplanned registers. A copy is compared without its register numbers. A change is one `RegionWarning` and the compile goes on, whatever `hazards=` of the region says (part of the error when the check fails for another reason). The `~` lines of a region locked under `"fix"` are gone when it is compiled under `"warn"` / `"error"` on gfx942 / gfx950: that is such a change, and a warning (under `"error"` a need inside the region is the error before it); needs that were not added are not written |
| `@ <name>` | the place of a nested region |
| a wait or nop without `~` | one you wrote: a compared line. Where `hazards="fix"` merges or tightens waits you wrote, the lock holds the rewritten line, and the same source under `"warn"` / `"error"` (which emit them as written) does not match it, and the other way round: write the lock under the `hazards=` value the region is compiled with |

Limits: a value entering a part is not tied to the part that defined it; a register range counts as planned
for the whole kernel; a pipeline that is unrolled at trace time has a region whose length depends on the
shape, so its lock is for one shape. The `locked` kernel of `example_min.py` shows the cycle: copy the file,
`FLYDSL_REGION_LOCK=update`, check, then `EXAMPLE_BREAK=1`.

## Registers: `reg.*`

| Call | Use |
|---|---|
| `reg.register_place(frag, reg.rocdl.VGPR32, start_idx=64)` | register memory made elsewhere (MMA fragments): on the fragment itself, in the block that creates it, not on a slice |
| `x = reg.rocdl.VGPR32[40](x)`; `acc = reg.rocdl.VGPR32[64:68](acc)`; `reg.register_value(x, cls, start_idx=n)` | an SSA value. **Only the returned value is placed** |
| `gA = reg.rocdl.SGPR32[36:40](fx.rocdl.make_buffer_tensor(A))` | a buffer resource: four SGPRs from a multiple of 4; every `fx.copy` through the returned tensor and tensors made from it uses them |
| `fx.rocdl.mir(..., out=reg.rocdl.VGPR32[20])` | the result of a named instruction, also one nothing reads |
| `v = reg.anchor(v, reg.rocdl.VGPR32)`; `o0, o1 = reg.anchor([o0, o1], reg.rocdl.VGPR32)` | a value anchor, not a placement: the value in some VGPR at this point, no fixed number; nothing moves its computation across the call or folds it into its reader. VGPR32 only. `auto` / `assist`: the empty tied asm (`"=v,0"`). `compiler="check"`: no instruction; the value must already have its register (enters the region, or `out=`); made in the region by an `fx.rocdl.mir` without `out=`, or read again without the anchor, is a `ValueError` at the end of the `with` |
| `reg.RegisterAllocator(cls, start_idx).allocate(T)` | new register memory, laid out like `fx.SharedAllocator`. Not for an SGPR scalar carried round a loop |
| `reg.cap("hot", vgprs=128)` | the region may not use `v128` or above; checked, reported under the region |
| `reg.separate([...])`, `reg.ring(name, [...])`, `reg.share([...])` | groups: members in different registers / in one register. Preferences for vector registers; reported |
| classes | `reg.rocdl.VGPR32`, `SGPR32`, `AGPR32`; numbers are the ISA's `vN`, `sN`, `aN` |

Rules that cost compiles when they are not known:

- A placement is checked only in a kernel that has a region, manual-mode code, a group or a cap (then FlyDSL
  switches the register plan on). Elsewhere it is a hint.
- The budget is in every report and message. Measured: gfx942 256 for `block=(64|256|512, 1, 1)`, 128 for 1024;
  gfx1250 1024 for 32 and 64 threads, 512 for 256, 128 for 1024. A function without the work-group attribute
  (`"amdgpu-flat-work-group-size"`, which FlyDSL sets from `block=`) has 64: an `llc` probe on hand-written IR
  must carry the attribute, or `v64` and above look ignored.
- Reserved on gfx942: `s32`, `s100`-`s101`. Kernel inputs sit in the lowest registers (thread id `v0`).
- A fixed number is a floor for the kernel's register count (a value in `v200` makes the kernel use 201 VGPRs,
  which can lower occupancy): prefer low numbers, and check `vgpr_count` in the listing or with
  `/isa-resource-diff`.
- 64-bit and wider VGPR and AGPR values start at even registers, a buffer resource at a multiple of 4;
  `register_place` uses `start_idx` as given, without rounding.
- A scalar that is part of a wider value is placed with it: an element of a vector, the low half of a
  zero-extended index (a placed value used as a pointer index), a constant shared with a wider constant. The
  request is then read as one for the whole register (`bad-start`, `two-places`). Place the wider value.
- Placing the value read from a fragment (`frag.load()`) does not make the MMAs accumulate there: place the
  fragment. Reading a placed fragment element by element competes with the placement: read it whole.

### Loop-carried scalars in a fixed SGPR

What works: a Python name assigned in a plain `for` loop, placed each time it is used and each time it is
advanced; the initial value an **unplaced, non-zero** constant (a placed constant, or a 0 shared with a wider
zero, is merged into a 128-bit register and fails `bad-start`).

```python
next_tile = fx.Int32(tile_bytes)                       # unplaced; "the next tile to load", so it is not 0
for k in range(0, n, 2):                               # plain range: a 32-bit counter
    with fx.region("hot", mode="manual"):
        next_tile = reg.rocdl.SGPR32[44](next_tile)    # in s44 for the loads that use it
        ...
        next_tile = reg.rocdl.SGPR32[44](next_tile + tile_bytes)   # advanced in place: s_addk_i32 s44, ...
```

`range(..., init=[...])` with `yield` carries values too but gives a 64-bit loop counter. `RegisterAllocator(
SGPR32)` memory read and advanced in a loop is carried as a vector of bytes and cannot hold its place.

### Owning the operands of a memory access (rarely needed)

`fx.copy` computes its address operands inside itself (LDS address, buffer voffset, soffset): they are never
values of yours, so they cannot be placed. Under the default lock they do not have to be. Only for
`lock="literal"` or a `compiler="check"` region:

- buffer loads: `fx.rocdl.mir("BUFFER_LOAD_DWORDX4_OFFEN", voffset, rsrc, soffset, 0, 0, False, type=fx.Vector[fx.Float16, 8], side_effects=True)`
  then `fx.memref_store_vec(data, fragment_atom)`; the voffset is a placed byte offset (a pointer difference on
  the global tensor), the resource a placed buffer tensor's, the soffset a carried scalar;
- LDS: one placed base address per buffer and a view with constant strides
  (`fx.crd2idx`, `fx.add_offset`, `fx.ptrtoint`, `reg.register_value`, `fx.inttoptr`, `fx.make_view`).
  **Trap**: a read through `fx.inttoptr` of a placed address no longer points into an LDS buffer the compiler
  knows, so behind a load into LDS every such read gets `s_waitcnt vmcnt(0)` (status `ok`).
  Keep the pointer: `fx.add_offset(buffer.ptr, placed_address - first_buffer_address)`.

## `fx.rocdl.mir(opcode, *operands, type=None, out=None, side_effects=None, keep=None, scc=None, vcc=None, m0=None, alias=None)`

| Argument | Meaning |
|---|---|
| `opcode` | the instruction name of this LLVM, form included: `"V_ADD_U32_e64"`, `"DS_READ_B128_gfx9"`, `"BUFFER_LOAD_DWORDX4_OFFEN"` |
| `*operands` | in the instruction's order: a value for a register, a Python constant for an immediate field; a register name (a string) is an error outside a `compiler="none"` region (below) |
| `type=` | the result type; a tuple for several results (one more `fx.Boolean` takes a flag the instruction writes); `None` for none. Whole 32-bit registers: `fx.Int32`, `fx.Vector[fx.Int32, n]` |
| `out=` | where the result goes: `reg.rocdl.VGPR32[20]`, `reg.rocdl.VGPR32[0:4]`; a tuple for several results |
| `side_effects=True` | keeps the instruction in order with memory accesses; needed for a load, a store, a write of M0. A call with no result whose instruction names no effect (`V_NOP_e32`, a `V_CMP_LT_I32_e32` whose VCC nothing reads) stays in the code also without it and without `keep`. It does not hold an instruction whose result nothing reads: that is deleted after selection with what only it read, and the region report has a `removed:` line (with `keep=True` a compile error instead) |
| `keep=True` | emitted as written (encoding, operand order, constants) or the compile fails; a `compiler="check"` region sets it, and `keep=False` there is an error. It needs a used result, except on a call with no result whose instruction names no effect (`V_NOP_e32`), which stays. Outside a region it does not keep the order |
| `scc=`, `vcc=`, `m0=` | the value the instruction reads implicitly from that register |
| `alias=(scopes, noalias)` | alias scopes of an instruction that reads or writes LDS |

The names: `write_oplist.py <file>` writes one line per name of the LLVM in use, tab-separated:

```
BUFFER_LOAD_DWORDX4_OFFEN   ok   AV_128_Align2 = (VGPR_32, SReg_128_XNULL, SReg_32, imm, imm, imm)   side-effects
DS_READ_B128_gfx9           ok   AV_128_Align2 = (VGPR_32, imm, imm)                                 side-effects
V_ADD_U32_e64               ok   VGPR_32 = (VS_32, VS_32, clamp=0)
```

Column three: the result class and the operand classes (`imm` an immediate, `name=0` one that may be left out);
`side-effects`: needs `side_effects=True`; column five (`operands+=SCC`, `results+=SCC`): what goes by keyword
and which flag can be one more result. LLVM writes the list once per process: one process per arch.

Patterns (`docs/experimental/machine_instructions.md`):

```python
lo, c = fx.rocdl.mir("S_ADD_U32", a, b, type=(fx.Int32, fx.Boolean))            # the carry is a result
hi = fx.rocdl.mir("S_ADDC_U32", ah, bh, scc=c, type=fx.Int32)                   # and goes in by keyword
m0 = fx.rocdl.mir("S_MOV_B32", lds_address, type=fx.Int32, side_effects=True)   # s_mov_b32 m0, s: your instruction
fx.rocdl.mir("BUFFER_LOAD_DWORDX4_LDS_OFFEN", voffset, rsrc, soffset, 0, 0, False, False, m0=m0, alias=(scopes, others))
m = fx.rocdl.mir("V_CMP_LT_I32_e64", x, 5, type=fx.Int64, out=reg.rocdl.SGPR32[4:6])   # a lane mask in s[4:5]
```

- A resource operand takes the pointer from `fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(ptr, num_records_bytes=n))`,
  `n` the bytes of the buffer. Without `num_records_bytes` the resource has no bound, the hardware does not drop an
  access past the buffer, and a manual region whose `mir` reads it gets a `RegionWarning` (`a buffer resource that a
  machine instruction of a manual region reads has no bound`); a resource from outside the traced kernel is not seen.
- A register carries a value from its writer to its readers only inside one block and while nothing else writes
  it; otherwise the compiler copies it in front of the reader (with `keep`: a compile error).
- gfx942 and gfx950 want one wait state between the write of M0 and a load into LDS: put an instruction of your own
  between them, or the compiler adds `s_nop 0` (counted in the report; `example_min.py lds` shows both; in a
  `compiler="check"` region under `"warn"` or `"error"` it is a finding, and the `s_nop` is not added).
- A load into LDS written with `mir` and without `alias=` is waited for by every later LDS read: the compiler adds
  `s_waitcnt vmcnt` in front of the first one, whichever LDS variable it reads. `alias=` narrows that: a later read
  waits for the load only where its own scopes say it may alias the load. The scopes are a promise nothing checks,
  and the region report does not show a wait that is missing: where a read depends on the load, give the load and
  the read scopes that say they alias, or write `fx.rocdl.wait(...)` in front of it.
- In a manual region of a kernel with 2 or more LDS variables, a synchronous load into LDS without a scope is a
  `RegionWarning` (`a load into LDS written in a manual region has no alias scope`). An `fx.copy` whose LDS
  address is an offset of its variable (`fx.add_offset(lds.a.ptr, n)`, a slice) has the variable's scope and is
  silent; one made by `fx.inttoptr` is not (`fx.inttoptr` of the variable's own `fx.ptrtoint`, nothing added, is
  the variable again). Asynchronous loads are not checked: their wait is `wait_asyncmark`.
  With `fx.copy(m0=)` no scope reaches the load: no warning, a report line, and the wait is the author's.
  The count is of the variables the kernel uses: a field of a shared struct it never touches is not one. A load
  written as `fx.rocdl.mir` is silent (its waits: the bullet above).
- When inline asm becomes `mir` in `"assist"` code or in a check region under `hazards="fix"`, delete its
  hand-written hazard nops: the compiler now sees the instructions and adds its own on top. In a
  `compiler="check"` region under `"warn"` or `"error"` on gfx942 and gfx950 the compiler adds none: keep the
  written nops, or write the ones the warning names. In a `compiler="none"` region nothing is added and nothing
  is a warning or an error: the author writes every wait and nop.
- Limits: a long compare whose result is read by an instruction that names `vcc` as an operand does not write
  VCC (use the short select with `vcc=`, or place the mask in an SGPR pair); VCC cannot be connected on a wave32
  target; EXEC is not an operand; a compiler wait for one given load cannot be switched off. An inline-asm value
  anchor is `reg.anchor` ("Registers" above), also in a `compiler="check"` region.

## A kernel written on registers: `compiler="none"`

`with fx.region(name, mode="manual", compiler="none") as r:` is the whole kernel when it is the kernel's only
region and only statement and has no `r.bind`, no `r.read` and no name in `preserves=`; otherwise it is a region inside other code
(below, "A region on registers inside other code"). Inside: only `fx.rocdl.mir(opcode, *operands)`,
`r.label(name)`, and in a region inside other code `r.bind` and `r.read`.

| | |
|---|---|
| `fx.rocdl.mir("V_ADD_U32_e32", "v2", "v2", "v2")` | one instruction: every explicit operand in the order of its description, definitions first. A register is a `str` (`"v5"`, `"s[4:5]"`, `"a3"`, `"ttmp2"`, `"vcc"`, `"exec"`, `"m0"`, `"scc"`, ...), an immediate an `int` (its 64-bit pattern; a wait is its encoded field, `fx.rocdl.mir("S_WAITCNT", 0xC07F)`), a label a `str`. No keyword; returns nothing. The source-modifier, clamp and output-modifier immediates may be left out all together (then 0) |
| `r.label("again")` | a label in front of the next instruction; a branch names it, before or after it. Every `str` operand that is not a register spelling must be a label of the region |
| kernel arguments | declared with their types, never used in Python: they lay out the argument segment, and the code loads from it (`s[0:1]` is the argument pointer when only the ids are on) |
| `hazards=`, `lock=`, a switch that names the region | errors; a kernel-wide switch leaves the region as it is |

Compile hints of such a kernel (an error on a compile without one, and on a kernel whose none region stands
inside other code):

| Hint | |
|---|---|
| `launch_ids={"workgroup": "x", "workitem": "x"}` | work-group id axes loaded into SGPRs (a subset of `"xyz"` in order, `""` for none), work-item id axes (`"x"`, `"xy"`, `"xyz"`; `""` is the same as `"x"`), on gfx942 and gfx950 packed into `v0` (x in bits 0 to 9, y in bits 10 to 19, z in bits 20 to 29): no id is loaded into `v1` / `v2`, and a read of either at launch is refused; a key left out is `""` / `"x"`. Without the hint: work-group id x and work-item id x |
| `launch_ids={..., "dispatch_ptr": True, "queue_ptr": True, "dispatch_id": True}` | the other inputs (`False` when left out); each moves the registers of the inputs behind it (with the dispatch pointer and the dispatch id: dispatch pointer `s[0:1]`, argument pointer `s[2:3]`, dispatch id `s[4:5]`) |
| `descriptor_vgprs=<n>`, `descriptor_agprs=<n>`, `descriptor_sgprs=<n>` | the register counts of the kernel descriptor; without one LLVM derives it from the code. A register beyond a declared count is a compile error |
| `float_denorm_mode_32`, `float_denorm_mode_16_64`, `ieee_mode`, `dx10_clamp` | the float mode the kernel starts in, as for any kernel |
| `keep_hidden_args` | refused: it adds code in front of the kernel's own |

Given as `flyc.compile[{"launch_ids": {"workgroup": "x", "workitem": "x"}}](launch, ...)`. The report of such a
kernel has `"regions": []` and the region under `"raw"`: `id`, `name`, `mode` `"manual"`, `compiler` `"none"`,
`instructions`, `bytes`, `launch_registers`, `undefined_reads`, `written`, `highest_vgpr` / `_agpr` / `_sgpr`,
`descriptor` (`vgprs`, `agprs`, `sgprs`, each `{"value", "from"}`, `from` `"code"` or `"attribute"`),
`occupancy`, `findings` (each `pass`, `kind`, `pos`, `asm`, `would_add`, `src`; `hazard` and `nops` for a
`nop`), `finding_count`, `finding_counts`, `not_applied`; `indexed` only when not empty. Finding kinds are an
open set (seen: `wait`, `nop`, `vccz`, `dcache`, `mode`, `fixup`, `tail`): count whatever is there.

### A region on registers inside other code

| | |
|---|---|
| `r.bind(register, value)` | puts `value` into `register` when the region starts. `register`: one register or a range of the vector, scalar or accumulation file (`"v100"`, `"s[80:81]"`, `"a60"`); a named register (`vcc`, `exec`, `m0`, `scc`, `ttmp*`) is refused: bind to an `s` register and copy it in the region. `value`: a FlyDSL value with the bits of the register or range, 32 per register (an index is refused: `fx.Int32(i)`), or a Python `int`, the constant of one register or of a pair (signed or unsigned pattern). Written in front of the first instruction and label; a register once. Returns nothing |
| `r.read(register, type)` | the value the region leaves in `register`, as a value of `type` (what `type=` of `fx.rocdl.mir` takes, of the size of the register; no default). The first read ends the body: only reads follow it; a register once. The region writes the register on every path to its end, or binds it |
| `v` / `a` and `s` registers | a value per lane, and one value for the wave: a value per lane bound to an `s` register is an LLVM error |
| a statement in the region | an error with its line, also inside the parentheses of a bind: compute values in front of the `with`. A statement whose op has no line of its own (`fx.rocdl.s_nop`, `fx.rocdl.s_barrier`, `fx.rocdl.s_setprio`, `llvm.inline_asm`) is refused at the instruction, label, bind or read written behind it, with that line (`the statement in front of this line is none of them`), several in front of one line together (`the statements in front of this line are none of them`) |
| EXEC, the mode register | the region may write them: the compiler saves EXEC (`s_mov_b64 s[n:n+1], exec`) and each `S_SETREG` field of the mode register (`s_getreg_b32` of that field) in front of the region and restores them behind. `preserves=("exec",)` / `("mode",)`: the region restores it itself, the compiler adds nothing. Bound values are put into their registers on the lanes that are on in front of the region and read on the lanes that are on behind it: a region that turns on lanes that were off finds no bound value on them, and what it writes on them is not read |
| where | in `auto` code, also in a loop body or a branch arm, beside other regions; not inside another region, not in a kernel a switch makes `manual`; gfx942, gfx950. A `compiler="check"` region may stand in the same kernel under every value of `hazards=`: nothing is added inside either region; a wait, nop or fix-up that an instruction of the region behind needs for the code before it belongs to the region behind (`edge` of a none region, `entry_added` of a `compiler="check"` region), and what the compiler places behind a none region for that region itself (the restores, the copies of `r.read`) stays under its `edge`, `where` `behind`. A wait or nop that the copy of a bound value needs is listed under `edge` in front of the copy |
| refused by LLVM | a value per lane into `s`, a value or read type of another size than its register, a read the region does not write on every path, a read before a write that no bind gives, a flag (`scc`, `vcc`, `m0`) read before the region writes it (`m0` passes where the none regions in front write it on every way, and no compiled code of the kernel writes M0), an instruction that ends the program or branches through a register, the indexed-register mode (also a write of a field of the mode register in which LLVM places the bit that enables the indexed-register mode), a write of the mode register that the compiler cannot save, a write of, or a bind to, a register the kernel keeps for itself (the stack pointer `s32` in a kernel with a call, the frame pointer `s33` in a kernel that has one; `m0`, the trap registers and `sgpr_null` stay writable), a bind to a register above the number of registers the function states, a value of SCC of kept code across a region that writes SCC (a `DSLCompileError`). A text about a bound value names it by its position, from 0 as in the report |
| around it | the compiler adds nothing inside the region; what the code in front makes necessary for its instructions is added in front (a wait, a nop, a fix-up, a copy into a bound register), the restores behind; what it cannot place outside stays a finding of the region. In a loop of compiled code, a load the region leaves unwaited gets its wait in front of the region for the next round (listed under `edge`; a wait written in the region removes it), and behind a region with a wait or nop finding the compiled code gets what it needs itself |
| hints | `launch_ids`, `descriptor_*` refused; `keep_hidden_args` accepted |

The report of such a kernel has the none regions under `"raw_regions"` (a list, in the order written) and no
`"raw"`: each object as above without `launch_registers`, `undefined_reads`, `descriptor`, `occupancy`, plus
`bound` and `read`, one `{"reg", "value", "src"}` per `r.bind` / `r.read` in the order written (`value` from 0),
`saved` (`["exec"]`, `["mode"]`, both or none) and `edge`, one `{"pass", "kind", "where", "asm"}` per
instruction the compiler added at an end, in the order of the code: `kind` `save` / `restore` (EXEC or a mode
field, pass `amdgpu-fly-mir-raw`), `copy` (into a bound register in front, out of a read register behind,
`amdgpu-fly-mir-raw`), `wait` (`si-insert-waitcnts`), `nop`, `fixup` (`gcn-hazard-recognizer`), `branch` (behind
a region whose end leads to a block that is not written behind it, `amdgpu-fly-mir-raw`); `where` `front` / `behind`. `written` names `exec`, `exec_lo` or `mode` when the region writes them. `read_first`
lists the registers the region reads before it writes them on some path from its start, named as `written`
names them, `exec` when it reads EXEC first, and `m0` when it reads M0 as the regions in front left it.
`tools/region_report.py` prints `registers a value is bound to: v100 s80`, `registers a value is read from:
v102`, `saved in front of the region and restored behind it: exec`, one line per edge entry (`added by the
compiler in front of the region: s_mov_b64 s[0:1], exec [save, amdgpu-fly-mir-raw]`, `added by the compiler in
front of the region: s_waitcnt vmcnt(0) [wait, si-insert-waitcnts]`), and with `--listing` one line per value
(`v100 <- value 0 (<file>:12)`).

### A region with exits: places (experimental)

The form `tools/asm2raw.py --split` writes for a kernel in which a branch crosses a cut; its words may change.

| | |
|---|---|
| `p = fx.place(name)` | a named point of the kernel between regions: a statement at the top level, outside every region, not under an `if`, not in a loop. `name` is spelled as a label, once in a kernel. The code in front falls into it; a none region directly in front ends in it |
| `p.read(register, type)` | the value the register holds when the code arrives at the place; register and type as `r.read`. The reads are the first statements at the place; a register once per place. Every region that arrives, by an exit or its end, leaves the register (written on every path, or bound); compiled code may fall only into a place without reads |
| `r.exit(name)` | an operand of `fx.rocdl.mir` where a label may stand, in the region whose `r` made it: the branch leaves the region for the place `name`, written in front of the region or behind it |
| a region with an exit | a top-level statement; no `r.read`; ends in the code behind it, the place written directly behind it where there is one (never, when its last entry is `S_BRANCH`); names EXEC and the mode register in `preserves=` when it writes them (no save); gfx942, gfx950; no `compiler="check"` region has exits |
| between the regions | nothing, where each region binds a value to the register it was read from; the wait of a bound compiled value stands in front of the first region that reads the register |
| refused | a loop of regions with two entries or two exit blocks; a region with exits under a per-lane branch; a read no region serves (`references/messages.md` §10b) |

The text report lists under `registers a value is read from` the registers read at the places the region
reaches, without a source line.

## Patterns from production kernels

- **A constant in a register, set once before the loop.** A constant that is no inline immediate is
  materialised in front of each use, inside the loop (machine LICM is off for manual-mode code), also when it is
  written before the loop. The cure is a placed named move before the loop:
  `c = fx.rocdl.mir("S_MOV_B32", bits, type=fx.Int32, out=reg.rocdl.SGPR32[n]).bitcast(fx.Float32)`.
  Without `out=` the allocator rematerialises it at each use. A scalar that feeds a
  packed instruction is held as a 64-bit register: an even register, the next one free.
- **Mode-aware helpers instead of forked ones.** `fx.region.current_mode()` gives the mode
  of the code being traced (`"auto"` or `"manual"`; `"manual"` in a `compiler="check"` region): a fence helper
  emits `sched_barrier(0)` only when it returns `"auto"`, and the helper's original path stays byte for byte what
  it was outside the region.
- **A load into LDS that was inline asm.** `s_mov_b32 m0, $0 ; s_nop 0 ; buffer_load_dword $1, $2, 0 offen
  offset:N lds` becomes `m0 = fx.rocdl.mir("S_MOV_B32", base, type=fx.Int32, side_effects=True)` and
  `fx.rocdl.mir("BUFFER_LOAD_DWORD_LDS_OFFEN", voff, rsrc, fx.Int32(0), N, 0, False, False, m0=m0, alias=...)`:
  `rsrc` from `fx.rocdl.get_buffer_rsrc(...)`; the scalar offset written as `fx.Int32(0)` is emitted as the
  literal `0`; the `s_nop 0` is not written, the compiler adds it.
- **Alias scopes: one per kind of LDS traffic that never overlaps, and every LDS access of the loop gets one.**
  An access without scopes waits for every pending load into LDS, and so does one that shares the load's scope.
  A named instruction takes `alias=(scopes, noalias)`; a `fx.generic_load`: `op = value.ir_value().owner`, then
  `op.attributes["alias_scopes"]` and `["noalias_scopes"]` as `ir.ArrayAttr`. For `fx.ptr_load` /
  `fx.ptr_store` no way was found: write them as `DS_READ2_B64_gfx9` / `DS_WRITE_B128_gfx9` with `alias=`.
- **The promise is the one the inline asm made by being invisible**: the kernel's own wait and barrier in front
  of the first read of the loaded buffer stay, as `fx.rocdl.s_waitcnt(...)` and `fx.rocdl.mir("S_BARRIER")`. Write
  a wait with `fx.rocdl.wait` (a nop with `fx.rocdl.s_nop`); a wait written as
  `fx.rocdl.mir("S_WAITCNT", ...)` counts as the author's too, but under `hazards="fix"` two such waits next
  to each other are a compile error.
- **Wide LDS accesses by name**: neighbouring LDS reads and writes are not fused in a region; write
  `fx.rocdl.mir("DS_READ2_B64_gfx9", ...)` where the reference build had the wide form, and
  `DS_WRITE2_B64_gfx9` for two stores. Operands: the byte address, the two 64-bit values, the two offsets (they
  count 8 bytes: `0, 2` is `offset1:2`), `False` for `gds`. In a `mode="manual"` region, compiled for gfx942 and
  gfx950 (the `s_waitcnt` between the two is the wait the read needs for the write):

  ```python
  fx.rocdl.mir("DS_WRITE2_B64_gfx9", addr, x0, x1, 0, 2, False, side_effects=True)  # e.g. ds_write2_b64 v0, v[2:3], v[4:5] offset1:2
  fx.rocdl.s_waitcnt(lgkmcnt=0)
  pair = fx.rocdl.mir("DS_READ2_B64_gfx9", addr, 0, 2, False, type=fx.Vector[fx.Int64, 2], side_effects=True)
  ```
  Use `pair` behind the region (a store): a read whose result nothing uses is deleted and the report has a
  `removed:` line for it.
- **Arithmetic as named instructions** is ordered like a memory instruction and keeps its form:
  `fx.rocdl.mir("V_SUB_F32_e32", a, b, type=fx.Float32)`, `"V_MUL_F32_e32"`, `"V_ADD_F32_e32"`. It is the only
  way to fix the form and order of arithmetic; exact for a subtraction and a multiplication, not for a
  fast-math sum, whose association the compiler otherwise chooses.
- **Buffer tensors before the region**: `fx.rocdl.make_buffer_tensor(...)` written in the first part and used
  behind a branch is reported as `moved`.

## Environment variables

| Variable | Effect |
|---|---|
| `FLYDSL_REGION_MODE` | overrides the modes; the values are `auto` and `manual` |
| `FLYDSL_REGION_LOCK=update` | rewrites the region locks instead of checking them |
| `FLYDSL_REGION_LOCK=compare` | checks the region locks and writes none: a missing file or section is an error |
| `FLYDSL_REGION_REPORT=<dir>` | keeps the region report of every compile |
| `FLYDSL_DUMP_IR=1`, `FLYDSL_DUMP_DIR` | IR and ISA dumps (`17_final_isa.s`, written even when the region check fails); dumping bypasses the disk cache |
| `FLYDSL_GPU_ARCH=gfx950`, `COMPILE_ONLY=1` | compile for another arch, launch nothing |
| `FLYDSL_RUNTIME_CACHE_DIR` | never point it at a used directory when measuring; `run.sh` and `run_arm.py` set fresh ones |
