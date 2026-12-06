---
orphan: true
---

<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 FlyDSL Project Contributors -->

# Register allocation (experimental)

`flydsl.experimental.register_allocation` asks the register allocator to place per-thread register
memory at chosen numbers of a register class, such as the A/B operands of an MFMA in given AGPRs, an
accumulator in a given VGPR range, a few uniform values in fixed SGPRs. It also declares groups of
values that should, or should not, end up in one register.

The feature is experimental and may change or be removed without a deprecation period. It is
reached only as the subpackage `flydsl.experimental.register_allocation` (also
`fx.experimental.register_allocation`); this page imports it as `reg`:

```python
from flydsl.experimental import register_allocation as reg
```

| API                                                         | Description                                                                                        |
| ----------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| `reg.RegisterAllocator(register_class, start_idx)`          | Allocates new register memory in `register_class`, from `start_idx` upward                         |
| `reg.register_place(storage, register_class, *, start_idx)` | Places register memory created elsewhere, such as MMA fragments                                    |
| `reg.register_value(value, register_class, *, start_idx)`   | Returns an SSA value (a `Numeric`, a `Vector`) or a buffer resource, placed in `register_class`    |
| `register_class[n](value)`, `register_class[a:b](value)`    | `register_value` at `a`, for a value of at most `b - a` registers; `[n]` is `[n:n+1]`              |
| `reg.anchor(values, register_class)`                        | Keeps a value, or a list of them, in a VGPR at this point, at no number; not a placement           |
| `reg.RegisterRange`                                         | What `register_class[a:b]` is: read-only `register_class`, `start`, `count`, `stop`; callable      |
| `reg.rocdl.SGPR32`, `.VGPR32`, `.AGPR32`                    | The AMDGPU register classes; numbers are the ISA `sN`, `vN`, `aN`                                  |
| `reg.RegisterClass(target, name, register_bits)`            | Any LLVM register class by name and member width, such as `RegisterClass("amdgcn", "VGPR_32", 32)` |
| `reg.separate(members, *, name=None)`                       | Asks that the members, register memory or SSA values, stay in different registers                  |
| `reg.ring(name, members)`                                   | `separate` for a named set of buffers; the registers of each member are reported                   |
| `reg.share(members, *, name=None)`                          | Asks that the members use one register                                                             |
| `reg.cap(region, *, vgprs=None, agprs=None)`                | Records, on the kernel, a bound on the registers a region may use                                  |
| `reg.register_plan()`, `reg.kernel_caps(func_op)`           | The groups and caps declared so far; the caps recorded on one kernel                               |

[`examples/experimental/register_allocation/register_allocation.py`](../../examples/experimental/register_allocation/register_allocation.py)
uses register class indexing and `register_place` in complete kernels.

## Register classes and numbers

The register class is required: it is what the feature places values in. Register memory without
placement, where the compiler chooses both the class and the numbers, is created with
`fx.make_rmem_tensor` or `fx.make_fragment_like`.

Numbers index the members of the class and count whole members: `start_idx=40` in `SGPR32` is
`s40`. Every entry point takes `start_idx`, the first register; the storage or value occupies it
and the registers after it, exactly.

Placement is a register allocation hint, not a guarantee. By default nothing checks the result:
when the requested registers are taken, unusable, or the value has to be split or spilled, LLVM
places the value or part of it elsewhere, normally in the same register class, and compilation
still succeeds without a diagnostic, in a few cases with wrong code (see
[Limitations](#limitations)); check the final ISA. With the register plan switched on (see
[What the register plan checks](#what-the-register-plan-checks)) every request that is not met is
recorded with its reason, and a kernel compiled with region modes fails on such a record instead
of compiling silently.

Even without such conflicts, the result can still fall short of the request in ordinary code, such
as an accumulator read element by element or carried around a loop: part of the value's live range
ends up in other registers. How closely a request is met also depends on the rest of the kernel and
on the LLVM version.

The registers are not reserved for the whole kernel: other values may use them before the first
write and after the last read. Because a fixed number sets a floor on the kernel's register count
(a value in `v200` makes the kernel use at least 201 VGPRs, which can lower occupancy), prefer low
numbers. The lowest registers hold kernel inputs such as the thread ID, the kernel argument
pointer, and the workgroup ID, so start fixed ranges above them. To plan one of those registers
itself, move the input out first: place it elsewhere with `register_value` and use only the placed
value, and do the same for values computed from it that live as long. While an input, or a value
the compiler keeps in its register, is in use, a placement there is not met; with the register
plan, the `pin-not-met` record names the value that holds the register.

## `reg.RegisterAllocator` — the register memory allocator

`RegisterAllocator` has the `allocate(T)` / `Storage[T]` interface of
[`fx.SharedAllocator`](../language/storage_and_allocator.md#fxsharedallocator--the-shared-memory-allocator)
and is used the same way inside a `@flyc.kernel` body. Every allocation is placed in the
allocator's class, so group values by class: one struct per class, allocated by an allocator for
that class.

```python
@fx.struct
class BlockRegisters:  # uniform across the block
    base: fx.Int32
    bias: fx.Int32

@fx.struct
class LaneRegisters:  # one value per lane
    x: fx.Int32
    y: fx.Int32
    result: fx.Int32

# Inside a @flyc.kernel body:
sgprs = reg.RegisterAllocator(reg.rocdl.SGPR32, start_idx=40)
vgprs = reg.RegisterAllocator(reg.rocdl.VGPR32, start_idx=32)
block = sgprs.allocate(BlockRegisters)  # s40-s41
lane = vgprs.allocate(LaneRegisters)    # v32-v34

block.base.poke(fx.block_idx.x * 64)
lane.x.poke(X[block.base.peek() + fx.thread_idx.x])
```

Sizes and alignments stay in bytes, as for shared memory: an allocation is aligned to the larger of
`dsl_align_of(T)` and `allocate(..., alignment=...)`. The same alignment constrains register
numbers: an allocation aligned to 16 bytes starts at a multiple of 4 registers, so the allocator
rounds its next number up.

```python
regs = reg.RegisterAllocator(reg.rocdl.VGPR32, start_idx=65)
count = regs.allocate(fx.Int32)                               # v65
tile = regs.allocate(fx.Vector[fx.Float32, 4], alignment=16)  # v68-v71
```

A type's alignment describes its byte layout, not hardware register rules. On gfx90a and later,
64-bit and wider VGPR/AGPR operands start at even registers, yet `fx.Vector[fx.Float16, 4]` is only
2-byte aligned. Raise the alignment with `fx.Align[T, A]` or `alignment=` where an instruction
requires it; a misaligned start leaves the hint without a usable register (see
[Limitations](#limitations)).

## `reg.register_place` — placing existing register memory

`register_place` places register memory that the allocator did not create, such as the fragments
made by the MMA API. Call it on the fragment itself, not on a view or slice of it, in the block that
creates it; the placement covers the whole fragment.

`start_idx` is used as given, without rounding: choose a start that meets the instruction rules
above, such as an even register for 64-bit and wider operands on gfx90a and later.

```python
frag_A = thr_mma.make_fragment_A(A)
frag_B = thr_mma.make_fragment_B(B)
frag_C = thr_mma.make_fragment_C(C)

# Request A/B in AGPRs and C in VGPRs.
reg.register_place(frag_A, reg.rocdl.AGPR32, start_idx=0)  # a0-a3
reg.register_place(frag_B, reg.rocdl.AGPR32, start_idx=4)  # a4-a7
reg.register_place(frag_C, reg.rocdl.VGPR32, start_idx=64)  # v64-v79
```

`RegisterAllocator` is a layout convenience over `register_place`.

## `reg.register_value` — placing an SSA value

`register_value` places a value instead of register memory: a `Numeric` or a `Vector` computed in
the kernel, or a kernel argument. It returns the value with the placement; only the returned value
is placed, so use it instead of the original.

```python
bias = reg.register_value(bias, reg.rocdl.SGPR32, start_idx=40)        # s40
x = reg.register_value(X[i], reg.rocdl.VGPR32, start_idx=32)           # v32
y = reg.register_value(x * 3 + bias, reg.rocdl.VGPR32, start_idx=33)  # v33
```

Indexing a register class gives the same call with a size check. `[a:b]` places a value of at most
`b - a` registers (32 bits each for the classes in `reg.rocdl`) at registers `a` to `b - 1`, and
`[n]` is `[n:n+1]`. A range takes both a start and a stop, and a value that does not fit raises
`ValueError`:

```python
bias = reg.rocdl.SGPR32[40](bias)   # reg.register_value(bias, reg.rocdl.SGPR32, start_idx=40)
acc = reg.rocdl.VGPR32[64:68](acc)  # v64-v67; acc has at most 4 x 32 bits
```

The instructions that compute the value are chosen as without placement; when one of them writes
other registers, its result is copied into the requested ones. In particular, placing the value read
from an MMA fragment (`frag.load()`) does not make the MMAs accumulate there: place the fragment
itself with `register_place` for that.

### Using the original after placing it

Only the returned value is placed. The original may still be used after the call, by the kernel
or by the compiler, which finds the same value again in another computation (a common
subexpression, the same expression inside library code, an induction variable it made for a
product, a shared constant). With the register plan on, the original then lives in a register of
the allocator's choice and the placed value is a copy of it: one move where `register_value` is
called, inside a loop if the call is. Nothing is rejected, and the plan reports the copy: the
placement is `honoured`, with `copy_of` naming the register it is copied from. Without the
register plan the original and the placed value compete for the place, and either may lose
without a diagnostic.

```python
row = tid * 16
placed = reg.rocdl.VGPR32[76](row)   # v76 = copy of row
x = X[placed]                        # reads v76
Y[tid] = x + row                     # row is still used: it stays in its own register
```

The register is even on purpose. A value that is used as an index is the low word of a 64-bit
address register, so the placement is of that register, `v76-v77`, and a 64-bit vector register
starts at an even number: at `VGPR32[75]` the same code fails with `bad-start: v75 was asked for
a 32-bit value, which the compiler holds as word 0 of the 64-bit register ...`. Give such a value
an even register and leave the next one free.

To avoid the move, use only the returned value after the call, and place a value where it is
computed last, not an intermediate that other computations are derived from.

### Placing a buffer resource

A buffer tensor (`fx.rocdl.make_buffer_tensor`) reads and writes through a buffer resource, four
32-bit words that every `buffer_load` and `buffer_store` names as `s[n:n+3]`. `register_value`
places it: pass the buffer tensor, or its buffer-descriptor pointer, and use what is returned.

```python
gA = reg.rocdl.SGPR32[36:40](fx.rocdl.make_buffer_tensor(A))  # resource of gA in s36-s39
gB = reg.register_value(fx.rocdl.make_buffer_tensor(B), reg.rocdl.SGPR32, start_idx=40)  # s40-s43
```

Every `fx.copy` through the returned tensor, and through tensors made from it (slices, divides,
partitions), loads and stores with the placed registers; the registers no longer depend on the
order in which the resources are created or on other code in front of a loop. The tensor passed in
still refers to the unplaced resource. A resource takes four SGPRs that start at a multiple of 4
(`SGPR32[36:40]`, not `[37:41]`); another class or start is a compile error.

## `reg.anchor` — keeping a value in a register at a point, at no number

```python
p = reg.anchor(p, reg.rocdl.VGPR32)              # one value
o0, o1 = reg.anchor([o0, o1], reg.rocdl.VGPR32)  # a list or tuple: the same shape back
```

The code in front of the call computes the value; the code behind it reads it from a VGPR. The compiler
neither moves the computation across the call nor folds it into what reads it, and it chooses the register.
It is not a placement: the register plan does not list it, and in a `compiler="check"` region it does not
count as one. Use the returned value from there on. `reg.rocdl.VGPR32` is the only class it takes.

- In `auto` and `assist` code it is an empty inline asm whose outputs are tied to its inputs (one asm for a
  list), the form kernels wrote by hand.
- In a `compiler="check"` region, where inline asm is refused, it adds no instruction: a register class hint on
  each 32-bit word of the value. The value must already have its register: it enters the region, or the
  instruction that makes it has `out=`. Two cases are errors at the end of the `with` block: the value is made
  in the region by an `fx.rocdl.mir` without `out=` ("an anchor is not a placement"), and the value without
  the anchor is read behind it ("read again without the anchor", which would cost a copy nobody wrote).
  Read behind the region instead, the value without the anchor is refused by the check after code generation,
  as a copy the register plan added (`unassigned: ... COPY`), a message that does not name the anchor.

## Register groups and caps

A group relates its members to each other instead of naming registers. A member is register memory,
such as an MMA fragment or storage from `RegisterAllocator`, or an SSA value of whole 32-bit
registers.

```python
reg.ring("kbuf", [frag_A0, frag_A1])   # two fragments that never share a register, reported as "kbuf"
reg.separate([frag_B0, frag_B1])       # the same, without a name
a, b = reg.separate([a, b])            # SSA values: use the returned ones
x, y = reg.share([x, y])               # one register, if they are not live together
reg.cap("mma", vgprs=128)              # region "mma" stays below v128
```

- Register memory is given as for `register_place`: the fragment itself, in the block that creates
  it. Every value read from or written to it is a member, so one fragment is usually many registers
  over the kernel. A part of it that is narrower than a register, such as one 16-bit element read
  alone, is not steered. The calls return the storage as given.
- For an SSA value only the returned value carries the group, as with `register_value`.
- `separate` and `ring` steer the allocator away from the other members' registers. Without them,
  values that are never live at the same time usually reuse one register. The steering is a
  preference: LLVM drops it where it would cost registers near an occupancy limit, and it applies to
  vector registers only (members in SGPRs are recorded and not steered). Members that end up in one
  register are reported; placing the members settles it.
- `share` is the opposite preference. It cannot hold for values that are live at the same time, and
  a placed value keeps its place.
- `cap` does not steer anything. It is recorded on the kernel, as the attribute `fly.register_caps`
  of its `gpu.func`, for the check after allocation that knows the regions; this package does not
  check it. Being part of the kernel, a cap is part of the JIT cache key.

The groups need the `fly-regplan` LLVM extension. FlyDSL turns its switch on for a kernel that
declares a group or a cap, has a region, or is compiled with the hint `region_mode="manual"`; on an
LLVM built without the extension such a kernel does not compile.

`reg.register_plan()` returns the groups and caps of the `@flyc.jit` function being compiled. Each
member of a group has a tag, which is how reports name it; `describe_tag(tag)` maps a tag back to
the group name and member. `reg.kernel_caps(func_op)` returns the caps of one kernel.

## What the register plan checks

For such a kernel LLVM records every placement it cannot meet, each with the function's VGPR, SGPR
and AGPR budget. The budget follows from the kernel's work-group size: a placement in `v130` is fine
with a budget of 256 and past a budget of 128. The records are in the kernel's region report: a
placement that is not met fails the compile with a `RegionError` that names it, and
`compiled.region_report_text(plan=True)` prints the plan. A kernel with none of these has its
placements as hints that nothing checks.

| Record        | Meaning                                                                                           |
| ------------- | ------------------------------------------------------------------------------------------------- |
| `past-budget` | A register past the function's budget                                                             |
| `past-file`   | A range past the end of the register file                                                         |
| `reserved`    | A register the function keeps for itself; the message names it and lists the reserved ones        |
| `bad-start`   | A start the value's registers do not have; the message gives the nearest starts                   |
| `two-places`  | One register asked to be in two places                                                            |
| `overlap`     | Two placed values that are live at once in one register                                           |
| `pin-not-met` | A placement that passed the checks above and still does not hold; names what holds the register   |

A request that is refused before allocation (the first five) is allocated like an unplaced value,
so the compile completes and the record is what reports it. Without the register plan the same
request is silent or, on a reserved register, ends the compilation with LLVM's "ran out of
registers".

A message states what was asked, what was given, and why. When the compiler holds a placed value
as a part of a wider register, the message says so before the reason, because the reason is then
about the wider register:

```text
bad-start: s46 was asked for a 32-bit value, which the compiler holds as word 3 of the 128-bit
register %21 (...), so the whole register is asked to be at s43-s46: s43-s46 is not a place for a
128-bit value: a 128-bit SGPR register starts at a multiple of 4, the nearest places are s40-s43
and s44-s47 (SGPR budget 102); place the wider value instead, or leave this one unplaced
```

### SGPR placement

SGPRs hold uniform values, and the compiler merges and widens them more freely than per-lane
values. Three things to know when placing them:

- **Reserved registers.** Some SGPRs below the budget are not for kernel values: on gfx942 `s32`
  (the stack pointer) and `s100`-`s101`. The `reserved` record lists them for the kernel at hand.
- **A scalar that is a part of a wider value is placed with it.** A 32-bit value that is only an
  element of a vector (one word of a hand-built buffer resource), the low half of a zero-extended
  index, or a constant shared with a wider constant (a 0 taken from a 128-bit zero) is kept inside
  the wider register, and its placement then asks for the whole register (the message above, or
  `two-places` when the wider value is placed as well). Place the wider value; do not place a scalar
  that only feeds a placed vector, and do not place constants.
- **A slot of SGPR register memory in a loop.** An `Int32` from
  `RegisterAllocator(SGPR32).allocate` that is read and advanced in a loop has an old and a new
  value, and the compiler may keep the old one in use after the new one is made: an `overlap` of
  two values at one register ("two values of one placed variable"). Across the loop the slot may
  also be carried as a vector of bytes, which becomes a 128-bit register (the merged message
  above). Carry such a value with the loop instead and place each new value where it is computed;
  leave the initial constant unplaced:

  ```python
  for k, (offset,) in range(n, init=[fx.Int32(first)]):
      ...                                              # uses offset
      offset = reg.rocdl.SGPR32[44](offset + step)     # the next value, in s44
      yield (offset,)
  ```

The limitations below apply to every entry point.

## Limitations

Placement does not change which instructions compute a value. The list below describes behavior
observed so far; it is not exhaustive, and other kernels may show other gaps between the request and
the result.

- **Conflicts move values silently.** If the requested registers are held by another live value,
  including another placed value, cannot hold the value (a misaligned start, or a range past the end
  of the register file), or register pressure forces a split or spill, the value or part of its
  live range ends up in other registers, with copies.
- **Placing part of a placed value.** Every read of placed storage is hinted, including a read of a
  single element, such as storing an MMA accumulator element by element. The hint of the element
  and the hint of the whole value compete, so the element can be copied out of the whole value,
  often through other registers, may not end up in its own register, and later reads of the whole
  value may come from a copy; the instructions that last write the whole value, such as the final
  MMAs into an accumulator, may write other registers. Where possible, read the whole storage once
  (for example `frag.load()`) and work on that value.
- **Loop-carried VGPR values may leave their registers.** A placed VGPR value carried around a
  loop, such as an MMA accumulator in VGPRs, can be in its registers within each iteration but not
  across the loop's back edge. Whether this happens depends on the rest of the kernel: with the
  accumulators of `examples/04-preshuffle_gemm.py` placed in VGPRs, the last MMA of each iteration
  writes other registers and the first MMA of the next iteration writes the placed ones again; a
  simpler K loop keeps them in place. MMA accumulators placed in AGPRs stayed in their registers
  across iterations in every kernel tried.
