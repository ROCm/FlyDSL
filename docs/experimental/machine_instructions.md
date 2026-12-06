---
orphan: true
---

<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 FlyDSL Project Contributors -->

# Named machine instructions (experimental)

`fx.rocdl.mir` emits one AMDGPU machine instruction by its name. LLVM selects the op to exactly that
instruction, with virtual registers, so the instruction is scheduled, gets registers, and is padded for
hazards and waits like one the compiler chose; no inline assembly is involved.

`mir` and `write_m0` are in `rocdl.__all__`, so the names `fx.rocdl.mir` and `fx.rocdl.write_m0` are stable
(`docs/api_stability.md`, section 2.1); `kept_as_written` is not in it and may change. The op
needs an LLVM build with the `fly-machine-op` and `fly-mir-fixes` extension patches; the ROCm backend switches selection on for
a kernel that uses the op.
Kernels written for earlier builds change their spelling: `fx.rocdl.mi` is `fx.rocdl.mir`. <!-- api-check: ignore -->

```python
lt = fx.rocdl.mir("V_CMP_LT_I32_e64", a, b, type=fx.Boolean)
r = fx.rocdl.mir("V_CNDMASK_B32_e64", x, y, lt, type=fx.Int32)
v = fx.rocdl.mir("DS_READ_B32_gfx9", addr, 0, False, type=fx.Int32, side_effects=True)
```

| Argument        | Meaning                                                                                                             |
| --------------- | ------------------------------------------------------------------------------------------------------------------- |
| `opcode`        | The instruction name of the LLVM pin, form included: `"V_BFM_B32_e64"`, `"V_MAX_U32_dpp"`, `"DS_READ_B32_gfx9"`       |
| `*operands`     | The operands in the instruction's order: a value for a register, a Python constant for an immediate field; a register name (a string) is an error, except in a `compiler="none"` region ([`region_modes.md`](region_modes.md)) |
| `type=`         | The type of the result; a pair for two results; `None` for none                                                     |
| `out=`          | The register of the result: a placement such as `reg.rocdl.VGPR32[20]`; a pair for two results; `"vcc"` writes a 64-bit scalar result (a lane mask) to VCC |
| `side_effects=` | `True` keeps the instruction in order with memory accesses; required for a load, a store or a side effect. It does not hold an instruction whose result nothing reads: that is deleted after selection with what only it read, and the region report has a `removed:` line (with `keep=True` a compile error instead) |
| `keep=`         | `True` keeps the instruction as written: the encoding, the operand order, its constants; a `compiler="check"` region sets it, and `keep=False` there is an error |
| `scc=`, `vcc=`, `m0=` | The value of SCC, VCC or M0 for an instruction that reads the register implicitly                             |
| `alias=`        | The alias scopes of an instruction that reads or writes LDS: a pair `(scopes, noalias)`                             |

The name, the operand count and each operand's type are checked against the instruction on the kernel's
target when the kernel is compiled. A mismatch is a `DSLCompileError` that names the instruction and the
operand; identical calls from one call site are reported once, with their number.

## Which names, which operands

LLVM writes the list for a target when it is given `-amdgpu-fly-machine-op-list=<file>`: one line per
instruction name, tab-separated.

```text
V_CNDMASK_B32_e64   ok   VGPR_32 = (src0_modifiers=0, VS_32, src1_modifiers=0, VS_32, SReg_64_XEXEC)
DS_READ_B128_gfx9   ok   AV_128_Align2 = (VGPR_32, imm, imm)                       side-effects
S_ADDC_U32          ok   SReg_32 = (SReg_32, SReg_32)                                             operands+=SCC results+=SCC
DS_READ_B32         ok   VGPR_32 = (VGPR_32, imm, imm)                              side-effects   operands+=M0
V_ADD_U32_e64_gfx9  no   'V_ADD_U32_e64_gfx9' is an encoding, not a code generation instruction
```

- Column three is what the instruction defines and the operands it takes: a register class, `imm` for an
  immediate field, `name=0` for an immediate that may be left out (all of them together).
- `side-effects` in column four: the op needs `side_effects=True`.
- Column five, where present: `operands+=` names the registers whose value is passed by keyword
  (`operands+=SCC` is `scc=`), `results+=` the registers a further result can take (next section).
- Column two is `ok`, or `no` with the reason. A name whose own predicates do not hold on the target is refused
  when the target has another instruction with the same encoding, which is what would be emitted:
  `fly.mir: 'BUFFER_LOAD_FORMAT_D16_XYZW_gfx80_OFFSET' is not available on gfx942` (the `*_gfx80_*` D16 buffer
  forms on gfx942 and gfx950: write the name without `_gfx80`).
- A name whose encoding on the target differs from it in an operand both have is refused as well, with the
  reason in column two: `'V_INTERP_P2_F32_e64' is encoded on gfx1100 as 'V_INTERP_P2_F32_inreg_gfx11', whose
  operand 5 takes a register of VGPR_32 where the instruction takes no register`. No name of gfx942 or gfx950
  is refused for this.
- An immediate of a field that defines fewer values than it has bits takes the defined values only: the SDWA
  selections `dst_sel`, `src0_sel` and `src1_sel` 0 to 6, `dst_unused` 0 to 2. Another value is refused when
  the kernel is compiled: `fly.mir: operand 4 of 'V_ADD_F32_sdwa' is the 2-bit field dst_unused, whose values
  are 0 to 2, got 3`.

## SCC, VCC and M0

Many instructions read or write a status register or M0 without naming it. With `mir`:

- the value that an instruction **reads** implicitly from SCC, VCC or M0 is passed by keyword: `scc=`
  (a `Boolean`, one bit for the wave), `vcc=` (a `Boolean`, one bit per lane), `m0=` (an `Int32`);
- an instruction that **writes** SCC or VCC implicitly gives it as one more result, a `Boolean`, when
  `type=` has one more entry. An instruction whose only output is the flag (`S_CMP_*`, `V_CMP_*_e32`) has
  it as its only result.

```python
lo, c = fx.rocdl.mir("S_ADD_U32", a, b, type=(fx.Int32, fx.Boolean))  # s_add_u32 lo, a, b
hi = fx.rocdl.mir("S_ADDC_U32", ah, bh, scc=c, type=fx.Int32)         # s_addc_u32 hi, ah, bh

lt = fx.rocdl.mir("S_CMP_LT_I32", a, b, type=fx.Boolean)              # s_cmp_lt_i32 a, b
r = fx.rocdl.mir("S_CSELECT_B32", x, y, scc=lt, type=fx.Int32)        # s_cselect_b32 r, x, y

m = fx.rocdl.mir("V_CMP_LT_I32_e32", u, v, type=fx.Boolean)           # v_cmp_lt_i32 vcc, u, v
w = fx.rocdl.mir("V_CNDMASK_B32_e32", u, v, vcc=m, type=fx.Int32)     # v_cndmask_b32 w, u, v, vcc
```

The register carries the value from the instruction that computes it to the one that reads it, as in
assembly; nothing is emitted in between. Several readers of one value are fine (one compare, two selects).

The value passed as one more operand instead is a compile error that names the keyword
(`'S_ADDC_U32' takes 2 operand(s), got 3; ...; it reads SCC implicitly: pass the value as scc=`), and so
is a keyword for a register the instruction does not read
(`'S_ADD_U32' does not read SCC implicitly, but scc= passes a value for it`).

**M0** has no instruction that writes it implicitly. The value an instruction reads from M0 is the result
of the named instruction that is to write M0: that instruction then has M0 as its destination, at the
place where it is written. A load into LDS in steps, with M0 written once and advanced in place:

```python
m0 = fx.rocdl.mir("S_MOV_B32", lds_address, type=fx.Int32, side_effects=True)   # s_mov_b32 m0, s
fx.rocdl.mir("BUFFER_LOAD_DWORDX4_LDS_OFFEN", voffset, rsrc, soffset, 0, 0, False, False, m0=m0)
m0 = fx.rocdl.mir("S_ADD_U32", 1024, m0, type=fx.Int32, side_effects=True)      # s_add_u32 m0, 1024, m0
fx.rocdl.mir("BUFFER_LOAD_DWORDX4_LDS_OFFEN", voffset, rsrc, soffset, 0, 0, False, False, m0=m0)
```

The same holds for VCC and the long compare, which has a destination operand: `V_CMP_LT_I32_e64` whose
result is the VCC of `V_CNDMASK_B32_e32` writes VCC.

When the register cannot carry the value, the value is copied into the register in front of the reader:
`s_mov_b32 m0, s`, and `s_nop` when that is right in front of a load into LDS; for SCC a save and a
restore. With `keep` that is a compile error that names the instruction in the way. The register carries
the value

- only inside one basic block,
- only while no other instruction writes the register in between,
- for a result written into M0, only if every use of that result can read it from there: the implicit
  read (`m0=`), or an operand of a named instruction that accepts the register (`s_add_u32 m0, 1024, m0`);
- for a result written into VCC, only if every use can read it from there: the implicit read (`vcc=`), or
  an explicit operand whose register class contains VCC (`v_cndmask_b32_e64 v0, v2, v0, vcc`,
  `s_and_b64 s[0:1], vcc, s[2:3]`).

Where the write stands among the other instructions is the order of the code: give the instructions
`side_effects=True` (`keep` implies it) when that position matters, for example to put another
instruction between the write of M0 and the load so that no `s_nop` is needed.

Limits: VCC cannot be connected on a wave32 target. EXEC is not an operand.

VCC as an explicit operand. For instructions kept as written (`keep=True`, `kept_as_written()`, a
`compiler="check"` region): a lane mask that an instruction wrote to VCC implicitly (the short compare) and
that is passed as an explicit operand is read from VCC: `V_CMP_LT_I32_e32` followed by `V_CNDMASK_B32_e64
..., mask` is `v_cmp_lt_i32_e32 vcc, ...` then `v_cndmask_b32_e64 v0, v2, v0, vcc`. An instruction with a
destination operand (the long compare, `S_OR_B64`) whose result is read only by explicit operands does not
write VCC by itself: `V_CMP_LT_I32_e64` followed by `V_CNDMASK_B32_e64 ..., mask` leaves the mask in a pair of
scalar registers the allocator picks (`v_cmp_lt_i32_e64 s[0:1], ...` then `v_cndmask_b32_e64 v0, v2, v0,
s[0:1]`), and in a `compiler="check"` region that is the error `unassigned: ... V_CMP_LT_I32_e64 ... defines
%8 (64 bits), which has no placement`. Give that instruction `out="vcc"` (`v_cmp_lt_i32_e64 vcc, ...` then
`v_cndmask_b32_e64 v20, v0, v0, vcc`; a compile error where a reader cannot read the result there), or place
the mask in a pair of scalar registers (`out=reg.rocdl.SGPR32[2:4]`: `v_cmp_lt_i32_e64 s[2:3], ...` then
`v_cndmask_b32_e64 v20, v0, v0, s[2:3]`). Both work in a `compiler="check"` region. Without `keep` the compiler chooses the encodings, so the listing may show
the short forms (`v_cmp_lt_i32_e32 vcc, ...` and `v_cndmask_b32_e32 ..., vcc`).

## A load into LDS and the waits

A load into LDS written with `mir` is a write to LDS for the compiler's waits. Written without `alias=`, it
is waited for by every later LDS read: the compiler adds `s_waitcnt vmcnt` in front of the first one,
whichever LDS variable it reads.

`alias=(scopes, noalias)` narrows that. It gives the instruction alias scopes: the scopes of the LDS it accesses and the
scopes it does not touch. They are the attributes that `alias_scopes` and `noalias_scopes` are on a load
and on `raw_ptr_buffer_load_lds`, so one set of scopes serves the named loads, the intrinsic loads and the
LDS reads and writes of a kernel. A later read then waits for the load only where its own scopes say it
may alias the load.

```python
domain = '#llvm.alias_scope_domain<id = "my_kernel.lds">'
buf = [ir.Attribute.parse(f'#llvm.alias_scope<id = "my_kernel.buf{i}", domain = {domain}>') for i in range(2)]

m0 = fx.rocdl.mir("S_MOV_B32", lds_address, type=fx.Int32, side_effects=True)
fx.rocdl.mir("BUFFER_LOAD_DWORDX4_LDS_OFFEN", voffset, rsrc, soffset, 0, 0, False, False, m0=m0,
            alias=([buf[0]], [buf[1]]))                 # writes buffer 0
value = fx.generic_load(pointer_into_buffer_1, count=4)
load = fx.as_ir_value(value).owner
load.attributes["alias_scopes"] = ir.ArrayAttr.get([buf[1]])     # reads buffer 1:
load.attributes["noalias_scopes"] = ir.ArrayAttr.get([buf[0]])   # no wait for the load above
```

The scopes are a promise that the compiler does not check, and the region report does not show a wait that
is missing: nothing flags it. Where a read does depend on the load, the wait is the author's: the kernel
needs its own `s_waitcnt` (and barrier) before it reads what the load wrote, as it does when the load is
inline assembly; or give the load and the read scopes that say they alias. Write that wait with `fx.rocdl.wait(...)`
(a nop with `fx.rocdl.s_nop(...)`). In a region a wait written as `fx.rocdl.mir("S_WAITCNT", ...)` counts
as the author's too, but under `hazards="fix"` two such waits next to each other are a compile error. A
named LDS read or write (`DS_READ_*`, `DS_WRITE_*`) takes `alias=` in the same way; any other instruction
with `alias=` is a compile error, and a load into LDS needs `scopes`, not only `noalias`.

The load into LDS that has no scope is an `fx.copy` or rocdl load whose LDS address is made from an integer
or written by `write_m0`: a later read that has a scope of its own, as LLVM gives each LDS variable of a
kernel that has two or more, is not waited for. In a manual region an address made from an integer is a
`RegionWarning`, and one written by `write_m0` a line of the region report.

## A 128-bit operand, and a result in a fragment

A buffer resource is passed as the pointer it is, where the instruction takes the four scalar registers
of a resource. A 128-bit result is a vector; `fx.memref_store_vec` puts it into a fragment (register
memory), from where `fx.gemm` and `fx.copy` use it.

```python
rsrc = fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(fx.get_iter(A), num_records_bytes=a_bytes))  # A's size
data = fx.rocdl.mir(
    "BUFFER_LOAD_DWORDX4_OFFEN", byte_offset, rsrc, 0, 0, 0, False,
    type=fx.Vector[fx.Float32, 4], side_effects=True,
)                                    # buffer_load_dwordx4 v[n:n+3], v, s[m:m+3], 0 offen
fx.memref_store_vec(data, fragment)  # a fragment of one atom, or one atom of it: fragment[None, i]
```

The operands of `BUFFER_LOAD_DWORDX4_OFFEN` are the byte offset register, the resource, the scalar offset,
then three immediates: offset, cache policy, swizzle. The element type of the vector is the fragment's;
two halves of a 128-bit value are slices (`data[0:2]`, `data[2:4]`; for 16-bit elements `data[0:4]`, `data[4:8]`), which cost
no instruction.

To put the resource into chosen registers, build it as four words and place those; the pointer has no
placement:

```python
base = fx.ptrtoint(fx.get_iter(A))
words = [base.to(fx.Int32), (base >> 32).to(fx.Int32) & 0xFFFF, num_bytes, flags]
rsrc = reg.rocdl.SGPR32[16:20](fx.Vector[fx.Int32, 4](words))   # s[16:19]
```

## A lane mask in chosen registers

The result of a long compare is a `Boolean`, which has no placement. Taken as the integer it is, `fx.Int64`
on a 64-lane target (or two words, `fx.Vector[fx.Int32, 2]`), it is one value for the wave in scalar
registers: it can be placed, and passed wherever an instruction reads a mask.

```python
m = fx.rocdl.mir("V_CMP_LT_I32_e64", x, 5, type=fx.Int64, out=reg.rocdl.SGPR32[4:6])  # v_cmp_lt_i32_e64 s[4:5], x, 5
r = fx.rocdl.mir("V_CNDMASK_B32_e64", a, b, m, type=fx.Int32)                         # v_cndmask_b32_e64 r, a, b, s[4:5]
```

## A result that is not used

`out=` places a result for the code that reads it. A result that nothing reads has no such code, and the
compiler would pick its register. Where the `out=` entry tells its registers, as `register_class[a:b]`
does (attributes `register_class` and `start`), they are the destination the instruction is emitted with,
as an assembly line names a destination that is not read:

```python
acc, _ = fx.rocdl.mir(
    "V_MAD_U64_U32_e64", a, b, c, type=(fx.Int64, fx.Int64),
    out=(reg.rocdl.VGPR32[0:2], reg.rocdl.SGPR32[4:6]),
)                                    # v_mad_u64_u32 v[0:1], s[4:5], a, b, c: the carry mask is not read
```

The registers are the first of the destination's register class that starts there (`SGPR32[4:6]` for a
64-bit scalar result is `s[4:5]`); a register the result cannot be in is a compile error. This is for the
registers the instruction defines, in the SGPR, VGPR and AGPR files, not for SCC or VCC.

## Kept as written

Like any instruction, a named one is still rewritten where LLVM sees a gain: shrunk to a shorter encoding,
commuted, given a folded constant, merged with an identical instruction or a neighbouring LDS access.
`keep=True`, or tracing the op inside `kept_as_written()`
(`from flydsl.expr.rocdl.mir import kept_as_written`), stops that: the instruction is emitted as written or
the compile fails with the reason. A kept instruction that has results needs at least one of them to be used.
