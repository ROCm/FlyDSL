---
orphan: true
---

<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 FlyDSL Project Contributors -->

# Change a few instructions of a kernel you already have: lift a stretch in place (experimental)

You have a FlyDSL kernel that works, and its compiled code has a stretch you want to change instruction by instruction:
another immediate, another order, a wait moved, and you want the rest of the kernel to stay as the compiler makes it.
The way is to lift the stretch from the kernel's own listing into a `compiler="check"` region, put the region into the
kernel where the stretch was, edit the lifted instructions, compare the new build with the old one, and lock the region.
This page walks through it on a small kernel, compile only; every command and every output on it was run.
[`region_modes_one_to_one.md`](region_modes_one_to_one.md) says what the lifted region promises and what the tool
refuses; [`region_modes_limits.md`](region_modes_limits.md) lists the limits of this path.

Words used here: a *listing* is the text of the compiled instructions, one per line (a wait or nop line starts
with `~`); a *stretch* is a run of consecutive instructions of it, and as the input of the tool a *fragment*; a
*live-in* is a register the stretch reads before it writes it, a *live-out* one it leaves written; the *lock* is
the file `<source>.regions.lock`, with one *section* per locked region.

## The kernel

A case file, in a folder of your own: the kernel, its launcher, and host buffers that only stand for the
arguments, so that it compiles without a device. `scale_case.py`:

```python
import torch

import flydsl.compiler as flyc
import flydsl.expr as fx

GROUPS, BLOCK = 4, 64


@flyc.kernel
def scale_kernel(A: fx.Pointer, C: fx.Pointer):
    i = fx.block_idx.x * BLOCK + fx.thread_idx.x
    x = A[i]
    C[i] = (x * 3 + 7) * x + 5


@flyc.jit
def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
    scale_kernel(A, C).launch(grid=(GROUPS, 1, 1), block=(BLOCK, 1, 1), stream=stream)


JIT = launch


def make_inputs(seed=0):
    buf = torch.zeros(GROUPS * BLOCK, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    return {"buf": buf, "args": (ptr, ptr)}


def output(inputs):
    return inputs["buf"]
```

`REPO` below is your checkout of the repository and `SCRIPTS` is `$REPO/.claude/skills/region-modes/scripts`. Run
every command from the folder of the case file, with FlyDSL importable (the skill's `run.sh` only sets that up).

## 1. Compile it and keep the listing

```bash
python3 $SCRIPTS/run_arm.py --case file:scale_case.py --out orig --compile-only
python3 $SCRIPTS/hotloop.py orig/kernels.hsaco --whole --out orig.lst
```

`--whole` lists the whole function, not the hot loop. For gfx942 the listing is:

```
s_load_dwordx4 s[4:7], s[0:1], 0x0
v_lshl_or_b32 v0, s2, 6, v0
v_ashrrev_i32_e32 v1, 31, v0
v_lshlrev_b64 v[0:1], 2, v[0:1]
~ s_waitcnt lgkmcnt(0)
v_lshl_add_u64 v[2:3], s[4:5], 0, v[0:1]
global_load_dword v4, v[2:3], off
v_lshl_add_u64 v[0:1], s[6:7], 0, v[0:1]
~ s_waitcnt vmcnt(0)
v_mad_u64_u32 v[2:3], s[0:1], v4, 3, 7
v_mad_u64_u32 v[2:3], s[0:1], v2, v4, 5
global_store_dword v[0:1], v2, off
s_endpgm
```

## 2. Find the stretch

In a real kernel the stretch is where the time goes, and a device finds it: a thread trace of the kernel
(`references/tuning.md`, section 6 of the skill) or the nop probe (section 5), which puts an `s_nop` at a place and
sees what it costs. This walk-through has no device and does not show either. Here the stretch is the two
`v_mad_u64_u32`: the arithmetic of the kernel. Count instructions as `--slice` does, from 0 and without waits and
nops: they are 7 and 8. `--slice A:B` holds both ends, so `--slice 7:8` is these two instructions.

## 3. Slice it

```bash
python3 $REPO/tools/asm2region.py orig.lst --steps --slice 7:8
```

```
asm2region steps: orig.lst [7:8; kept in front of 7: s_waitcnt vmcnt(0)]  (arch gfx942)
instructions 2, waits and nops 1: other 2
not a loop body (the last line is no branch): nothing is carried
...
pos  kind   producer         lds  carried  instruction
  ~  wait   -                -    -        s_waitcnt vmcnt(0)
  7  other  v4=live-in       -    -        v_mad_u64_u32 v[2:3], s[0:1], v4, 3, 7
  8  other  v2=7 v4=live-in  -    -        v_mad_u64_u32 v[2:3], s[0:1], v2, v4, 5
```

The wait in front of position 7 stays with the slice. The table says what each instruction reads: both read `v4`,
which nothing in the stretch writes, so `v4` is a live-in; the second reads `v2`, which instruction 7 wrote.
`--steps` writes nothing. For a loop body `--loop` and `--stages` apply (see `region_modes.md`).

## 4. Lift it

```bash
python3 $REPO/tools/asm2region.py orig.lst --slice 7:8 --arch gfx942 --out lift --name stretch --hazards error
```

The report names what the region needs from the code around it:

```
written in the region: 2 of 2 instructions, and all 1 waits and 0 nops
cannot be written: 0

live-in registers (1 values, 1 registers): live_ins() of the region file places them; the author names the kernel value of each
    v4           in_v4          1 x 32 bit   first read by line 1: v_mad_u64_u32 v[2:3], s[0:1], v4, 3, 7

live-out registers (2 values): what the region leaves in registers it wrote
    v[2:3]       v2_2       NOT read inside   from line 2: v_mad_u64_u32 v[2:3], s[0:1], v2, v4, 5
    s[0:1]       s0_2       NOT read inside   from line 2: v_mad_u64_u32 v[2:3], s[0:1], v2, v4, 5
```

`lift/stretch_region.py` holds `def stretch(in_v4, *, name="stretch", lock=False)`, which returns the live-outs as a
dict, and its region is

```python
with fx.region(name, mode="manual", compiler="check", hazards="error", lock=lock):
    fx.rocdl.s_waitcnt(vmcnt=0)  # s_waitcnt vmcnt(0)
    v2_1, s0_1 = fx.rocdl.mir("V_MAD_U64_U32_e64", in_v4, 3, fx.Int64(7), type=(W2, W2), out=(V[2:4], SG[0:2]))
    v2_2, s0_2 = fx.rocdl.mir("V_MAD_U64_U32_e64", v2_1[0], in_v4, fx.Int64(5), type=(W2, W2), out=(V[2:4], SG[0:2]))
```

(each `mir` line also ends in a comment with the assembly it was lifted from).

## 5. Put it in the kernel

Copy `lift/stretch_region.py` next to the case file: it is your source from here on. Its head says so: lifting again
with `--out lift --name stretch` writes the file in `lift/` anew, with the report and `stretch.expected.lst`, and an
edit made there is lost. The copy is the file you edit (step 6).

Copy `scale_case.py` to `inplace_case.py`; in its kernel, the source that made the stretch is replaced by the call.
The live-in is bound to the register the listing has it in, with a placement, and the live-out that the code behind
uses is read from the dict:

```python
import stretch_region as lifted
from flydsl.experimental import register_allocation as reg

V = reg.rocdl.VGPR32

@flyc.kernel
def scale_kernel(A: fx.Pointer, C: fx.Pointer):
    i = fx.block_idx.x * BLOCK + fx.thread_idx.x
    x = A[i]
    out = lifted.stretch(V[4](x))
    C[i] = out["v2_2"][0]
```

Compile it, keep its listing, and compare it with the original:

```bash
python3 $SCRIPTS/run_arm.py --case file:inplace_case.py --out new1 --compile-only
python3 $SCRIPTS/hotloop.py new1/kernels.hsaco --whole --out new1.lst
python3 $SCRIPTS/compare_listing.py --expected orig.lst --got new1/kernels.hsaco --whole
```

```
expected orig.lst: 11 instructions, 2 waits/nops
got      new1/kernels.hsaco: 11 instructions, 2 waits/nops
FAIL: listing differs in 1 place(s):
  order differs: 'v_lshl_add_u64 v[0:1], s[6:7], 0, v[0:1]' expected at 6, got at 8
```

The stretch is as it was, and one instruction **outside** it moved: the address of the store, which the compiler
had in front of the stretch, now stands behind the region. A region fixes its own instructions and not the auto
code around it; the instructions of the code behind a region can come out in another order. Read each such line and
decide if it matters; do not hide it. Here it does not: the address is made from values the region does not touch.
A `diff` of the two listings without their `#` header lines shows the same, and nothing else:

```bash
diff <(grep -v '^#' orig.lst) <(grep -v '^#' new1.lst)
```

```
8d7
< v_lshl_add_u64 v[0:1], s[6:7], 0, v[0:1]
11a11
> v_lshl_add_u64 v[0:1], s[6:7], 0, v[0:1]
```

The comparison of the original with the lifted-in-place build is the baseline for the edit: from here on compare
with `new1.lst`.

The check that compares the rest of the kernel, as a verdict and not as a reading of two listings, is
`tools/region_compare.py --outside`. Give it the stretch of the original that became the region, and the region
report of the new build to find the region in `new1.lst`:

```bash
python3 $REPO/tools/region_compare.py --outside orig.lst new1.lst --orig-slice 7:8 \
    --report new1/regions/scale_kernel_0.gfx942.regions.json --region stretch
```

```
outside the region: 9 instructions in ORIG (7 before, 2 after), 9 in NEW (6 before, 3 after)
region: ORIG 7:8 (2 instructions), NEW 6:7 (2 instructions), 0 edited
verdict outside: REORDERED
outside: 9 instructions, 0 added, 0 removed
crossed the region: v_lshl_add_u64 v[0:1], s[6:7], 0, v[0:1] (in front -> behind)
waits and nops outside: equal
result: FAIL
```

The verdict is EQUAL only when the instructions outside the region have the same registers, the same order and the same
split in front of the region and behind it; the exit status is then 0, and 1 for REORDERED, REGISTERS or DIFFERENT. Here
the `v_lshl_add_u64` that the `diff` shows crossed the region, so the verdict is REORDERED with a `crossed the region:`
line for it, and `0 added, 0 removed` says that nothing was added or removed: the code moved. On a real kernel expect
REORDERED, with `crossed the region:` lines, or DIFFERENT: a region lets no instruction cross it, and the code around it
is scheduled and allocated anew. The `outside:` line then tells whether anything was added or removed, and
`waits and nops outside:` whether the waits and nops outside the region changed (`--waits` makes them decide).
Where the outside instructions differ, a `differences:` line counts them as moved (same text, other place),
changed (same mnemonic, other operands), added and removed, and one row per instruction follows with that word;
[`region_modes_limits.md`](region_modes_limits.md) says which stretches leave the rest unchanged.

## 6. Edit

An edit is a line of `stretch_region.py`. The constant of the first multiply-add, 7, becomes 9:

```python
v2_1, s0_1 = fx.rocdl.mir("V_MAD_U64_U32_e64", in_v4, 3, fx.Int64(9), type=(W2, W2), out=(V[2:4], SG[0:2]))
```

The trailing comment still names the 7; it is the assembly it was lifted from, so update it when you keep the file.
Build again and compare with `new1.lst`:

```
9c9
< v_mad_u64_u32 v[2:3], s[0:1], v4, 3, 7
---
> v_mad_u64_u32 v[2:3], s[0:1], v4, 3, 9
```

One instruction differs, and it is the one edited. What the edited kernel computes is yours to check on a device
against a reference; the compile shows the instructions, not the result.

## 7. Lock it

`lock=True` keeps the region in a lock file beside the file that holds the `with fx.region(...)`, here
`stretch_region.py.regions.lock`. Pass it in the call, `lifted.stretch(V[4](x), lock=True)`, and write the lock with
the new instruction:

```bash
FLYDSL_REGION_LOCK=update python3 $SCRIPTS/run_arm.py --case file:inplace_case.py --out new2 --compile-only
```

The section of the lock holds the instructions of the region, with the edit, and no `~` line:

```
[scale_kernel_0/stretch@gfx942#478aeea5]
# occupancy: vgprs=5 agprs=0 sgprs=8 lds=0 waves=8 lds_waves=8
= check
: 0
s_waitcnt vmcnt(0)
v_mad_u64_u32 v[2:3], s[0:1], v4, 3, 9
v_mad_u64_u32 v[2:3], s[0:1], v2, v4, 5
```

A later build without `FLYDSL_REGION_LOCK=update` compares with it. Edit the 9 to 11 and compile:

```
RegionError: region lock check failed
[scale_kernel_0/stretch@gfx942#478aeea5] no longer matches .../stretch_region.py.regions.lock:
  the key is the same (signature, constants and arch did not change), so the difference comes from the region's source, the compile hints or the compiler
  position 1: operands changed: locked 'v_mad_u64_u32 v[2:3], s[0:1], v4, 3, 9', now 'v_mad_u64_u32 v[2:3], s[0:1], v4, 3, 11'
--- locked
+++ compiled
@@ -2,4 +2,4 @@
 : 0
 s_waitcnt vmcnt(0)
-v_mad_u64_u32 v[2:3], s[0:1], v4, 3, 9
+v_mad_u64_u32 v[2:3], s[0:1], v4, 3, 11
 v_mad_u64_u32 v[2:3], s[0:1], v2, v4, 5
If the change is intended, rewrite the lock with FLYDSL_REGION_LOCK=update.
```

The lock keeps the region, not the code around it: the order of the auto code behind the region is what step 5
compared.

## The same in a real kernel

[`moe_gemm2_lift_region.py`](../../examples/experimental/region_kernels/moe_gemm2_lift_region.py) is MoE GEMM
stage 2 of `kernels/moe/moe_gemm_2stage/` with this path taken: the epilogue math of one fragment (six
`v_pk_mul_f32`, four `v_add_u32`, two `v_perm_b32`, after the last MFMA) lifted from the kernel's own listing,
gfx942 and gfx950. The live-ins are the accumulator, the scales and the routed weight, each bound with a placement as
in step 5. The edit puts two pairs of independent instructions in another order. Step 5's comparison of that kernel
with the original gives `outside: 158 instructions, 0 added, 0 removed` on gfx942, with 11 instructions that cross
the region and waits and nops that differ at 7 places, so the verdict is `DIFFERENT`. The last MFMA now sits right in
front of the region, and the region starts with the `s_nop 3` its result needs. On a gfx942 device the output of the
test's configuration is bitwise equal to the original's. The file and its lock are in
`examples/experimental/region_kernels/`.

## What this walk-through does not show

- A loop and memory inside the stretch. A stretch of a hot loop has many live-ins; the binding of each is a placement
  like the one above, and most lines of the in-place kernel are such bindings (`region_modes_one_to_one.md`, "What
  you still write").
- The stretch found on a device (step 2), and the result of the edited kernel on a device.
- gfx950: the same commands compile for it with `--arch gfx950` and `FLYDSL_GPU_ARCH=gfx950`; a listing is for one
  target, so lift again from the gfx950 build.
