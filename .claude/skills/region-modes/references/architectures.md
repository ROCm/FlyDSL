# Architectures: gfx942, gfx950, gfx1250

## Architectures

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
| Compile only | gfx950; gfx1250 (limits in this file) |
| Not run on a build with the feature | the kernel tests (`tests/kernels`) |
| Commands of this file | `example_min.py` in both modes, a lock write and a lock check |

Load this before working for a target other than gfx942, or before claiming that something works on one.

## Summary

| | gfx942 | gfx950 | gfx1250 |
|---|---|---|---|
| What is verified | on the device: order, registers, lock, bit-identity, timing. The repository gate runs one `fx.region` test per level (`assist`, `check`), a kernel-level manual add and a `mir` compare there; the rest (the lifted and tuned kernels) is from acceptance runs recorded outside the repository | compiles, reports, locks; **no output was checked** | compiles, reports, locks; **not validated on hardware** |
| `manual` region | yes | yes | yes, with one refusal: a branch on a per-lane value |
| `compiler="check"` region | yes | yes | compiles: the compiler's `s_delay_alu`, `s_clause`, `s_set_vgpr_msb`, `s_wait_alu`, `v_nop` are `hazards=` lines |
| `compiler="none"` kernel | yes | compiles; **no output was checked** | no: refused in Python when the kernel is compiled |
| `compiler="none"` region inside other code | device tests in `tests/unit/test_region_none_mixed_device.py` | compiles; **no output was checked** | no: refused in Python when the kernel is compiled |

The LLVM extension patches are in `thirdparty/llvm-extensions/`, every `fly-*` entry under `extensions` in
`thirdparty/llvm-build-info.json` (the names: `references/setup.md`). Among them `fly-region-anchor` keeps a register
placement written in manual-mode code where it is written (on with `-amdgpu-fly-region-modes`), and a kernel
that uses `fx.rocdl.mir` needs `fly-machine-op` and `fly-mir-fixes`:
FlyDSL passes `-amdgpu-fly-machine-op`, `-amdgpu-fly-machine-op-warn` and `-amdgpu-fly-mir-fixes` for it.
A `compiler="none"` kernel needs `fly-mir-raw`; a `compiler="none"` region inside other code also needs
`fly-mir-raw-region` (the ops `rocdl.fly.mir.raw.region`), and one with exits `fly-mir-raw-region-exits` (the
op `rocdl.fly.mir.raw.region.br`; gfx942 and gfx950, compiled, not run on a device by the repository's tests).

For compile hints, function attributes and flags per target see `/llvm` (its `references/arch-gfx950.md` and
`references/arch-gfx1250.md`).

## gfx950

Compile for it with `FLYDSL_GPU_ARCH=gfx950`. A case whose `make_inputs` puts tensors on a device still needs
a GPU to build its inputs, so select one and pass `--compile-only`; `REGION_GPU=none` works only for cases
with host buffers (`example_min.py`, the lifter's test kernels):

```bash
RUN=${CLAUDE_SKILL_DIR}/scripts/run.sh
FLYDSL_GPU_ARCH=gfx950 REGION_GPU=0 $RUN 600 'python3 $TOOLS/run_arm.py --case file:$PWD/case.py --out $PWD/c950 --compile-only --expect-arch gfx950'
FLYDSL_GPU_ARCH=gfx950 REGION_GPU=none $RUN 300 'python3 $TOOLS/example_min.py lds'
```

The preshuffle GEMM written as a table (`schedule-table.md`) compiles for gfx950 with the same instructions
and waits, regions `ok`. A lock section is per arch: the first gfx950 build adds its section to a gfx942 lock.

What differs from gfx942:

- **One more wait state in places.** A listing lifted on gfx942 does not compile unchanged for gfx950 (it may
  need further waits or nops; the `compiler="check"` region warns, or with `hazards="error"` fails, as it should;
  on gfx942 and gfx950 the compiler adds neither under `"warn"` or `"error"`, only under `"fix"`).
- **M0 before a load into LDS.** The compiler wants one wait state between the instruction that writes M0 and
  the load. Written adjacent, each pair gets an `s_nop 0` (in a `compiler="check"` region under `"warn"` or
  `"error"` it is a finding, and the `s_nop` is not added). The write of M0 is your instruction
  (`m0 = fx.rocdl.mir("S_MOV_B32", addr, type=fx.Int32, side_effects=True)`, the load with `m0=m0`): put another
  instruction of yours between the two and no nop is added (`example_min.py lds` shows both).
- **A load into LDS and the waits** (`alias=` on the `mir` load): a load written without `alias=` is not waited for
  by a read that has alias information of its own (the scope LLVM gives each LDS variable of a kernel that has two
  or more, or scopes you wrote): the compiler adds the wait (`s_waitcnt vmcnt`) only where it finds that the access
  may depend on the load. `alias=` gives scopes that say two LDS accesses do not alias, so it adds no wait between
  them. The scopes are a promise nothing checks, and the region report does not show a wait that is missing: where a
  read depends on the load, write `fx.rocdl.wait(...)` in front of it, or give the load and the read scopes that say
  they alias.
- **An LDS read must stay an offset from an LDS buffer the compiler knows.** A read through `fx.inttoptr` of a
  placed address gets `s_waitcnt vmcnt(0)` with status `ok`; `fx.add_offset(buffer.ptr,
  placed - first)` avoids it.
- A pipeline that is unrolled at trace time (the FP8 4-wave GEMM: its K loop is unrolled) gives a region whose
  length depends on K. Its lock is for one shape; another K or
  block size is another section.
- **Not verified**: output. Say "compile only, output not checked" in any gfx950 result that was not run on a
  gfx950 device.

## gfx1250

Compile-only results; nothing here was validated on hardware.

### What compiles and is reported correctly

- A `manual` region keeps the written order, also as a loop body with WMMAs; dual-issue pairing (`v_dual_*`) is
  kept out of manual-mode code.
- A region with a branch on a **wave-uniform** value (`if wave == w:`, the form the gfx1250 GEMMs use for their
  TDM issue) is reported as parts `0`, `0.then.0`, `1`, each `ok`; also as the body of a dynamic loop, and
  around a whole loop (parts `1.loop.<m>`).
- A gfx1250 GEMM with its K-tile body written as a `manual` region (hint calls removed) compiles, and every
  part is reported `ok`.
- The lock: written, rechecked, passes after a change outside the region that renumbers registers, fails when the region is switched to `auto`.
- The register plan up to v1000 (budget 1024 for work-groups of 32 and 64 threads, 512 for 256, 128 for 1024),
  `fx.rocdl.mir` with ordinary opcodes and with WMMA.
- Author-written waits of the counters the gfx1250 GEMMs use (`s_wait_dscnt`, `s_wait_tensorcnt`) are reported
  as written.

### What does not

| Limit | Text or symptom | Way round |
|---|---|---|
| **A branch on a per-lane value in a `manual` region is refused** (`if tid < n:`; `example_min.py branch` is one) | `order: moved out of the region: pos -1 (k 3): s_wait_xcnt 0x0 [by now in bb.0]` and `... v_cmpx_gt_i32_e32 s2, v0 [by now in bb.0]`. The emitted code is in the written order: a limit of the checker | branch on a wave-uniform value, or keep the branch outside the region. A per-lane select was not tried |
| **Every padding instruction of the compiler is a `hazards=` line in a `compiler="check"` region** | the compiler's `s_delay_alu`, `s_clause`, `s_set_vgpr_msb` (any register at v256 or above), `s_wait_alu` and the `v_nop` of WMMA co-execution are its padding: each is a line of the warning (or the error under `hazards="error"`), with no call to write | `hazards="fix"`, or `manual` |
| The lock holds compiler insertions | in a GEMM's lock part of the lines are `v_nop`, `s_delay_alu` (`~` lines) and materialised constants (compared lines). They can change with code outside the region: a change of a `~` line is a `RegionWarning`, of a compared line the lock error | look at the diff first; update the lock if the outside edit is meant |
| Author-written waits are incomplete | `fx.rocdl.s_waitcnt` raises on gfx1250 (`fx.rocdl.wait(loadcnt=..., dscnt=..., kmcnt=...)` writes the split counters, as on gfx120x; it has no `expcnt` there); no call for `s_wait_alu`, `s_delay_alu`; `V_NOP`, `S_DELAY_ALU`, `S_WAITCNT_DEPCTR` through `mir` are deleted | the split-counter calls the kernels already use |
| Kernel-level `manual` | fails on a GEMM and on a small kernel with a divergent branch | regions |
| The written order costs registers | VGPRs rise from the hinted build to the region in source order | write the order so that operand registers are reused, and watch `vgpr_count` |

A missing wait is not something a functional check of the output is guaranteed to show; treat any gfx1250
result as unverified until it has run on hardware.

## `compiler="none"`: gfx942 and gfx950 only

A kernel written on registers is accepted for gfx942 and gfx950. Any other target is refused in Python
when the kernel is compiled, before LLVM sees it:
`kernel shift_kernel_0: region "shift" is compiler="none", and the none level is on gfx942 and gfx950 in this
version; the target is gfx1250` (a `ValueError`). On gfx942, `tests/unit/test_region_none_device.py` runs
two small kernels on the device and compares them with ordinary kernels. On gfx950 the same kernels compile;
no output was checked. LLVM checks the instruction names, the registers (`there is no register 'v300' on
gfx942`) and the counts the descriptor can declare (`1 to 256 on gfx942` for `descriptor_vgprs`) for the
target of the compile; nothing checks the hazards and waits of either target (they are findings of the
report).

A region on registers inside other code is accepted for the same two targets and refused the same way for
any other, gfx1250 included. `tests/unit/test_region_none_mixed_device.py` holds four such kernels, one of
which writes EXEC, compared on the device with ordinary kernels; their encodings are checked for gfx942.
A region that writes a field of the mode register (`S_SETREG_IMM32_B32`) is compiled for gfx942 there, its
`saved` and `edge` checked, and not run on the device. On
gfx950 the four compile, with each region emitted as written, no finding, and the same `edge` entries as on
gfx942 (EXEC saved in front of the region that writes it and restored behind it among them); no output was
checked.
