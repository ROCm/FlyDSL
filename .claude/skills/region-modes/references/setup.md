# Build, run wrapper, controls and verification

The detail behind the card (`SKILL.md`), which keeps the procedure.

## Is the feature in your build?

Region modes need the LLVM extension patches listed under `extensions` in
`thirdparty/llvm-build-info.json` (`fly-region-modes`, `fly-region-check`, `fly-regplan`,
`fly-region-plan`, `fly-machine-op`, `fly-region-spans`, `fly-region-vopd`,
`fly-region-access`, `fly-mir-fixes`, `fly-region-anchor`, `fly-mir-raw`, `fly-region-report`,
`fly-mir-raw-region`, `fly-region-written`, `fly-mir-raw-region-exits`, `fly-region-manual-hoist`;
`compiler="none"`, `references/none-level.md`,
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
the same bytes as on an LLVM without the extensions. The compile hint `llvm_options`
refuses every `amdgpu-fly-` name with a `ValueError` that names what sets it.

Check (compile only, no device):

```bash
REGION_GPU=none ${CLAUDE_SKILL_DIR}/scripts/run.sh 300 'python3 $TOOLS/example_min.py'
REGION_GPU=none ${CLAUDE_SKILL_DIR}/scripts/run.sh 300 'EXAMPLE_BREAK=1 python3 $TOOLS/example_min.py'
```

The first prints the region report of three small kernels (`status ok`); the second makes
each fail in its own way (a trace-time `ValueError`, a `plan:` violation, a wait the
`compiler="check"` region with `hazards="error"` does not write).


## Setting up a run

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


## Prove the instrument before reading it

- **Timing**: every `ab.py` run carries a positive control **of the kernel under test**:
  its own hint switch off, or its fences removed. First compare the code object's sha256 of that build with the shipped
  one: the hints can all be inactive in the configuration (then the ratio is 1 by
  construction; take another shape or a control variant). An added `s_nop` can be
  absorbed: put the control on the resource the trace shows saturated; a control that is
  absorbed or faster makes the run not attributable (`references/tuning.md`). The pair
  `example04:nohints` against `example04:hints` (clearly above 1 on gfx942) proves the
  instrument on a new machine, not your kernel.
- **"Equal" comparisons**: for bit-identity, a deliberately different kernel once (a
  reordered accumulation, `--case example04:reorder`, must give `DIFFERENT`); for the lock,
  a swap inside the region must fail; for a report, `EXAMPLE_BREAK=1`; for a trace, the
  no-hints build against the shipped one.


## Verifying

```bash
RUN=${CLAUDE_SKILL_DIR}/scripts/run.sh
REGION_GPU=0 $RUN 600 'python3 $TOOLS/run_arm.py --case file:$PWD/orig_case.py --out $PWD/orig --save-output'   # the reference, once
REGION_GPU=none $RUN 120 'python3 $TOOLS/bitident.py $PWD/orig $PWD/try2'                                      # IDENTICAL, exit 0
REGION_GPU=none $RUN 120 'python3 $TOOLS/hotloop.py $PWD/try2/kernels.hsaco --out $PWD/try2.lst'
REGION_GPU=none $RUN 120 'python3 $TOOLS/compare_listing.py --expected $PWD/orig/hotloop.lst --got $PWD/try2/kernels.hsaco --only "v_mfma|ds_read|ds_write|buffer_load|s_barrier" --mnemonics-only'
REGION_GPU=none $RUN 120 'python3 $TOOLS/skeleton.py $PWD/orig/hotloop.lst $PWD/try2/hotloop.lst'
```

- **No device run or timing (`references/tuning.md`) of a `compiler="check"` region that compiled with a `RegionWarning`
  line `not added`**: on gfx942 / gfx950 its binary lacks each wait or nop such a line names, and it can
  still pass a bit-identity run and time faster. Write them, or use `hazards="fix"`, first. `run_arm.py`
  and `ab.py` set no warning filter: put `warnings.simplefilter("error", flydsl.RegionWarning)` into the
  case file, or run `python3 -W error::RuntimeWarning ...` inside the quotes of `$RUN` (in pytest
  `-W error::flydsl.RegionWarning`; `python3 -W error::flydsl.RegionWarning` is ignored).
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
