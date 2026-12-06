# The measuring tools

Load this for a tool's options, the case-file protocol, or when a tool's output is unclear. The tools are in
`.claude/skills/region-modes/scripts/` (`$TOOLS` inside the wrapper, and on `PYTHONPATH` there), except
`asm2region.py`, `asm2raw.py`, `asm2kernel.py`, `region_report.py` and `region_compare.py`: those are
`$REPO/tools/`.

| File | What it is |
|---|---|
| `run.sh` | the run wrapper: this checkout's build, a fresh JIT cache, a timeout, optional GPU selection |
| `run_arm.py` | one compile in one process; keeps the code object, its hot-loop listing, the region reports, the output hash |
| `ab.py` | alternating A/B timing of several arms |
| `bitident.py` | are the outputs of two `run_arm.py` runs bit-identical? |
| `hotloop.py`, `compare_listing.py`, `segments.py`, `glued_waits.py` | the listing of a code object's hot loop, and comparisons of listings |
| `gemm04.py` | makes the built-in cases `example04:<variant>` from `examples/04-preshuffle_gemm.py` |
| `whoami.py` | which flydsl and LLVM a process loaded (evidence header of every run) |
| `example_min.py` | five small kernels, compile only; `EXAMPLE_BREAK=1` breaks each |
| `write_oplist.py` | writes the instruction list for `tools/asm2region.py` and for looking up `fx.rocdl.mir` names |
| `skeleton.py`, `war_dist.py` | listing tools: the skeleton of memory instructions, barriers and waits with the count of other instructions between them; for every load, how many MFMAs lie between it and the last MFMA that read a register it overwrites |
| `pair_ratio.py` | the ratio of two arms of a finished `ab.py` run neither of which is its base, judged by `ab.py`'s rule |
| `loopstat.py`, `cfloopstat.py`, `barrierstat.py`, `mfma_idle.py`, `valustat.py`, `trace_drive.py` | thread-trace analysis for a one-block loop, a loop with branches, a kernel without a loop, the matrix unit's idle share, the vector ALU's busy share; and the capture driver (`tuning.md` section 6) |

The tools need Python 3.10 or newer, `torch` with a GPU for device runs, and `llvm-objdump` / `llvm-readelf`
(the wrapper finds those of the LLVM the build was made with).

## `run.sh <timeout seconds> '<command>'`

| Parameter (environment) | Default | |
|---|---|---|
| `REGION_BUILD` | `build-fly` | the build directory, absolute or relative to the repository |
| `REGION_GPU` | unset | unset: devices as the environment gives them, no check. `<n>`: the command sees GPU n alone (`HIP_VISIBLE_DEVICES`), after a check that it is idle where `rocm-smi` is available. `none`: no device, `COMPILE_ONLY=1`, `FLYDSL_GPU_ARCH` defaults to gfx942 |
| `REGION_BUSY_OK` | unset | `1`: run although the selected GPU is not idle; its timings do not compare with those of an idle one |
| `REGION_SCRATCH` | `$PWD/.region-run` | where the fresh JIT caches go |

- Inside the command: `$REPO`, `$TOOLS`, `$PWD` (the directory you called the wrapper from), `$REF_LLVM` (the
  LLVM install the build was made with, from the build's `CMakeCache.txt`). Use double quotes inside the
  command string.
- `FLYDSL_RUNTIME_CACHE_DIR` is replaced by a new, empty directory on every call, whatever the caller's
  environment says: a shared or warm cache serves an older binary without compiling. The rest of the
  environment is kept (`FLYDSL_REGION_*`, `FLYDSL_GPU_ARCH`, `FLYDSL_DUMP_IR`, ...).
- A variable set in front of a wrapper around run.sh (K=v other.sh ...) is lost silently if that wrapper does not
  pass it on (docker exec does not by itself); set it inside the quotes: `run.sh 600 'FLYDSL_REGION_MODE=tile=auto
  python3 $TOOLS/run_arm.py --case file:$PWD/case.py'`.
- The idle check asks up to 8 times, 4 s apart: `rocm-smi` still shows 1 % for a few seconds after the
  previous process. Exit 3 when the GPU stays busy: `[run] GPU <n> is busy (or not there): nothing was run.
  fix: run again later (another user's run ends), or give an idle GPU with REGION_GPU=<n>; or accept:
  REGION_BUSY_OK=1 runs on the busy GPU, and its timings do not compare with those of an idle one`.
- Exit status: the command's; 124 on timeout. A pipe inside the command (`... | tail -1`) hides the status of
  what is in front of it.

## `run_arm.py`: one compile in one process

```bash
RUN=${CLAUDE_SKILL_DIR}/scripts/run.sh
REGION_GPU=0 $RUN 600 'python3 $TOOLS/run_arm.py --case file:$PWD/mine_case.py --out $PWD/try1'
REGION_GPU=0 $RUN 600 'python3 $TOOLS/run_arm.py --case example04:hints --out $PWD/hints --save-output'
```

| Option | |
|---|---|
| `--case` | `file:<case file>`, or `example04:<variant>`: the example as `hints` (as it is), `nohints` (no `hot_loop_scheduler()` call), `wrong` (a K block never accumulated), `reorder` (K blocks accumulated in the other order: a correct GEMM with other rounding, the control for bit-identity), `slow` (a wait before the first MFMA of every stage: a control for timing) |
| `--out` | optional: a new directory per run, `run_arm-XXXXXXXX` in the current directory, printed as `[run_arm] out <path>`; given, it must not exist yet. It holds `cache/` (the run's own JIT cache), `<kernel>.hsaco` (the code object the compile produced), `hotloop.lst` / `.json`, `regions/` (the region reports; not when `FLYDSL_REGION_REPORT` is set: they go where it points, and stderr says `run_arm: FLYDSL_REGION_REPORT is set, so the region reports go to <path>, not to <out>/regions. fix: unset FLYDSL_REGION_REPORT to have them in <out>/regions; or accept: read them where the variable points`), `output.sha256`, `result.json`, `whoami.json` |
| `--env K=V` | set before flydsl is imported (`--env FLYDSL_REGION_MODE=manual`) |
| `--time`, `--samples`, `--launches`, `--warmup` | timing: the median time per launch of back-to-back launches. For one look only; compare with `ab.py` |
| `--save-output` | keeps `output.pt`, for an element-wise report from `bitident.py` |
| `--compile-only`, `--expect-arch` | `COMPILE_ONLY=1`: nothing is launched; fail unless the code object targets that arch |
| `--no-listing`, `--seed` | skip the hot-loop listing; the seed of `make_inputs` |

It asserts exactly one real compile in the process and prints one `[run_arm] {...}` line: output sha256, code
object sha256, the hot-loop counts. A compile error (a `RegionError`) ends the run with the error text and a
non-zero status. A code object's sha256 is the identity of a build: two runs of one source must agree.

**A case file** defines:

```python
JIT                              # the @flyc.jit launcher
def make_inputs(seed=0) -> dict  # tensors; dict["args"] is the tuple of the launcher's positional arguments
def output(inputs)               # the result tensor, compared bit for bit
def reference_ok(inputs)         # optional: (bool, float) check against a host reference
```

`gemm04.py` has one as text (`FOOTER`): the driver of the example, as functions.

## `bitident.py <arm dir> <arm dir> ...`

Every arm against the first. `IDENTICAL: try2 == hints: output sha256 <16 hex digits> (different code objects)`,
exit 0; `DIFFERENT: reorder != hints ...: <n> of <N> elements differ in their bits; first at (<i>, <j>); max
|a-b| = <x>`, exit 1 (the control, with `--save-output` on both arms); exit 2 when the arms did not get the
same inputs or an arm's output changed inside its own process.

## `hotloop.py <code object> --out x.lst [--json x.json] [--whole] [--slice A:B] [--func NAME] [--loop N]`

The listing of the hot loop (the loop with the most MFMAs or WMMAs), read from the code object, never from a
`*_final_isa.s` dump. `--whole`: the whole kernel function. `--slice A:B`: instructions A..B of the hot loop, both
ends included, counted from 0 without waits and nops; the waits and nops in front of A and between A and B
stay (input for the lifter), and stderr says `hotloop: slice A:B: N instruction(s) (A..B inclusive), A '<insn>'
.. L '<insn>'; kept in front of A: <waits>`: the text of both ends, L the last instruction there (before B when the
loop ends first), so a wrong A or B shows before the fragment is lifted.

Listing format: one instruction per line; `~` in front of a wait or a nop (kept in place, compared separately,
never part of the order); a branch operand is `@<index of its target>`; `#` lines are comments, among them

```
# kernel: vgpr_count=191 sgpr_count=28 agpr_count=0 vgpr_spill_count=0 sgpr_spill_count=0 max_flat_workgroup_size=256 wavefront_size=64
# instructions=237 without_waits_nops=193 waits=44 nop_lines=0 nop_cycles=0 mfma=128 mfma_in_place=128 ds_read=32 ds_write=8 buffer_load=16 v_mov=0
```

`instructions=` counts waits and nops too; compare `without_waits_nops=`, `waits=`, `nop_lines=` and
`mfma_in_place=` between builds.

## `compare_listing.py --expected EXP.lst --got <x.hsaco or x.lst>`

Is the instruction order the same? Exit 0 same, 1 different (each difference names its instruction).

| Option | |
|---|---|
| `--only REGEX` | keep the instructions whose mnemonic matches, on both sides: `"v_mfma|ds_read|ds_write|buffer_load|s_barrier"` for the anchors of a GEMM loop |
| `--mnemonics-only` | drop the operands: a hand-written order may fold offsets and base registers differently, which is not an order difference |
| `--mask-registers` | `v12`, `v[4:7]`, `s5` become `v?`, `s?`: order and immediates |
| `--whole`, `--fragment` | compare against the whole kernel function; EXP must occur exactly once as a contiguous run (the lifter's check) |
| `--strict-padding` | wait and nop differences fail too (otherwise they are printed as a NOTE) |

## `ab.py --out <new dir> --rounds 5 --aa <arm> --arm name=<case>[,K=V] ...`

Alternating timing; the method and how to read it are in `tuning.md`, section 3. The first `--arm` is the base of
every ratio; `,K=V` sets an environment variable for that arm (`mine=file:$PWD/case.py,FLYDSL_REGION_MODE=manual`);
`--aa NAME` adds `NAME#2`, the same binary again, as the noise floor; `--reps 2` processes per arm per round;
`--summarize DIR` prints the summary of a finished run again. 4 arms x 2 processes x 5 rounds take
several minutes, so give the wrapper a timeout of 1800. The summary has one line per arm (its median time
per launch, the code object and the output hash), then the lines to read (`mine` is the
preshuffle GEMM written as a table, `schedule-table.md`):

```
noise floor (hints#2/hints, same binary): ratios <r1> ... <r5>  band [<lo>, <hi>]  max |d| <x>%
ratio mine/hints: median <m> range [<lo>, <hi>] per round <r1> ... <r5>  -> faster than base beyond noise
ratio nohints/hints: median <m> range [<lo>, <hi>] per round <r1> ... <r5>  -> slower than base beyond noise
outputs bit-identical across arms and rounds: True
```

Each process's directory is `<out>/r<round>/<arm>.<rep>/`, its log beside it. A ratio between two arms neither of
which is the base has no verdict line: compute it per round from `summary.json` and say so.

## `segments.py EXPECTED.lst GOT.lst` and `glued_waits.py x.lst [--expect "vmcnt(28) ..."]`

For pipelines with barriers: `segments.py` checks that between each pair of `s_barrier` both listings hold the
same number of MFMAs, LDS reads and buffer loads (did an instruction cross a barrier?); `glued_waits.py` prints,
for each `s_barrier`, the wait directly in front of it.

## Region reports and the lifter

`python3 $REPO/tools/region_report.py <dir or report.json> [--listing] [--plan] [--lock <file>]`,
`python3 $REPO/tools/region_compare.py -- <command>` (manual against auto, per region; the command runs twice
with the same arguments, so no fixed `--out` in it; `run_arm.py` without `--out` makes a new directory per run:
`region_compare.py -- python3 $TOOLS/run_arm.py --case file:$PWD/mine_case.py --compile-only`) and
`python3 $REPO/tools/asm2region.py ...` are tools of the repository: `api.md` and `lifting.md`. `asm2region.py LISTING
--steps --stages N` prints the step table and behind it the schedule text to paste (`lifting.md`, its legend;
`schedule-table.md`, a sample). A stage ends at its last MMA or, when an `s_barrier` stands between that MMA and
the next stage's first MMA, in front of the first such barrier, which opens the next stage: a load in front of
that barrier stays in the stage that issues it.

`region_report.py`, `region_compare.py` and `asm2region.py` exit 0 when all is well, 1 on a finding, a difference or an input they cannot read (one line, no traceback), and 2 only on a usage error, which includes an option that does nothing with the others given. With `--steps` or `--census` an option of the region written (`--compiler`, `--m0-nop`, `--live-out`, `--group`, ...) is refused: neither writes a region.

The report's second line is the kernel's occupancy, `registers 150 VGPRs, 0 AGPRs, 20 SGPRs, LDS 16384 bytes (static LDS only): 3
waves per SIMD (registers allow 3, LDS allows 4)` (`occupancy` in the JSON); a lock section keeps it as the
comment `# occupancy: vgprs=.. agprs=.. sgprs=.. lds=.. waves=..` (only the waves are compared), and a compile
whose registers allow another number of waves per SIMD than the locked one fails the lock check.

## Thread-trace scripts

`loopstat.py`, `cfloopstat.py`, `barrierstat.py`, `mfma_idle.py`, `valustat.py` read a decoded dispatch
directory (`ui_output_agent_<pid>_dispatch_<n>`); `tuning.md` section 6 says which is for which kind of kernel.
`trace_drive.py <case file> [launches]` compiles a case file and launches its kernel a few times, so that a case
file can be given to the profiler as its command; it prints the build and the code object's sha256.

## `skeleton.py`, `war_dist.py`, `pair_ratio.py`

```bash
RUN=${CLAUDE_SKILL_DIR}/scripts/run.sh
REGION_GPU=none $RUN 120 'python3 $TOOLS/skeleton.py $PWD/orig/hotloop.lst $PWD/try2/hotloop.lst'
REGION_GPU=none $RUN 120 'python3 $TOOLS/war_dist.py $PWD/try2/hotloop.lst'
REGION_GPU=none $RUN 120 'python3 $TOOLS/pair_ratio.py $PWD/ab1 mine/nohints'
```

`skeleton.py` prints one line per listing, for example `LOAD 1 LOAD 1 LOAD 1 LOAD w(vm(3)) 12 w(vm(2)) 16 ...
BAR 36 lds_wr`: the memory instructions, barriers and waits in order, and the number of other instructions
between them. It is the first comparison of a `manual` build with the `auto` build of an arithmetic-heavy
kernel (are the loads issued together, or is each one waited for?).

## Case files for production kernels

- **`run_arm.py` hashes through numpy** every tensor at the top level of the dict `make_inputs` returns, except
  the key `C`, and the result of `output()`. numpy has no bfloat16 and no fp8
  (`TypeError: Got unsupported ScalarType BFloat16`). So: `output()` returns an integer view
  (`inputs["C"].view(torch.int16)`); bf16 inputs at the top level are integer views too; fp8 tensors and very
  large inputs live only in `args` or in a tuple (a large top-level tensor is copied to the host in every
  process; put a digest computed on the GPU in its place). The launcher's arguments keep their real dtype.
- **Name the output `C`**, or keep it out of the dict: under another key it is hashed as an input after the
  first launch and `bitident.py` answers `NOT COMPARABLE` instead of `DIFFERENT`. `bitident.py` explains a
  difference only for element sizes 2, 4, 8.
- **A kernel launched through a host wrapper**: do not retype the launcher's arguments. `scripts/record_launch.py`
  calls the shipped host function once with its launch replaced by a recorder, and returns the call with the
  compile hints it was made under (the host function can set `llvm_options` and fast math: without them the case
  compiles another build):

  ```python
  from record_launch import record_launch   # beside run_arm.py

  launch = record_launch(host_fn, "_run_compiled", *host_args).through()       # a dispatcher: launcher is arg 0
  launch = record_launch(host_fn, "launch_flash_attn_generic", *host_args)     # the jit launcher, a free variable
  JIT = launch.callee
  return {"C": out, "args": launch.args, "hints": launch.hints}                # make_inputs
  ```

  The name is looked up where the host function reads it: a free variable of its closure, or a global of its
  module (`_run_compiled` from `kernels/common/tensor_shim.py`); not an attribute. `run_arm.py` and
  `trace_drive.py` compile under `make_inputs()["hints"]`, and `result.json` keeps them as `compile_hints`.
- **Use the kernel's own test**: its inputs, seed, configuration and tolerance (`reference_ok`, behind an
  environment switch so that the A/B processes do not pay for it). Say when the test itself was not run.
- **Compile-only without a device**: with host tensors and `fx.Stream(None)` in `make_inputs` (switch on
  `COMPILE_ONLY`) a case compiles under `REGION_GPU=none`. Such a compile can differ from the device build in
  kernel-argument offsets: compare listings, not sha256. The lock section is the same.
- **Positive-control arms**: the kernel's own switch (its scheduler option off, its fences removed), not
  `example04:nohints`. Compare the code objects first: the hints can be inactive in the configuration. For a
  migrated kernel, the arm with its regions `auto`: `FLYDSL_REGION_MODE='*=auto'`, which switches regions written
  `mode="manual"` too; locked regions give one `lock not compared` line each on stderr and compile. On the migrated
  flash attention (N128, gfx942, four locked regions) that arm gave the code object of the copy with the regions
  written `mode="auto"`.
- **Freeze the sources** of an `ab.py` run: every process imports them again. An arm's `K=V` cannot hold a
  comma. For a kernel whose launch is so long that the default 2100 launches would take minutes per process:
  `--samples 20 --launches 5 --warmup 10`.

## Kernels without a loop, and loops of several blocks

- `hotloop.py` without `--loop` picks the loop with the most MFMAs, which for nested loops is the outermost
  one: list the loops and pick (`--loop N`; one loop can appear with several back edges: take the widest).
- The listing ends at the first back edge: a conditional arm the compiler laid out behind it is missing.
  `buffer_load=` in the head counts `buffer_load*` only, not `global_load*`.
- No back edge (a pipeline unrolled at trace time, a kernel of straight-line code): the listing is the whole
  function (`whole_function=True`) up to `s_endpgm`; the alignment `s_nop` behind it are not in the listing and
  not in `nop_lines`. Loads into LDS with an `s_nop` right in front, in the listing of `--whole --out whole.lst`:
  `grep -B1 -E '^buffer_load_dword\S* .*\blds\b' whole.lst | grep -c '^~ s_nop'` (all loads into LDS:
  `grep -cE '^buffer_load_dword\S* .*\blds\b' whole.lst`). `loopstat.py` does not work there: `barrierstat.py` (cut at barriers), `cfloopstat.py` (a loop
  with conditional arms).

## `tools/asm2raw.py`: a whole kernel onto registers

A tool of the repository (beside `tools/asm2region.py`): every kernel of a code object, one to one, as a
`compiler="none"` kernel. It writes its own instruction list (`--oplist` to give one) and needs `llc` of an LLVM
with the extension (`--llvm`) and, for `--check` of the IR, `ld.lld` (`--lld`; the default is `bin/ld.lld` of
`--llvm`, else the one on `PATH`; with none of them the tool stops with a usage error before it compiles
anything).

```bash
REGION_GPU=none $RUN 600 'python3 $REPO/tools/asm2raw.py $PWD/kernel.co --out $PWD/raw --llvm $REF_LLVM --lld <ld.lld> --check'
REGION_GPU=none $RUN 600 'python3 $REPO/tools/asm2raw.py $PWD/kernel.co --out $PWD/raw --llvm $REF_LLVM --emit py --check'
```

The first compiles the IR, the second runs the generated FlyDSL kernel; both compare the result with the
original and write `<kernel>.report.txt`. Read `instruction identity:` (the verdict and the exit status),
`launch state:` (the descriptor fields the launch depends on; a difference does not change the exit status),
`findings:` (what LLVM would have added). Without `--check` nothing is compared and the exit status is 0.
Details: `lifting.md`, last section.

With `--func`, more flags cut the lifted kernel into several none regions, the hot loop one of them:

- `--ranges` lists the loop ranges (`first:last`, instruction count, `can be cut`, `can be cut with exits:
  <n> regions, <k> exits` or the reason; a range that can be cut without exits also `a counted loop the
  lifter can write` or `not lifted: <reason>`).
- `--split A:B[,C:D...] --emit py` writes `<kernel>.split.py` (regions `part0`, `range1`, `part1`, ...,
  values passed with `r.bind` / `r.read`); without `--check` it is neither compiled as it stands nor
  compared. With `--check` it compiles and compares it and fails on a differing instruction or a differing
  launch state (register counts aside); a failed check removes the `.split.py` and its code object
  (provisional). Waits, nops and branches the compiler added at region edges, each listed under `edge`,
  pass (exit 0, file kept; nothing lifted) with `instruction identity: DIFFERENT` still in the report and
  a line `the instructions differ only by the N instructions the compiler added at the edges of the
  regions`. A refusal is one line, `NOT SPLIT: ...`. Where a branch crosses a cut, the
  regions get exits and the file is written with `fx.place`, `place.read` and `r.exit` (experimental); a
  loop of regions with `two entries` or `two exit blocks` is refused, a value written on one way in only is
  taken over (`written on one way in only:`; guarded against LLVM's `written`), and `--lift` does not go
  with exits.
- `--lift range1[,...]` with `--split` writes those ranges as loops of compiled code around one
  `compiler="check"` region each (the range without its back branch, as `tools/asm2region.py` writes it, on
  the original's registers). Only a counted loop is lifted: a compare of SCC and a conditional branch on SCC
  back to its top, no other branch, its flag read by nothing behind it, every instruction one the lifter
  writes; else `NOT SPLIT: range1 A:B cannot be lifted: ...`. `--hazards warn|error|fix` (default `warn`): under
  `error` the compile is refused for a wait or nop the region needs and does not hold; under `warn` nothing is added and the `lifted:` line reports what the region needs; under `fix` the compiler adds
  it, `  added: ...` names each, and a check whose only difference is those instructions passes.

Details: `lifting.md`, "Cutting a lifted kernel at its loops".
