# Lifting assembly into a `compiler="check"` region, or a whole kernel onto registers

## Keeping an assembly sequence

`tools/asm2region.py` writes the source of a `compiler="check"` region from a listing:
one `fx.rocdl.mir` call per instruction with every register, and the waits, nops and
barriers as written. The level is fixed when the file is written: `--compiler check`
(default) or `assist` (a manual region with every `fx.rocdl.mir` kept as written, the
fallback), and `--hazards warn|error|fix` for a check region (without `--hazards` none is written: the target's default, `warn` on gfx942 / gfx950, `fix` elsewhere; on gfx942 / gfx950 a default lift emits the waits and nops of the listing only, apart from what is added in front of the region for its first instruction, and each warning line `not added` names a wait or nop the binary lacks: no device run until none is left; `--hazards fix` has the compiler add them). The commands (instruction list, fragment, lift, compile and compare) are under "The four steps"
below; the lift itself:

```bash
REGION_GPU=none ${CLAUDE_SKILL_DIR}/scripts/run.sh 300 'python3 $REPO/tools/asm2region.py $PWD/frag.lst --arch gfx942 --oplist $PWD/oplist/mi-list-gfx942.tsv --out $PWD/lift --name frag --test-kernel'
```

- **You still write** the kernel value of every live-in (`live_ins()` of the region file places it; which kernel value is in which
  register at entry), the loop control around
  a lifted body, and the meaning of the registers: all in "What you still write by hand" below.
- **A listing taken from inline asm can lack a hazard nop** (gfx942 and gfx950: one wait state between
  the write of M0 and a load into LDS): a `compiler="check"` region warns about it, or with
  `--hazards error` refuses it; `--m0-nop` writes the nops. **Alias scopes (`--lds-alias`)
  are an unchecked promise.** A listing is for one target.
- **A whole kernel** (`tools/asm2kernel.py`) is experimental (`region_tool.py lift-structured`);
  a whole kernel is reversed at the none level by `tools/asm2raw.py` (`references/none-level.md`). Use
  `tools/asm2region.py` for hot loops; the whole-kernel lifter and its limits:
  `references/lifting.md`.

Load this when an assembly sequence has to be kept as it is: a hot loop of an existing code object, a fragment
written by hand, an inline-asm block to be replaced. The tool is `tools/asm2region.py`; the user document is
`docs/experimental/region_modes.md` ("Lifting assembly into a region"), and `tests/unit/test_asm2region.py` is a
working example of the steps. `tools/asm2region.py` is the supported tool, for hot loops; the whole-kernel
lifter `tools/asm2kernel.py` is an experiment (section "A whole kernel: `tools/asm2kernel.py`"). A whole
kernel kept one to one, with nothing bound to FlyDSL values, is `tools/asm2raw.py` and the `compiler="none"`
level (last section).

## The four steps

```bash
RUN=${CLAUDE_SKILL_DIR}/scripts/run.sh
# 1. The instruction names of this LLVM for the arch, once per arch (LLVM writes the list once per process).
REGION_GPU=none $RUN 300 'python3 $TOOLS/write_oplist.py $PWD/oplist/mi-list-gfx942.tsv'
# 2. The listing: instructions 0..15 of the hot loop of a code object, waits and nops between them kept.
REGION_GPU=none $RUN 120 'python3 $TOOLS/hotloop.py $PWD/try2/kernels.hsaco --slice 0:15 --out $PWD/frag.lst'
# 3. Lift. --test-kernel also writes a kernel that puts a made-up value into every live-in register.
REGION_GPU=none $RUN 300 'python3 $REPO/tools/asm2region.py $PWD/frag.lst --arch gfx942 --oplist $PWD/oplist/mi-list-gfx942.tsv --out $PWD/lift --name frag --test-kernel'
# 4. Compile the test kernel and compare what it emits with what was lifted.
REGION_GPU=none $RUN 300 'python3 $TOOLS/run_arm.py --case file:$PWD/lift/frag_test.py --out $PWD/lift/run --compile-only'
REGION_GPU=none $RUN 120 'python3 $TOOLS/compare_listing.py --expected $PWD/lift/frag.expected.lst --got $PWD/lift/run/kernels.hsaco --whole --fragment'
```

On the first 16 instructions of the preshuffle GEMM's hot loop (gfx942): 16 instructions and 4 waits lifted
(LDS reads, MFMAs, one `s_add_i32`, one buffer load); region `frag` `check` `ok`, waits `4+0`; `PASS: fragment matches: 16 instructions, same order, same operands`, `waits and nops: equal (4)`.
For gfx950 set `FLYDSL_GPU_ARCH=gfx950` in front of steps 1, 3 and 4 and pass `--arch gfx950`.

The level is chosen at the lift and written literally into the generated `fx.region(...)`: `--compiler check`
(the default) gives `mode="manual", compiler="check"`; `--hazards warn|error|fix` gives its `hazards=` (without
`--hazards` none is written and the region takes the target's default; `--hazards` with `--compiler assist` is refused). `--compiler assist` gives a
`mode="manual"` region with every `fx.rocdl.mir` kept as written (`kept_as_written()`): the fallback for a
fragment a check region refuses. The default on gfx942 and gfx950, `warn`, warns for each wait or nop the compiler needs and the
listing does not hold (on other targets the default is `fix`). On gfx942 and gfx950 the compiler does not add it: a default lift emits the waits and nops of the
listing only (what the first instruction needs because of the code before the region is still added in front of the
region), each line of the warning that says `not added` names a wait or nop the binary lacks, and the region runs
on a device only when no such line is left; `--hazards fix` has the compiler add them. The compile passes: a check that a lift is faithful uses `--hazards error` or the warning filter
(`warnings.simplefilter("error", flydsl.RegionWarning)`, pytest `-W error::flydsl.RegionWarning`).

The listing may be `llvm-objdump -d` text, a code object, a `hotloop.py` listing (`*.lst`: one instruction per
line, `~` in front of waits and nops), or `-` for standard input.

## What comes out

| File | Content |
|---|---|
| `<name>_region.py` | `def <name>(<live-ins>, *, name="<name>", lock=False)` (and `lds_scopes=None` with alias scopes): the region as a function, one `fx.rocdl.mir` call per line with `out=`, waits as `fx.rocdl.s_waitcnt`. `LIVE_IN`: per parameter the registers its value must be in at entry. `LIVE_OUT`: what the region leaves in the registers it wrote (the function returns them as a dict). `ACCUMULATES`: for each MFMA accumulator among the results, the live-in it started from. With `--loop`: `carry(out)`, the loop-carried arguments of the next iteration. `live_ins(<live-ins>, *, unplaced=())`: the live-ins placed in their registers from kernel values of any type whose bits fill them; `unplaced=` names those left unplaced (a loop result the compile cannot verify; the lock still checks them). The lock holds registers and instruction order, not which kernel value is bound to which parameter: two live-ins of the same size bound the wrong way round compile and pass it |
| `<name>_report.txt` / `.json` | counts; the live-ins with their first reader; live-outs ("NOT read inside" ones must be used behind the region, or the compile fails); the state of the wait counters the fragment was scheduled for at its entry; every line that cannot be written, with the reason |
| `<name>.expected.lst` | what the region has to emit, for `compare_listing.py` |
| `<name>_test.py` | with `--test-kernel`: a case file, compile only. To see which waits and nops the compiler wants, read the `RegionWarning` of the default `hazards="warn"`, or lift with `--hazards fix` and read the report |

A line that cannot be written and has written lines on both sides **cuts** the fragment: the tool writes one
region per piece (`<name>_p0`, `<name>_p1`, ...), and you write the cut line as ordinary code between them.
`lock=True` on the generated function locks the region; the lock file is beside `<name>_region.py`.

## What you still write by hand

- **The kernel value of every live-in** (`live_ins()` of the region file places it): which value of the kernel is in which register at the entry of the region,
  usually one placement per value (`reg.rocdl.VGPR32[a:b](value)`, `out=` of a load in front). In a lifted
  loop most code lines are bindings. Three rules:
  - **A live-in that is part of a wider value.** The report lists a live-in by the registers the listing
    reads (`s[8:9] in_s8_9 2 x 32 bit`); when the region uses them inside a wider operand (the buffer
    resource `s[8:11]`), the compiler holds the value as wide as that use, and a placement of the part fails
    (a `bad-start` pin, or an `overlap` with another placed value inside the place of the whole register; the cure
    of either line names the whole value). Place the whole value in front of the region where the original has it and pass its
    words: `rsrc_B = reg.rocdl.SGPR32[8:12](words)`, then
    `fx.Vector.from_elements([rsrc_B[0], rsrc_B[1]], fx.Int32)`.
    An SGPR value of 64 bits starts on an even register, one of 128 bits on a multiple of 4. The
    `bad-start` line of such a pin names the whole value and the places that fit (`references/messages.md`,
    section 3). Or lift with `--group` so that the whole value is one live-in.
  - **One register, two values.** A live-in register the region writes again (an address advanced by
    16) holds two values of one variable: place the value where it is read and again where it is
    written, rebinding the name (`x = reg.rocdl.SGPR32[2](x)` before the reads,
    `x = reg.rocdl.SGPR32[2](x + 16)` to advance it), so that nothing reads the old value after the new
    one is made; after `y = reg.rocdl.SGPR32[2](x)` read `y`, not `x`. Otherwise the pin fails with
    `overlap: ... two values of one placed variable`, and its line gives this cure.
  - **The words of a buffer resource** are the ones `fx.rocdl.make_buffer_ptr` writes: the address low
    word, the high word `& 0xFFFF`, `0xFFFFFFFF` (no bound) and the flags, `0x27000` on gfx942 and gfx950. A
    kernel built another way has its own: read them in the original's prologue (`hotloop.py CODE_OBJECT
    --whole`).
  - **The types.** The generated calls take and give `fx.Int32` values (`fx.Vector[fx.Int32, n]` for n
    registers): pass a float fragment as `frag.load().bitcast(fx.Int32)` and read a result back with
    `.bitcast(fx.Float32)`.
- **The loop control** around a lifted loop body: `--loop` leaves the branch, its compare and what only they
  read to FlyDSL's loop.
- **The meaning of each register**: the listing does not carry it. The report's "first read by" and the wait
  state at entry are the hints: a live-in that is the result of a load still in flight must be old enough at
  entry for the wait in front of its first read.
- **The wait state at entry.** The waits of the listing are emitted as written; they are right only if the
  region is entered in the state it was cut in.

## Options

| Option | Use |
|---|---|
| `--arch`, `--oplist FILE` | the target and its instruction list; without `--oplist` `llc` of `$MLIR_PATH` or `$REF_LLVM` writes it into `--out` as `machine-op-list-<arch>.tsv` (an LLVM without the extension: `asm2region: no --oplist was given and <llc> wrote no instruction list for <arch> (<why>). fix: give --oplist FILE, or set REF_LLVM to an LLVM install built with the fly-machine-op extension`). `--list` is refused: `error: --list is spelled --oplist. fix: write --oplist FILE` |
| `--steps` | lift nothing: print the step table of the listing (below); `--out` not needed |
| `--stages N` | with `--steps`: the loop body holds N pipeline stages of the same number of MMAs; the schedule text has one string per stage (default 1) |
| `--slice A:B` | instructions A..B of the listing, both ends included, counted from 0 without waits and nops; the waits and nops in front of A and between A and B stay |
| `--addr A:B`, `--func NAME`, `--objdump PATH` | objdump input: by address, by function. Of a code object `--func` is the kernel from its function symbol to its end, labels inside included; a label is `no function` there (name the kernel, the fragment by `--addr`) |
| `--only REGEX` | lift only the instructions whose text matches (waits and nops stay): for a fragment into which the compiler mixed instructions of the code behind it |
| `--loop` | the fragment is a loop body that ends with its branch |
| `--compiler check\|assist`, `--hazards warn\|error\|fix` | the level and `hazards=` written into the region (above) |
| `--group vN:COUNT` | treat COUNT registers from vN as one live-in value |
| `--lds-alias auto\|apart\|none` | alias scopes on the LDS instructions (below); `auto` picks `apart` when the fragment loads into LDS |
| `--m0-nop` | write `s_nop 0` in front of a load into LDS that stands directly behind the write of its M0 (below) |
| `--test-kernel`, `--census`, `--all-gaps` | the test kernel; count only what can be written and why not; list every unwritten line |

## The step table: `--steps`

Read it before writing a hot loop as a table: `python3 $REPO/tools/asm2region.py $PWD/frag.lst --steps`
(`--slice`, `--loop` as above) lifts nothing and prints one row per instruction, columns
`pos kind producer lds carried instruction`:

```
  1  lds-read  v66=live-in  2048  -  ds_read_b128 v[100:103], v66 offset:2048
  3  mma  v[96:97]=0 v[88:89]=128 v[60:63]=147  -  v[88:89] v[60:63]  v_mfma_f32_16x16x16_f16 v[60:63], v[96:97], v[88:89], v[60:63]
```

`pos` counts as `--slice` does (`~` for a wait or `s_nop`; a `v_nop` has a pos, kind `nop`); `kind` is one of `load`, `store`, `lds-read`, `lds-write`,
`mma`, `barrier`, `wait`, `nop`, `branch`, `other`; `producer` gives for each register read `REG=POS` (the
result of the instruction at POS), `REG=POS+W` (from its word W on) or `REG=live-in`; `lds` the offset of an
LDS access as the line gives it (`offset0,offset1` of a two-element access, not bytes); `carried`, in a loop body
(the last line branches back to the first, or `--loop`), the registers read from the iteration before. A
listing whose last line branches back to a later line is no loop body: the third header line names the
`--slice` that is. The sixth header line says how to name a step: by its pos, an mma also by the steps its
producer cells name, a load or an LDS read by its address register and offset. The listing may be the hot loop
of your own build (`hotloop.py CODE_OBJECT --out mine.lst`, then `asm2region.py mine.lst --steps`): its rows are
the steps of that build in the order they run. With `--out DIR --name NAME` also `NAME_steps.txt` and `NAME_steps.json` (keys `source arch
instructions kinds loop rows`; a row `pos kind asm reads writes lds`; a read `reg producer word carried`).
The header lines and the errors: `docs/experimental/region_modes.md`, "Lifting assembly".

Behind the table, the steps as a schedule text to paste into a table (`references/schedule-table.md`), one
string per stage (`--stages N`, default 1), in a block `SCHEDULE_TEXT = (` ... `)` with `    # stage s` in
front of each string. Its header is `schedule: the steps as a schedule text in the words of the skill's references/schedule-table.md, N stage(s); rows without a word (waits and nops not counted): <kind n, ...>`, then the legend:

- `R(m,kb) an LDS read whose result only the MMAs M(m,..) of its stage take as A operand, kb its rank among those reads (by the first k it feeds); RB(n,kb) the same for B operands; RO(i) any other LDS read`
- `W(i) an LDS write, i the rank of its offset; W(i,g) when the stage writes through more than one address register, g that register in the order of first use`
- `LA(i) or LA(i,g) a load whose result W(i) or W(i,g) writes to LDS, LB(j) any other load, S(i) a store, each counted in the stage; BAR s_barrier`
- `M(m,n,k) an MMA: one m for the MMAs that share an A operand or an accumulator, one n for those that share a B operand or an accumulator (each numbered by the step that wrote the operand), k its place on its accumulator in the stage`

A load straight into LDS (`buffer_load_dword ... lds`) has no LDS write W, so it is LB(j) even when it carries the A operand.
A load is `LA(i)` (`LA(i,g)`) when `W(i)` (`W(i,g)`) stores its result; `M`'s chain follows the C operand's
producer, so a renamed accumulator stays one chain. When the operands do not tell the MMAs apart: `stage s: the A and B operands do not tell the MMAs apart: they are named M(i), in their order`. When LDS reads feed MMAs of another stage: `stage s: N LDS reads feed MMAs of another stage: they are named RO(i) (check --stages)`. In the JSON:
`schedule` (the stage texts), per row `step`. Refused: `--stages cuts the schedule text of --steps. fix: add --steps, or leave --stages out`; `--stages counts pipeline stages. fix: give 1 or more`; `asm2region: --stages N: the listing has M MMAs, which do not split into N stages of the same count. fix: give the number of pipeline stages of the loop body (a divisor of M), or leave --stages out`.

## Two things a listing does not carry

- **Alias scopes.** Without them the compiler needs `s_waitcnt vmcnt(0)` in front of every LDS access behind a load into
  LDS, each a `hazards=` finding of the check region (added under `"fix"`; under `"warn"` and `"error"` on gfx942 and
  gfx950 a wait the binary lacks). With `--lds-alias apart` the
  generated module declares one scope for the region's loads into LDS and one for its LDS reads and writes, each apart
  from the other (`lds_scopes=` of the generated function takes the kernel's own scopes). **This is a promise nothing
  checks**: an LDS read of the region does not read what a load into LDS wrote, in the region or still in flight at its
  entry, unless one of the region's own waits is in between. It holds for a listing cut from a working code object and
  entered in the wait state it was cut in.
- **The wait state behind a write of M0 (gfx942 and gfx950).** The compiler's hazard rule wants one wait state between the
  write of M0 and the load into LDS that reads it: `s_nop 0`. Inline assembly is never seen by that
  rule, so a listing taken from inline asm can have the load directly behind the write. The `compiler="check"`
  region then emits it as written and warns about the nop that is missing (the default on gfx942: the binary is without
  it), refuses it with `--hazards error`, and with `--hazards fix` gets the nop added by the compiler, so the
  listing is **not reproduced as written**. `--m0-nop` writes the nops into the region; they
  are in the report and in `<name>.expected.lst`, so the region emits the listing plus the nops. Whether the
  hazard matters on the hardware is not established here.

## What cannot be written (reasons in the report)

`control-flow`; `register-carry` (a value of SCC, VCC or M0 read with no writer in the fragment, for example
across a loop's back edge or a cut; or written with no reader); `flag-only-result` (a compare whose flag only a
branch reads); EXEC as an operand; `s_and_saveexec_b64`; `lifter` (no mapping in the tool: `ds_swizzle_b32`,
`v_permlane32_swap`, `s_buffer_load_*` with a register offset, an `op_sel` entry for the result); and a value in
VCC read by an instruction that names `vcc` as an operand (the long compare then leaves its result unplaced:
`unassigned`). SCC, VCC and M0 are values to the tool: a reader gets them by keyword, a written flag is one
more entry of `type=`, `s_mov_b32 m0, s18` is a value without `out=`.

## What to expect

| What | Result |
|---|---|
| The gfx942 preshuffle GEMM hot loop and tail as two `compiler="check"` regions with `hazards="error"` | output bit-identical on the device; the lock of a lifted region has no `~` line |
| Timing of a lifted loop against the original | can be slower beyond noise with identical hot-loop instructions: time it with `ab.py` |
| gfx950 `fp4_gemm_4wave` hot loop, compile only | the loop in one region (the loop control stays outside), the waits as written, the placements honoured; in a generated test kernel with made-up live-ins, not in the real kernel |
| What a lifted region does to the code behind it | the `auto` code behind it can come out in another order (for example two stores no longer merged: every `mir(..., out=)` call is a node of the block, and a size-capped search in LLVM can give up); the region itself is unchanged |
| A listing is for one target | the gfx942 loop does not compile unchanged for gfx950: it may need further waits or nops there, and the `compiler="check"` region warns, or with `hazards="error"` fails, as it should |

Compiled and compared on gfx942: MFMA f16, `ds_read/write_b128`, `buffer_load_dwordx4 offen`, scalar and VALU
arithmetic, `s_load_dword*`, `global_load_dwordx4`, DPP, `v_and_b32_sdwa`, `ds_bpermute_b32`, `v_pack_b32_f16`,
`v_cvt_pk_fp8_f32`; on gfx950, compile only: `v_bitop3_b32`, `v_pk_mul_f32`, the f8f6f4 and scale MFMA forms,
`ds_read_b64_tr_b16`. Mapped but never compiled: buffer and global stores, the `_SADDR` global forms, source
modifiers (`-v`, `|v|`, `clamp`, `mul:2`), other DPP control words, SDWA compares, the `_mac_` MFMA forms.

## Replacing inline asm in an existing kernel

Most inline-asm use sites have a replacement (`fx.rocdl.mir`, or wait and barrier ops in a `manual` region);
a value anchor (`"=v,0"`) is `reg.anchor(v, reg.rocdl.VGPR32)`, which a `compiler="check"` region accepts; any
other inline asm there is a `ValueError` at the end of the `with` (write it in front of or behind the region); a site that
writes M0 needs the M0 keyword and a buffer-resource operand (both exist). When converting: delete
hand-written hazard nops where the compiler adds (`"assist"` code and
`hazards="fix"`; it adds its own on top) and keep them in a `compiler="check"` region under `"warn"` / `"error"` on
gfx942 / gfx950, where it adds none, and in a `compiler="none"` region, where nothing is added and the author
writes every wait and nop;
`keep=True` outside a region keeps the encoding, not the order; a load into LDS written without `alias=` is waited
for by every later LDS read (`s_waitcnt vmcnt` in front of the first one, whichever LDS variable it reads), and
`alias=` narrows that to the reads whose own scopes say they may alias the load. The scopes are a promise nothing
checks: where a read depends on the load, give the load and the read scopes that say they alias, or write
`fx.rocdl.wait(...)` in front of it.

## One entry: tools/region_tool.py

`tools/region_tool.py <subcommand> ARGS` is one entry with a subcommand for each task; the scripts stay runnable and a script called directly behaves as before.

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

## A whole kernel: `tools/asm2kernel.py` (experiment)

`tools/asm2kernel.py lift ORIG --out DIR --oplist LIST` cuts a whole kernel of a code object into blocks, lifts
every block with `asm2region.py` and writes a FlyDSL kernel around the regions; `compare` and `kernarg` check the
rebuilt kernel against the original. Every piece is written as `compiler="check", hazards="fix"`. When the compile
of the kernel fails because a check region holds register copies the compiler added, the error ends with the
option to lift again with: `--piece-mode <piece>=assist` (a manual region with every instruction kept as written;
the listing then differs by the copies; the value of earlier builds, `manual-keep`, is refused with the line to
write). `--manual BLOCK:FIRST:LAST` makes a stretch of a block a manual region of its own. The entry the listing assumes (`kernarg_segment_ptr()`, `keep_hidden_args`, `static_lds_size`, EXEC and
the ABI) is in `docs/experimental/region_modes.md`.

The whole-kernel lifter is an experiment: a whole kernel is reversed at the none level (`compiler="none"`) by
`tools/asm2raw.py` (next section). Use `tools/asm2region.py` for hot loops. Known limits:

- **A listing alone can merge two functions without a message**: when the front function ends in `s_trap`, a
  `s_swappc_b64` that does not return or a branch that is always taken, and the next function starts at the
  address its own branch goes to, the second is read as a label of the first, and `--func` then fails with a
  wrong text. A code object, or a listing with `--meta` (the function symbols come from the ELF), is not
  affected. In a listing alone a tail jump between two functions also reads the second as dead code.
- An ELF given as `--meta` that does not belong to the listing renames the function.
- `lift -` (the listing from standard input) without `--meta` fails with a bare `FileNotFoundError`.
- Kernels it does not handle fail with an error of the lift or of the compile: a dead value that LLVM merges
  between a kill and a later loop, dispatch arm or loop latch; kernels that name `s32` or `s100`-`s101` beyond
  what the build places; a register asked to be in two places (`two-places`).

Apart from the first, each of these fails with an error or changes nothing in the output.

## A whole kernel on registers: `tools/asm2raw.py`

`tools/asm2raw.py` lifts every kernel of a code object into one `compiler="none"` region each: one
`fx.rocdl.mir` call per instruction on the registers of the code object, labels `L_<address>`, the
branches to them. Nothing is interpreted and nothing is bound: LLVM disassembles each instruction and
assembles its text again (`llvm-mc --show-inst`), which must give the bytes of the code object, and the
instruction is written under the name of a code generation instruction with that encoding. It is the
fallback that keeps any assembly as it is; the price is that the kernel is no FlyDSL code any more (no
value, no layout, no FlyDSL argument handling): it is the code object again, written in Python.

```bash
RUN=${CLAUDE_SKILL_DIR}/scripts/run.sh
REGION_GPU=none $RUN 600 'python3 $REPO/tools/asm2raw.py $PWD/kernel.co --out $PWD/raw --llvm $REF_LLVM --lld <ld.lld> --check'
```

`--help` prints:

```
usage: asm2raw.py [-h] --out OUT [--arch ARCH] [--func FUNC] [--llvm LLVM]
                  [--lld LLD] [--oplist OPLIST] [--emit EMIT] [--check]
                  [--built BUILT] [--compare BUILT] [--ranges]
                  [--split A:B[,C:D...]] [--lift range1[,range2...]]
                  [--hazards {warn,error,fix}]
                  code_object
```

| Option | Use |
|---|---|
| `--func FUNC` | one kernel; without it every kernel of the code object |
| `--emit ll,py` | what to write (default both): `<kernel>.ll` (one `llvm.amdgcn.fly.mir.raw` call, for `llc -amdgpu-fly-machine-op`) and `<kernel>.py` (the FlyDSL kernel, with `COMPILE_HINTS` and the work-group size as `known_block_size`; run as a script it writes its code object) |
| `--check` | compile into `<kernel>.hsaco` (`--built`, default `--out`) and compare: the IR with `llc` and `ld.lld` when `ll` is in `--emit`, else the FlyDSL kernel by running `<kernel>.py`. Writes `<kernel>.region.json` (the region report) |
| `--compare BUILT` | compare `--func` with the kernel in a code object built another way |
| `--oplist OPLIST` | the list of `-amdgpu-fly-machine-op-list`; without it written to `--out` |
| `--ranges`, `--split A:B[,...]` | with `--func`: list the loop ranges; cut the kernel at the ranges picked (below) |
| `--lift range1[,...]`, `--hazards warn\|error\|fix` | with `--split`: write these ranges as loops around a `compiler="check"` region; its `hazards=` (default `warn`): a wait or nop the region needs and does not hold is a warning, a compile error, or added by the compiler (below) |

`<kernel>.report.txt` with `--emit py --check`, on a kernel made from the example of
`docs/experimental/region_modes.md` (the IR route also lists the argument names and
`.uniform_work_group_size` of the note under `other fields`):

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

- `instruction identity:` the verdict: the same bytes, the same number of instructions and no `tail` finding.
  The exit status of `--check` / `--compare` is 0 only if every kernel was lifted and is `same`.
- `launch state:` the descriptor fields the launch depends on (enable bits, user SGPR count, segment sizes,
  register counts, float modes, entry); `DIFFERENT` names them and does not change the exit status.
- `check:` `same`, or bytes, descriptor, note and the note's register counts, each `same` or with the number of
  differences; or why the check failed.
- `other fields (reference):` every other difference of the descriptor and the metadata note; not a verdict.
- `warning:` a kernel whose metadata has arguments the runtime fills (`hidden_*`) gets a `warning:` line: in the
  rebuilt kernel they are parameters that the caller must fill.
- **A lift without `--check` verifies nothing**: the files are written, the exit status is 0.

The parameters of the generated kernel are typed by size alone (the metadata has no type the file could
use): 8 bytes at a multiple of 8 `fx.Int64` (pointers too), 4 bytes at a multiple of 4 `fx.Int32`, anything
else and the gaps `fx.Int32` / `fx.Int8` named `<argument>_<offset>` and `pad_<offset>`; the example's
`C: fx.Tensor, n: fx.Int32` comes back as `arg0: fx.Int64, arg1: fx.Int32, arg2: fx.Int32`.

Not lifted (reason in the report): a relocatable object, an instruction LLVM does not assemble back to its
bytes, a branch out of the kernel or through a register, a last instruction that does not end the program,
argument preload, a descriptor that enters the kernel elsewhere than at its symbol. Lifted with `launch
state: DIFFERENT`, no hint expresses it: the work-group info SGPR, a private segment, a float round mode
other than 0. Lifted and counted in a `note:` line: a `v_mfma_scale_f32_16x16x128_f8f6f4` with bit 13 or 14
of its first word set (LLVM's encoding does not use them and writes 0), for which the verdict reads `same (N
words differ only in unused bits)`. The code is not checked against hazards: read `findings:` (what LLVM
would have added by its own rules); whether the hardware needs each one is not checked by anything.

### Cutting a lifted kernel at its loops: `--ranges`, `--split`, `--lift`

Use it to move a lifted kernel off the none level piece by piece: the range picked (the hot loop) becomes a
region of its own with its `r.bind` / `r.read` registers as its interface, the code around it stays none.
List the ranges first, then split at the ones marked `can be cut`:

```bash
REGION_GPU=none $RUN 600 'python3 $REPO/tools/asm2raw.py $PWD/kernel.co --out $PWD/raw --llvm $REF_LLVM --func my_kernel --ranges'
REGION_GPU=none $RUN 600 'python3 $REPO/tools/asm2raw.py $PWD/kernel.co --out $PWD/raw --llvm $REF_LLVM --func my_kernel --emit py --split 0x1520:0x1534 --check'
REGION_GPU=none $RUN 600 'python3 $REPO/tools/asm2raw.py $PWD/kernel.co --out $PWD/raw --llvm $REF_LLVM --func my_loop_kernel --emit py --split 0x1524:0x154c,0x1554:0x1564 --lift range1 --check'
```

- `--ranges` prints one line per loop (target of a backward branch to the branch): `0x1520:0x1534  6
  instructions  can be cut  not lifted: 0x152c: 's_cbranch_scc1 L_1538' leaves the loop: ...`, where a
  branch crosses the cut `0x1510:0x1520  5 instructions  can be cut with exits: 4 regions, 1 exits`
  (below; nothing about a lift), or the reason. `can be cut` is the verdict of
  the tool's own cut rules but one (`the instruction list and the compiler do not agree on what <region>
  writes` is found in the compile of `--split`); LLVM can still refuse the split (a flag read across the cut). A range that can be
  cut also says `a counted loop the lifter can write` or `not lifted: <reason>` (`--lift`, below). For a
  range that can be cut, `--ranges` checks two things: that it is a counted loop and that the lifter can
  write every instruction of its body. Whether the lifted kernel compiles to the original's instructions is
  what `--split A:B --lift range1 --check` says.
- `--split` writes `<kernel>.split.py`: regions `part0`, `range1`, `part1`, ... (empty parts left out), each a
  none region inside other code. Without `--check` the file is neither compiled as it stands nor compared
  (exit 0). `--check` adds `<kernel>.split.hsaco`, `<kernel>.split.region.json` and compares as for the whole
  kernel; `<kernel>.split.report.txt` adds `regions: ...`, `register counts (reference): ...`, `edge: N` and,
  where a register is bound to the undefined value, `undefined reads: <region>: <registers>`, and for a
  register taken over on one way in only `written on one way in only: <region>: <registers>; ...`. It fails
  (`SPLIT FAILED: ...`, exit 1) if an instruction differs (but for what `--hazards fix` added in a lifted
  range, below, or what the compiler added at the edges) or the launch state differs (register counts
  aside); it then removes `<kernel>.split.py` and `<kernel>.split.hsaco` (provisional), keeps
  the report (and
  the region report if the compile wrote one), and the line ends `; <kernel>.split.py and its code object
  are not kept`.
- **Edge additions pass.** With nothing lifted, a split whose only differences are waits, nops and branches
  the compiler added in front of or behind a region, each listed under `edge` (`  edge: range1: front wait
  [si-insert-waitcnts]: s_waitcnt lgkmcnt(0)`), passes: exit 0, file and code object kept, a line
  `the instructions differ only by the N instructions the compiler added at the edges of the regions`.
  `instruction identity: DIFFERENT (...)` stays in the report beside exit 0: read the exit status and that
  line. Strict: per region [listed front][its own instructions][listed behind], then the rest, in
  order; each listed instruction of its kind (`s_waitcnt`, `s_nop`, `s_branch`); an added branch skips only
  additions; originals equal but for unused bits. Unlisted, missing, inside a region, a moved region,
  another kind: fails (`the instructions differ`). With `--lift`, any `edge` record still fails.
- The generated file states the four rules it is written by: launch values bound in the region that reads
  them first, else in the first region (so the hardware loads what the original has it load); the last
  `s_endpgm` not written; every region `preserves=("exec", "mode")`; a register nothing wrote bound to
  `_unwritten()`. They are needed, not a proof: only `--check` shows what the compiler added.
- The bind / read lists are LLVM's: one compile with a placeholder bound to every register a region's
  instructions name; its region report's `read_first` and `written` per region. In a none region the tool
  follows no value through the code; for a lifted range the lifter's value flow says what its body takes. A
  half of the argument pointer that a region reads from the launch, after an earlier region wrote the other
  half, is bound alone, computed from the pointer in front of the first region.
- **A cut that a branch crosses: exits (experimental).** A branch to an instruction of its own region or
  to the first instruction behind its region stays a branch. Any other branch is an exit (in a kernel with
  exits, also a branch to the first instruction behind a region that ends in an unconditional branch): the regions are
  cut again in front of every target (`range1_2`, `part1_2`, ...) and the file is written with places:
  every region but the first stands behind `at_<region> = fx.place("<region>")`, reads there the registers
  it takes over (`at_range1.read("s82", fx.Int32)`) and binds them; a branch that leaves its region is
  `mir("S_CBRANCH_SCC1", r.exit("part1_2"))`; an exit to the kernel's end names the place `end`; no region
  has an `r.read`. What the hardware loads at launch is bound in every region that reads it or passes it on
  before anything wrote it. `--lift` does not go with exits. The form and its rules: `references/none-level.md`, "A region
  with exits: places"; a kernel whose cut has no exit is written without places, with `r.read` (above).
- **One way in only**: a register one way into a region leaves written and another not is taken over all
  the same (read at the place; bound undefined on a way that holds none, also where a region only passes it
  on), named in `written on one way in only:`. Guard: per region the instruction list's writes and LLVM's
  `written` of the trial compile must be the same set, else `NOT SPLIT: the instruction list and the
  compiler do not agree on what <region> writes: ...`.
- **Way into a loop**: a region that falls into a loop's first region (the only way in from outside) and has
  another way on is cut again behind its last branch (pieces numbered on, `_2`, ...); else the compiler can
  put a block of its own there and the split does not compile. Not covered: the region in front's exit is
  its last instruction; a loop head with two ways in from outside.
- **What the cut with exits gives.** A small loop comes back instruction for instruction (a loop
  tested at its top, cut as its test and its body, gfx942 and gfx950). With the LLVM extensions of
  `region-v0.5`: a region may read `m0` that the piece in front writes on every way to it (unless the
  kernel's compiled code writes M0 anywhere); a piece only an exit reaches stays where it is written (the
  written block order of a kernel with exits). With the tool of `region-v0.5`: edge additions are listed
  and pass. What stays: loops of
  regions with `two entries` or `two exit blocks`, and the ranges `--ranges` gives a reason for. Besides,
  `SPLIT FAILED: the instructions differ` where the compiler adds an unlisted `s_dcache_wb` at the
  program's end, and `NOT LIFTED: ...` (arguments preloaded into scalar registers,
  `kernarg_preload_length`; a branch to an address in a register or out of the kernel): no cut. Try
  another cut, or keep the kernel whole at the none level.
- `NOT SPLIT: ...` (exit 1), nothing written: a cut with exits that the compiler cannot take (`0x1508:
  's_cbranch_scc1 L_1514' cannot be an exit: two entries: the loop range1, range2 is entered at range1 and
  at range2`; `... cannot be an exit: two exit blocks: the loop range1, range2 leaves for part2 and for
  part2_2`; an exit to the kernel's
  first instruction; a region that no way reaches; a region with no way out; `--lift` beside exits); an end
  of the program in front of the kernel's last instruction; the indexed-register mode; a
  launch state with anything loaded besides the argument pointer in `s[0:1]`, the work-group ids x / x, y /
  x, y, z and the work-item id x, or with a rounding mode or a private segment (`the launch state cannot be
  reproduced: ...`, each named with its descriptor field, also the reason on every `--ranges` line); what
  LLVM refuses in a region inside other code, in its words (`range1: LLVM refuses: reads scc before the raw
  region writes it ...: a flag cannot be passed into a none region`). An empty or malformed `--split`
  argument is a usage error (exit 2). A branch through a register is not lifted at all. A register one
  region writes on one path only and a later one reads fails only at `--check`: `the value read from s85 is
  neither written by the none region on every path nor bound`, `SPLIT FAILED: it did not compile;
  my_kernel.split.py and its code object are not kept`.
- Expect: `launch_ids` and `descriptor_*` are not written in a split kernel, so the descriptor's register
  counts are the compiler's; read `register counts (reference)` as a reference, not a difference. Most
  kernels with a loop have a branch that crosses a cut around it: they are cut with exits (above).
- `--lift range1[,range2...]` (with `--split`) writes those ranges as a loop of compiled code
  (`range1_goes_on = fx.Boolean(True)`, `while range1_goes_on:`) whose body is ONE `compiler="check"` region:
  the range without its back branch, as `tools/asm2region.py` writes it, on values placed in the original's
  registers; the condition is the result of the range's compare. The parts stay none; the interface is the
  split's, register by register.
- Lifted only: a counted loop (last instructions a compare of SCC and a conditional branch on SCC back to its
  first instruction, no other branch), whose compare's flag nothing behind the loop reads, with every body
  instruction one `asm2region.py` can write. Else `NOT SPLIT: range2 0x1554:0x1564 cannot be lifted:
  0x1564: 's_branch L_1554' goes back unconditionally, ...` (exit 1), nothing written. Not lifted: a loop
  tested at its top, a loop on a per-lane mask.
- `--hazards warn|error|fix` (default `warn`) is the lifted regions' `hazards=`; under `error` the compile is
  refused for a wait or nop a lifted region needs and does not hold. The report adds per lifted range
  `lifted: range1: check, status ok, violations 0; added by the compiler: 0 waits, 0 nops, 0 copies;
  reported and not added: 0 waits, 1 nops` (`warn`: nothing added, the region's needs reported; `--check`
  wants the original instruction for instruction). Under `fix` the compiler adds them, `  added: range1:
  s_nop 0` names each, and where the instructions differ only by those (nothing removed) the check prints
  `the instructions differ only by the 1 instructions the compiler added in the lifted regions`, passes
  (exit 0) and keeps the file and code object; any other difference, launch state or `edge` fails it.
- `--lift` or `--hazards` without `--split`, or `--hazards` without `--lift`: usage error (exit 2).
- A result of the body that nothing uses fails only at `--check`: `... is kept as written, but no result of
  it is used and the instruction would be removed`.
- A lifted region beside none regions needs a build whose LLVM extensions accept a check region that reports
  its hazards (`hazards="warn"`) there.
