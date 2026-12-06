# Reading the report and fixing violations

The detail behind the card (`SKILL.md`), which keeps the procedure.

## Reading the report and fixing violations

```bash
REGION_GPU=none ${CLAUDE_SKILL_DIR}/scripts/run.sh 120 'python3 $REPO/tools/region_report.py $PWD/try1/regions --listing --plan'
```

(`run_arm.py` keeps the reports in `<out>/regions/`, or where `FLYDSL_REGION_REPORT` points when it is set.
The tool on a folder without reports exits 1 with `cannot read the region report <path>: the folder holds no
*.regions.json. fix: ...`.) The first line names the kernel: `mode` there is the kernel's mode (`auto` beside
manual regions is the default of the code outside them), and `fenced loops %N, ...` lists the loops that hold
manual-mode code (the compiler moves nothing out of them, except the arithmetic of a `hoist=True` region). The second line is the occupancy of
the whole kernel, `registers .. VGPRs, .. AGPRs, .. SGPRs, LDS .. bytes (static LDS only): N waves per SIMD (registers allow .., LDS allows ..; waves_per_eu asks for .. | waves_per_eu not set)`. When the registers allow fewer waves than `waves_per_eu` asks for, the compile passes with a
`flydsl.RegionWarning` that names both numbers (`waves_asked` in the JSON).
(`occupancy` in the JSON). It counts the LDS the kernel declares; LDS a launch gives by size (dynamic LDS) is not
in it, so `LDS 0 bytes ... LDS allows 8` says nothing about that limit: compute it from the launch. Then one row per part: level (the compiler level of a check or none region, else the mode), status, instructions, waits and
nops as `written+added` (added is 0 where the compiler adds nothing; a line under the table,
`needs, not added: ...`, and `findings` in the JSON list the needs; each record of `added_lines` in the JSON has
`origin`: `"author"` = written in the source, `"compiler"` = added by the compiler), compiler copies, register
footprint, `relocated` (how many arithmetic instructions written in the part were emitted outside it; the
`allowed, no action:` block lists them), the order check. In the listing, `src` is the source line the compile
kept for an instruction, empty where it kept none. Under the table, per `compiler="check"` region, a line
`region "clamp": hazards="error"`: the value it was compiled with, where left out the target's default
(`"warn"` on gfx942 and gfx950, `"fix"` on others); `hazards` in its JSON entry.
**A compile can pass every check and be worse.** Each time: the listing against your
table by data flow; the added waits against the reference (a read through
`fx.inttoptr` of a placed address can lose its LDS buffer and add `s_waitcnt vmcnt(0)`
lines, status `ok`); nops; `relocated`; `created ... s_mov_b32 ... [by compiler]` lines (constants in
the loop); `created ... scratch_load_dword ... [by compiler]` lines (a spilled value loaded again, often right
in front of its use with an `s_waitcnt vmcnt(0)` behind it: `references/messages.md`); the waves per SIMD.
With a `hoist=True` region the table has a `hoisted` column, and a part lists
`hoisted  s_mov_b32 s12, 0x4000 (k 7) now in bb.3` (left the loop; the source line is
printed before `now` when the compile has one) and, where it landed in manual-mode code,
`created ... [by hoisted]`: asked for, never a violation.
Under a part, `<region>: m0: <n> written by write_m0(), <k> copied again by the compiler` where `n` or `k` is not
0 (`regions[].m0 = {"written": n, "recopied": k}`, counts of the emitted code; `references/writing.md`), and
`<region>: hints dropped in manual code: <sum> (<op> <n>, ...)`: the scheduling hints a helper issued inside
`fx.region.drop_hints_in_manual()` in that region (`regions[].dropped_hints`, on the region's first part; a
cache hit gives the counts of its own trace; hints dropped outside every `fx.region` are counted nowhere).
In front of the `allowed, no action:` block, one line for each `fx.rocdl.mir` written in a manual region that is in
no emitted instruction. With `side_effects=True`, deleted as dead code: `<region>: removed: the fx.rocdl.mir at <where> (<ir>) is in no emitted instruction: nothing that is kept read its result, so it was deleted as dead code, with what only it read. fix: use its result in code that is kept, such as a store`. Without it, deleted or merged
with an identical one before LLVM got it: `<region>: removed: the fx.rocdl.mir("<opcode>") at <file>:<line> is in no emitted instruction: nothing read its result, so the compiler deleted it before code generation, or it was identical to one written before it and became that one. fix: use its result in code that is kept, such as a store; write two identical ones once and use the value twice`. The line has `at <file>:<line>` where the trace has one;
a `RegionWarning` repeats these lines (a `RegionError` in a `compiler="check"` region); an auto region gets none, and the status is unchanged.
Then, in a kernel that uses 2 or more LDS variables, one line for each source line of a manual region whose synchronous loads into LDS have no alias scope: `<region>: <n> loads into LDS at <file>:<line> have no alias scope (address made from an integer), ...`, repeated by a `RegionWarning` that ends in the cure; and one line `<n> loads into LDS take the address of fx.rocdl.write_m0 (fx.copy(m0=)) ...: the compiler adds no wait for a later LDS read of them; that wait is the kernel's to write (s_waitcnt vmcnt)`, with no warning. JSON: `regions[].unscoped_lds_loads` `[{src, loads, lds_variables, cause}]`, `cause` one of `integer`, `m0`.
Then one line for each source line of a manual region whose `fx.rocdl.mir` instructions read a buffer resource made without a bound: `<region>: <n> instructions at <file>:<line> read the resource made at <file>:<line> with no bound (num_records 0xFFFFFFFF): ...`, repeated by a `RegionWarning` that ends in the cure (`num_records_bytes=` on the maker). JSON: `regions[].unbounded_resources` `[{src, made, uses}]`.
Then one line for each `fx.copy` or `fx.gemm` of a manual region that the compiler expands into more atom calls than were written at its line: `<region>: the fx.copy at <file>:<line> is <n> atom calls, emitted in the order the expansion takes, which the region does not place. fix: write one fx.copy per atom, on slices that hold the values of one atom (`src[None, i]`, `dst[None, i]`), and place each one` (`<k> fx.copy at ... are` where one line holds k of them; for `fx.gemm` the cure names rank-1 slices of the fragments (`d[None, m, n]`, `a[None, m, k]`, `b[None, n, k]`, `c[None, m, n]`)). JSON `regions[].atom_calls = [{"op": "fx.copy", "src": "k.py:41", "ops": 1, "calls": 8}]` on the region's first part: `ops` ops written at that line, `calls` atom calls the compiler made of them. A `RegionWarning` repeats these lines (a `RegionError` in a `compiler="check"` region), a cache hit too; an auto region gets none, and the status is unchanged.

| Message starts with | Meaning | Change |
|---|---|---|
| `plan: pin of ... : past-budget / past-file / reserved / bad-start / two-places / overlap / pin-not-met` | a placement that cannot be met; the text gives request, result, reason | another register; `bad-start` names the nearest places that fit (`fix: ask for s6-s7 or s10-s11, where the 128-bit register that holds the value starts at a multiple of 4, or place that whole value.`) |
| `unassigned: ... defines %N, which has no placement` | `compiler="check"`: a result without a register | `out=` on that instruction |
| `check: ... is not an instruction-level op: a compiler="check" region holds ...` / `check: ... is a copy the register plan added` | arithmetic in a `compiler="check"` region / a placed value's original is still used | the line's `fix:` (compute it in front of the region, or keep its parts in registers of their own) or `fx.rocdl.mir` / place the value where it is made |
| `a compiler="check" region needs a wait or nop that is not written` (a `RegionWarning` under `hazards="warn"`, a `RegionError` under `"error"`) | the compiler needs a wait or nop in a `compiler="check"` region that you did not write (on gfx942 / gfx950 it is not added; elsewhere the line says what it added); the line names the instruction and, on gfx9, the call to write (`write fx.rocdl.s_waitcnt(vmcnt=0) to own it`) | write that call there, or reorder |
| `added:` / `written-wait:` in a `compiler="check"` region | a pass added a wait or nop there, or changed or dropped one you wrote: a defect of the compiler, not of the source; or the wait of an `fx.memory_fence` written there, which is the compiler's | report it; for the fence, `hazards="fix"` or `compiler="assist"` |
| `region lock check failed`: `operands changed`, `removed: ... is locked but was not emitted`, `added:`, `swapped`, `moved` | the region differs from its lock | undo, or if intended `FLYDSL_REGION_LOCK=update` |
| `region lock: what the compiler added changed; the instructions, their order and the waves per SIMD are as locked` (a `RegionWarning`; the compile goes on) | the compiler's waits, nops or copies in a locked region (`~` lines) changed, for example after an edit in front of the region | a wait written in front of the loop or the region (`references/lock.md`), or if intended `FLYDSL_REGION_LOCK=update`; strict: the warning filter |
| `... has no section in ...lock` (with `FLYDSL_REGION_LOCK=compare`); `is a region lock of format 2` (or 1) | no section yet (new region, arch, **shape, table or factory parameter**); an old file | a table that changes from build to build: read it from a module-level table (`references/lock.md`); a new configuration: `FLYDSL_REGION_LOCK=update` |
| `removed: ... is in no emitted instruction` | a written op was merged, deleted or fused: the same access twice, neighbouring stores, library code | use its value; write the wide access |
| `removed: 'load.as1': 2 written in region "body", 1 reached code generation` | an access the front end merged with another (two identical ones; two stores in the arms of an `if` / `else`), or deleted because nothing reads it, before code generation; counted per region and kind, no line | write the access once (behind the branch for the arms) and use its value |
| `moved: ... is outside it` | an op was taken to another block: an intrinsic read only behind an `if`, a buffer tensor made in the region | write it where it is read; make buffer tensors before the region |
| `moved: ... was written in front of '...' and is selected behind it` | instruction selection built a read again at the instruction that uses its value, behind an op written after it | write the read at its first use, or another table (`references/writing.md` item 5) |
| `shape:` | control flow other than `if` / `else` and one-exit loops | end the region before it |

The block `allowed, no action:` behind the regions is no error: by region name, `region "hot" (<file>:<line>): 8 instructions
folded or merged away: shufflevector 8`, `N instructions taken out of the loop by hoist=True, then merged with
an identical one or deleted there: ...`, `arithmetic written here and emitted outside it[; N of the M form an
address]:` with a line for each; for the kernel `arithmetic emitted in another place than it was written`.
A `compiler="check"` region reads `check` in the report table, in the region headings
(`region "sum" (<file>:<line>) (check, bb.0):`) and in the lock (`= check`). LLVM's findings keep their
names: a line starting `exact:` (or `unassigned:`) is about a `compiler="check"` region; the one on an op that is
not an instruction-level op is printed `check: ...`.
To make every `RegionWarning` an error: `warnings.simplefilter("error",
flydsl.RegionWarning)` or pytest `-W error::flydsl.RegionWarning`. `python -W` and
`PYTHONWARNINGS` cannot name the category (`Invalid -W option ignored: invalid module name: 'flydsl'`, and the
run goes on): there `-W error::RuntimeWarning` makes every `RuntimeWarning` an error, a `RegionWarning` among them. `hazards="error"` in the source does it for
the waits and nops behind the first instruction of that region only.
Every message with its full text and cure: `references/messages.md`.
