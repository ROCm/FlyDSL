# The levels in full, and what manual-mode code leaves to you

The detail behind the card (`SKILL.md`), which keeps the procedure.

## Choosing the level

| Level | You write | Checked | Stays the compiler's |
|---|---|---|---|
| `auto` (kernel default, or a region) | a name | nothing; the region's two ends are scheduling boundaries, so the code differs from the kernel without it | everything |
| `manual` region (level `compiler="assist"`, the default), or kernel (`FLYDSL_REGION_MODE=manual`, compile hint `region_mode`) | the order of everything in it: instruction-level ops are guaranteed; arithmetic is not checked, and two independent steps can be merged (see below) | each instruction-level op is emitted once, in the block it was written in, in the written order | unplaced registers; waits and nops; *which* instructions compute arithmetic; branches, loop control, block layout |
| `compiler="check"` region (`mode="manual", compiler="check"`) | order, every register, every encoding; straight-line code | on top: every defined register is placed; only instruction-level ops; `fx.rocdl.mir` ops kept as written; a wait or nop the compiler needs and you did not write is a finding, which `hazards=` makes a warning (default on gfx942 and gfx950), an error or an accepted addition (default on other targets) | what is added in front of the region for the first instruction (a warning, also under `hazards="error"`, except in a block that branches back to itself with other code in front of the region, where it follows `hazards=`) |
| `compiler="none"` region (`mode="manual", compiler="none"`): the whole kernel, or a region inside other code | every instruction on registers, with labels and branches; for the whole kernel the launch state (compile hints), for a region inside other code the values bound in front (`r.bind`) and read behind (`r.read`) | only that LLVM can encode it as written and that what the code reads is loaded at launch (whole kernel) or bound or written (region); nothing is added inside: what the compiler would have added is a finding in the report, never a warning or an error | the whole kernel: nothing, it encodes; a region: the code around it, which puts the bound values into their registers and keeps its own values out of the ones the region writes (`references/none-level.md`) |

Everything but the name is a keyword argument. `compiler=` is written in the source only,
together with `mode="manual"`. Left out it is `assist` everywhere: a region does not take
the level of the region around it, and a kernel has no default level. Written, also
`assist` needs `mode="manual"`; `None` is refused. `hazards=` is written only on a
`compiler="check"` region:

| `hazards=` | A wait or nop the compiler needs and you did not write |
|---|---|
| `"warn"` (left out, on gfx942 and gfx950) | `flydsl.RegionWarning` naming the instruction and the call to write; the compile passes. On gfx942 and gfx950 nothing is added: the binary is the region as written, and on the device it can read a value before it has arrived. On other targets the compiler adds it and the warning names what it added |
| `"error"` | `flydsl.RegionError` with the same lines; on gfx942 and gfx950 nothing is added |
| `"fix"` (left out, on any other target: there the wait or nop is often one that no call writes) | added by the compiler, listed in the report as the compiler's, no warning |

Writing the call the warning names makes the wait yours. `hazards=` covers waits and nops
only: any other instruction the compiler inserts in a `compiler="check"` region (an `s_setreg`
mode change, say) is an `exact:` error. Under `"fix"` the compiler may merge or tighten written
waits (the report lists each place under `rewritten`: `pos`, `written`, `emitted`; the text
report has a line for it), and two waits written next to each other with `fx.rocdl.mir` are then
a compile error; under `"warn"` / `"error"` on gfx942 / gfx950 written waits are emitted as
written, and one too weak for the next instruction is a finding with the wait to write in its
place (`written`, `merged` in the JSON): replace your line or lines by it, do not add it, and
the code is that of `"fix"` there. A count at the maximum of its field (`vmcnt(63)`,
`lgkmcnt(15)`, `expcnt(7)` on gfx942 / gfx950) waits for nothing and is not counted as a wait.
With every finding written back the code can still differ from the `"fix"` build where `"fix"`
merges two waits you wrote as two lines (same waits, one instruction less); `rewritten` of the
`"fix"` report lists those places. Writing findings back can take one more compile round (two
waits replaced by one can leave a hazard nop needed behind them, which the next compile
reports), and a too-weak wait written in front of the first instruction of the region shows as
the entry line, not as such a finding. A region that spans several blocks gets what a later part
needs between the parts (a warning), so its code is not only what is written.
The switches (`FLYDSL_REGION_MODE`, the compile hint `region_mode`, one grammar) set only
`auto` or `manual`, never the level or `hazards`: a `compiler="check"` region switched to
`auto` is an auto region for that compile, with one `flydsl.RegionWarning`: the checks of
its level are off and its instructions are not kept as written (order and encodings are
the compiler's); placements and the register plan still apply. Switched to
`manual` it stays a `compiler="check"` region. A
switch that names no region is an error in the hint, a warning in the variable. First
match decides a region's mode: its name in a switch; `*=auto` (also over a region written
`mode="manual"`: one switch gives the compiler's build of a migrated kernel); the mode
written on the region; the kernel default (`*=manual` among them). A locked region a
switch makes `auto` is not compared with its lock (one `RegionWarning`), and
`FLYDSL_REGION_LOCK=update` under that switch is a `RegionError`.
`compiler="none"` (the none level) is the whole kernel written on registers, or a region on
registers inside an `auto` kernel with values bound in and read out (`references/none-level.md`); a
switch that names it, `hazards=` and `lock=` are errors. Kernels from earlier builds (each old spelling is an
error that gives the line to write): `mode="exact"` is `mode="manual", compiler="check"`;
there `padding="report"` is `hazards="fix"`, `padding="error"` is `hazards="error"`;
`region_modes={"mma": "manual"}` is `region_mode="mma=manual"`;
`fx.rocdl.mi` is `fx.rocdl.mir`. <!-- api-check: ignore -->

An **instruction-level op** is what you write as one instruction: a memory access
(`fx.copy` of one atom, a load or store of a pointer or tensor), one MMA (`fx.gemm` on one
atom), a wait, nop or barrier, an `fx.rocdl.mir` op. Arithmetic is not one, unless written
as `fx.rocdl.mir`. A `fx.copy` or `fx.gemm` over several atoms is several instructions in the order of
the expansion: in a manual region a `RegionWarning` (`references/report.md`); write one per atom.

- **Default: `manual` regions around the stretches of the hot loop where the order of
  memory accesses and MMAs matters, in an `auto` kernel.** Not the whole loop body when it
  holds an arithmetic-heavy stretch: end the region in front of it and begin another behind
  it; the code between regions is `auto` code and the region ends are scheduling boundaries
  (one region around a loop body with a softmax can be slower than regions around the memory
  and MMA stretches with the softmax left between them). Put a region *inside* the loop: around a `for` loop it keeps the loop's test at
  the top. A `manual` kernel is refused on real kernels (fused loads).
- **Arithmetic in manual-mode code: the scheduler does not move it, its content is still
  the compiler's.** It may still be folded, merged,
  selected in another form, and partly moved out of the loop (an address that depends on
  the loop counter; the report counts it as `relocated`). This file lists what follows from it. **Its place
  between the instruction-level ops is not checked**: the IR vectorizer can merge two
  independent steps into `v_pk_*` instructions at the later step (gfx942: MFMA, softmax
  step 0, MFMA, step 1 came out MFMA, MFMA, steps 0 and 1), and the report still says
  `order ok`, the order of the instruction-level ops (the line under the report table says
  so). A dependent chain came out as written (gfx942). Read the listing when the place
  matters.
- **Waits and hazard padding are computed by the compiler** at every level but
  `compiler="none"`, by design: recomputed for the final order; a wait you write stays as written and
  the compiler adds what is still needed after it, so a strict one (`vmcnt(0)` in front of the readers of two
  staggered loads) replaces the compiler's per-consumer waits (`vmcnt(2)`, then `vmcnt(0)`) with itself and serializes
  the loads; none can be switched off. In a `compiler="none"` region nothing is added and nothing
  is a warning or an error: the waits and nops you write are the only ones in it, and the
  report lists what the compiler would have added (`references/none-level.md`); in front of a region inside other
  code the compiler adds what the code in front makes necessary, and lists it (`edge`).
  In `auto` and `assist` code the compiler adds them; in a `compiler="check"` region each
  one it needs that you did not write is a finding of `hazards=`, naming the instruction
  (on gfx9, for `s_waitcnt` / `s_nop`, also the call to write): write it, or change the
  order or the registers. **Write a wait with `fx.rocdl.wait(...)` (`load=`, `lds=`, or the
  target's counter; `fx.rocdl.s_waitcnt(...)` writes the same wait on gfx9) and a nop with `fx.rocdl.s_nop(...)`**: the checker tells yours from the compiler's by the op, and
  `fx.rocdl.mir("S_WAITCNT", ...)` counts as yours too, but under `hazards="fix"` two such
  waits next to each other are a compile error. *Padding* is what the
  compiler adds (`s_waitcnt`, `s_nop`); reports count it as `written+added`. What the first
  instruction needs because of the code before the region is added in front of the region
  under every `hazards=`; write the wait as the first instruction to own it. A need that was
  not added is a line `the compiler needs '...' ..., not added; write ... to own it`.
  A written wait that is too weak is a line `the compiler needs '...' ... where '...' is
  written, not changed; write ... in its place to own it`.
- **A region changes code outside itself**: registers you fix are held, its fences stop
  passes, and its end is a scheduling boundary (an epilogue no longer interleaves with the
  last MFMAs). Guaranteed: the region is as written. So time the whole kernel.
- **`compiler="check"` is the wrong tool** for a span with a branch or loop and for
  arithmetic you will not hoist or rewrite as named instructions. On gfx1250 it compiles
  (compile only), and each padding instruction the compiler adds there (`s_delay_alu`,
  `s_set_vgpr_msb`, a split-counter wait) is a line of the `hazards=` warning or error with
  no call to write: use `hazards="fix"` there. Use it
  for a straight-line stretch that must come out register for register, typically lifted
  from assembly, nested in a `manual` region of level `assist`.


## What the compiler no longer does in manual-mode code, and you now do yourself

The shipped order copied into a `manual` region is slower than the shipped kernel until this
list is worked off. Read the loop's mnemonic
histogram against the reference (`v_mul_lo`, `v_lshl_add`, `v_add_u32`, `s_mov_b32`,
`v_mov`) and the wait and nop counts. `tools/region_compare.py -- <command that compiles
the kernel>` prints them per region, the manual build against the same region switched to
`auto`, by class (wide reads, constants set up, address arithmetic, waits, nops; last
column manual minus auto); `references/api.md` has its forms and limits.

| The compiler no longer | You | What forgetting it looks like |
|---|---|---|
| hoists loop invariants; **every loop that holds manual-mode code is fenced, the outer ones too** | compute them before the loop, or write `hoist=True` on the region (below) | more instructions in the loop than in the shipped kernel |
| keeps a constant in a register across the loop: it is materialised in front of each use, also when written before the loop | a placed named move before the loop: `fx.rocdl.mir("S_MOV_B32", bits, type=fx.Int32, out=reg.rocdl.SGPR32[n])`, or `hoist=True` | a move per constant in every iteration |
| merges arithmetic shared by branch arms | compute it once before the first branch and pass it in | the same product computed in every arm |
| fuses neighbouring LDS reads or writes into wide ones (no error) | name the wide instruction (`fx.rocdl.mir("DS_READ2_B64_gfx9", ...)`) | `ds_read_b64` pairs where one `ds_read2_b64` was meant |
| orders arithmetic: the written order is the emitted order, except that two independent steps can be merged into packed instructions (this file) | reorder the statements (producers apart from their readers: all compares, then all selects), or keep the stretch between two regions | a hazard `s_nop` behind every `v_exp` written in front of its reader; a softmax inside the region can be slower |
| issues loads ahead of the arithmetic between them | write the loads first; compare the skeleton of memory instructions, barriers and waits with the `auto` build (`skeleton.py`, `references/setup.md`) | "load, arithmetic, load, arithmetic": every load waited for before the next is issued |
| refines a wait the kernel wrote into what each consumer needs: a written wait stays as written and the compiler adds its own | delete the kernel's own pipeline waits in the region; keep only those that carry a promise of yours (in front of a barrier; in front of reads an alias scope declared apart from a load) | the old wait blocks longer than before; with none written the compiler emits exact per-consumer waits (more lines, no loss) |
| computes load addresses outside the loop when the tile index is dynamic | slice the atoms of tile 0 before the loop, pass the tile as `soffset=` (**needs no region**: try it on the shipped kernel first) | `v_add_u32` for the load addresses in every iteration |

A VALU instruction between two matrix instructions is not free (only waits, LDS reads and
scalar instructions hide), so every arithmetic instruction left in the loop counts.

**`hoist=True`** (`with fx.region("pa", mode="manual", hoist=True):`, level `assist` only; a
nested region does not inherit it; no kernel-level spelling) lets the compiler take the
region's loop-invariant arithmetic and its constants out of the loop. Memory accesses, MMAs,
waits, `fx.rocdl.mir` ops, placements and the instruction that defines a placed register
stay. It is an arm of its own, with costs:

- **Registers**: what left holds its register across the whole loop. Read the occupancy
  line (`references/registers.md`, `references/report.md`) of both arms.
- **The lock** fails once when something left the loop (`removed: position N ... is locked
  but was not emitted`, and `operands changed` behind it; the error begins `hoist=True took
  N instructions of the region out of its loop ...`): read the diff, then
  `FLYDSL_REGION_LOCK=update`. With nothing invariant, the listing and the lock stay.
- **Anchor in front of the loop**: the instruction that makes a placed value, or a value
  that nothing but its `reg.anchor` reads, stays in the loop with it; what it reads can leave.
  So an anchor in the loop keeps its producer in every iteration (example 09: 13 instructions
  in the loop body against 12 with the anchor in front). The producer of an anchored value
  with a second reader, or of one that reaches the anchor through a copy, can leave, and a
  copy into the anchor's register stays. Anchored, or placed, in front of the loop, the value is
  computed there; a placed value holds its register across the loop.
- **The `hoisted` count is a lower bound** (`references/report.md`): a constant the compiler made that no
  statement wrote (in the loop it was a `created ... [by compiler]` line) is in no list
  when it leaves. Count the loop's instructions in the listing, not the `hoisted` lines.
