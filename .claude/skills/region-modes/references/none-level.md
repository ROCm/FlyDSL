# Written on registers: `compiler="none"`, places and launch hints

The detail behind the card (`SKILL.md`), which keeps the procedure.

## Written on registers: `compiler="none"`

When a kernel has to stay exactly as an assembler or another compiler made it, write it as
one `compiler="none"` region: every instruction an `fx.rocdl.mir` call on register names,
labels with `r.label`, branches to them; LLVM encodes it and adds nothing. Such a kernel is
its region and nothing else: its arguments are declared and never used in Python, and the
code loads them itself.

```python
with fx.region("shift", mode="manual", compiler="none") as r:
    fx.rocdl.mir("S_LOAD_DWORD_IMM", "s6", "s[0:1]", 12, 0)   # an argument, from the segment
    fx.rocdl.mir("S_WAITCNT", 0xC07F)                        # s_waitcnt lgkmcnt(0): yours to write
    r.label("again")
    fx.rocdl.mir("S_SUB_U32", "s6", "s6", 1)
    fx.rocdl.mir("S_CMP_LG_U32", "s6", 0)
    fx.rocdl.mir("S_CBRANCH_SCC1", "again")
    fx.rocdl.mir("S_ENDPGM", 0)
```

- **What the hardware loads at launch is a compile hint**, not code: `launch_ids` (work-group
  and work-item id axes, `dispatch_ptr`, `queue_ptr`, `dispatch_id`) and the register counts
  of the descriptor (`descriptor_vgprs` / `_agprs` / `_sgprs`). A read of a register the
  launch does not load is a compile error that names the hint (`references/messages.md` §10).
  The work-item ids are packed into `v0`; no id is loaded into `v1` or `v2`, and a read of
  either at launch is refused. A `v_pk_*` instruction whose `op_sel` and `op_sel_hi` name
  the same half of a 64-bit source reads only that half (`s[4:5]` with `op_sel_hi:[1,0]` on
  it: `s4`); the mix and matrix forms read the whole register.
- **Nothing is checked against hazards.** A wait or nop the compiler would have added is a
  finding of the report (`findings, what the compiler would have added and did not: N`),
  never a warning: read it for every kernel you write by hand. In a whole kernel EXEC and
  the mode register are the kernel's; nothing restores them.
- **Lift instead of typing**: `tools/asm2raw.py <code object> --out <dir> --check` writes the
  kernel as `<kernel>.py` and `<kernel>.ll` and says `instruction identity: same` or
  `DIFFERENT`. Without `--check` it verifies nothing (`references/lifting.md`). With `--func`,
  `--ranges` lists the loops and `--split A:B --emit py` cuts the kernel into none regions, the
  loop one of its own with `r.bind` / `r.read` as its interface; only `--check` compiles the
  written file and compares it. Where a branch crosses a cut the regions get exits (`--ranges`:
  `can be cut with exits`; the written file uses `fx.place` / `r.exit`, experimental, below).
  Waits, nops and branches the compiler adds at region edges, each listed under `edge`, pass
  `--check` (exit 0, file kept) while `instruction identity:` still says `DIFFERENT`; read the
  exit status and the line `the instructions differ only by the N instructions the compiler
  added at the edges of the regions` (`references/lifting.md`). `--lift range1` writes a counted
  loop (compare of SCC, branch on SCC back to its top, no other branch) as a loop around one
  `compiler="check"` region;
  `--hazards warn` (default) adds nothing and reports what it needs, `--hazards fix` adds it
  and the check passes where those added instructions are the only difference.
- gfx942 and gfx950 only. Signature and hints: `references/api.md`; the full rules and the
  report: `docs/experimental/region_modes.md`.

**A region on registers inside a kernel.** The same region can stand in an `auto` kernel,
between ordinary code, in a loop body or a branch arm; values go in through registers in
front of it and come out behind it:

```python
x = A[i]                                                      # ordinary code
with fx.region("scale", mode="manual", compiler="none") as r:
    r.bind("v100", x)                                         # in: a value per lane
    r.bind("s80", k)                                          # in: one value for the wave
    fx.rocdl.mir("V_MUL_LO_U32_e64", "v101", "v100", "s80")
    fx.rocdl.mir("V_ADD_U32_e32", "v102", 7, "v101")
    y = r.read("v102", fx.Int32)                              # out: the last thing in the region
C[i] = y
```

- **Which form.** The whole-kernel form when every instruction of the kernel is fixed (a
  lifted code object, `tools/asm2raw.py`). The region form when a stretch has to be these
  instructions on these registers, branches included, and the rest of the kernel is
  ordinary code. `compiler="check"` instead when the stretch is straight-line, its values
  can stay FlyDSL values placed by the register plan, and you want the compiler's hazard
  findings (`hazards=`) and a lock; a none region has neither and is checked against nothing.
- **Order**: binds first, then instructions and labels, reads last; each register bound once
  and read once. `v` / `a` registers hold a value per lane, `s` registers one value for the
  wave: a value per lane bound to an `s` register is an LLVM error. Compute every bound
  value in front of the `with`: any other statement in the region is an error.
- **Around it the compiler** puts the bound values into their registers, adds in front of
  the region what the code in front makes necessary for its instructions (a wait, a nop, a
  fix-up, a copy into a bound register), and keeps its own values out of the registers the
  region writes; inside it adds nothing, and what it cannot place outside stays a finding of
  the region, the author's to write. In a loop, a load the region leaves unwaited gets its
  wait in front of the region for the next round, listed under `edge` (write the wait in the
  region to make it yours). The registers named count for the kernel's occupancy
  (the highest register named, `v102`, makes 103 VGPRs).
- **EXEC and the mode register**: a region may write them. The compiler saves EXEC
  (`s_mov_b64`) and each `S_SETREG` field of the mode register (`s_getreg_b32` /
  `s_setreg_b32`) in front of the region and restores them behind, so the code behind runs
  on the lanes and in the mode it had. Write `preserves=("exec",)`, `("mode",)` or both only
  when the region restores them itself (or does not write them): then the compiler adds
  nothing, and nothing checks the promise. Bound values are put into their registers on the
  lanes that are on in front of the region, and reads take the lanes that are on behind it:
  a region that turns on lanes that were off finds no bound value on them, and what it
  writes on them is not read.
- **Refused**: inside another region, in a kernel that a switch makes `manual`;
  in the region an instruction that ends the program or branches through a register
  (`S_ENDPGM`, `S_SETPC_B64`), a flag (`scc`, `vcc`) read before the region writes it, `m0`
  read so where the regions in front do not write it (next bullet), the indexed-register mode; a value of SCC of kept code across a region that writes
  SCC; the compile hints of the whole-kernel form (`launch_ids`, `descriptor_*`).
- **M0 from region to region**: a none region may read `m0` before it writes it where the
  none regions in front write `m0` on every way to it (per exit and end of a region with
  exits; a call or inline asm between them ends it); `read_first` lists `"m0"`. The check of
  the emitted code refuses it when any instruction of the compiler in the kernel writes M0,
  per kernel, not per path; a call of a function anywhere in the kernel and inline asm that
  names `m0` count as such a write (`'SI_CALL'` / `'INLINEASM'` in the text): `none region N:
  reads m0 as the none regions in front of it left it, and '<OPC>' in this function, outside
  the none regions, writes m0 (...). fix: write m0 in the none region that reads it, or take
  the instruction in quotes out of the kernel`.
- The report has each such region under `raw_regions` with `bound`, `read`, `saved` and
  `edge`: what the compiler added at the region's edge, kind `save`, `restore`, `copy`,
  `wait`, `nop` or `fixup`, printed as `added by the compiler in front of the region:
  s_waitcnt vmcnt(0) [wait, si-insert-waitcnts]`. The messages are in
  `references/messages.md` §10a, the device tests in
  `tests/unit/test_region_none_mixed_device.py`; a region that writes a mode field
  (`S_SETREG_IMM32_B32`) is compiled there, not run on the device.

**A region with exits: places (experimental).** A branch of a none region goes to a label of
that region. With three more words a branch can leave its region for a named point of the
kernel between regions. The form is what `tools/asm2raw.py --split` writes for a kernel in
which a branch crosses a cut; read it there first, write it by hand second. Its words may
change.

```python
with fx.region("front", mode="manual", compiler="none") as r:
    r.bind("s60", n)
    fx.rocdl.mir("S_MOV_B32", "s61", "s60")
head = fx.place("head")                               # a place: top level, outside every region
count, total = head.read("s60", fx.Int32), head.read("s61", fx.Int32)   # reads first at the place
with fx.region("test", mode="manual", compiler="none") as r:
    r.bind("s60", count)
    r.bind("s61", total)
    fx.rocdl.mir("S_CMP_EQ_U32", "s60", 0)
    fx.rocdl.mir("S_CBRANCH_SCC1", r.exit("done"))    # the branch leaves the region for "done"
body = fx.place("body")
count, total = body.read("s60", fx.Int32), body.read("s61", fx.Int32)
with fx.region("body", mode="manual", compiler="none") as r:
    r.bind("s60", count)
    r.bind("s61", total)
    fx.rocdl.mir("S_SUB_U32", "s60", "s60", 1)
    fx.rocdl.mir("S_ADD_U32", "s61", "s61", "s60")
    fx.rocdl.mir("S_BRANCH", r.exit("head"))          # back to the test
done = fx.place("done")
total = done.read("s61", fx.Int32)
C[i] = total                                          # compiled code
```

- **Rules**: `fx.place(name)` is a top-level statement (not in a region, under an `if` or in
  a loop), its name used once; `p.read(register, type)` stands directly behind its place, a
  register once per place; `r.exit(name)` is an operand where a label may stand, in the
  region whose `r` made it. A region with an exit is a top-level statement and has no
  `r.read`: its values leave it at its places. A region whose last entry is `S_BRANCH`
  never reaches its end.
- **A read at a place** needs every region that arrives there, by an exit or by its end, to
  leave the register: written on every path to that exit or end, or bound. Only none
  regions arrive at a place with reads; compiled code may fall into a place without reads.
- **Nothing between the regions** when each region binds a value to the register it was read
  from: the example compiles on gfx942 and gfx950 to the written instructions with one
  `edge` record, the wait for the load of `n` in front of "front".
- **Where that wait stands**: in front of the first region that *reads* the bound register.
  If "front" only bound `s60` and did not read it, the wait would stand in front of "test",
  inside the loop, once per trip (listed under `edge` of "test"). Read the register in the
  region in front of the loop, or write the wait there.
- **Refused**: a loop of regions that is entered at two of its regions (`two entries`) or
  leaves for two places (`two exit blocks`), named in a note of the error; a region with
  exits that writes EXEC or the mode register without naming them in `preserves=`; such a
  region under a branch taken per lane; a `compiler="check"` region with exits. Messages:
  `references/messages.md` §10b; the full rules: `docs/experimental/region_modes.md`, "A
  region with exits: places".
- **Written block order**: a kernel with a region that names an exit keeps its blocks in
  the written order, automatically (block placement does not run, the branch folder moves
  no block). Its compiled code is laid out as written too: where it has control flow, a
  branch more can come; on gfx950 a compiled loop loses its alignment. Nothing checks the
  emitted order. Developer switch only: hidden `llc` `-amdgpu-fly-mir-raw-region-m0-order`
  (`=false` = region-v0.4 for this rule and M0 from region to region).
