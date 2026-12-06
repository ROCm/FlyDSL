# Writing a region and migrating a kernel

The detail behind the card (`SKILL.md`), which keeps the procedure.

## Writing the region

1. **Take the order from a listing** of the best existing build (`hotloop.py`, `references/setup.md`; with
   nested loops list them and pick, `--loop N`), after the no-region gains are in. The
   compiler's own order is no regular table: it moves MFMAs across barriers and loads two
   tiles ahead; lift it by data flow.
2. **Make every op one instruction.** Slice one-atom views once, before the loop, in plain
   Python; then `fx.copy(atom, src, dst)` is one `ds_read` / `ds_write` / `buffer_load` and
   `fx.gemm(tiled_mma, c, a, b, c)` on rank-1 slices one MFMA. A fragment whose first mode
   is nested, such as C's `(4, 1)`, is indexed `frag[(None, 0), m, n]`. Write each access
   once and use its value (an access the front end merges or deletes is a counted `removed`);
   create buffer tensors before the region.
3. **Write the schedule as a table**: a string or list of steps (`R(m,kb)` LDS read,
   `M(m,n,k)` MFMA, `LA(i)` / `LB(j)` global load, `W(i)` LDS write, `BAR`), and one
   emitter that makes one call per step. A reorder is an edit of the table. Keep the walker
   and its caches at module level (a plain-Python helper nested in a traced helper breaks).
   Pattern with code: `references/schedule-table.md`.
4. **Check the table with a dependency model at import**, so that a reorder cannot
   silently break the data flow: no MFMA before its operand is read; per accumulator the K
   atoms in the original order (that keeps the output bit-identical); no register
   overwritten while still needed; LDS read only between the right barriers. Register
   fragments are values, not memory: give the model a buffer count per fragment kind. A
   dependency model refuses a wrong table before any compile.
5. **Check the listing against the table by data flow**, not only the report. A read that
   instruction selection builds again at its first use (for example the first LDS read of a
   loop body whose fragment is carried around the loop) is a `moved` violation that ends
   in "is selected behind it": reported, not prevented, so that table cannot be had as
   written (`references/messages.md` section 4). The check pairs accesses by kind, part
   and written order, not by value.
6. **Control flow**: a `manual` region may hold `if`, `if` / `else`, loops with one exit
   and other regions. It is then checked, reported and locked as its **parts**, one per
   basic block, named by the source structure: `0`, `1` along a sequence; `0.then.0`,
   `0.else.0` the arms of the branch that ends part `0`; `1.loop.0` (test), `1.loop.1`
   (body); `<name>+1` the stretch behind a nested region. Every `if` also yields parts
   where its paths join, often empty, and identical tails of two arms are merged before
   the check: consecutive numbers are not consecutive stretches of code. Write a shared
   tail once, behind the branch; write an intrinsic where it is read, not in front of the
   `if`. A `compiler="check"` region inside an `assist` one is the intended nesting;
   `auto` inside is refused.
7. **A kernel without a loop** (a pipeline unrolled at trace time): one `manual` region
   around the whole unrolled pipeline, the step list generated from a per-tile template,
   the whole list checked by the model; the lock then has thousands of lines.
8. **Library code inside a region** (`fx.coop.BlockReduce`: scalar LDS reads that the
   compiler merges) fails with `removed`: write the wide access yourself, or end the region
   around the call.
9. **No scheduling hint in manual-mode code** (refused while tracing). `sched_barrier(0)` is
   accepted and has no effect in manual-mode code. A helper shared with `auto` code that emits hints: call it inside
   `with fx.region.drop_hints_in_manual():` (also `from flydsl.expr.region import drop_hints_in_manual`; hints dropped in manual code, emitted
   in auto code); keep the block around that call only, so a stray hint elsewhere in the
   region is still refused. The API on one page: `references/api.md`.


## Loads into LDS: M0 written where you put it (`m0=`)

A load into LDS (`fx.copy` with `fx.rocdl.BufferCopyLDS32b()` / `BufferCopyLDS128b()`) reads its LDS address
from M0. Without `m0=` the compiler writes M0 directly in front of each such load: one `s_mov_b32 m0` per load,
and an `s_nop 0` between the two (on gfx942 and gfx950 the load needs one wait state after the write). In a
`mode="manual"` region write M0 yourself, earlier:

```python
dst = fx.slice(lds_tile, (None, k))     # slice once: both calls take this same object
with fx.region("loop", mode="manual"):
    m0 = fx.rocdl.write_m0(dst)         # s_mov_b32 m0 here, in the written order
    src = fx.slice(src_rows, (None, row))  # instructions of yours between: no s_nop
    fx.copy(g2s_atom, src, dst, m0=m0, soffset=fx.Int32(k_offset))  # reads that M0
```

- `fx.rocdl.write_m0(dst)` writes the LDS address of `dst` into M0 at its place in the region and returns
  it (an `fx.Int32`) for `m0=`. `fx.copy(atom, src, dst, m0=m0)` is the same load as without `m0=`, minus the
  compiler's own write of M0 in front of it. `dst` is a view of LDS (of `fx.slice` or `fx.make_view`), not an
  element of one. One write serves every later `fx.copy(..., m0=m0)` of that `dst` (another `soffset=` each);
  it is your instruction, so in a locked region it is a line of the lock. Pass the value only as `m0=`,
  unchanged: no arithmetic on it, and `soffset=m0` is no read of it (that write is dropped, the warning below).
- A region written `"manual"` that a switch makes `"auto"` (`FLYDSL_REGION_MODE='*=auto'`): `write_m0` emits
  nothing and the load is written as without `m0=`, so the compiler's build stays comparable.
- **Where it helps**: a hot loop whose loads into LDS show as `s_mov_b32 m0` + `s_nop 0` pairs. **Write it right
  behind the previous load into LDS** (the previous reader of M0), not earlier and not later: written directly in
  front of its own load it costs the `s_nop` again, and written in front of the previous load it is copied again
  (below). Compute the LDS address of `dst` one step earlier, before that previous load: a `v_readfirstlane` of a VGPR that a VALU has just written pays its
  own wait state, so a write right after the VALU that computes the address only moves the `s_nop` in front of
  the `v_readfirstlane`. Judge the saving by the `s_nop` count of the whole kernel, not by the window between
  the write and its load: `examples/experimental/region_modes/10-lds_dma_m0.py` has 4 `s_nop` in 59
  instructions without `m0=` and 0 in 55 with it, on gfx942 and gfx950. An instruction of yours between the
  write and its load (there the next row's global address) fills the wait state of M0.
- **A loader that issues several loads into LDS per call** (two B loads back to back): the same rule inside it.
  Pass the M0 of its first load in and return the one written for the next call's first load:

  ```python
  dsts = [fx.slice(lds_rows, (None, row(s))) for s in fx.range_constexpr(2 * n)]  # slice once each

  def load_pair(p, m0, last):
      fx.copy(g2s_atom, fx.slice(src, (None, row(2 * p) + lane)), dsts[2 * p], m0=m0)
      m0 = fx.rocdl.write_m0(dsts[2 * p + 1])            # right behind the load that read the M0 before
      second = fx.slice(src, (None, row(2 * p + 1) + lane))  # an instruction of yours: fills the wait state
      fx.copy(g2s_atom, second, dsts[2 * p + 1], m0=m0)
      if fx.const_expr(last):
          return None                                    # no load follows: a write here would be dropped
      return fx.rocdl.write_m0(dsts[2 * p + 2])          # for the next call's first load

  with fx.region("loop", mode="manual"):
      m0 = fx.rocdl.write_m0(dsts[0])
      for p in fx.range_constexpr(n):
          m0 = load_pair(p, m0, p == n - 1)
  ```

  Built on gfx942 and gfx950 with `n = 2`, this has no `s_nop`; with each write directly in front of its load,
  one per load; with both writes of a call in front of its first load, one per call (its second write is
  copied again).
- **What it does not change**: the load is the atom's, with its memory information, as without `m0=`. Prefer
  it to a `fx.rocdl.mir` load with `m0=` when the atom fits: that one needs `alias=`.
- **Copied again**: the compiler writes M0 again in front of the load (correct, the gain is lost) when
  something between the write and its load writes M0 (another `write_m0`, a `mir` instruction, a load into
  LDS without `m0=`, for which the compiler writes M0), or when the two are in different blocks (the write
  before the loop, the load in it; a branch between). Each such copy is a `~` line of the lock, marked `c` in
  the report's listing and counted in its `m0:` line; it is no warning.
  So a `write_m0` set before a runtime loop whose `fx.copy(m0=)` stands inside it is right code but saves
  nothing: the compiler writes M0 again in the loop (`recopied 1`); write it inside the loop body.

Refused or warned, each once: the first two at the call, the others when the kernel's trace ends, at the line
of the `fx.copy` or `write_m0`:

| Text | When | Cure |
|---|---|---|
| `fx.rocdl.write_m0(): only inside a mode="manual" region, where the written order is kept. fix: move the call into the region, or drop it and call fx.copy() without m0=` | the call in `"auto"` code or outside a region | as it says |
| `fx.rocdl.write_m0(dst): dst is not a view of LDS memory. fix: pass the view the copy writes to, for example fx.slice(lds_tile, (None, k))` | an element (`lds_tile[k]`) or a view of global or buffer memory | as it says |
| `fx.copy(m0=): <atom> does not load into LDS and reads no M0. fix: drop m0=, or use fx.rocdl.BufferCopyLDS32b() / BufferCopyLDS128b()` | `m0=` on any other atom | as it says |
| `fx.copy(m0=): dst is not the value given to fx.rocdl.write_m0(). fix: pass the same dst to both calls` | another object, also an equal slice made twice (checked by identity) | slice once, pass that variable |
| `fx.rocdl.write_m0(dst): the fx.copy that reads it is <n> atom calls over dst, each a load into LDS at an address of its own, and M0 holds one. fix: write one fx.copy per atom, each with fx.rocdl.write_m0() of its own slice of one atom (dst[None, i]), or drop m0=` | a `dst` of several atoms (`lds_tile[0, None]` with a 32-bit atom): every load would take the address of the first | as it says |
| `RegionWarning`: `fx.rocdl.write_m0(): the value is used by no fx.copy(m0=), so the M0 write is dropped. fix: pass it as m0=, or remove the call` | the returned value reaches no `fx.copy(m0=)` | as it says |
| `fx.copy(m0=): the value is not one that fx.rocdl.write_m0() returned. fix: pass the value of write_m0(dst) as m0=, or drop m0=` | `m0=` given anything else: a value computed from it (`m0 + 4`), another `fx.Int32` | pass `m0` as `write_m0` returned it |

Report: one line per region where `n` or `k` is not 0,
`m0: <n> written by write_m0(), <k> copied again by the compiler`, and in the JSON
`regions[].m0 = {"written": n, "recopied": k}`. `k > 0`: find the `~` lines in front of the
loads in the lock and remove what stands between the write and its load, or move the write into the load's
block.


## Migrating an existing kernel

For a kernel that has fences, written waits, inline asm and helpers shared between the hot
loop and other paths. Work on a copy; compile, compare with the reference listing and
output, and time each step before the next.

1. **Reference and controls first**: the kernel as it is (output saved, listing of the hot
   loop), and one `ab.py` run with its fences or hints removed as the positive control.
2. **Make the helpers mode-aware instead of forking them**:
   `fx.region.current_mode()` (`"auto"` or `"manual"`; `"manual"` in a
   `compiler="check"` region too; `fx.region.current_compiler()` gives the level of the
   innermost region); a fence helper emits `sched_barrier(0)` only for
   `"auto"`, so the original path stays byte for byte what it was outside the region and
   on other targets. A helper in a shared module that a migration of one kernel must not
   change: subclass it in the copy, and let each overridden method call the original
   (`super()`) when `fx.region.current_mode() == "auto"`.
3. **Fences out, region in, order from the listing.** With the fences deleted the code
   comes out in *source* order, which is not what the fenced build emitted (and can be slower).
   Decode the reference listing into a step table (`tools/asm2region.py LISTING --steps --stages N`
   prints the schedule text to paste,
   `references/lifting.md`), one emitter, a dependency check; compare with `compare_listing.py` (`references/setup.md`; add `s_setprio` to `--only` where the
   kernel sets priorities) until only waits and nops differ.
   **Drop every `sched_barrier(0)` too**, also in a branch this build does not trace (another target, a
   `fx.const_expr` flag that is off): it is accepted in a manual region and does nothing there, so it only
   hides that a fence was left behind. Proof that it does nothing, on a copy of
   `examples/experimental/region_modes/00-starter.py` with `fx.rocdl.sched_barrier(0)` as the first line of the
   region body (`FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR=<dir>` on each build): the LLVM IR of the copy holds one
   `llvm.amdgcn.sched.barrier(i32 0)`, the plain build none, and `cmp` of the two `17_final_isa.s` prints nothing:
   the same final ISA.
4. **Work off the table of `references/levels.md`**: the kernel's own waits out, invariants and shared
   arithmetic hoisted by hand, constants placed, arithmetic-heavy stretches left between
   regions. Hoist the pointer, not only the index: with the index hoisted, the shift from
   element to byte offset stays in the fenced loop, for every pointer in every iteration.
5. **Inline asm to `fx.rocdl.mir`**, with an alias scope on every LDS access of the loop
   (`references/api.md`, "Patterns from production kernels").
6. **Lock, then the survival test** (`references/lock.md`): an edit outside the regions, one between two
   regions of the same loop, and a swap inside.

A region around a whole body that holds an arithmetic-heavy stretch (a softmax) can be slower
than regions around the memory and MMA stretches with that stretch left between them.
