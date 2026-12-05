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
9. **No scheduling hint in manual-mode code** (refused while tracing; `sched_barrier(0)`
   is allowed). A helper shared with `auto` code that emits hints: call it inside
   `with fx.region.drop_hints_in_manual():` (also `from flydsl.expr.region import drop_hints_in_manual`; hints dropped in manual code, emitted
   in auto code); keep the block around that call only, so a stray hint elsewhere in the
   region is still refused. The API on one page: `references/api.md`.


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
   Decode the reference listing into a step table (`tools/asm2region.py LISTING --steps`,
   `references/lifting.md`), one emitter, a dependency check; compare with `compare_listing.py` (`references/setup.md`; add `s_setprio` to `--only` where the
   kernel sets priorities) until only waits and nops differ.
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
