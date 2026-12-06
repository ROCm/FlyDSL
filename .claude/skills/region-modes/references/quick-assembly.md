# Quick path: keep an assembly sequence in a FlyDSL kernel

Four steps. The long text and every option: `lifting.md`, "The four steps".

1. **Write the listing of the stretch**: `hotloop.py CODE_OBJECT --slice A:B --out frag.lst`; the instruction
   names of your LLVM once per arch with `write_oplist.py`.
2. **Lift it**: `tools/asm2region.py frag.lst --arch ... --oplist ... --out DIR --name NAME --test-kernel` writes
   a `compiler="check"` region with one `fx.rocdl.mir` call per instruction, every register and the waits and
   nops as listed. The level and `hazards=` are chosen here, not afterwards.
3. **Compile the test kernel and compare** with `compare_listing.py --expected ... --got ... --fragment`: the same
   instructions in the same order, or the first difference.
4. **Bind what the listing does not carry**: which kernel value is in which live-in register, the loop control
   around the lifted body, and every alias scope (an unchecked promise). `lifting.md`, "What you still write by
   hand"; limits: `docs/experimental/region_modes_limits.md`.

A whole kernel on registers instead of a stretch: `none-level.md`.
