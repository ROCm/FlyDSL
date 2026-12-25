# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Write individual AMDGPU operations by mnemonic with ``cdna3`` (gfx942) or ``cdna4`` (gfx950).

Architecture-specific spellings stay in LLVM metadata. For example, use ``cdna3.V_FMA_F16_e64``
or ``cdna4.V_FMA_F16_e64`` for packed register words and ``V_FMA_F16`` for scalar halves.
The explicit binding is named by ``form.api_name``. The native opcode is available as ``form.mir``.

Start without a region. Wrap the same code in ``ScheduleRegion()`` for grouping and then
``ScheduleRegion(force=True)`` for ordering and machine selection. To select just one
instruction under any schedule, pass ``force=True`` to it. The default ``force=False``
inherits a forced region. Only a region requests ordering. For example::

    x = cdna3.V_MUL_F32(src0=a, src1=b, force=True)
    y = cdna3.V_ADD_F32(x, c)

Direct inputs use AMDGPU TableGen names in both modes. The Python argument order is
independent of the native machine operand order. Use ``src2`` for the MFMA accumulator.
Read ``cdna3.pyi`` and ``cdna4.pyi`` for the signatures and logical types.
The architecture modules declare each callable by name. CDNA4 imports matching CDNA3
implementations and declares its own variants where the types or hardware differ. The
read-only ``INSTRUCTIONS`` and ``CATALOG`` mappings index these declarations outside a kernel::

    import inspect
    from flydsl.expr.rocdl.experimental.inst import Literal, cdna3, cdna4

    for name, op in cdna3.INSTRUCTIONS.items():
        print(name, op.signature(force=False), op.signature(force=True))
        assert inspect.signature(op) == op.signature(force=True)
    entry = cdna3.CATALOG["V_FMAC_F32"]
    assert entry.status == "bound"
    print(entry.forms[0].mir, entry.forms[0].constraints)
    print(cdna3.V_ADD_F32_e64.form.inputs)

Filter an architecture's instructions by mnemonic or inspect one directly::

    print([name for name in cdna4.INSTRUCTIONS if name.startswith("V_SMFMAC")])
    help(cdna4.V_SUB_F32_e64)

In a kernel, pass DSL values or register tensors and optionally store the result with ``out=``::

    acc = cdna3.V_MFMA_F32_32X32X8_BF16(a, b, acc)
    cdna3.V_MFMA_F32_32X32X8_BF16(frag_a, frag_b, frag_acc, out=frag_acc)  # fx.Tensor fragments, result stored
    v = cdna3.BUFFER_LOAD_DWORDX4(srsrc=buf, vaddr=i * 16, soffset=base, dtype=fx.BFloat16x8, aux="nt")
    cdna3.BUFFER_LOAD_DWORDX4(buf, i * 16, out=frag)
    x = frag.ref(1)
    cdna3.V_FMA_F32(x, scale, bias, out=x)  # update element 1 of an FP32 fragment in place

One-element register views supply scalar operands, including offsets. Larger fragments supply vectors.
In all modes, tensors passed as data operands or ``out`` must use ``fx.AddressSpace.Register``.
In both modes, memory tensors in the requested address space supply their iterator. For
``srsrc``, use ``fx.rocdl.make_buffer_tensor``. The byte displacement of a view is added
to ``vaddr``. A forced OFFEN call can also specify a 12-bit immediate ``offset=``.
Address operands also accept pointers or integer register tensors holding the address bits.
LDS addresses use 32 bits, global and constant addresses 64 bits and buffer resources 128 bits.
Multi-result operations return a tuple or write a tuple of register tensors supplied as ``out=``.
Instructions with a result read their inputs before writing ``out`` and return ``None`` when it is supplied.
When a register tensor loses unsigned type information on readback, cast before widening,
for example ``fx.Int64(fx.Uint32(frag[0]))``.
An instruction whose return type follows a tensor operand keeps the whole vector when ``out`` is omitted,
so ``cdna3.V_READFIRSTLANE_B32(x)[0]`` still selects the scalar.

Use the instruction's architecture for source modifiers, e.g. ``cdna3.mod`` or ``cdna4.mod``.
Wrap a floating source once with ``cdna3.mod.ABS(x)``, ``cdna3.mod.NEG(x)`` or
``cdna3.mod.NEG_ABS(x)`` for ``-abs(x)``. Wrappers do not compose. Each argument
lists the supported classes in ``modifiers`` and the native subset in ``native_modifiers``.
Normal calls apply arithmetic to the typed value. Forced selection uses native modifiers
when possible. For example, ``cdna3.V_ADD_F32(cdna3.mod.ABS(x), y, force=True)`` selects e64.
``cdna3.V_ADD_F32_e32(cdna3.mod.ABS(x), y, force=True)`` warns and computes ABS before the e32 add.

Use ``Literal(value)`` from this module on either architecture to request a trailing literal word.
Both modes check literal positions and values. Normal selection uses the ordinary value.
``cdna3.V_ADD_F32(Literal(1.0), x, force=True)`` uses e32 and a literal word. Inspect
``op.literal_sources`` for eligible logical source names.

Operands and required immediates accept positional or named arguments. Optional immediates take
keywords. On ``V_FMA_F32`` and ``V_FMA_F32_e64``, specifying ``clamp`` requires forced selection,
even when the supplied value is zero.
Semantic aliases such as ``V_ADD_F32`` use ordinary arithmetic by default.
``ScheduleRegion(force=True)`` selects a machine binding for every declared instruction.
Only instruction calls request scheduling. Other operations, including arithmetic used as an
argument, ``fx.copy`` and ``fx.gemm``, follow their usual lowering inside the region::

    with cdna3.ScheduleRegion(force=True):
        offset = fx.Int32(fx.thread_idx.x) * 4
        x = cdna3.BUFFER_LOAD_DWORD(src, offset, dtype=fx.Float32)
        y = cdna3.V_FMA_F32(x + 1.0, scale, bias, clamp=1)
        z = cdna3.V_ADD_F32_e64(cdna3.mod.ABS(x), y)
        cdna3.BUFFER_STORE_DWORD(z, dst, offset)

Use the Fly region extensions with ``inst-isa`` for CDNA bindings and explicit literal words.
The compiler option
``{"llvm_options": {"amdgpu-disable-sched-mir": True}}`` disables only MIR markers.
GPU kernels use Fly region boundaries unless ``set_block_order`` requests an explicit layout.
Ordering applies within each marked machine scheduling region. The current backend can also
restrict scheduling of ordinary operations in a mixed region. LLVM can add moves, waits and nops.
Native LDS DMA selects the address mode. ASYNCMARK and WAIT_ASYNCMARK bind to MIR markers without hardware encodings.
Use ``trace=True`` to record the requests in :class:`ScheduleRegion`.
"""

from . import cdna3 as cdna3
from . import cdna4 as cdna4
from ._operands import Literal as Literal
from ._sched import ScheduleRegion as ScheduleRegion

for _arch, _mod in (("gfx942", cdna3), ("gfx950", cdna4)):
    for _inst in _mod.INSTRUCTIONS.values():
        _arches = _inst.arches or ()
        if _arch not in _arches:
            _inst.arches = (*_arches, _arch)
del _arch, _mod, _inst, _arches

__all__ = [
    "cdna3",
    "cdna4",
    "ScheduleRegion",
    "Literal",
]
