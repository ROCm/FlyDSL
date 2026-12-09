# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""One named AMDGPU machine instruction as an op, for manual code.

``rocdl.fly.mir`` and ``rocdl.fly.mir.se`` come from the LLVM extension
``thirdparty/llvm-extensions/fly-machine-op.patch`` and are selected under its
switch ``-amdgpu-fly-machine-op``, which the ROCm backend sets only for a
kernel that holds one. ``mir`` is reached as ``fx.rocdl.mir``; it is not in
``rocdl.__all__``: experimental, not covered by ``docs/api_stability.md``.
"""

from ..meta import dsl_loc_tracing
from ..region import manual_code


def _ods(name):
    from ..._mlir.dialects import rocdl as _rocdl

    op = getattr(_rocdl, name, None)
    if op is None:
        raise AttributeError(
            f"ROCDL op not found: {name} (needs the fly-machine-op LLVM extension). "
            "fix: build FlyDSL with an LLVM that has thirdparty/llvm-extensions/fly-machine-op.patch"
        )
    return op


def _result_type(type_):
    """Return ``(ir type, DSL type or None)`` for one entry of ``type=``."""
    from ..._mlir import ir

    if isinstance(type_, ir.Type):
        return type_, None
    return type_.ir_type, type_


@dsl_loc_tracing
def mir(opcode, *operands, type=None, side_effects=None, keep=False, scc=None, vcc=None, alias=None):
    """Emit the machine instruction ``opcode``; only in manual code.

    **SCC and VCC.** The value that an instruction reads implicitly from one
    of them is passed by keyword, ``scc=`` or ``vcc=``; an instruction that
    writes SCC or VCC implicitly gives it as one more result when ``type=``
    has one more entry. Where the register can carry the value from the
    instruction that computes it to the one that reads it, it does, as in
    assembly, and nothing is emitted between them::

        lo, c = fx.rocdl.mir("S_ADD_U32", a, b, type=(fx.Int32, fx.Boolean))  # s_add_u32 lo, a, b
        hi = fx.rocdl.mir("S_ADDC_U32", ah, bh, scc=c, type=fx.Int32)         # s_addc_u32 hi, ah, bh

        m = fx.rocdl.mir("V_CMP_LT_I32_e32", u, v, type=fx.Boolean)           # v_cmp_lt_i32 vcc, u, v
        w = fx.rocdl.mir("V_CNDMASK_B32_e32", u, v, vcc=m, type=fx.Int32)     # v_cndmask_b32 w, u, v, vcc

    The value passed as one more operand instead, and a keyword for a
    register the instruction does not read, are compile errors that name the
    keyword. The register carries the value only inside one block and only
    while nothing else writes it; otherwise the value is copied into it in
    front of the reader (for SCC a save and a restore), and with ``keep``
    that is a compile error which names the instruction in the way. VCC
    cannot be connected on a wave32 target. M0 is written with
    ``fx.rocdl.write_m0`` for ``fx.copy(..., m0=)``.

    **A 128-bit operand.** A buffer resource is passed as the pointer it is,
    ``fx.rocdl.get_buffer_rsrc`` of a buffer tensor or buffer pointer, where
    the instruction takes the four scalar registers of a resource. A load of
    128 bits has a vector result, and ``fx.memref_store_vec`` puts it into a
    fragment (register memory), from where ``fx.gemm`` and ``fx.copy`` use
    it::

        rsrc = fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(pointer, num_bytes))
        data = fx.rocdl.mir("BUFFER_LOAD_DWORDX4_OFFEN", voffset, rsrc, soffset, 0, 0, False,
                           type=fx.Vector[fx.Float16, 8], side_effects=True)
        fx.memref_store_vec(data, fragment[None, i])  # one atom of the fragment, 128 bits

    Args:
        opcode: Name of the code generation instruction in LLVM, form
            included (``"V_BFM_B32_e64"``, ``"V_MAX_U32_dpp"``,
            ``"DS_READ_B32_gfx9"``). A name LLVM or the target does not have
            is a compile error.
        *operands: The explicit use operands in the instruction's operand
            order. A value is a register operand. A Python ``bool``, ``int``
            or ``float`` is an ``i1``, ``i32`` or ``f32`` constant: an
            immediate field (an offset, an SDWA select, a DPP control, a cache
            policy) takes only a constant, and a constant in a register
            operand is materialized and folded by LLVM (with ``keep`` it is
            the immediate of the instruction as it stands). The source-modifier,
            clamp and output-modifier immediates may be left out all together
            and are then 0. A lane mask (a compare result, a carry) is a
            ``Boolean``. A buffer resource operand takes the resource
            pointer.
        type: Type of the result: a DSL type or an ``ir.Type``; a pair for an
            instruction with two results; ``None`` for an instruction without
            one. The results are the registers the instruction defines, then,
            if one more type is given, the SCC or VCC it writes implicitly, a
            ``Boolean``. At most two results.
        side_effects: ``True`` keeps the instruction in order with memory
            accesses and stops identical ones from being merged or an unused
            one from being removed before instruction selection; required for
            an instruction that loads, stores or has side effects. ``True``
            also for an instruction without a result, with ``keep`` or with
            ``alias``. It does not hold an instruction whose result
            nothing reads: after selection that is deleted with what only it
            read; with ``keep=True`` it is a compile error instead.
        keep: ``True`` keeps the instruction as written from selection to
            emission: the encoding named, the operand order given, a constant
            as the immediate it is here, no merge with another instruction. A
            compile error tells where that is not possible: a constant the
            encoding cannot hold in that operand (a 32-bit literal in an
            ``_e64`` form on gfx942, a constant where the encoding takes a
            register), a scalar register where it takes a vector register or
            more scalar sources than it reads, and an instruction no result
            of which is used.
        scc: Value of SCC for an instruction that reads it implicitly: a
            ``Boolean``, one bit for the wave.
        vcc: Value of VCC for an instruction that reads it implicitly: a
            ``Boolean``, one bit per lane.
        alias: Alias scopes of an instruction that reads or writes LDS: a
            pair ``(scopes, noalias)``, each a list of ``#llvm.alias_scope``
            attributes or ``None``.

    Returns:
        ``None``, the result, or the pair of results. A result is a DSL value
        of its ``type``, or an ``ir.Value`` where ``type`` was an ``ir.Type``.
    """
    from ..._mlir import ir
    from ..typing import as_ir_value

    manual_code(f"fx.rocdl.mir({opcode!r})", 'write it inside a with fx.region(name, mode="manual") block')

    types = [] if type is None else list(type) if isinstance(type, (tuple, list)) else [type]
    # Without side effects two identical ops are one before LLVM ever selects them, and an op without a
    # result, or one that touches LDS, would be dropped or moved.
    side_effects = bool(side_effects) or keep or not types or alias is not None

    resolved = [_result_type(t) for t in types]
    result_types = [ir_type for ir_type, _ in resolved]
    values = [as_ir_value(v) for v in operands]
    # What the op says beyond its operands travels as property strings behind the opcode.
    props = []
    for register, value in (("scc", scc), ("vcc", vcc)):
        if value is not None:
            values.append(as_ir_value(value))
            props.append(register)
    attrs = {}
    if props:
        attrs["props"] = ir.ArrayAttr.get([ir.StringAttr.get(p) for p in props])
    if alias is not None:
        attrs["alias_scopes"], attrs["noalias_scopes"] = (ir.ArrayAttr.get(list(s)) if s else None for s in alias)
    if side_effects:
        emitted = _ods("fly_mir_se")(result_types, opcode, values, keep=keep or None, **attrs)
    else:
        emitted = _ods("fly_mir")(result_types, opcode, values, **attrs)
    if not types:
        return None

    results = [emitted] if len(types) == 1 else list(emitted)
    for i, (_, dsl_type) in enumerate(resolved):
        if dsl_type is not None and not isinstance(results[i], dsl_type):
            results[i] = dsl_type(results[i])
    return results[0] if len(types) == 1 else tuple(results)
