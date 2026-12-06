# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""One named AMDGPU machine instruction as an op.

``rocdl.fly.mir`` and ``rocdl.fly.mir.se`` come from the local ``fly-machine-op``
LLVM patch and are selected with ``-amdgpu-fly-machine-op``, which the ROCm
backend sets for a kernel that uses them. ``mir`` is exported as
``fx.rocdl.mir``; ``mir`` and ``write_m0`` are in ``rocdl.__all__`` and so
stable (``docs/api_stability.md`` §2.1), ``kept_as_written`` is not.
``kept_as_written`` is what a region with ``compiler="check"`` enters around
its body.

In a region with ``compiler="none"`` the same function writes an instruction
on registers. Such a region becomes one ``rocdl.fly.mir.raw`` op, from the
local ``fly-mir-raw`` LLVM patch, when it ends; inside a kernel with other
code it is one ``rocdl.fly.mir.raw.region`` op, from the local
``fly-mir-raw-region`` patch.
"""

import threading
from contextlib import contextmanager

from ..meta import dsl_loc_tracing
from ..region import current_compiler, none_region

__all__ = ["mir", "kept_as_written"]

# What ``mir(keep=None)`` resolves to: set by kept_as_written() for the ops traced inside it.
_kept = threading.local()


@contextmanager
def kept_as_written(enabled=True):
    """Make every ``mir`` op traced in the block kept as written, unless it says ``keep=`` itself.

    This is the switch a ``compiler="check"`` region turns on: what is written
    in the region is what is emitted. Import it from this module
    (``from flydsl.expr.rocdl.mir import kept_as_written``); ``fx.rocdl.mir`` is
    the function.
    """
    previous = getattr(_kept, "enabled", False)
    _kept.enabled = bool(enabled)
    try:
        yield
    finally:
        _kept.enabled = previous


def _ods(name):
    from ..._mlir.dialects import rocdl as _rocdl

    op = getattr(_rocdl, name, None)
    if op is None:
        raise AttributeError(
            f"ROCDL op not found: {name} (needs the local fly-machine-op LLVM patch). "
            "fix: build FlyDSL with an LLVM that has the fly-machine-op patch (thirdparty/llvm-extensions)"
        )
    return op


def _operand(value, where):
    """Coerce an operand to ``ir.Value``: bool -> i1, int -> i32, float -> f32 constants."""
    from .. import arith as _arith_ext
    from ..typing import as_ir_value

    if isinstance(value, str):
        raise TypeError(
            f"mir: {where} is the string {value!r}: an operand is a value or a Python constant. A register name is "
            'an operand only in a none region: fx.region(name, mode="manual", compiler="none")'
        )
    if isinstance(value, (bool, int, float)):
        return _arith_ext.unwrap(value)
    return as_ir_value(value)


def _result_type(type_):
    """Return ``(ir type, DSL type or None)`` for one entry of ``type=``."""
    from ..._mlir import ir

    if isinstance(type_, ir.Type):
        return type_, None
    ir_type = getattr(type_, "ir_type", None)
    if not isinstance(ir_type, ir.Type):
        raise TypeError(f"mir: type must be a DSL type or an ir.Type, got {type_!r}")
    return ir_type, type_


# Register file letter of the register classes an unused result can be written to.
_REGISTER_FILES = {"SGPR_32": "s", "VGPR_32": "v", "AGPR_32": "a"}


def _first_register(place):
    """Return ``"s4"`` for an ``out=`` entry that tells its registers (``register_class``, ``start``), else ``None``."""
    letter = _REGISTER_FILES.get(getattr(getattr(place, "register_class", None), "name", None))
    start = getattr(place, "start", None)
    if letter is None or not isinstance(start, int):
        return None
    return f"{letter}{start}"


def _scope_array(scopes):
    """Return the ``ArrayAttr`` of one side of ``alias=``, or ``None`` for an empty one."""
    from ..._mlir import ir

    if scopes is None or isinstance(scopes, ir.ArrayAttr):
        return scopes
    scopes = list(scopes)
    return ir.ArrayAttr.get(scopes) if scopes else None


def _on_registers(region, opcode, operands, keywords) -> None:
    """Check an instruction written in the ``compiler="none"`` region ``region`` and add it to the region."""
    for keyword, value in keywords.items():
        if value is not None:
            raise TypeError(
                f'mir: {keyword}= is written for {opcode} in the compiler="none" region "{region.name}", where an '
                "instruction is its name and its operands and takes no keyword: a register it writes is an operand, "
                f"and it is emitted as written. Leave {keyword}= out"
            )
    for number, operand in enumerate(operands, 1):
        if isinstance(operand, bool) or not isinstance(operand, (str, int)):
            raise TypeError(
                f'mir: operand {number} of {opcode} is a {type(operand).__name__}: in the compiler="none" region '
                f'"{region.name}" an operand is a register or a label (str) or an immediate (int), not a value. '
                'fix: write a register name ("v100"), a label or an int here; a value goes into the region with '
                "r.bind and out of it with r.read"
            )
        if isinstance(operand, int) and not -(1 << 63) <= operand < (1 << 64):
            raise ValueError(
                f"mir: operand {number} of {opcode} does not fit 64 bits: {operand}. "
                "fix: write an immediate from -2**63 to 2**64 - 1"
            )
    region._instruction(opcode, operands)


@dsl_loc_tracing
def mir(opcode, *operands, type=None, out=None, side_effects=None, keep=None, scc=None, vcc=None, m0=None, alias=None):
    """Emit the machine instruction ``opcode``.

    LLVM selects the op to that instruction with virtual registers and its
    implicit operands, so it is scheduled, allocated and padded for hazards
    and waits like an instruction LLVM chose itself; no inline asm is
    involved. The name, the operand count and the operand types are checked
    against the instruction on the kernel's target when the kernel is
    compiled, and a mismatch is a compile error that names the instruction
    and the operand.

    Like any instruction it is then still rewritten where LLVM sees a gain:
    shrunk to a shorter encoding, commuted (``V_CMP_LT`` can come out as
    ``v_cmp_gt``), given a folded constant, merged with an identical
    instruction or with a neighbouring LDS access. ``keep=True`` stops all of
    that: the instruction is emitted as written or the compile fails.

    Where the instruction ends up among its neighbours is LLVM's choice unless
    the code is in ``manual`` mode: a named instruction is an ordinary
    scheduling unit, kept or not.

    Example::

        lt = fx.rocdl.mir("V_CMP_LT_I32_e64", a, b, type=fx.Boolean)
        r = fx.rocdl.mir("V_CNDMASK_B32_e64", x, y, lt, type=fx.Int32)
        lo, carry = fx.rocdl.mir("V_ADD_CO_U32_e64", a, b, type=(fx.Int32, fx.Boolean))
        v = fx.rocdl.mir("DS_READ_B32_gfx9", addr, 0, False, type=fx.Int32, side_effects=True)
        fx.rocdl.mir("DS_WRITE_B32_gfx9", addr, v, 0, False)
        s = fx.rocdl.mir("V_LSHLREV_B32_e64", 3, r, type=fx.Int32, keep=True)  # v_lshlrev_b32_e64 v, 3, v

    **SCC, VCC and M0.** The value that an instruction reads implicitly from
    one of them is passed by keyword, ``scc=``, ``vcc=`` or ``m0=``; an
    instruction that writes SCC or VCC implicitly gives it as one more result
    when ``type=`` has one more entry. Where the register can carry the value
    from the instruction that computes it to the one that reads it, it does,
    as in assembly, and nothing is emitted between them::

        lo, c = fx.rocdl.mir("S_ADD_U32", a, b, type=(fx.Int32, fx.Boolean))  # s_add_u32 lo, a, b
        hi = fx.rocdl.mir("S_ADDC_U32", ah, bh, scc=c, type=fx.Int32)         # s_addc_u32 hi, ah, bh

        lt = fx.rocdl.mir("S_CMP_LT_I32", a, b, type=fx.Boolean)              # s_cmp_lt_i32 a, b
        r = fx.rocdl.mir("S_CSELECT_B32", x, y, scc=lt, type=fx.Int32)        # s_cselect_b32 r, x, y

        m = fx.rocdl.mir("V_CMP_LT_I32_e32", u, v, type=fx.Boolean)           # v_cmp_lt_i32 vcc, u, v
        w = fx.rocdl.mir("V_CNDMASK_B32_e32", u, v, vcc=m, type=fx.Int32)     # v_cndmask_b32 w, u, v, vcc

    The value passed as one more operand instead, and a keyword for a
    register the instruction does not read, are compile errors that name the
    keyword.

    VCC as an explicit operand. A lane mask that an instruction wrote to VCC
    implicitly, passed as an explicit 64-bit scalar operand, is read from VCC
    where nothing writes VCC in between; ``out="vcc"`` writes a result to VCC
    (a compile error where a reader cannot read it there)::

        m = fx.rocdl.mir("V_CMP_GT_U32_e32", 32, t, type=fx.Boolean)                  # v_cmp_gt_u32 vcc, 32, t
        o = fx.rocdl.mir("S_OR_B64", m, s, type=fx.Int64, out="vcc")                  # s_or_b64 vcc, vcc, s
        a = fx.rocdl.mir("S_AND_B64", s, o, type=fx.Int64)                            # s_and_b64 a, s, vcc

    M0 has no instruction that writes it implicitly. The value an instruction
    reads from M0 is the result of the named instruction that is to write M0:
    that instruction then has M0 as its destination, where it is written. A
    load into LDS in steps, M0 written once and advanced in place::

        m0 = fx.rocdl.mir("S_MOV_B32", lds_address, type=fx.Int32)            # s_mov_b32 m0, s
        fx.rocdl.mir("BUFFER_LOAD_DWORDX4_LDS_OFFEN", voffset, rsrc, soffset, 0, 0, False, False, m0=m0)
        m0 = fx.rocdl.mir("S_ADD_U32", 1024, m0, type=fx.Int32)               # s_add_u32 m0, 1024, m0
        fx.rocdl.mir("BUFFER_LOAD_DWORDX4_LDS_OFFEN", voffset, rsrc, soffset, 0, 0, False, False, m0=m0)

    The same holds for VCC and the long compare, which has a destination
    operand: ``V_CMP_LT_I32_e64`` whose result is the VCC of
    ``V_CNDMASK_B32_e32`` writes VCC. The register carries the value only
    inside one block, only while nothing else writes it, and for a result
    written into M0 or VCC only if every use of the result can read it there.
    Otherwise the value is copied into the register in front of the reader
    (``s_mov_b32 m0, s`` and, right in front of a load into LDS, an
    ``s_nop``; for SCC a save and a restore), and with ``keep`` that is a
    compile error which names the instruction in the way. Give the
    instructions ``side_effects=True`` (``keep`` implies it) where the
    position of the write among the other instructions matters. VCC cannot be
    connected on a wave32 target.

    **A load into LDS and the waits.** A load into LDS written without
    ``alias=`` is waited for by every later LDS read: the compiler adds
    ``s_waitcnt vmcnt`` in front of the first one, whichever LDS variable it
    reads. ``alias=(scopes, noalias)`` narrows that: it gives the instruction
    the alias scopes that ``alias_scopes`` and ``noalias_scopes`` are on a
    load or on ``raw_ptr_buffer_load_lds`` (the scopes of the LDS it accesses
    and the scopes it does not touch), and a later read waits for the load
    only where its own scopes say it may alias the load::

        buf = [ir.Attribute.parse(f'#llvm.alias_scope<id = "k.buf{i}", domain = {domain}>') for i in range(2)]
        fx.rocdl.mir("BUFFER_LOAD_DWORDX4_LDS_OFFEN", voffset, rsrc, soffset, 0, 0, False, False, m0=m0,
                    alias=([buf[0]], [buf[1]]))  # a read tagged buf[1] does not wait for it

    The scopes are a promise that nothing checks, and the region report does
    not show a wait that is missing: where a read depends on the load, give
    the load and the read scopes that say they alias, or write
    ``fx.rocdl.wait(...)`` in front of the read. The load into LDS that has no
    scope is an ``fx.copy`` or rocdl load whose LDS address is made from an
    integer or written by ``write_m0``: a later read that has a scope of its
    own, as LLVM gives each LDS variable of a kernel that has two or more, is
    not waited for (in a manual region an address made from an integer is a
    ``RegionWarning``, one written by ``write_m0`` a line of the region
    report).

    **A result that is not used.** ``out=`` places a result for the code
    that reads it. Where nothing reads the result, the registers of ``out=``
    are the destination the instruction is emitted with, as an assembly line
    names a destination that is not read::

        acc, _ = fx.rocdl.mir("V_MAD_U64_U32_e64", a, b, c, type=(fx.Int64, fx.Int64),
                             out=(reg.rocdl.VGPR32[0:2], reg.rocdl.SGPR32[4:6]))  # v_mad_u64_u32 v[0:1], s[4:5], ..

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

    The operands are the instruction's: byte offset register, resource, scalar
    offset, then the immediates offset, cache policy and swizzle. To place the
    resource in chosen registers, build it as ``fx.Vector[fx.Int32, 4]`` (base
    low, base high, byte count, flags) and place that; the pointer itself has
    no placement.

    **A lane mask in chosen registers.** The result of a long compare is a
    ``Boolean``, which has no placement. Taken as the integer it is,
    ``fx.Int64`` on a 64-lane target, it can be placed and passed where an
    instruction reads a mask::

        m = fx.rocdl.mir("V_CMP_LT_I32_e64", x, 5, type=fx.Int64, out=reg.rocdl.SGPR32[4:6])
        r = fx.rocdl.mir("V_CNDMASK_B32_e64", a, b, m, type=fx.Int32)  # v_cndmask_b32_e64 r, a, b, s[4:5]

    **In a region with compiler="none".** The instruction is written on
    registers and emitted as written; nothing above applies. The operands
    are every explicit operand in the order of the instruction's description,
    definitions first: a ``str`` is a register (``"v5"``, ``"s[0:1]"``,
    ``"a3"``, ``"vcc"``, ``"exec"``, ``"m0"``) or, in a branch, a label of the
    region (``r.label``); an ``int`` is an immediate, as its 64-bit pattern.
    The source-modifier, clamp and output-modifier immediates may be left out
    all together and are then 0. No keyword is taken and nothing is
    returned::

        with fx.region("count", mode="manual", compiler="none") as r:
            fx.rocdl.mir("S_MOV_B32", "s5", 0)             # s_mov_b32 s5, 0
            r.label("loop")
            fx.rocdl.mir("S_ADD_U32", "s5", "s5", 1)       # s_add_u32 s5, s5, 1
            fx.rocdl.mir("S_CMP_LT_U32", "s5", "s4")       # s_cmp_lt_u32 s5, s4
            fx.rocdl.mir("S_CBRANCH_SCC1", "loop")         # s_cbranch_scc1 loop
            fx.rocdl.mir("S_ENDPGM", 0)

    Anywhere else a register name as an operand is an error.

    Args:
        opcode: Name of the code generation instruction in the LLVM pin, form
            included (``"V_BFM_B32_e64"``, ``"V_MAX_U32_dpp"``,
            ``"DS_READ_B32_gfx9"``). A name the pin or the target does not
            have is a compile error.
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
        out: Register of the result, for fully assigned code: a callable that
            takes the result and returns the placed value, such as
            ``reg.rocdl.VGPR32[20]`` of
            ``flydsl.experimental.register_allocation``; a pair for two
            results, where ``None`` leaves one unplaced. An entry that has
            the attributes ``register_class`` and ``start``, as
            ``register_class[a:b]`` has, is also where a result that nothing
            reads is written. ``"vcc"`` writes a 64-bit scalar result to VCC.
        side_effects: ``True`` keeps the instruction in order with memory
            accesses and stops identical ones from being merged or an unused
            one from being removed before instruction selection; required for
            an instruction that loads, stores or has side effects. Defaults to
            ``True`` for an instruction without a result or with ``keep``,
            else ``False``. It does not hold an instruction whose result
            nothing reads: after selection that is deleted with what only it
            read, and the region report has a ``removed:`` line; with
            ``keep=True`` it is a compile error instead.
        keep: ``True`` keeps the instruction as written from selection to
            emission: the encoding named, the operand order given, a constant
            as the immediate it is here, no merge with another instruction. A
            compile error tells where that is not possible: a constant the
            encoding cannot hold in that operand (a 32-bit literal in an
            ``_e64`` form on gfx942, a constant where the encoding takes a
            register), a scalar register where it takes a vector register or
            more scalar sources than it reads, and an instruction no result
            of which is used. ``None`` takes the setting of the enclosing
            :func:`kept_as_written` block, ``False`` outside one. ``False``
            inside a ``compiler="check"`` region is an error.
        scc: Value of SCC for an instruction that reads it implicitly: a
            ``Boolean``, one bit for the wave.
        vcc: Value of VCC for an instruction that reads it implicitly: a
            ``Boolean``, one bit per lane.
        m0: Value of M0 for an instruction that reads it implicitly: an
            ``Int32``.
        alias: Alias scopes of an instruction that reads or writes LDS: a
            pair ``(scopes, noalias)``, each a list of ``#llvm.alias_scope``
            attributes or ``None``. A load into LDS needs ``scopes``.

    Returns:
        ``None``, the result, or the pair of results. A result is a DSL value
        of its ``type``, or an ``ir.Value`` where ``type`` was an ``ir.Type``.
    """
    if not isinstance(opcode, str) or not opcode.isidentifier():
        error = ValueError if isinstance(opcode, str) else TypeError
        raise error(f"mir: opcode must be an instruction name such as 'V_BFM_B32_e64', got {opcode!r}")

    region = none_region()
    if region is not None:
        keywords = dict(type=type, out=out, side_effects=side_effects, keep=keep, scc=scc, vcc=vcc, m0=m0, alias=alias)
        return _on_registers(region, opcode, operands, keywords)

    types = [] if type is None else list(type) if isinstance(type, (tuple, list)) else [type]
    if len(types) > 2:
        raise ValueError(
            f"mir: an instruction has at most two results, got {len(types)} types. "
            "fix: write type= with the results the instruction has, at most two"
        )
    outs = [None] * len(types) if out is None else list(out) if isinstance(out, (tuple, list)) else [out]
    if len(outs) != len(types):
        raise ValueError(
            f"mir: out names {len(outs)} register(s) for {len(types)} result(s). "
            "fix: write one entry of out= for each type in type=, None for a result that needs no register"
        )
    if keep is None:
        keep = getattr(_kept, "enabled", False)
    elif not keep and current_compiler() == "check":
        raise ValueError(
            f'mir: {opcode} is written keep=False inside a compiler="check" region, which keeps every instruction as '
            "written: leave keep= out"
        )
    if side_effects is None:
        side_effects = keep or not types
    if not types and not side_effects:
        raise ValueError(
            "mir: an instruction without a result has side effects. "
            "fix: leave side_effects=False out, or write type= for the result"
        )
    # Without side effects two identical ops are one before LLVM ever selects them.
    if keep and not side_effects:
        raise ValueError("mir: keep=True needs side_effects=True")

    resolved = [_result_type(t) for t in types]
    result_types = [ir_type for ir_type, _ in resolved]
    values = [_operand(v, f"operand {i} of {opcode}") for i, v in enumerate(operands, 1)]
    # What the op says beyond its operands travels as property strings behind the opcode.
    props = []
    for register, value in (("scc", scc), ("vcc", vcc), ("m0", m0)):
        if value is not None:
            values.append(_operand(value, f"{register}= of {opcode}"))
            props.append(register)
    for number, place in enumerate(outs, 1):
        if isinstance(place, str) and place != "vcc":
            raise ValueError(f'mir: out= takes a register placement, None or "vcc", got {place!r}')
        register = place if isinstance(place, str) else _first_register(place)
        if register is not None:
            props.append(f"def{number}={register}")
    attrs = {}
    if props:
        from ..._mlir import ir

        attrs["props"] = ir.ArrayAttr.get([ir.StringAttr.get(p) for p in props])
    if alias is not None:
        if not isinstance(alias, (tuple, list)) or len(alias) != 2:
            raise ValueError("mir: alias= takes a pair (scopes, noalias) of alias-scope attribute lists")
        if not side_effects:
            raise ValueError(
                "mir: alias= is for an instruction that reads or writes LDS, which has side effects. "
                "fix: write side_effects=True with alias=, or leave alias= out"
            )
        attrs["alias_scopes"], attrs["noalias_scopes"] = (_scope_array(scopes) for scopes in alias)
    if side_effects:
        emitted = _ods("fly_mir_se")(result_types, opcode, values, keep=keep or None, **attrs)
    else:
        emitted = _ods("fly_mir")(result_types, opcode, values, **attrs)
    if not types:
        return None

    results = [emitted] if len(types) == 1 else list(emitted)
    for i, ((_, dsl_type), place) in enumerate(zip(resolved, outs)):
        # The placement is the existing strict pin; the placed value replaces the result.
        # "vcc" is no placement: LLVM makes VCC the destination (the def<k>=vcc property).
        if place is not None and not isinstance(place, str):
            results[i] = place(results[i])
        if dsl_type is not None and not isinstance(results[i], dsl_type):
            results[i] = dsl_type(results[i])
    return results[0] if len(types) == 1 else tuple(results)
