# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Experimental explicit AMDGPU instruction selection."""

from ..._mlir import ir
from ..._mlir.dialects import rocdl
from ..meta import dsl_loc_tracing
from ..typing import as_ir_value


@dsl_loc_tracing
def mir(opcode, *operands, type=None, side_effects=False, keep=False, scc=None, vcc=None, alias=None):
    """Select an AMDGPU instruction by its LLVM codegen name in an ordinary kernel.

    Pass explicit uses in machine operand order. ``type`` is a DSL or IR type,
    a pair of types, or None for instructions without results. An implicit
    SCC or VCC definition can be taken as an extra Boolean result. Pass it
    to the next instruction via ``scc=`` or ``vcc=`` on either wave size::

        mask = fx.rocdl.mir("V_CMP_LT_I32_e32", x, y, type=fx.Boolean)
        z = fx.rocdl.mir("V_CNDMASK_B32_e32", x, y, vcc=mask, type=fx.Int32)

    Set ``side_effects=True`` for memory accesses and other side effects.
    LDS operations accept ``alias=(scopes, noalias_scopes)``. With ``keep=True``
    require the requested encoding and operand order through emission.
    LLVM schedules the instructions and allocates registers in both modes.
    """
    types = [] if type is None else list(type) if isinstance(type, (list, tuple)) else [type]
    if len(types) > 2:
        raise ValueError("fx.rocdl.mir supports at most two results")
    effectful = side_effects or keep or not types or alias is not None
    builder = getattr(rocdl, "fly_mir_se" if effectful else "fly_mir", None)
    if builder is None:
        raise RuntimeError("fx.rocdl.mir requires LLVM built with thirdparty/llvm-extensions/fly-machine-op.patch")

    result_types = [t if isinstance(t, ir.Type) else t.ir_type for t in types]
    values = [as_ir_value(v) for v in operands]
    props = []
    for register, value in (("scc", scc), ("vcc", vcc)):
        if value is not None:
            props.append(ir.StringAttr.get(register))
            values.append(as_ir_value(value))

    attrs = {}
    if props:
        attrs["props"] = ir.ArrayAttr.get(props)
    if keep:
        attrs["keep"] = True
    if alias is not None:
        scopes, noalias = alias
        if scopes:
            attrs["alias_scopes"] = ir.ArrayAttr.get(list(scopes))
        if noalias:
            attrs["noalias_scopes"] = ir.ArrayAttr.get(list(noalias))

    emitted = builder(result_types, opcode, values, **attrs)
    if not types:
        return None
    results = [emitted] if len(types) == 1 else list(emitted)
    for i, t in enumerate(types):
        if not isinstance(t, ir.Type) and not isinstance(results[i], t):
            results[i] = t(results[i])
    return results[0] if len(types) == 1 else tuple(results)
