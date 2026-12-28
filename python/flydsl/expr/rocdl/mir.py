# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Select named AMDGPU instructions inside an ordinary kernel.

Use lower-case LLVM codegen names. An exact name wins, otherwise the
short form requests e32. LLVM checks the actual chip during compilation.

    mask = mir.v_cmp_lt_i32(x, y)
    z = mir.v_cndmask_b32(x, y, vcc=mask)
    result = mir.v_add_u32_e64(z, y, keep=True)

Pass explicit uses in machine operand order. VOP results default to the
TableGen representation (signless integers use Int32 etc.). Supply
``type=`` for other data results or to override the default. A pair of
types can request an extra implicit SCC/VCC result. Pass status inputs
via ``scc=`` or ``vcc=``. Use ``keep=True`` to require the specified encoding.
"""

import re as _re
from functools import lru_cache as _cache
from functools import partial as _partial

from ..._mlir import ir as _ir
from ..._mlir.dialects import rocdl as _rocdl
from ..meta import dsl_loc_tracing as _dsl_loc_tracing
from ..numeric import Boolean as _Boolean
from ..numeric import Numeric as _Numeric
from ..typing import Vector as _Vector
from ..typing import as_ir_value as _as_ir_value


@_cache(maxsize=None)
def __getattr__(name):
    if name.startswith("_"):
        raise AttributeError(name)
    if not hasattr(_rocdl, "fly_mir"):
        raise RuntimeError("mir requires LLVM built with thirdparty/llvm-extensions/fly-machine-op.patch")
    from ..._mlir._mlir_libs import _mlirDialectsFlyROCDL

    # Cache only context-independent metadata. Every trace owns its IR types.
    return _partial(_emit, _mlirDialectsFlyROCDL.lookup_mir(name))


def _infer(opcode, vt, second_mask):
    if vt == "void":
        return []
    match = _re.fullmatch(r"(?:v(\d+))?((?:i|bf|f)\d+)", vt)
    if not match:
        raise TypeError(f"{opcode} requires an explicit type=")
    lanes, scalar = match.groups()
    element = _Numeric.from_ir_type(_ir.Type.parse(scalar))
    result = _Vector[element, int(lanes)] if lanes else element
    return [result, _Boolean] if second_mask else [result]


@_dsl_loc_tracing
def _emit(info, *operands, type=None, side_effects=False, keep=False, scc=None, vcc=None, alias=None):
    opcode, vt, second_mask, effects = info
    if type is None:
        types = _infer(opcode, vt, second_mask)
    else:
        types = list(type) if isinstance(type, (list, tuple)) else [type]
    if len(types) > 2:
        raise ValueError("fx.rocdl.mir supports at most two results")
    effectful = effects or side_effects or keep or not types or alias is not None
    builder = _rocdl.fly_mir_se if effectful else _rocdl.fly_mir

    result_types = [t if isinstance(t, _ir.Type) else t.ir_type for t in types]
    values = [_as_ir_value(v) for v in operands]
    props = []
    for register, value in (("scc", scc), ("vcc", vcc)):
        if value is not None:
            props.append(_ir.StringAttr.get(register))
            values.append(_as_ir_value(value))

    attrs = {}
    if props:
        attrs["props"] = _ir.ArrayAttr.get(props)
    if keep:
        attrs["keep"] = True
    if alias is not None:
        scopes, noalias = alias
        if scopes:
            attrs["alias_scopes"] = _ir.ArrayAttr.get(list(scopes))
        if noalias:
            attrs["noalias_scopes"] = _ir.ArrayAttr.get(list(noalias))

    emitted = builder(result_types, opcode, values, **attrs)
    if not types:
        return None
    results = [emitted] if len(types) == 1 else list(emitted)
    for i, t in enumerate(types):
        if not isinstance(t, _ir.Type) and not isinstance(results[i], t):
            results[i] = t(results[i])
    return results[0] if len(types) == 1 else tuple(results)
