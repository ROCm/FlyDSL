# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Register-placement hints that are not in upstream LLVM.

``rocdl.sched.bank`` / ``rocdl.sched.vgpr`` / ``rocdl.sched.sgpr`` /
``rocdl.sched.agpr`` come from the local ``schedule-bank-and-gpr`` patch.
Any path under this module is unstable (``docs/api_stability.md`` §2).
"""

from math import prod

from ..meta import dsl_loc_tracing

# What a strict pin can take, per target: the number of registers of each file, 0 for a file the target does not
# have. Only targets and files whose limit was measured by compiling a pin on each side of it are listed: a
# pin past the limit is dropped without a word, and on a target without accumulation registers a pin in them
# aborts the compile. A target or a file that is not listed is not checked.
_STRICT_PIN_FILES = {
    "gfx908": {"a": 256},
    "gfx90a": {"v": 256, "a": 256},
    "gfx942": {"v": 256, "s": 100, "a": 256},
    "gfx950": {"v": 256, "s": 100, "a": 256},
    "gfx1030": {"v": 256, "a": 0},
    "gfx1100": {"v": 256, "s": 105, "a": 0},
    "gfx1151": {"v": 256, "s": 105, "a": 0},
    "gfx1200": {"v": 256, "s": 105, "a": 0},
    "gfx1201": {"v": 256, "s": 105, "a": 0},
    "gfx1250": {"v": 1024, "s": 105, "a": 0},
}
_FILE_NAMES = {"v": "VGPR", "s": "SGPR", "a": "AGPR"}


def _target_arch() -> str:
    """The arch the active compile builds for; ``""`` outside a compile or when it cannot be told.

    A pin written outside a kernel compile (IR built by hand, a tool) has no target to be held to, and the
    machine's own arch must never decide for a build that is made for another one.
    """
    from ...compiler.kernel_function import CompilationContext

    if CompilationContext.get_current() is None:
        return ""
    try:
        from ...compiler.backends import get_backend

        return get_backend().target.arch.split(":", 1)[0].split("-", 1)[0]
    except Exception:
        return ""


def check_register_pin(letter: str, start, count: int, what: str, arch=None) -> None:
    """Refuse a pin in a register file the target lacks, or past the end of the file.

    ``letter`` is ``"v"``, ``"s"`` or ``"a"``; ``start`` the first register, or None for a pin that leaves
    the number to the allocator; ``count`` the registers the value takes; ``what`` names the pin in the
    message. A target that cannot be told, and a target or file that is not in ``_STRICT_PIN_FILES``, is
    not checked.
    """
    arch = _target_arch() if arch is None else arch
    if not arch:
        return
    limit = _STRICT_PIN_FILES.get(arch, {}).get(letter)
    if limit is None:
        return
    if limit == 0:
        raise ValueError(
            f"{what}: target {arch} has no accumulation registers. "
            "fix: pin the value in a VGPR, or compile for a target that has them (gfx90a, gfx942, gfx950)"
        )
    if start is None:
        return
    count = max(count, 1)
    if start + count > limit:
        raise ValueError(
            f"{what}: registers {letter}{start} to {letter}{start + count - 1} are past {letter}{limit - 1}, "
            f"the last {_FILE_NAMES[letter]} a pin can take on target {arch}. "
            f"fix: pin at {letter}{max(limit - count, 0)} or below"
        )


def _dwords(value_ir) -> int:
    """Number of 32-bit registers the IR value takes."""
    from ..._mlir import ir as _ir

    ty = value_ir.type
    if isinstance(ty, _ir.VectorType):
        bits = ty.element_type.width * prod(ty.shape)
    else:
        bits = getattr(ty, "width", 32)
    return -(-bits // 32)


__all__ = [
    "sched_bank",
    "sched_vgpr",
    "sched_sgpr",
    "sched_agpr",
]


def _ods(name):
    from ..._mlir.dialects import rocdl as _rocdl

    op = getattr(_rocdl, name, None)
    if op is None:
        raise AttributeError(f"ROCDL op not found: {name} (needs the local schedule-bank-and-gpr LLVM patch)")
    return op


def _check_regnum(regnum):
    if regnum is not None and regnum < 0:
        raise ValueError(f"regnum must be a non-negative register number or None, got {regnum}")
    return regnum


def _to_ir(v):
    """Coerce DSL Numeric to ir.Value if needed."""
    from ..._mlir import ir as _ir
    from .. import arith as _arith_ext

    if isinstance(v, int):
        return _arith_ext.unwrap(_arith_ext.constant(v, type=_ir.IntegerType.get_signless(32)))
    if isinstance(v, float):
        return _arith_ext.unwrap(_arith_ext.constant(v, type=_ir.F32Type.get()))
    if not isinstance(v, _ir.Value) and hasattr(v, "ir_value"):
        return v.ir_value()
    return v


@dsl_loc_tracing
def sched_bank(value, bank, soft=False, **kw):
    """VGPR bank scheduling hint (gfx1250).

    Returns *value* unchanged (identity at IR level).  Guides the register
    allocator to place *value* in the requested 256-register bank (0-3).
    Default is strict; pass ``soft=True`` for an advisory hint.
    """
    val_ir = _to_ir(value)
    return _ods("sched_bank")(res=val_ir.type, value=val_ir, bank=bank, soft=soft or None, **kw)


@dsl_loc_tracing
def sched_vgpr(value, regnum=None, soft=False, **kw):
    """VGPR exact-register scheduling hint.

    Returns *value* unchanged (identity at IR level).  Guides the register
    allocator to place *value* in the specified VGPR number (0-1023).
    For wide values (64/128/256-bit), *regnum* is the starting register.
    With ``regnum=None`` *value* only has to stay in the VGPR file, in any
    register.
    Default is strict; pass ``soft=True`` for an advisory hint.
    """
    val_ir = _to_ir(value)
    regnum = _check_regnum(regnum)
    if not soft:
        check_register_pin("v", regnum, _dwords(val_ir), "sched_vgpr")
    return _ods("sched_vgpr")(res=val_ir.type, value=val_ir, regnum=regnum, soft=soft or None, **kw)


@dsl_loc_tracing
def sched_sgpr(value, regnum=None, soft=False, **kw):
    """SGPR exact-register scheduling hint.

    Returns *value* unchanged (identity at IR level).  Guides the register
    allocator to place *value* in the specified SGPR number (0-105, fewer on some targets).
    For wide values (64/128/256-bit), *regnum* is the starting register.
    With ``regnum=None`` *value* only has to stay in the SGPR file, in any
    register.
    Default is strict; pass ``soft=True`` for an advisory hint.
    """
    val_ir = _to_ir(value)
    regnum = _check_regnum(regnum)
    if not soft:
        check_register_pin("s", regnum, _dwords(val_ir), "sched_sgpr")
    return _ods("sched_sgpr")(res=val_ir.type, value=val_ir, regnum=regnum, soft=soft or None, **kw)


@dsl_loc_tracing
def sched_agpr(value, regnum=None, soft=False, **kw):
    """AGPR exact-register scheduling hint (gfx90a/gfx940).

    Returns *value* unchanged (identity at IR level).  Guides the register
    allocator to place *value* in the specified AGPR number (0-255).
    For wide values (64/128/256-bit), *regnum* is the starting register.
    With ``regnum=None`` *value* only has to stay in the AGPR file, in any
    register.
    Default is strict; pass ``soft=True`` for an advisory hint.
    Only valid on targets with MAI instructions.
    """
    val_ir = _to_ir(value)
    regnum = _check_regnum(regnum)
    if not soft:
        check_register_pin("a", regnum, _dwords(val_ir), "sched_agpr")
    return _ods("sched_agpr")(res=val_ir.type, value=val_ir, regnum=regnum, soft=soft or None, **kw)
