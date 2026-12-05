# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""``fx.rocdl.wait``: one wait call for every target, by the counters of the target."""

from ..._mlir import ir
from ..._mlir.dialects import llvm
from ..._mlir.dialects import rocdl as mlir_rocdl
from ...runtime.device import get_rocm_arch
from ..meta import dsl_loc_tracing
from .utils import normalize_s_waitcnt_field

__all__ = ["wait"]

# The counter each portable name stands for: on a target with one s_waitcnt for all counters, and on one with a
# wait instruction per counter.
_S_WAITCNT_ALIASES = {"load": "vmcnt", "lds": "lgkmcnt"}
_SPLIT_ALIASES = {"load": "loadcnt", "lds": "dscnt"}

# Each target's counters with the largest count its wait holds; a split target waits on them in this order.
_CDNA_COUNTERS = {"vmcnt": 63, "lgkmcnt": 15, "expcnt": 7}
_RDNA3_COUNTERS = {"vmcnt": 63, "lgkmcnt": 63, "expcnt": 7}
_GFX120_COUNTERS = {"loadcnt": 63, "storecnt": 63, "dscnt": 63, "kmcnt": 31}
_GFX1250_COUNTERS = {
    "loadcnt": 63,
    "storecnt": 63,
    "dscnt": 63,
    "kmcnt": 31,
    "xcnt": 63,
    "asynccnt": 63,
    "tensorcnt": 63,
}


def _family(arch: str):
    """``(portable names, {counter: largest count})`` of ``arch``; ``None`` where no wait counter is known."""
    if arch.startswith(("gfx942", "gfx950")):
        return _S_WAITCNT_ALIASES, _CDNA_COUNTERS
    if arch.startswith("gfx11"):
        return _S_WAITCNT_ALIASES, _RDNA3_COUNTERS
    if arch.startswith("gfx120"):
        return _SPLIT_ALIASES, _GFX120_COUNTERS
    if arch.startswith("gfx1250"):
        return _SPLIT_ALIASES, _GFX1250_COUNTERS
    return None


def _counts(arch: str, written: dict) -> dict:
    """``{counter: count}`` of the keywords ``written``, by the target's own counter names."""
    family = _family(arch)
    if family is None:
        raise ValueError(
            f"fx.rocdl.wait: no wait counters are known for target arch {arch!r}. fix: compile for gfx942, gfx950, "
            "gfx11xx, gfx120x or gfx1250."
        )
    aliases, maxima = family
    known = ", ".join([f"{alias}= ({counter})" for alias, counter in aliases.items()] + [f"{n}=" for n in maxima])
    if not written:
        raise TypeError(f"fx.rocdl.wait: no counter is named; {arch} has {known}. fix: name the counter to wait on.")
    counts = {}
    for name, value in written.items():
        counter = aliases.get(name, name)
        if counter not in maxima:
            raise TypeError(
                f"fx.rocdl.wait: {arch} has no counter {name}=; its counters are {known}. fix: write one of these "
                "names, or load= / lds=, which every target has."
            )
        if counter in counts:
            other = next(n for n in written if n != name and aliases.get(n, n) == counter)
            raise TypeError(
                f"fx.rocdl.wait: {other}= and {name}= are the same counter on {arch} ({counter}). fix: write one of "
                "them."
            )
        try:
            counts[counter] = normalize_s_waitcnt_field(f"fx.rocdl.wait: {name}=", value, maxima[counter])
        except ValueError:
            # Name the keyword written, which on this target may stand for a counter of another name.
            raise ValueError(
                f"fx.rocdl.wait: {name}={value} is out of range on {arch}, where {counter} counts 0 to "
                f"{maxima[counter]}. fix: write a count from 0 to {maxima[counter]}."
            ) from None
    return counts


def _wait_kmcnt(count: int) -> None:
    # The dialect has no op for this counter; the intrinsic it would lower to is the same instruction.
    i16 = ir.IntegerType.get_signless(16)
    value = llvm.ConstantOp(i16, ir.IntegerAttr.get(i16, count)).result
    llvm.call_intrinsic(None, "llvm.amdgcn.s.wait.kmcnt", [value], [], [])


def _wait_xcnt(count: int) -> None:
    # Neither the dialect nor LLVM has an intrinsic for this counter: the instruction itself.
    from .mir import mir

    mir("S_WAIT_XCNT", count)


@dsl_loc_tracing
def wait(*, load=None, lds=None, **counters):
    """Wait until each named counter is at most its count.

    ``load=`` names the counter of global and buffer loads on every target,
    ``lds=`` the counter of LDS accesses: ``vmcnt`` and ``lgkmcnt`` on gfx942,
    gfx950 and gfx11xx, where ``lgkmcnt`` also counts scalar memory reads and,
    on gfx942 and gfx950, ``vmcnt`` also counts stores; ``loadcnt`` and
    ``dscnt`` on gfx120x and gfx1250. Every other keyword is a counter of the
    target by its own name: on gfx942, gfx950 and gfx11xx ``vmcnt``,
    ``lgkmcnt``, ``expcnt``, waited on by one ``s_waitcnt``; on gfx120x
    ``loadcnt``, ``storecnt``, ``dscnt``, ``kmcnt``, on gfx1250 these and
    ``xcnt``, ``asynccnt``, ``tensorcnt``, each waited on by its own
    ``s_wait_*`` instruction. A count is a static integer. A counter not named
    is not waited on.

    Example::

        fx.rocdl.wait(load=0)             # s_waitcnt vmcnt(0) on gfx942
        fx.rocdl.wait(load=1, lds=0)      # s_waitcnt vmcnt(1) lgkmcnt(0)
        fx.rocdl.wait(tensorcnt=0)        # s_wait_tensorcnt 0x0 on gfx1250
    """
    written = {name: value for name, value in (("load", load), ("lds", lds)) if value is not None}
    written.update({name: value for name, value in counters.items() if value is not None})
    arch = get_rocm_arch()
    counts = _counts(arch, written)
    aliases, maxima = _family(arch)
    if aliases is _S_WAITCNT_ALIASES:
        from .universal import s_waitcnt

        # One instruction for all named counters, as one s_waitcnt call writes them.
        s_waitcnt(**counts)
        return
    for counter in maxima:  # one fixed order, whatever the order written
        if counter not in counts:
            continue
        if counter == "kmcnt":
            _wait_kmcnt(counts[counter])
        elif counter == "xcnt":
            _wait_xcnt(counts[counter])
        else:
            getattr(mlir_rocdl, f"s_wait_{counter}")(counts[counter])
