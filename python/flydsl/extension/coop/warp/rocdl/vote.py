# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Wave32 and wave64 ROCDL overrides for warp vote, ballot, and compaction rank."""

from __future__ import annotations

from .....compiler.backends import current_target
from .....expr.gpu import lane_id
from .....expr.math import ctpop
from .....expr.numeric import Boolean, Int32, Int64, Integer, Uint32, Uint64
from .....expr.rocdl import ballot, mbcnt_hi, mbcnt_lo
from ..._common import _resolve_warp_width
from ..vote import _as_predicate
from ..vote import warp_all as _portable_warp_all
from ..vote import warp_any as _portable_warp_any
from ..vote import warp_ballot as _portable_warp_ballot
from ..vote import warp_ballot_rank as _portable_warp_ballot_rank
from ..vote import warp_count as _portable_warp_count

__all__ = [
    "warp_any",
    "warp_all",
    "warp_ballot",
    "warp_count",
    "warp_ballot_rank",
]

_FULL_MASK32 = 0xFFFFFFFF
_FULL_MASK64 = 0xFFFFFFFFFFFFFFFF


def _raw_ballot32(pred: Boolean) -> Uint32:
    return Uint32(Int32(ballot(Int32.ir_type, pred.ir_value())))


def _raw_ballot64(pred: Boolean) -> Uint64:
    return Uint64(Int64(ballot(Int64.ir_type, pred.ir_value())))


def _mbcnt_lo(mask32: Uint32, init: Int32) -> Int32:
    return Int32(mbcnt_lo(Int32.ir_type, mask32.ir_value(), init.ir_value()))


def _mbcnt_hi(mask32: Uint32, init: Int32) -> Int32:
    return Int32(mbcnt_hi(Int32.ir_type, mask32.ir_value(), init.ir_value()))


def warp_any(predicate: bool | int | Integer, *, width: int | None = None) -> Boolean:
    width = _resolve_warp_width(width, "warp_any width")
    warp_threads = current_target().warp_size
    if warp_threads not in (32, 64):
        return _portable_warp_any(predicate, width=width)
    pred = _as_predicate(predicate)
    if width == 1:
        return pred
    if warp_threads == 32:
        raw32 = _raw_ballot32(pred)
        if width == 32:
            return raw32 != Uint32(0)
        base = Uint32(lane_id() & Int32(~(width - 1)))
        window = raw32 & (Uint32((1 << width) - 1) << base)
        return window != Uint32(0)
    raw64 = _raw_ballot64(pred)
    if width == 64:
        return raw64 != Uint64(0)
    base = Uint64(Uint32(lane_id() & Int32(~(width - 1))))
    window = raw64 & (Uint64((1 << width) - 1) << base)
    return window != Uint64(0)


def warp_all(predicate: bool | int | Integer, *, width: int | None = None) -> Boolean:
    width = _resolve_warp_width(width, "warp_all width")
    warp_threads = current_target().warp_size
    if warp_threads not in (32, 64):
        return _portable_warp_all(predicate, width=width)
    pred = _as_predicate(predicate)
    if width == 1:
        return pred
    if warp_threads == 32:
        raw32 = _raw_ballot32(pred)
        if width == 32:
            return raw32 == Uint32(_FULL_MASK32)
        base = Uint32(lane_id() & Int32(~(width - 1)))
        low_mask = Uint32((1 << width) - 1)
        return ((raw32 >> base) & low_mask) == low_mask
    raw64 = _raw_ballot64(pred)
    if width == 64:
        return raw64 == Uint64(_FULL_MASK64)
    base = Uint64(Uint32(lane_id() & Int32(~(width - 1))))
    low_mask = Uint64((1 << width) - 1)
    return ((raw64 >> base) & low_mask) == low_mask


def warp_ballot(predicate: bool | int | Integer, *, width: int | None = None) -> Uint64:
    width = _resolve_warp_width(width, "warp_ballot width")
    warp_threads = current_target().warp_size
    if warp_threads not in (32, 64):
        return _portable_warp_ballot(predicate, width=width)
    pred = _as_predicate(predicate)
    if width == 1:
        return pred.select(Uint64(1), Uint64(0))
    if warp_threads == 32:
        raw32 = _raw_ballot32(pred)
        if width == 32:
            return Uint64(raw32)
        base = Uint32(lane_id() & Int32(~(width - 1)))
        return Uint64((raw32 >> base) & Uint32((1 << width) - 1))
    raw64 = _raw_ballot64(pred)
    if width == 64:
        return raw64
    base = Uint64(Uint32(lane_id() & Int32(~(width - 1))))
    return (raw64 >> base) & Uint64((1 << width) - 1)


def warp_count(predicate: bool | int | Integer, *, width: int | None = None) -> Int32:
    width = _resolve_warp_width(width, "warp_count width")
    warp_threads = current_target().warp_size
    if warp_threads not in (32, 64):
        return _portable_warp_count(predicate, width=width)
    pred = _as_predicate(predicate)
    if width == 1:
        return pred.select(Int32(1), Int32(0))
    if warp_threads == 32:
        raw32 = _raw_ballot32(pred)
        if width < 32:
            base = Uint32(lane_id() & Int32(~(width - 1)))
            raw32 = raw32 & (Uint32((1 << width) - 1) << base)
        return ctpop(raw32).to(Int32)
    raw64 = _raw_ballot64(pred)
    if width == 64:
        return ctpop(raw64).to(Int32)
    base = Uint64(Uint32(lane_id() & Int32(~(width - 1))))
    logical32 = Uint32(raw64 >> base)
    if width < 32:
        logical32 = logical32 & Uint32((1 << width) - 1)
    return ctpop(logical32).to(Int32)


def warp_ballot_rank(predicate: bool | int | Integer, *, width: int | None = None) -> tuple[Int32, Int32]:
    width = _resolve_warp_width(width, "warp_ballot_rank width")
    warp_threads = current_target().warp_size
    if warp_threads not in (32, 64):
        return _portable_warp_ballot_rank(predicate, width=width)
    pred = _as_predicate(predicate)
    if width == 1:
        return Int32(0), pred.select(Int32(1), Int32(0))
    if warp_threads == 32:
        mask32 = _raw_ballot32(pred)
        if width < 32:
            base = Uint32(lane_id() & Int32(~(width - 1)))
            mask32 = mask32 & (Uint32((1 << width) - 1) << base)
        rank = _mbcnt_lo(mask32, Int32(0))
        total = ctpop(mask32).to(Int32)
        return rank, total
    raw64 = _raw_ballot64(pred)
    if width == 64:
        lo32 = Uint32(raw64)
        hi32 = Uint32(raw64 >> Uint64(32))
        lo_cnt = _mbcnt_lo(lo32, Int32(0))
        rank = _mbcnt_hi(hi32, lo_cnt)
        total = ctpop(raw64).to(Int32)
        return rank, total
    base = Uint64(Uint32(lane_id() & Int32(~(width - 1))))
    low_mask64 = Uint64((1 << width) - 1)
    window64 = raw64 & (low_mask64 << base)
    lo32 = Uint32(window64)
    hi32 = Uint32(window64 >> Uint64(32))
    lo_cnt = _mbcnt_lo(lo32, Int32(0))
    rank = _mbcnt_hi(hi32, lo_cnt)
    logical32 = Uint32(raw64 >> base)
    if width < 32:
        logical32 = logical32 & Uint32((1 << width) - 1)
    total = ctpop(logical32).to(Int32)
    return rank, total


# The contracts are the portable ones, and so is their documentation.
for _name, _portable in (
    ("warp_any", _portable_warp_any),
    ("warp_all", _portable_warp_all),
    ("warp_ballot", _portable_warp_ballot),
    ("warp_count", _portable_warp_count),
    ("warp_ballot_rank", _portable_warp_ballot_rank),
):
    globals()[_name].__doc__ = _portable.__doc__
del _name, _portable
