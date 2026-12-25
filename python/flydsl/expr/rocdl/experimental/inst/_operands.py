# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Literal operands and source transformations shared by CDNA instructions."""

from dataclasses import dataclass
from typing import ClassVar

from ....numeric import Int32, Numeric


@dataclass(frozen=True, slots=True, eq=False)
class _Operand:
    value: object

    def __post_init__(self):
        if isinstance(self.value, _Operand):
            if isinstance(self, Literal) or isinstance(self.value, Literal):
                raise TypeError("Pass a scalar directly to Literal. Literal and source modifiers cannot be nested.")
            raise TypeError("Use one source modifier per operand. Use mod.NEG_ABS(x) for -abs(x).")


@dataclass(frozen=True, slots=True, eq=False)
class Literal(_Operand):
    """Request a trailing literal word for a compile-time scalar with ``force=True``.

    Normal selection uses the scalar value. Both modes check the source position
    and bit pattern. See ``op.literal_sources`` for the eligible operands.
    """

    value: int | float | Numeric


class SourceModifier(_Operand):
    __slots__ = ()
    encoding: ClassVar[int]


# The packed FP16 form reads the low half of an Int32 when op_sel is unavailable.
_HALF_SIGN = 1 << 15


class ABS(SourceModifier):
    """Take the absolute value of the source."""

    __slots__ = ()
    encoding = 2

    @staticmethod
    def apply(value):
        return value & ~_HALF_SIGN if isinstance(value, Int32) else abs(value)


class NEG(SourceModifier):
    """Negate the source."""

    __slots__ = ()
    encoding = 1

    @staticmethod
    def apply(value):
        return value ^ _HALF_SIGN if isinstance(value, Int32) else -value


class NEG_ABS(SourceModifier):
    """Negate the absolute value of the source."""

    __slots__ = ()
    encoding = 3

    @staticmethod
    def apply(value):
        return value | _HALF_SIGN if isinstance(value, Int32) else -abs(value)


FLOAT_MODIFIERS = (ABS, NEG, NEG_ABS)
