#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Conformance tests for ``docs/language/arithmetic_types.md``.

Same scope as that spec: the ``Numeric`` / ``Vector`` type tower and its public
methods, how a value holds a compile-time or run-time payload, and the
type-interoperability lattice + per-operation result rules for scalar / vector /
mixed operands. Keep the two in sync when either changes.

    Part 1  →  ## The type tower           (type tower, shared public methods, Vector)
    Part 2  →  ## Compile-time and run-time values
    Part 3  →  ## Type interoperability     (operand normalization, common type, result type)
"""

import operator

import pytest
from lang_utils import dtype_of, dynamic_binop, dynamic_literal_binop, run, source_ir, vec

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import func
from flydsl.compiler.protocol import construct_from_ir_values, extract_to_ir_values
from flydsl.expr import math as fmath
from flydsl.expr.arith import ArithValue
from flydsl.expr.numeric import (
    BFloat16,
    Boolean,
    Float16,
    Float32,
    Int8,
    Int16,
    Int32,
    Int64,
    Numeric,
    Uint32,
    as_numeric,
)
from flydsl.expr.typing import (
    Float32x4,
    ReductionOp,
    Vector,
    VectorAlias,
    full,
    full_like,
    zeros_like,
)

pytestmark = pytest.mark.l1a_compile_no_target_dialect


# ###########################################################################
# Shared fixtures & helpers
#   (docs/language/arithmetic_types.md → operand builders / expected-type tables)
# ###########################################################################


def _assert_alias_ir_type(alias, shape, dtype):
    vty = ir.VectorType(alias.ir_type)
    assert tuple(vty.shape) == shape
    assert Numeric.from_ir_type(vty.element_type) is dtype


# ── Core dtype set (docs/language/arithmetic_types.md) ────────────────────
CORE = [
    fx.Boolean,
    fx.Int8,
    fx.Int16,
    fx.Int32,
    fx.Int64,
    fx.Uint32,
    fx.Float16,
    fx.BFloat16,
    fx.Float32,
    fx.Float64,
]


# ── Table A — common-type lattice (intermediate type) ─────────────────────
# Rows/cols follow CORE order. Mirrors docs/language/arithmetic_types.md Table A.
COMMON_TYPE_EXPECTED = {
    fx.Boolean: [
        fx.Boolean,
        fx.Int8,
        fx.Int16,
        fx.Int32,
        fx.Int64,
        fx.Uint32,
        fx.Float16,
        fx.BFloat16,
        fx.Float32,
        fx.Float64,
    ],
    fx.Int8: [
        fx.Int8,
        fx.Int8,
        fx.Int16,
        fx.Int32,
        fx.Int64,
        fx.Uint32,
        fx.Float16,
        fx.BFloat16,
        fx.Float32,
        fx.Float64,
    ],
    fx.Int16: [
        fx.Int16,
        fx.Int16,
        fx.Int16,
        fx.Int32,
        fx.Int64,
        fx.Uint32,
        fx.Float16,
        fx.BFloat16,
        fx.Float32,
        fx.Float64,
    ],
    fx.Int32: [
        fx.Int32,
        fx.Int32,
        fx.Int32,
        fx.Int32,
        fx.Int64,
        fx.Uint32,
        fx.Float32,
        fx.Float32,
        fx.Float32,
        fx.Float64,
    ],
    fx.Int64: [
        fx.Int64,
        fx.Int64,
        fx.Int64,
        fx.Int64,
        fx.Int64,
        fx.Int64,
        fx.Float64,
        fx.Float64,
        fx.Float64,
        fx.Float64,
    ],
    fx.Uint32: [
        fx.Uint32,
        fx.Uint32,
        fx.Uint32,
        fx.Uint32,
        fx.Int64,
        fx.Uint32,
        fx.Float32,
        fx.Float32,
        fx.Float32,
        fx.Float64,
    ],
    fx.Float16: [
        fx.Float16,
        fx.Float16,
        fx.Float16,
        fx.Float32,
        fx.Float64,
        fx.Float32,
        fx.Float16,
        fx.Float32,
        fx.Float32,
        fx.Float64,
    ],
    fx.BFloat16: [
        fx.BFloat16,
        fx.BFloat16,
        fx.BFloat16,
        fx.Float32,
        fx.Float64,
        fx.Float32,
        fx.Float32,
        fx.BFloat16,
        fx.Float32,
        fx.Float64,
    ],
    fx.Float32: [
        fx.Float32,
        fx.Float32,
        fx.Float32,
        fx.Float32,
        fx.Float64,
        fx.Float32,
        fx.Float32,
        fx.Float32,
        fx.Float32,
        fx.Float64,
    ],
    fx.Float64: [
        fx.Float64,
        fx.Float64,
        fx.Float64,
        fx.Float64,
        fx.Float64,
        fx.Float64,
        fx.Float64,
        fx.Float64,
        fx.Float64,
        fx.Float64,
    ],
}


def _expected_common_type(a, b):
    return COMMON_TYPE_EXPECTED[a][CORE.index(b)]


def _widen_bool(t):
    """Bool widens to Int32 for arithmetic ops (Table A note)."""
    return fx.Int32 if t is fx.Boolean else t


# ── Operand builders (constant operands, built inside a trace) ─────────────
def _scalar(dtype):
    return dtype(1)


def _vector(dtype):
    return fx.Vector.filled(4, 1, dtype)


_SAME_KIND_OPERANDS = [
    ("scalar", lambda a, b: (_scalar(a), _scalar(b))),
    ("vector", lambda a, b: (_vector(a), _vector(b))),
]


_ALL_KIND_OPERANDS = [
    *_SAME_KIND_OPERANDS,
    ("vector-scalar", lambda a, b: (_vector(a), _scalar(b))),
    ("scalar-vector", lambda a, b: (_scalar(a), _vector(b))),
]


def _assert_result_types(op, a, b, expected, *, operand_kinds=_SAME_KIND_OPERANDS):
    for name, make_operands in operand_kinds:
        assert dtype_of(op(*make_operands(a, b))) is expected, f"{name} {a.__name__} {op.__name__} {b.__name__}"


def _assert_raises(op, a, b, *, operand_kinds=_SAME_KIND_OPERANDS):
    for _name, make_operands in operand_kinds:
        with pytest.raises(TypeError):
            op(*make_operands(a, b))


# Same-dtype operands; expected result dtype per op. (bool handled separately.)
_ARITH_SAME = [
    fx.Int8,
    fx.Int16,
    fx.Int32,
    fx.Int64,
    fx.Uint32,
    fx.Float16,
    fx.BFloat16,
    fx.Float32,
    fx.Float64,
]


_TRUEDIV_EXPECTED = {
    fx.Int8: fx.Float32,
    fx.Int16: fx.Float32,
    fx.Int32: fx.Float32,
    fx.Int64: fx.Float64,
    fx.Uint32: fx.Float32,
    fx.Float16: fx.Float16,
    fx.BFloat16: fx.BFloat16,
    fx.Float32: fx.Float32,
    fx.Float64: fx.Float64,
}


_INT_TYPES = [fx.Int8, fx.Int16, fx.Int32, fx.Int64, fx.Uint32]


_FLOAT_TYPES = [fx.Float16, fx.BFloat16, fx.Float32, fx.Float64]


_INT_FLOAT_PAIRS = [(fx.Int32, fx.Float32), (fx.Float32, fx.Int32)]


# ###########################################################################
# Part 1 — The type tower
#   (docs/language/arithmetic_types.md → ## The type tower)
# ###########################################################################


# ── Numeric scalars & the type tower ────────────────────────────────────────


class TestTypeTower:
    """Every type named in the spec's type tower is importable from ``fx``."""

    NAMES = [
        # integers
        "Int4", "Int8", "Int16", "Int32", "Int64", "Int128",
        "Uint8", "Uint16", "Uint32", "Uint64", "Uint128",
        # floats
        "Float16", "BFloat16", "Float32", "Float64",
        # narrow floats
        "Float8E5M2", "Float8E4M3FN", "Float8E4M3FNUZ", "Float8E5M2FNUZ", "Float8E4M3B11FNUZ",
        "Float8E4M3", "Float6E2M3FN", "Float6E3M2FN", "Float8E8M0FNU", "Float4E2M1FN",
        # predicate
        "Boolean",
    ]  # fmt: skip

    @pytest.mark.parametrize("name", NAMES)
    def test_type_exported(self, name):
        assert hasattr(fx, name), f"fx.{name} missing"
        assert issubclass(getattr(fx, name), Numeric)

    @pytest.mark.parametrize("name", [name for name in NAMES if "Float" in name])
    def test_float_run_time_values_are_arith_values(self, name):
        dtype = getattr(fx, name)
        with ir.Context(), ir.Location.unknown():
            module = ir.Module.create()
            with ir.InsertionPoint(module.body):
                function = func.FuncOp("f", ([dtype.ir_type], []))
                with ir.InsertionPoint(function.add_entry_block()):
                    (value,) = function.entry_block.arguments
                    assert isinstance(dtype(value).ir_value(), ArithValue)

    def test_boolean_is_width_one(self):
        assert Boolean.width == 1


# ── Public methods (shared by Numeric and Vector) ───────────────────────────


class TestOperators:

    def test_add_two_tensors(self):
        def body():
            _ = vec(Float32) + vec(Float32)

        assert "arith.addf" in source_ir(body)

    def test_mul_scalar_broadcast(self):
        def body():
            _ = vec(Float32) * 2.0

        # Scalar 2.0 is splatted into a vector constant via arith_const
        assert "arith.mulf" in source_ir(body)

    def test_sub_reverse(self):
        def body():
            _ = 1.0 - vec(Float32)

        # Scalar 1.0 is splatted into a vector constant via arith_const
        assert "arith.subf" in source_ir(body)

    def test_int_add(self):
        def body():
            _ = vec(Int32) + vec(Int32)

        assert "arith.addi" in source_ir(body)

    def test_comparison_returns_boolean(self):
        def body():
            result = vec(Float32) < vec(Float32)
            assert isinstance(result, Vector)
            assert result.dtype is Boolean

        run(body)

    def test_bitwise_and_or_xor(self):
        def body():
            ta = vec(Uint32)
            tb = vec(Uint32)
            _ = ta & tb
            _ = ta | tb
            _ = ta ^ tb

        ir_text = source_ir(body)
        assert "arith.andi" in ir_text
        assert "arith.ori" in ir_text
        assert "arith.xori" in ir_text

    def test_shift_ops(self):
        def body():
            ta = vec(Uint32)
            _ = ta >> 16
            _ = ta << 8

        ir_text = source_ir(body)
        assert "arith.shrui" in ir_text
        assert "arith.shli" in ir_text

    def test_unsigned_shift_uses_shrui(self):
        """Uint32 Vector >> must use shrui, not shrsi."""

        def body():
            _ = vec(Uint32) >> 16

        ir_text = source_ir(body)
        assert "arith.shrui" in ir_text
        assert "arith.shrsi" not in ir_text

    def test_signed_shift_uses_shrsi(self):
        """Int32 Vector >> must use shrsi."""

        def body():
            _ = vec(Int32) >> 16

        assert "arith.shrsi" in source_ir(body)

    def test_neg(self):
        def body():
            _ = -vec(Float32)

        assert "arith.negf" in source_ir(body)

    def test_truediv(self):
        def body():
            _ = vec(Float32) / vec(Float32)

        assert "arith.divf" in source_ir(body)

    def test_pow(self):
        def body():
            _ = vec(Float32) ** vec(Float32)

        assert "math.powf" in source_ir(body)

    def test_floordiv_int(self):
        def body():
            _ = vec(Int32) // vec(Int32)

        assert "arith.floordivsi" in source_ir(body)

    @pytest.mark.parametrize(("divisor", "shift"), [(2, 1), (4, 2), (128, 7)])
    def test_signed_scalar_floordiv_power_of_two_uses_shift(self, divisor, shift):
        def body(a: Int32):
            _ = a // divisor

        ir_text = source_ir(body, -129)
        assert f"arith.constant {shift} : i32" in ir_text
        assert "arith.shrsi" in ir_text
        assert "arith.floordivsi" not in ir_text

    @pytest.mark.parametrize(("divisor", "shift"), [(2, 1), (4, 2), (128, 7)])
    def test_signed_vector_floordiv_power_of_two_uses_shift(self, divisor, shift):
        def body():
            _ = vec(Int32) // divisor

        ir_text = source_ir(body)
        assert f"dense<{shift}> : vector<8xi32>" in ir_text
        assert "arith.shrsi" in ir_text
        assert "arith.floordivsi" not in ir_text

    @pytest.mark.parametrize("divisor", [3, -8])
    def test_signed_floordiv_other_constants_stays_floordiv(self, divisor):
        def body(a: Int32):
            _ = a // divisor

        ir_text = source_ir(body, -129)
        assert "arith.floordivsi" in ir_text
        assert "arith.shrsi" not in ir_text

    def test_unsigned_floordiv_power_of_two_stays_divui(self):
        def body(a: Uint32):
            _ = a // 8

        ir_text = source_ir(body, 129)
        assert "arith.divui" in ir_text
        assert "arith.shrsi" not in ir_text

    @pytest.mark.parametrize("divisor", [4, 1 << 100, -(1 << 127)])
    def test_signed_floordiv_wider_than_64_bits_stays_floordiv(self, divisor):
        """The MLIR bindings read wide signless constants back unsigned (-(1 << 127) reads as 1 << 127), so they are
        not rewritten to a shift. Revisit once the bindings are fixed."""
        from flydsl.expr.utils.arith import arith_const

        def body():
            _ = arith_const(5, ir.IntegerType.get_signless(128)) // divisor

        ir_text = source_ir(body)
        assert "arith.floordivsi" in ir_text
        assert "arith.shrsi" not in ir_text

    def test_signed_floordiv_mismatched_types_is_rejected(self):
        from flydsl.compiler.diagnostics import DSLCompileError
        from flydsl.expr.utils.arith import arith_const

        def body(a: Int32):
            _ = a.ir_value() // arith_const(4, ir.IntegerType.get_signless(64))

        with pytest.raises(DSLCompileError, match="same type"):
            source_ir(body, 129)

    def test_mod_int(self):
        def body():
            _ = vec(Int32) % vec(Int32)

        assert "arith.remsi" in source_ir(body)

    def test_neg_int(self):
        """Negating an integer Vector should produce arith.subi (0 - x)."""

        def body():
            result = -vec(Int32)
            assert isinstance(result, Vector)

        assert "arith.subi" in source_ir(body)

    def test_neg_preserves_unsigned_dtype(self):
        """Unary `-` keeps the element dtype, including unsignedness."""

        def body():
            assert (-vec(Uint32)).dtype is Uint32
            assert (-vec(Int32)).dtype is Int32

        assert "arith.subi" in source_ir(body)

    def test_invert(self):
        """`~` on an integer Vector emits xori and keeps the (signed) dtype."""

        def body():
            result = ~vec(Int32)
            assert isinstance(result, Vector)
            assert result.dtype is Int32

        assert "arith.xori" in source_ir(body)

    def test_invert_preserves_unsigned_dtype(self):
        """`~vec(Uint32)` must stay Uint32 (not decay to Int32)."""

        def body():
            assert (~vec(Uint32)).dtype is Uint32

        assert "arith.xori" in source_ir(body)

    def test_invert_float_raises(self):
        """`~` on a float Vector raises TypeError (bitwise is integer-only)."""

        def body():
            with pytest.raises(TypeError):
                ~vec(Float32)

        run(body)

    def test_abs_preserves_dtype(self):
        """`abs()` keeps the element dtype for signed int, unsigned int, and float."""

        def body():
            assert abs(vec(Int32)).dtype is Int32
            assert abs(vec(Uint32)).dtype is Uint32
            assert abs(vec(Float32)).dtype is Float32

        ir_text = source_ir(body)
        assert "math.absi" in ir_text  # signed int
        assert "math.absf" in ir_text  # float

    def test_divmod(self):
        """`divmod(v, w)` returns the (floordiv, mod) pair, both keeping dtype."""

        def body():
            q, r = divmod(vec(Int32), vec(Int32))
            assert q.dtype is Int32
            assert r.dtype is Int32

        ir_text = source_ir(body)
        assert "arith.floordivsi" in ir_text
        assert "arith.remsi" in ir_text

    def test_pow_int(self):
        """`**` on an integer Vector keeps the integer dtype."""

        def body():
            assert (vec(Int32) ** vec(Int32)).dtype is Int32

        run(body)

    def test_reverse_bitwise(self):
        def body():
            ta = vec(Uint32)
            tb = vec(Uint32)
            # reverse ops: rhs.__rand__ etc.
            r1 = tb & ta
            r2 = tb | ta
            r3 = tb ^ ta
            assert isinstance(r1, Vector)
            assert isinstance(r2, Vector)
            assert isinstance(r3, Vector)

        ir_text = source_ir(body)
        assert "arith.andi" in ir_text
        assert "arith.ori" in ir_text
        assert "arith.xori" in ir_text


class TestScalarUnaryOps:
    """Scalar unary operators mirror the shared-method table and preserve the
    compile-time property just like the binary operators."""

    def test_abs_folds_compile_time(self):
        def body():
            r = abs(Int32(-5))
            assert r.is_static()
            assert int(r) == 5

        run(body)

    def test_abs_boolean_raises(self):
        """abs is undefined for a boolean, consistently for static and run-time
        values (the IR layer already rejects it)."""

        def body(x: fx.Boolean):
            with pytest.raises(TypeError):
                abs(Boolean(True))  # compile-time
            with pytest.raises(TypeError):
                abs(x)  # run-time

        run(body, True)

    def test_neg_folds_compile_time(self):
        def body():
            r = -Int32(3)
            assert r.is_static()
            assert int(r) == -3

        run(body)

    def test_invert_folds_compile_time(self):
        """`~x` on a compile-time integer folds (no MLIR), like every other
        bitwise operator — regression guard for the compile-time property."""

        def body():
            r = ~Int32(0)
            assert r.is_static()
            assert int(r) == -1

        run(body)

    def test_invert_preserves_unsigned(self):
        def body():
            r = ~Uint32(0)
            assert r.is_static()
            assert dtype_of(r) is Uint32
            assert int(r) == 0xFFFFFFFF

        run(body)

    def test_invert_boolean_is_logical_not(self):
        def body():
            assert dtype_of(~Boolean(True)) is Boolean
            assert bool(~Boolean(True)) is False
            assert bool(~Boolean(False)) is True

        run(body)

    def test_invert_runtime_emits_ir(self):
        def body(n: fx.Int32):
            assert not (~n).is_static()

        assert "arith.xori" in source_ir(body, 5)

    def test_divmod_scalar(self):
        def body():
            q, r = divmod(Int32(7), Int32(3))
            assert int(q) == 2
            assert int(r) == 1
            assert dtype_of(q) is Int32

        run(body)


class TestVectorCommonTypeHandling:
    """Mixed-dtype vector operators convert both operands to a common type
    using the same rule as scalar Numeric arithmetic
    """

    def test_int_plus_float_uses_common_type(self):
        """Int32 Vector + Float32 Vector → float; must emit addf, not addi."""

        def body():
            result = vec(Int32) + vec(Float32)
            assert result.dtype is Float32

        ir_text = source_ir(body)
        assert "arith.addf" in ir_text
        assert "arith.addi" not in ir_text

    def test_float_plus_int_uses_common_type(self):
        """Float32 Vector + Int32 Vector → float (LHS already float)."""

        def body():
            result = vec(Float32) + vec(Int32)
            assert result.dtype is Float32

        assert "arith.addf" in source_ir(body)

    def test_int_widening_uses_common_type(self):
        """Int16 Vector + Int32 Vector widens to the wider integer type."""

        def body():
            result = vec(Int16) + vec(Int32)
            assert result.dtype is Int32

        assert "arith.addi" in source_ir(body)

    def test_f16_plus_f32_extends_narrow_operand(self):
        """Float16 + Float32 uses Float32; the narrower operand is extended."""

        def body():
            result = vec(Float16) + vec(Float32)
            assert result.dtype is Float32

        ir_text = source_ir(body)
        assert "arith.extf" in ir_text
        assert "arith.addf" in ir_text

    def test_scalar_numeric_operand_uses_common_type(self):
        """Int32 Vector + Float32 scalar converts the vector to float."""

        def body():
            result = vec(Int32) + Float32(2.0)
            assert result.dtype is Float32

        assert "arith.addf" in source_ir(body)

    def test_python_float_operand_uses_common_type(self):
        """BFloat16 Vector + Python float uses f32 (no explicit .to())."""

        def body():
            result = vec(BFloat16) + 1.0
            assert result.dtype is Float32

        ir_text = source_ir(body)
        assert "arith.extf" in ir_text
        assert "arith.addf" in ir_text


class TestToConversion:

    def test_same_type_noop(self):
        def body():
            ta = vec(Float32)
            assert ta.to(Float32) is ta

        run(body)

    @pytest.mark.parametrize("dtype, comparison", [(Int32, "arith.cmpi ne"), (Float32, "arith.cmpf une")])
    def test_vector_to_boolean(self, dtype, comparison):
        def body():
            result = vec(dtype).to(Boolean)
            assert result.dtype is Boolean
            assert result.shape == (8,)

        assert comparison in source_ir(body)

    def test_float_to_float_truncf(self):
        def body():
            _ = vec(Float32).to(BFloat16)

        assert "arith.truncf" in source_ir(body)

    def test_float_to_float_extf(self):
        def body():
            _ = vec(Float16).to(Float32)

        assert "arith.extf" in source_ir(body)

    def test_float_to_int(self):
        def body():
            _ = vec(Float32).to(Int32)

        assert "arith.fptosi" in source_ir(body)

    def test_int_to_float(self):
        def body():
            _ = vec(Int32).to(Float32)

        assert "arith.sitofp" in source_ir(body)

    def test_uint_to_float(self):
        """Uint32 → Float32 should use uitofp, not sitofp."""

        def body():
            result = vec(Uint32).to(Float32)
            assert result.dtype is Float32

        ir_text = source_ir(body)
        assert "arith.uitofp" in ir_text
        assert "arith.sitofp" not in ir_text

    def test_float_to_uint(self):
        """Float32 → Uint32 should use fptoui, not fptosi."""

        def body():
            result = vec(Float32).to(Uint32)
            assert result.dtype is Uint32

        ir_text = source_ir(body)
        assert "arith.fptoui" in ir_text
        assert "arith.fptosi" not in ir_text

    def test_int16_to_int32(self):
        """Int16 → Int32 should use extsi."""

        def body():
            result = vec(Int16).to(Int32)
            assert result.dtype is Int32
            assert result.shape == (8,)

        assert "arith.extsi" in source_ir(body)

    def test_same_width_float_to_float_goes_through_f32(self):
        """``arith`` has no op for a same-width float cast: ``truncf`` needs a
        strictly narrower and ``extf`` a strictly wider result type. f32 holds
        every sub-32-bit float value exactly, so the detour rounds once."""

        def body():
            result = vec(Float16).to(BFloat16)
            assert result.dtype is BFloat16
            assert result.shape == (8,)

        ir_text = source_ir(body)
        assert "arith.extf" in ir_text and "vector<8xf32>" in ir_text
        assert "arith.truncf" in ir_text

    def test_to_ir_value_returns_self(self):
        """to(ir.Value) should return self unchanged."""

        def body():
            ta = vec(Float32)
            assert ta.to(ir.Value) is ta

        run(body)

    def test_to_preserves_shape(self):
        def body():
            result = vec(Float32).to(BFloat16)
            assert result.shape == (8,)
            assert result.dtype is BFloat16

        run(body)


class TestRoundingMode:
    """``x.to(dtype, rounding_mode=...)`` — narrowing float-to-float casts only
    (spec: ## Rounding-mode control)."""

    def test_scalar_narrowing_carries_the_attribute(self):
        def body(a: Float32):
            _ = a.to(Float16, rounding_mode=fx.RoundingMode.upward)

        assert "arith.truncf %arg0 upward : f32 to f16" in source_ir(body, 1.0)

    def test_vector_narrowing_carries_the_attribute(self):
        def body():
            _ = vec(Float32).to(Float16, rounding_mode=fx.RoundingMode.to_nearest_away)

        assert "to_nearest_away : vector<8xf32> to vector<8xf16>" in source_ir(body)

    def test_omitted_mode_emits_no_attribute(self):
        def body(a: Float32):
            _ = a.to(Float16)

        assert "arith.truncf %arg0 : f32 to f16" in source_ir(body, 1.0)

    def test_same_type_is_a_noop(self):
        def body(a: Float32):
            assert a.to(Float32, rounding_mode=fx.RoundingMode.downward) is a

        run(body, 1.0)

    def test_widening_is_exact_so_the_mode_is_dropped(self):
        def body(a: Float32):
            _ = Float16(a).to(Float32, rounding_mode=fx.RoundingMode.downward)

        ir_text = source_ir(body, 1.0)
        assert "arith.extf" in ir_text
        assert "downward" not in ir_text

    def test_same_width_cast_rounds_on_the_truncf_step(self):
        """The f32 detour is exact, so the mode belongs to the second step."""

        def body(a: Float32):
            _ = Float16(a).to(BFloat16, rounding_mode=fx.RoundingMode.upward)

        ir_text = source_ir(body, 1.0)
        assert "arith.extf" in ir_text and ": f16 to f32" in ir_text
        assert "arith.truncf" in ir_text and "upward : f32 to bf16" in ir_text

    @pytest.mark.parametrize(
        "cast",
        [
            lambda a: a.to(Int32, rounding_mode=fx.RoundingMode.upward),
            lambda a: Int32(a).to(Float32, rounding_mode=fx.RoundingMode.upward),
            lambda a: vec(Float32).to(Int32, rounding_mode=fx.RoundingMode.upward),
        ],
        ids=["float_to_int", "int_to_float", "vector_float_to_int"],
    )
    def test_non_float_cast_is_rejected(self, cast):
        def body(a: Float32):
            with pytest.raises(TypeError, match="float-to-float"):
                cast(a)

        run(body, 1.0)

    def test_compile_time_value_is_rejected(self):
        def body():
            with pytest.raises(ValueError, match="run-time value"):
                _ = Float32(1.5).to(Float16, rounding_mode=fx.RoundingMode.upward)

        run(body)


class TestNumericIntrospection:
    """``Numeric``-only class/instance methods from the spec's method table."""

    @pytest.mark.parametrize(
        "ty,width,log_width",
        [
            (Int8, 8, 3),
            (Int16, 16, 4),
            (Int32, 32, 5),
            (Int64, 64, 6),
            (Float16, 16, 4),
            (Float32, 32, 5),
        ],
        ids=lambda t: getattr(t, "__name__", t),
    )
    def test_width_and_log_width(self, ty, width, log_width):
        assert ty.width == width
        assert ty.log_width == log_width

    def test_is_static_compile_time_true(self):
        def body():
            assert Int32(5).is_static() is True

        run(body)

    def test_is_static_available_on_all_numeric(self):
        """``is_static`` lives on the ``Numeric`` base, so floats have it too
        (regression guard: it used to be Integer-only)."""

        def body():
            assert Float32(1.0).is_static() is True
            assert BFloat16(1.0).is_static() is True
            assert Boolean(True).is_static() is True

        run(body)

    def test_is_static_runtime_false(self):
        def body(n: fx.Int32):
            assert n.is_static() is False

        run(body, 5)

    def test_as_numeric_is_publicly_exported(self):
        """The spec lists ``as_numeric`` as a public helper, so it must be
        reachable from the ``flydsl.expr`` namespace (regression guard for the
        ``typing.__all__`` export)."""
        assert hasattr(fx, "as_numeric")
        assert fx.as_numeric is as_numeric

    def test_as_numeric_and_from_python_value(self):
        def body():
            # exercise via the public ``fx`` path the spec documents
            assert dtype_of(fx.as_numeric(5)) is Int32
            assert dtype_of(fx.as_numeric(1.0)) is Float32
            assert dtype_of(Numeric.from_python_value(5)) is Int32
            assert dtype_of(Numeric.from_python_value(True)) is Boolean

        run(body)

    def test_from_python_value_big_int_is_int64(self):
        def body():
            assert dtype_of(Numeric.from_python_value(5_000_000_000)) is Int64

        run(body)

    def test_as_numeric_passthrough(self):
        def body():
            x = Int32(7)
            assert as_numeric(x) is x

        run(body)

    def test_from_ir_type(self):
        def body():
            from flydsl._mlir.extras import types as T

            assert Numeric.from_ir_type(T.f32()) is Float32
            assert Numeric.from_ir_type(T.i32()) is Int32
            assert Numeric.from_ir_type(T.i(4)) is fx.Int4

        run(body)

    def test_scalar_to_value_preserving(self):
        """``x.to(dtype)`` is a value-preserving scalar conversion (spec method
        table); a compile-time value stays compile-time."""

        def body():
            r = Int32(5).to(Float32)
            assert dtype_of(r) is Float32
            assert r.is_static() and float(r.value) == 5.0
            assert Float32(5.0).to(Int32).value == 5
            x = Int32(5)
            assert x.to(Int32) is x  # same-type conversion is a no-op

        run(body)


class TestVectorOps:

    def test_bitcast(self):
        def body():
            result = vec(Float32).bitcast(Uint32)
            assert result.shape == (8,)
            assert result.dtype is Uint32

        assert "vector.bitcast" in source_ir(body)

    def test_bitcast_width_change(self):
        """f32 → f16 bitcast: 8 elements * 32 bits = 256 bits → 16 elements * 16 bits."""

        def body():
            result = vec(Float32).bitcast(Float16)
            assert result.shape == (16,)
            assert result.dtype is Float16

        assert "vector.bitcast" in source_ir(body)

    def test_shuffle(self):
        def body():
            result = vec(Float32).shuffle(vec(Float32), [0, 2, 4, 6])
            assert result.shape == (4,)
            assert result.dtype is Float32

        assert "vector.shuffle" in source_ir(body)

    def test_bitcast_widen_element_shrinks_lanes(self):
        """Widening the element type shrinks the lane count (total bits fixed):
        Float16 x8 (128 bits) → Float32 x4."""

        def body():
            result = Vector.filled(8, 1.0, Float16).bitcast(Float32)
            assert result.dtype is Float32
            assert result.shape == (4,)

        assert "vector.bitcast" in source_ir(body)


class TestScalarBitcast:
    """``Numeric.bitcast`` reinterprets the bits at equal width."""

    def test_float_to_int_roundtrip(self):
        def body():
            i = Float32(1.0).bitcast(Int32)
            assert dtype_of(i) is Int32
            back = i.bitcast(Float32)
            assert dtype_of(back) is Float32

        assert "arith.bitcast" in source_ir(body)

    def test_bad_dtype_raises(self):
        def body():
            with pytest.raises(TypeError):
                Float32(1.0).bitcast(123)

        run(body)


class TestElementAccess:

    def test_getitem_int(self):
        def body():
            elem = vec(Float32)[0]
            assert isinstance(elem, Float32)

        assert "vector.extract" in source_ir(body)

    def test_getitem_invalid_type(self):
        def body():
            with pytest.raises(TypeError):
                vec(Float32)["bad"]

        run(body)


class TestReduction:

    def test_reduce_add(self):
        def body():
            _ = vec(Float32).reduce(ReductionOp.ADD)

        assert "vector.reduction <add>" in source_ir(body)

    def test_reduce_max(self):
        def body():
            _ = vec(Float32).reduce(ReductionOp.MAX)

        assert "vector.reduction <maxnumf>" in source_ir(body)

    def test_reduce_min(self):
        def body():
            _ = vec(Float32).reduce(ReductionOp.MIN)

        assert "vector.reduction <minimumf>" in source_ir(body)

    def test_reduce_with_fastmath(self):
        def body():
            _ = vec(Float32).reduce(ReductionOp.ADD, fastmath=fx.FastMathFlags.fast)

        ir_text = source_ir(body)
        assert "fastmath" in ir_text.lower() or "fast" in ir_text

    def test_reduce_returns_numeric(self):
        """reduce() should return Numeric, not raw ir.Value."""

        def body():
            assert isinstance(vec(Float32).reduce(ReductionOp.ADD), Float32)

        run(body)

    def test_int_reduce_add(self):
        def body():
            assert isinstance(vec(Int32).reduce(ReductionOp.ADD), Int32)

        assert "vector.reduction <add>" in source_ir(body)

    def test_int_reduce_max_signed(self):
        """Int32 MAX should use maxsi, not maxnumf."""

        def body():
            assert isinstance(vec(Int32).reduce(ReductionOp.MAX), Int32)

        assert "vector.reduction <maxsi>" in source_ir(body)

    def test_int_reduce_max_unsigned(self):
        """Uint32 MAX should use maxui."""

        def body():
            assert isinstance(vec(Uint32).reduce(ReductionOp.MAX), Uint32)

        assert "vector.reduction <maxui>" in source_ir(body)

    def test_int_reduce_min_signed(self):
        """Int32 MIN should use minsi."""

        def body():
            assert isinstance(vec(Int32).reduce(ReductionOp.MIN), Int32)

        assert "vector.reduction <minsi>" in source_ir(body)

    def test_int_reduce_min_unsigned(self):
        """Uint32 MIN should use minui."""

        def body():
            assert isinstance(vec(Uint32).reduce(ReductionOp.MIN), Uint32)

        assert "vector.reduction <minui>" in source_ir(body)

    def test_reduce_with_init_val(self):
        """reduce() with init_val should pass acc to vector.reduction."""

        def body():
            result = vec(Float32).reduce(ReductionOp.ADD, init_val=Float32(0.0))
            assert isinstance(result, Float32)

        assert "vector.reduction <add>" in source_ir(body)

    def test_reduce_string_add(self):
        """reduce() accepts plain string 'add'."""

        def body():
            assert isinstance(vec(Float32).reduce("add"), Float32)

        assert "vector.reduction <add>" in source_ir(body)

    def test_reduce_string_max(self):
        """reduce() accepts plain string 'max'."""

        def body():
            _ = vec(Float32).reduce("max")

        assert "vector.reduction <maxnumf>" in source_ir(body)

    def test_reduce_combining_kind_direct(self):
        """reduce() accepts raw CombiningKind."""
        from flydsl._mlir.dialects._vector_enum_gen import CombiningKind

        def body():
            assert isinstance(vec(Float32).reduce(CombiningKind.ADD), Float32)

        assert "vector.reduction <add>" in source_ir(body)

    def test_reduce_bad_op_raises(self):
        """reduce() raises on invalid op type."""

        def body():
            with pytest.raises(TypeError):
                vec(Float32).reduce(42)

        run(body)

    def test_reduce_bad_string_raises(self):
        """reduce() raises on unknown string."""

        def body():
            with pytest.raises(ValueError, match="unknown"):
                vec(Float32).reduce("foobar")

        run(body)


class TestFactories:

    def test_full(self):
        def body():
            t = full(8, 1.0, Float32)
            assert t.shape == (8,)
            assert t.dtype is Float32

        assert "vector.broadcast" in source_ir(body)

    def test_full_like(self):
        def body():
            ta = vec(Float32)
            t = full_like(ta, 0.0)
            assert t.shape == ta.shape
            assert t.dtype == ta.dtype

        assert "vector.broadcast" in source_ir(body)

    def test_zeros_like(self):
        def body():
            ta = vec(Float32)
            t = zeros_like(ta)
            assert t.shape == ta.shape
            assert t.dtype == ta.dtype

        assert "vector.broadcast" in source_ir(body)

    def test_full_with_numeric_fill(self):
        """full() with Numeric fill_value should work."""

        def body():
            t = full(8, Float32(2.5), Float32)
            assert t.shape == (8,)
            assert t.dtype is Float32

        assert "vector.broadcast" in source_ir(body)

    def test_classmethod_filled(self):
        def body():
            t = Vector.filled(8, 1.0, Float32)
            assert t.shape == (8,)
            assert t.dtype is Float32

        assert "vector.broadcast" in source_ir(body)

    def test_classmethod_filled_like(self):
        def body():
            ta = vec(Float32)
            t = Vector.filled_like(ta, 2.0)
            assert t.shape == ta.shape
            assert t.dtype is Float32

        assert "vector.broadcast" in source_ir(body)

    def test_classmethod_zeros_like(self):
        def body():
            ta = vec(Float32)
            t = Vector.zeros_like(ta)
            assert t.shape == ta.shape
            assert t.dtype is Float32

        assert "vector.broadcast" in source_ir(body)


class TestFmath:

    def test_exp2_tensor(self):
        def body():
            result = fmath.exp2(vec(Float32))
            assert isinstance(result, Vector)
            assert result.dtype is Float32
            assert result.shape == (8,)

        assert "math.exp2" in source_ir(body)

    def test_rsqrt_tensor(self):
        def body():
            _ = fmath.rsqrt(vec(Float32))

        assert "math.rsqrt" in source_ir(body)

    def test_fastmath_flag(self):
        from flydsl.expr.arith import FastMathFlags

        def body():
            _ = fmath.exp2(vec(Float32), fastmath=FastMathFlags.fast)

        assert "fast" in source_ir(body)

    def test_scalar_float(self):
        """math on scalar Float32 returns Float32 Numeric."""

        def body():
            result = fmath.sqrt(Float32(1.0))
            assert not isinstance(result, Vector)
            assert isinstance(result, Float32)

        run(body)

    def test_vector_scalar_atan2(self):
        """atan2 with Vector and scalar broadcasts the scalar."""

        def body():
            ta = vec(Float32)
            # scalar is broadcast to match vector type via _coerce_other
            _ = fmath.atan2(ta, ta)

        run(body)

    def test_new_functions_exist(self):
        """Verify all newly added functions are accessible."""
        for name in ["erf", "acos", "asin", "atan", "atan2", "tan", "log10"]:
            assert hasattr(fmath, name), f"fmath.{name} missing"

    def test_erf_tensor(self):
        def body():
            _ = fmath.erf(vec(Float32))

        assert "math.erf" in source_ir(body)

    def test_atan2_tensor(self):
        def body():
            result = fmath.atan2(vec(Float32), vec(Float32))
            assert isinstance(result, Vector)

        assert "math.atan2" in source_ir(body)


class TestSelect:
    """`cond.select` promotes its two branches to their common type with the same
    Type-interoperability rules as the operators (spec: shared method table)."""

    def test_scalar_select_promotes_to_common_type(self):
        def body(x: fx.Int32):
            r = (x < fx.Int32(2)).select(fx.Float32(1.0), x)
            assert dtype_of(r) is fx.Float32

        run(body, 5)

    def test_scalar_select_same_type_stays(self):
        def body(x: fx.Int32):
            r = (x < fx.Int32(2)).select(fx.Int32(1), fx.Int32(2))
            assert dtype_of(r) is fx.Int32

        run(body, 5)

    def test_scalar_select_literal_branch_normalized_by_value(self):
        """A Python-literal branch enters by DSL type (float→Float32) before the
        common type is taken, so `select(1.0, int32)` promotes to Float32."""

        def body(x: fx.Int32):
            r = (x < fx.Int32(2)).select(1.0, x)
            assert dtype_of(r) is fx.Float32

        run(body, 5)

    def test_scalar_select_emits_promotion_cast(self):
        def body(x: fx.Int32):
            (x < fx.Int32(2)).select(fx.Float32(1.0), x)

        ir_text = source_ir(body, 5)
        assert "arith.select" in ir_text
        assert "arith.sitofp" in ir_text  # the Int32 branch is promoted to f32

    def test_vector_select_promotes_element_type(self):
        def body():
            cond = _vector(fx.Int32) < _vector(fx.Int32)  # Boolean vector
            r = cond.select(_vector(fx.Float32), _vector(fx.Int32))
            assert isinstance(r, fx.Vector)
            assert r.dtype is fx.Float32
            assert r.shape == (4,)

        run(body)

    def test_vector_select_scalar_branch_broadcast(self):
        def body():
            cond = _vector(fx.Int32) < _vector(fx.Int32)
            r = cond.select(fx.Float32(1.0), _vector(fx.Int32))
            assert r.dtype is fx.Float32
            assert r.shape == (4,)

        run(body)

    def test_vector_select_mismatched_lane_count_raises(self):
        def body():
            cond = fx.Vector.filled(4, 1, fx.Int32) < fx.Vector.filled(4, 1, fx.Int32)
            with pytest.raises(ValueError):
                cond.select(fx.Vector.filled(3, 1, fx.Float32), fx.Vector.filled(3, 1, fx.Float32))

        run(body)

    def test_vector_non_boolean_condition_converted_by_truthiness(self):
        """A non-``Boolean`` condition vector converts lane-wise by ``!= 0``,
        matching scalar select (previously produced invalid IR)."""

        def body():
            cond = _vector(fx.Int32)  # i32 vector, not i1
            r = cond.select(_vector(fx.Float32), _vector(fx.Float32))
            assert r.dtype is fx.Float32
            assert r.shape == (4,)

        ir_text = source_ir(body)
        assert "arith.cmpi" in ir_text  # lane-wise != 0
        assert "arith.select" in ir_text

    def test_vector_boolean_condition_no_extra_conversion(self):
        """A genuine Boolean condition vector is used as-is (no spurious != 0)."""

        def body():
            cond = _vector(fx.Int32) < _vector(fx.Int32)  # already Boolean vector
            cond.select(_vector(fx.Float32), _vector(fx.Float32))

        # exactly one cmpi: the comparison itself, no added truthiness test
        assert source_ir(body).count("arith.cmpi") == 1

    def test_non_boolean_condition_converted_by_truthiness(self):
        """A non-``Boolean`` condition is accepted and converted by a nonzero
        test (``!= 0``), not rejected as an invalid select operand."""

        def body(x: fx.Int32):
            r = x.select(fx.Int32(10), fx.Int32(20))
            assert dtype_of(r) is fx.Int32

        ir_text = source_ir(body, 5)
        assert "arith.cmpi" in ir_text  # x != 0 truthiness test
        assert "arith.select" in ir_text

    def test_non_boolean_float_condition(self):
        """A float condition also converts by truthiness (cmpf != 0)."""

        def body(x: fx.Float32):
            r = x.select(fx.Int32(1), fx.Int32(2))
            assert dtype_of(r) is fx.Int32

        assert "arith.cmpf" in source_ir(body, 1.0)

    def test_static_boolean_condition_folds(self):
        """A compile-time ``Boolean`` condition folds at trace time: the chosen
        branch is returned directly, staying compile-time (no ``arith.select``)."""

        def body():
            r_true = Boolean(True).select(Int32(10), Int32(20))
            assert r_true.is_static() and int(r_true) == 10
            r_false = Boolean(False).select(Int32(10), Int32(20))
            assert r_false.is_static() and int(r_false) == 20

        assert "arith.select" not in source_ir(body)

    def test_static_condition_folds_after_promotion(self):
        """Folding still yields the promoted common type."""

        def body():
            r = Boolean(True).select(Int32(1), Float32(2.0))
            assert r.is_static()
            assert dtype_of(r) is Float32
            assert float(r.value) == 1.0

        run(body)

    def test_static_non_boolean_condition_folds_by_truthiness(self):
        """A compile-time non-``Boolean`` condition converts by truthiness and
        then folds, preserving the compile-time category end-to-end."""

        def body():
            assert int(Int32(5).select(Int32(10), Int32(20))) == 10  # nonzero → true
            assert int(Int32(0).select(Int32(10), Int32(20))) == 20  # zero → false
            assert int(Float32(2.5).select(Int32(1), Int32(2))) == 1

        run(body)

    def test_static_condition_runtime_branch_stays_runtime(self):
        """Folding preserves category: a static condition selecting a run-time
        branch yields a run-time value."""

        def body(x: fx.Int32):
            r = Boolean(True).select(x, Int32(0))
            assert not r.is_static()

        run(body, 7)

    def test_runtime_condition_not_folded(self):
        """A run-time condition must NOT fold — it still emits ``arith.select``."""

        def body(x: fx.Int32):
            r = (x < Int32(3)).select(Int32(10), Int32(20))
            assert not r.is_static()

        assert "arith.select" in source_ir(body, 5)

    def test_scalar_boolean_select_with_vector_branches_falls_back(self):
        """A scalar ``Boolean`` condition with non-scalar (Vector) branches takes
        the raw-select fallback (no scalar promotion) and still produces a
        correctly-typed Vector."""

        def body():
            r = (Int32(1) < Int32(2)).select(_vector(fx.Float32), _vector(fx.Float32))
            assert isinstance(r, fx.Vector)
            assert r.dtype is fx.Float32
            assert r.shape == (4,)

        run(body)


# ── Vector type specifics ───────────────────────────────────────────────────


class TestConstruction:

    def test_init_from_vector(self):
        def body():
            raw = vec(Float32).ir_value()
            t = Vector(raw, 8, Float32)
            assert t.shape == (8,)
            assert t.dtype is Float32
            assert t.element_type is Float32
            assert t.numel == 8

        run(body)

    def test_init_shape_int_vs_tuple(self):
        def body():
            raw = vec(Float32).ir_value()
            t1 = Vector(raw, 8, Float32)
            t2 = Vector(raw, (8,), Float32)
            assert t1.shape == t2.shape == (8,)

        run(body)

    def test_signed_false_for_float(self):
        def body():
            assert vec(Float32).signed is False

        run(body)

    def test_signed_true_for_int32(self):
        def body():
            assert vec(Int32).signed is True

        run(body)

    def test_signed_false_for_uint32(self):
        def body():
            assert vec(Uint32).signed is False

        run(body)

    def test_str_repr(self):
        def body():
            s = str(vec(Float32))
            assert "Vector" in s
            assert "Float32" in s

        run(body)


class TestVectorAliases:
    """Specialized construction, shape normalization, names, and type identity."""

    def test_subscription_and_factory_share_type_identity(self):
        assert Vector[Float32, 4] is VectorAlias(Float32, 4) is Float32x4
        assert Vector[Float32, 3] is VectorAlias(Float32, 3)
        assert Vector[Float32, 4] is not Vector[Uint32, 4]

    @pytest.mark.parametrize("params", [Float32, (), (Float32,), (Float32, 4, 16)])
    def test_subscription_requires_dtype_and_lanes(self, params):
        with pytest.raises(TypeError, match="Vector\\[dtype, lanes\\]"):
            Vector[params]

    @pytest.mark.parametrize("dtype", [None, float, Numeric, Vector, [Float32]])
    def test_specialization_rejects_invalid_dtype(self, dtype):
        with pytest.raises(TypeError, match="concrete Numeric"):
            Vector[dtype, 4]

    @pytest.mark.parametrize("lanes", [0, -1, True, 4.0, (4, 0), [4, True], ((2, 3.0),)])
    def test_specialization_rejects_invalid_lanes(self, lanes):
        # Check validation even after a colliding cache key has been populated.
        Vector[Float32, 1]
        Vector[Float32, 4]
        with pytest.raises(TypeError, match="positive integer"):
            VectorAlias(Float32, lanes)

    def test_specialized_type_cannot_be_respecialized(self):
        with pytest.raises(TypeError, match="already specialized"):
            Float32x4[Int32, 8]

    @pytest.mark.parametrize("shape", [4, (2, 2), ((2, 2),)])
    def test_cached_class_does_not_cache_mlir_context(self, shape):
        alias = Vector[Float32, shape]
        with ir.Context() as first, ir.Location.unknown():
            first_type = alias.ir_type
            assert first_type.context is first
        with ir.Context() as second, ir.Location.unknown():
            assert Vector[Float32, shape] is alias
            assert alias.ir_type.context is second
            assert alias.ir_type != first_type

    def test_specialization_preserves_instance_indexing_and_ir_reconstruction(self):
        def body():
            alias = Vector[Uint32, 4]
            value = alias([0, 1, 2, 0xFFFFFFFF])
            assert len(list(value)) == 4
            assert isinstance(value[-1], Uint32)
            with pytest.raises(IndexError):
                value[4]
            rebuilt = construct_from_ir_values(alias, alias, extract_to_ir_values(value))
            assert type(rebuilt) is alias
            assert rebuilt.dtype is Uint32 and rebuilt.shape == (4,)

        run(body)

    @pytest.mark.parametrize(
        "shape, canonical, name, numel",
        [
            (4, (4,), "Float32x4", 4),
            ((4,), (4,), "Float32x4", 4),
            ([4], (4,), "Float32x4", 4),
            ((2, 2), (2, 2), "Vector[Float32, (2, 2)]", 4),
            (((2, 2),), ((2, 2),), "Vector[Float32, ((2, 2),)]", 4),
            ((2, (1, 2)), (2, (1, 2)), "Vector[Float32, (2, (1, 2))]", 4),
            ([2, [1, 2]], (2, (1, 2)), "Vector[Float32, (2, (1, 2))]", 4),
        ],
    )
    def test_shape_specialization_name_construction_and_ir_round_trip(self, shape, canonical, name, numel):
        target = fx.Vector[fx.Float32, shape]
        assert target is fx.VectorAlias(fx.Float32, canonical)
        assert target.__name__ == name

        def body():
            assert target.ir_type == fx.Vector.make_type(shape, fx.Float32)
            assert tuple(ir.VectorType(target.ir_type).shape) == (numel,)
            values = (
                target(1.0),
                target([1.0] * numel),
                target.from_elements([1.0] * numel),
                target.filled(shape, 1.0, fx.Float32),
                target(fx.Vector.filled(numel, 1.0, fx.Float32)),
            )
            for value in values:
                assert type(value) is target
                assert value.shape == canonical and value.numel == numel
                rebuilt = construct_from_ir_values(target, value, extract_to_ir_values(value))
                assert type(rebuilt) is target and rebuilt.shape == canonical
                rebuilt = construct_from_ir_values(target, target, extract_to_ir_values(value))
                assert type(rebuilt) is target and rebuilt.shape == canonical

        run(body)

    def test_shape_cache_preserves_structure_and_copies_lists(self):
        assert fx.Vector[fx.Float32, 4] is fx.Vector[fx.Float32, (4,)] is Float32x4
        types = (Float32x4, fx.Vector[fx.Float32, (2, 2)], fx.Vector[fx.Float32, ((2, 2),)])
        assert len(set(types)) == len({t.__name__ for t in types}) == 3
        shape = [2, [1, 2]]
        target = fx.Vector[fx.Float32, shape]
        shape[1][1] = 3
        assert target is fx.Vector[fx.Float32, (2, (1, 2))]
        assert target is not fx.Vector[fx.Float32, shape]

    @pytest.mark.parametrize("shape", [(), [], ((),), ((), 2), (2, []), [2, [1, []]]])
    def test_specialization_rejects_empty_shape_nodes(self, shape):
        with pytest.raises(TypeError, match="non-empty at every level"):
            fx.Vector[fx.Float32, shape]
        with pytest.raises(TypeError, match="non-empty at every level"):
            fx.VectorAlias(fx.Float32, shape)

    def test_nested_shape_indexing_and_constructor_checks(self):
        target = fx.Vector[fx.Float32, (2, (1, 2))]

        def body():
            value = target([1.0, 2.0, 3.0, 4.0])
            assert type(value[1, (0, 1)]) is fx.Float32
            assert value[None, (0, None)].shape == (2, (2,))
            assert target.zeros_like(value).shape == value.shape
            with pytest.raises(ValueError, match="expects shape"):
                target(value, shape=(4,))
            with pytest.raises(ValueError, match="expects dtype"):
                target(value, dtype=fx.Int32)
            with pytest.raises(ValueError, match="elements"):
                target([1.0, 2.0])

        run(body)

    def test_alias_is_specialized_subclass(self):
        from flydsl.expr.typing import Float32x4

        assert issubclass(Float32x4, Vector)

        def body():
            _assert_alias_ir_type(Float32x4, (4,), Float32)

        run(body)

    def test_alias_exported_from_package(self):
        import flydsl.expr as fx

        assert fx.Float32x4 is Float32x4

        def body():
            _assert_alias_ir_type(fx.BFloat16x8, (8,), BFloat16)
            _assert_alias_ir_type(fx.Int8x16, (16,), Int8)

        run(body)

    def test_make_type_matches_plain_vector(self):
        from flydsl.expr.typing import Float16x8

        def body():
            assert Float32x4.make_type(4, Float32) == Vector.make_type(4, Float32)
            assert Float16x8.make_type(8, Float16) == Vector.make_type(8, Float16)

        run(body)

    def test_construct_enforces_fixed_shape_and_dtype(self):
        from flydsl.expr.typing import Float32x2

        def body():
            v = Float32x4.filled(4, 1.0, Float32)
            assert isinstance(v, Float32x4)
            assert v.dtype is Float32
            assert v.shape == (4,)
            with pytest.raises(ValueError):
                # value has 4 elements but the alias fixes the shape to (2,)
                Float32x2(v.ir_value())
            with pytest.raises(ValueError):
                Float32x4(v.ir_value(), dtype=Float16)

        run(body)

    def test_construct_accepts_matching_dtype_keyword(self):
        def body():
            v = Float32x4(Vector.filled(4, 1.0, Float32).ir_value(), dtype=Float32)
            assert isinstance(v, Float32x4)
            assert v.dtype is Float32
            assert v.shape == (4,)

        run(body)

    def test_construct_from_scalar_splat(self):
        from flydsl.expr.typing import Int8x16

        def body():
            f32_vec = Float32x4(1.0)
            assert isinstance(f32_vec, Float32x4)
            assert f32_vec.dtype is Float32
            assert f32_vec.shape == (4,)

            i8_vec = Int8x16(7)
            assert isinstance(i8_vec, Int8x16)
            assert i8_vec.dtype is Int8
            assert i8_vec.shape == (16,)

        run(body)

    def test_construct_from_typed_list_elements(self):
        from flydsl.expr.typing import Int32x4

        def body():
            f32_vec = Float32x4([Float32(0.0), Float32(1.0), Float32(2.0), Float32(3.0)])
            assert isinstance(f32_vec, Float32x4)
            assert f32_vec.dtype is Float32
            assert f32_vec.shape == (4,)

            i32_vec = Int32x4([i for i in range(4)])
            assert isinstance(i32_vec, Int32x4)
            assert i32_vec.dtype is Int32
            assert i32_vec.shape == (4,)

        run(body)

    def test_construct_from_literal_list_uses_alias_dtype(self):
        from flydsl.expr.typing import Int8x16

        def body():
            f32_vec = Float32x4([0, 1, 2, 3])
            assert isinstance(f32_vec, Float32x4)
            assert f32_vec.dtype is Float32
            assert f32_vec.shape == (4,)

            i8_vec = Int8x16([i for i in range(16)])
            assert isinstance(i8_vec, Int8x16)
            assert i8_vec.dtype is Int8
            assert i8_vec.shape == (16,)

        run(body)

    def test_construct_from_typed_tuple_elements(self):
        from flydsl.expr.typing import Float16x8

        def body():
            v = Float16x8(tuple(Float16(i) for i in range(8)))
            assert isinstance(v, Float16x8)
            assert v.dtype is Float16
            assert v.shape == (8,)

        run(body)


class TestVectorSpecialization:
    """When a specialized Vector becomes plain, and how reconstruction restores it."""

    @pytest.mark.parametrize(
        "operation",
        [
            pytest.param(lambda v: v + 1.0, id="add"),
            pytest.param(lambda v: -v, id="negate"),
            pytest.param(abs, id="abs"),
            pytest.param(lambda v: v.reshape(v.shape), id="same-shape-reshape"),
            pytest.param(lambda v: v.bitcast(v.dtype), id="same-dtype-bitcast"),
            pytest.param(lambda v: v[None,], id="tuple-slice"),
            pytest.param(lambda v: v.shuffle(v, [0, 1, 2, 3]), id="shuffle"),
            pytest.param(lambda v: (v > 0.0).select(v, v), id="vector-select"),
            pytest.param(fmath.sqrt, id="sqrt"),
            pytest.param(lambda v: fx.min(v, v), id="min"),
            pytest.param(lambda v: fx.full_like(v, 0.0), id="full-like"),
            pytest.param(fx.zeros_like, id="zeros-like"),
            pytest.param(lambda v: fx.Vector(v, v.shape, v.dtype), id="base-constructor"),
        ],
    )
    def test_same_shape_and_dtype_do_not_imply_specialized_result(self, operation):
        def body():
            value = Float32x4(1.0)
            result = operation(value)
            assert type(value) is Float32x4
            assert type(result) is fx.Vector
            assert result.dtype is fx.Float32 and result.shape == (4,)
            assert type(Float32x4(result)) is Float32x4

        run(body)

    @pytest.mark.parametrize(
        "operation",
        [
            pytest.param(lambda v: +v, id="unary-plus"),
            pytest.param(lambda v: v.ir_value(), id="ir-value"),
            pytest.param(lambda v: v.to(v.dtype), id="same-dtype-to"),
            pytest.param(lambda v: v.to(ir.Value), id="to-ir-value"),
            pytest.param(lambda v: v.broadcast_to(v.shape), id="same-shape-broadcast"),
            pytest.param(lambda v: v[None], id="none-index"),
            pytest.param(lambda v: fx.Vector.__coerce__(v), id="base-coercion"),
            pytest.param(lambda v: fx.min(v), id="single-operand-min"),
        ],
    )
    def test_identity_operations_preserve_specialization(self, operation):
        def body():
            value = Float32x4(1.0)
            assert operation(value) is value

        run(body)

    def test_type_and_shape_changing_operations_return_plain_vectors(self):
        def body():
            value = Float32x4(1.0)
            for result, dtype, shape in (
                (value.to(fx.Float16), fx.Float16, (4,)),
                (value > 0.0, fx.Boolean, (4,)),
                (value.reshape((2, 2)), fx.Float32, (2, 2)),
                (value.broadcast_to((2, 4)), fx.Float32, (2, 4)),
                (value.bitcast(fx.Int8), fx.Int8, (16,)),
            ):
                assert type(result) is fx.Vector
                assert result.dtype is dtype and result.shape == shape
            assert type(value[0]) is fx.Float32
            assert type(value.reduce("add")) is fx.Float32
            assert type(Float32x4.filled_like(value, 0.0)) is Float32x4
            assert type(Float32x4.from_elements([1.0] * 4, fx.Float32)) is Float32x4

        run(body)

    def test_python_and_inline_jit_annotations_do_not_coerce_vectors(self):
        def identity(value: fx.Vector) -> fx.Vector:
            return value

        @flyc.jit
        def jit_identity(value: fx.Vector) -> fx.Vector:
            return value

        @flyc.jit
        def annotated_add(value: Float32x4) -> Float32x4:
            return value + 1.0

        @flyc.jit
        def annotated_identity(value: Float32x4) -> Float32x4:
            return value

        def body():
            value = Float32x4(1.0)
            assert identity(value) is value
            assert jit_identity(value) is value
            result = annotated_add(value)
            assert type(result) is fx.Vector
            assert annotated_identity(result) is result
            assert type(annotated_identity(fx.Vector[fx.Float32, 2](0.0))) is fx.Vector[fx.Float32, 2]

        run(body)

    def test_kernel_boundary_preserves_actual_vector_class_but_struct_uses_field_type(self):
        Generic = fx.Struct["value" : fx.Vector]
        Specialized = fx.Struct["value":Float32x4]

        @flyc.kernel
        def kernel(value: fx.Vector, generic: Generic, specialized: Specialized):
            assert type(value) is Float32x4
            assert type(generic.value) is fx.Vector
            assert type(specialized.value) is Float32x4

        def body():
            value = Float32x4(1.0)
            assert Generic(value).value is value
            kernel(value, Generic(value), Specialized(value)).launch(grid=1, block=1)

        text = source_ir(body)
        assert "gpu.func" in text and "vector<4xf32>" in text

    def test_ir_metadata_cannot_recover_alias_signedness_or_logical_shape(self):
        def body():
            value = fx.Vector[fx.Uint32, 4](1)
            result = operator.add(value, value)
            assert type(result) is fx.Vector and result.dtype is fx.Uint32
            # Fetch the raw result to exercise reconstruction without wrapper metadata.
            raw = result.owner.results[0]
            assert type(raw) is fx.Vector
            assert raw.dtype is fx.Int32
            assert type(fx.as_dsl_value(raw)) is fx.Vector
            recovered = fx.as_dsl_value(raw, value)
            assert type(recovered) is type(value) and recovered.dtype is fx.Uint32

            shaped = value.reshape((2, 2))
            result = operator.add(shaped, shaped)
            assert result.shape == (2, 2) and result.dtype is fx.Uint32
            raw = result.owner.results[0]
            assert raw.shape == (4,)
            recovered = construct_from_ir_values(type(shaped), shaped, [raw])
            assert recovered.shape == (2, 2) and recovered.dtype is fx.Uint32
            assert extract_to_ir_values(value)[0] is value
            packed = fx.Vector[fx.Float16, 2](1.0)
            assert type(fx.shuffle_xor(packed, 1, 64)) is fx.Vector

        run(body)

    def test_dynamic_regions_restore_entry_class_while_static_loop_keeps_body_result(self):
        def body(n: fx.Int32):
            value = Float32x4(1.0)
            for _ in range(n):
                assert type(value) is Float32x4
                value = value + 1.0
                assert type(value) is fx.Vector
            assert type(value) is Float32x4

            if n > 0:
                value = value + 1.0
                assert type(value) is fx.Vector
            assert type(value) is Float32x4

            count = fx.Int32(0)
            while count < n:
                value = value + 1.0
                assert type(value) is fx.Vector
                count = count + 1
            assert type(value) is Float32x4

            for _ in fx.range_constexpr(1):
                value = value + 1.0
            assert type(value) is fx.Vector

        text = source_ir(body, 2)
        assert all(op in text for op in ("scf.for", "scf.if", "scf.while"))

    def test_scalar_selection_and_dynamic_conditional_use_true_branch_template(self):
        def body(cond: fx.Boolean):
            specialized = Float32x4(1.0)
            generic = specialized + 1.0
            assert type(cond.select(specialized, generic)) is Float32x4
            assert type(cond.select(generic, specialized)) is fx.Vector
            picked = specialized if cond else generic
            assert type(picked) is Float32x4
            picked = generic if cond else specialized
            assert type(picked) is fx.Vector

        run(body, True)

    def test_nested_shape_survives_kernel_and_loop_reconstruction(self):
        target = fx.Vector[fx.Float32, (2, (1, 2))]

        @flyc.kernel
        def kernel(value: fx.Vector, count: fx.Int32):
            assert type(value) is target and value.shape == (2, (1, 2))
            for _ in range(count):
                value = value + 1.0
            assert type(value) is target and value.shape == (2, (1, 2))

        def body():
            kernel(target(1.0), fx.Int32(2)).launch(grid=1, block=1)

        source_ir(body)


class TestProtocol:
    def test_extract_to_ir_values_roundtrip(self):
        def body():
            values = vec(Float32).__extract_to_ir_values__()
            assert len(values) == 1
            reconstructed = Vector.__construct_from_ir_values__(values)
            assert isinstance(reconstructed, ir.Value)

        run(body)

    def test_hash(self):
        """Vector must be hashable since __eq__ is overridden."""

        def body():
            h = hash(vec(Float32))
            assert isinstance(h, int)

        run(body)


# ###########################################################################
# Part 2 — Compile-time and run-time values
#   (docs/language/arithmetic_types.md → ## Compile-time and run-time values)
# ###########################################################################


class TestCompileTimeVsRuntime:
    """Arithmetic preserves the compile-time property (spec: "Compile-time and
    run-time values"): compile-time ⊕ compile-time folds to a compile-time
    value; contact with a run-time value yields a run-time value."""

    def test_const_op_const_stays_compile_time(self):
        def body():
            r = fx.Int32(3) + fx.Int32(4)
            assert r.is_static()
            assert int(r) == 7

        run(body)

    def test_const_op_runtime_becomes_runtime(self):
        def body(n: fx.Int32):
            r = fx.Int32(3) + n
            assert not r.is_static()

        run(body, 4)

    def test_runtime_op_runtime_stays_runtime(self):
        def body(a: fx.Int32, b: fx.Int32):
            assert not (a + b).is_static()

        run(body, 3, 4)


class TestIntegerWrapAround:
    """Constructing or folding an integer reduces it mod 2**width (spec:
    "Compile-time and run-time values" → integer wrap-around), so the folded
    result matches what the equivalent run-time op would compute."""

    @pytest.mark.parametrize(
        "dtype, value, expected",
        [
            (fx.Uint32, 2**32 + 5, 5),
            (fx.Uint32, -1, 0xFFFFFFFF),
            (fx.Int32, 2**31, -(2**31)),
            (fx.Uint64, 2**64 + 5, 5),  # above every machine integer
            (fx.Uint64, -1, 0xFFFFFFFFFFFFFFFF),
            (fx.Int64, 2**63, -(2**63)),
            (fx.Int8, 200, -56),
            (fx.Int4, 20, 4),  # no numpy dtype
            (fx.Uint128, 2**128 + 9, 9),  # no numpy dtype
        ],
    )
    def test_python_int_wraps_to_width(self, dtype, value, expected):
        def body():
            r = dtype(value)
            assert r.is_static()
            assert int(r) == expected

        run(body)

    @pytest.mark.parametrize(
        "op, rhs, expected",
        [
            (operator.add, 2, 1),
            (operator.sub, -2, 1),
            (operator.mul, 3, 0xFFFFFFFFFFFFFFFD),
        ],
    )
    def test_uint64_fold_wraps_like_uint32(self, op, rhs, expected):
        """The 64-bit static fold must not overflow where the 32-bit one wraps."""

        def body():
            lhs = fx.Uint64(0xFFFFFFFFFFFFFFFF)
            assert int(op(fx.Uint32(0xFFFFFFFF), fx.Uint32(rhs))) == expected & 0xFFFFFFFF
            r = op(lhs, fx.Uint64(rhs))
            assert r.is_static()
            assert int(r) == expected

        run(body)

    @pytest.mark.parametrize(
        "src, dst, value, expected",
        [
            (fx.Uint32, fx.Uint64, 7, 7),
            (fx.Int32, fx.Uint8, -1, 255),  # sign-extend, then truncate
            (fx.Int8, fx.Uint32, -1, 0xFFFFFFFF),
            (fx.Uint64, fx.Uint32, 2**40 + 3, 3),
            (fx.Uint128, fx.Uint64, 2**100 + 7, 7),  # source has no numpy dtype
            (fx.Uint64, fx.Int4, 20, 4),  # destination has no numpy dtype
        ],
    )
    def test_static_narrowing_truncates(self, src, dst, value, expected):
        def body():
            r = dst(src(value))
            assert r.is_static()
            assert int(r) == expected

        run(body)

    def test_boolean_is_not_reduced_to_minus_one(self):
        """``Boolean`` is width 1 and signed; reducing it would map True to -1."""

        def body():
            assert int(fx.Boolean(True)) == 1
            assert int(fx.Boolean(5)) == 1
            assert int(fx.Boolean(False)) == 0

        run(body)


class TestWideIntegerConstants:
    """An unsigned constant at or above ``2**63`` must reach the IR with its
    bits intact — ``ir.IntegerAttr`` takes a signed C integer for widths up to
    64, so it has to be reinterpreted host-side first."""

    KEY = 0x9E3779B97F4A7C15
    KEY_AS_SIGNED = KEY - (1 << 64)

    def test_uint64_constant_materializes(self):
        def body():
            fx.Uint64(self.KEY).ir_value()

        assert f"arith.constant {self.KEY_AS_SIGNED} : i64" in source_ir(body)

    def test_all_ones_uint64_constant_materializes(self):
        def body():
            fx.Uint64(0xFFFFFFFFFFFFFFFF).ir_value()

        assert "arith.constant -1 : i64" in source_ir(body)

    def test_arith_const_helpers_accept_wide_unsigned(self):
        from flydsl.expr.utils.arith import arith_const, constant, constant_vector

        def body():
            arith_const(self.KEY, ir.IntegerType.get_signless(64))
            constant(self.KEY, type=ir.IntegerType.get_signless(64))
            constant_vector(self.KEY, ir.VectorType.get([2], ir.IntegerType.get_signless(64)))

        text = source_ir(body)
        assert f"arith.constant {self.KEY_AS_SIGNED} : i64" in text
        assert f"dense<{self.KEY_AS_SIGNED}> : vector<2xi64>" in text

    def test_narrower_and_wider_constants_are_unchanged(self):
        """Regression guard: only the i64 path needed reinterpretation."""
        from flydsl.expr.utils.arith import arith_const

        def body():
            arith_const(0xFFFFFFFF, ir.IntegerType.get_signless(32))
            arith_const(-1, ir.IntegerType.get_signless(64))
            arith_const(0xD2E7470EE14C6C93, ir.IntegerType.get_signless(128))
            arith_const(5, ir.IndexType.get())

        text = source_ir(body)
        assert "arith.constant -1 : i32" in text
        assert "arith.constant -1 : i64" in text
        assert "arith.constant 15197193596820024467 : i128" in text
        assert "arith.constant 5 : index" in text


class TestCompileTimeAsPython:
    """A compile-time ``Numeric`` is usable wherever Python expects a value; a
    run-time one raises when forced to Python."""

    def test_int_and_bool_and_if(self):
        def body():
            assert int(Int32(5)) == 5
            assert bool(Boolean(True)) is True
            if Int32(1):
                pass
            else:
                raise AssertionError("compile-time truthiness failed")

        run(body)

    def test_runtime_forced_to_python_raises(self):
        def body(n: fx.Int32):
            with pytest.raises(RuntimeError):
                int(n)

        run(body, 5)


# ###########################################################################
# Part 3 — Type interoperability
#   (docs/language/arithmetic_types.md → ## Type interoperability)
# ###########################################################################


# ── Operand normalization ───────────────────────────────────────────────────


class TestNormalizationEdges:
    """Operand-normalization corners from the spec that the core lattice test
    (compact table) does not reach."""

    def test_big_int_literal_enters_as_int64(self):
        """A Python int outside the Int32 range normalizes to Int64."""

        def body():
            assert dtype_of(Int32(3) + 5_000_000_000) is Int64

        run(body)

    def test_small_int_literal_enters_as_int32(self):
        def body():
            assert dtype_of(Int32(3) + 2) is Int32

        run(body)

    def test_bool_shift_stays_boolean(self):
        """Per the spec, a Boolean in a shift stays Boolean."""

        def body():
            r = Boolean(True) << Boolean(True)
            assert dtype_of(r) is Boolean

        run(body)


class TestOperandKindIndependence:
    """Same op on the same dtypes yields the same result dtype whether operands
    are scalar, vector, or Python literals, in either order."""

    CASES = [
        (operator.add, fx.Int32, fx.Float32, fx.Float32),
        (operator.add, fx.Float16, fx.Int64, fx.Float64),
        (operator.mul, fx.Uint32, fx.Int32, fx.Uint32),
        (operator.truediv, fx.Int32, fx.Int32, fx.Float32),
        (operator.lt, fx.Int32, fx.Float32, fx.Boolean),
    ]

    @pytest.mark.parametrize("op,a,b,expected", CASES)
    def test_all_kinds_agree(self, op, a, b, expected):
        def body():
            _assert_result_types(op, a, b, expected, operand_kinds=_ALL_KIND_OPERANDS)

        run(body)

    def test_python_literal_operands(self):
        """Literals enter the lattice by DSL type: int→Int32, float→Float32."""

        def body():
            # Int32 vector + python float → Float32
            assert dtype_of(_vector(fx.Int32) + 1.0) is fx.Float32
            # Float32 vector + python int → Float32
            assert dtype_of(_vector(fx.Float32) + 1) is fx.Float32
            # scalar Int32 + python float → Float32
            assert dtype_of(_scalar(fx.Int32) + 1.0) is fx.Float32

        run(body)


# ── Common type ─────────────────────────────────────────────────────────────


class TestCommonTypeLattice:
    @pytest.mark.parametrize("a", CORE, ids=lambda t: t.__name__)
    def test_arith_result_matches_spec_scalar_and_vector(self, a):
        """`+` result equals Table A with bool pre-widened to i32, for BOTH the
        scalar and vector operator paths (operand-kind independence + the single
        shared lattice)."""

        def body():
            for b in CORE:
                expected = _expected_common_type(_widen_bool(a), _widen_bool(b))
                _assert_result_types(operator.add, a, b, expected)

        run(body)


class TestDynamicScalarInterop:
    """Dynamic scalar operands use the same type interop rules as the spec table.

    These cases keep coverage for widths outside the compact core table without
    maintaining a second type-rule test file, and exercise the promotion path
    with run-time operands (jit parameters).
    """

    @pytest.mark.parametrize(
        "ty",
        [
            fx.Int8,
            fx.Int16,
            fx.Uint8,
            fx.Uint16,
            fx.Int32,
            fx.Int64,
            fx.Uint32,
            fx.Uint64,
            fx.Int128,
            fx.Uint128,
        ],
        ids=lambda t: t.__name__,
    )
    def test_same_type_stays_narrow(self, ty):
        assert dynamic_binop(ty, ty, operator.add)[0] is ty
        assert dynamic_binop(ty, ty, operator.mul)[0] is ty

    @pytest.mark.parametrize(
        "a,b,expected",
        [
            (fx.Int8, fx.Int16, fx.Int16),
            (fx.Int8, fx.Int32, fx.Int32),
            (fx.Int16, fx.Int64, fx.Int64),
            (fx.Uint8, fx.Uint16, fx.Uint16),
            (fx.Uint16, fx.Uint64, fx.Uint64),
            (fx.Int32, fx.Int128, fx.Int128),
            (fx.Int64, fx.Int128, fx.Int128),
            (fx.Uint32, fx.Uint128, fx.Uint128),
        ],
        ids=lambda t: t.__name__,
    )
    def test_same_sign_wider_wins(self, a, b, expected):
        assert dynamic_binop(a, b, operator.add)[0] is expected
        assert dynamic_binop(b, a, operator.add)[0] is expected

    @pytest.mark.parametrize(
        "a,b,expected",
        [
            (fx.Int32, fx.Uint32, fx.Uint32),
            (fx.Int32, fx.Uint64, fx.Uint64),
            (fx.Int64, fx.Uint32, fx.Int64),
            (fx.Int8, fx.Uint16, fx.Uint16),
            (fx.Int16, fx.Uint8, fx.Int16),
            (fx.Int128, fx.Uint128, fx.Uint128),
            (fx.Int128, fx.Uint64, fx.Int128),
            (fx.Int128, fx.Uint32, fx.Int128),
            (fx.Uint128, fx.Int32, fx.Uint128),
            (fx.Uint128, fx.Int64, fx.Uint128),
        ],
        ids=lambda t: t.__name__,
    )
    def test_mixed_sign(self, a, b, expected):
        assert dynamic_binop(a, b, operator.add)[0] is expected
        assert dynamic_binop(b, a, operator.add)[0] is expected

    def test_python_int_literal_enters_as_int32(self):
        assert dynamic_literal_binop(fx.Int8, 5, operator.add) is fx.Int32

    def test_int128_plus_float64_uses_float64(self):
        assert dynamic_binop(fx.Int128, fx.Float64, operator.add)[0] is fx.Float64
        assert dynamic_binop(fx.Float64, fx.Int128, operator.add)[0] is fx.Float64

    def test_int128_truediv_lifts_to_float64(self):
        assert dynamic_binop(fx.Int128, fx.Int128, operator.truediv)[0] is fx.Float64

    def test_int128_floordiv_stays_integer(self):
        assert dynamic_binop(fx.Int128, fx.Int128, operator.floordiv)[0] is fx.Int128


# ── Result type ─────────────────────────────────────────────────────────────


class TestOperationResultType:
    @pytest.mark.parametrize(
        "op", [operator.add, operator.sub, operator.mul, operator.floordiv, operator.mod, operator.pow]
    )
    @pytest.mark.parametrize("ty", _ARITH_SAME, ids=lambda t: t.__name__)
    def test_arith_keeps_common_type(self, op, ty):
        """`+ - * // % **` all keep the common type `C` (spec result-type table)."""

        def body():
            _assert_result_types(op, ty, ty, ty)

        run(body)

    @pytest.mark.parametrize("ty", _ARITH_SAME, ids=lambda t: t.__name__)
    def test_truediv_result(self, ty):
        def body():
            _assert_result_types(operator.truediv, ty, ty, _TRUEDIV_EXPECTED[ty])

        run(body)

    @pytest.mark.parametrize("op", [operator.lt, operator.le, operator.gt, operator.ge, operator.eq, operator.ne])
    @pytest.mark.parametrize("ty", [fx.Int32, fx.Uint32, fx.Float32], ids=lambda t: t.__name__)
    def test_comparison_returns_boolean(self, op, ty):
        def body():
            _assert_result_types(op, ty, ty, fx.Boolean)

        run(body)

    @pytest.mark.parametrize("op", [operator.and_, operator.or_, operator.xor, operator.lshift, operator.rshift])
    @pytest.mark.parametrize("ty", _INT_TYPES, ids=lambda t: t.__name__)
    def test_bitwise_shift_keeps_int_type(self, op, ty):
        def body():
            _assert_result_types(op, ty, ty, ty)

        run(body)

    @pytest.mark.parametrize("op", [operator.and_, operator.or_, operator.xor, operator.lshift, operator.rshift])
    @pytest.mark.parametrize("ty", _FLOAT_TYPES, ids=lambda t: t.__name__)
    def test_bitwise_shift_on_float_raises(self, op, ty):
        """Bitwise/shift on a float common type raises TypeError for BOTH paths
        (previously the vector path emitted invalid IR)."""

        def body():
            _assert_raises(op, ty, ty)

        run(body)

    @pytest.mark.parametrize("op", [operator.and_, operator.or_, operator.xor, operator.lshift, operator.rshift])
    @pytest.mark.parametrize(
        "a,b",
        _INT_FLOAT_PAIRS,
        ids=[f"{a.__name__}-{b.__name__}" for a, b in _INT_FLOAT_PAIRS],
    )
    def test_bitwise_shift_on_int_float_common_type_raises(self, op, a, b):
        def body():
            _assert_raises(op, a, b, operand_kinds=_ALL_KIND_OPERANDS)

        run(body)


class TestBoolArithmetic:
    @pytest.mark.parametrize("op", [operator.add, operator.sub, operator.mul])
    def test_bool_arith_widens_to_int32(self, op):
        def body():
            _assert_result_types(op, fx.Boolean, fx.Boolean, fx.Int32)

        run(body)

    def test_bool_comparison_stays_boolean(self):
        def body():
            _assert_result_types(operator.lt, fx.Boolean, fx.Boolean, fx.Boolean)

        run(body)

    @pytest.mark.parametrize("op", [operator.and_, operator.or_, operator.xor])
    def test_bool_bitwise_stays_boolean(self, op):
        def body():
            _assert_result_types(op, fx.Boolean, fx.Boolean, fx.Boolean)

        run(body)


class TestIntermediateType:
    def test_comparison_uses_common_type_before_compare(self):
        """`Int32 < Float32`: intermediate is f32 (common type), result is bool.

        The integer operand is cast (sitofp) to f32 and the comparison is cmpf.
        """
        result_dtype, ir_text = dynamic_binop(fx.Int32, fx.Float32, operator.lt)
        assert result_dtype is fx.Boolean
        assert "arith.sitofp" in ir_text  # int → f32 intermediate cast
        assert "arith.cmpf" in ir_text  # compared as f32
