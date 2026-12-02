#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Tests for the behavior ``docs/language/control_flow.md`` describes.

Which ``if`` / ``for`` / ``while`` statements and conditional expressions run while tracing
and which become runtime branches and loops, which names a runtime branch or loop carries
and what they hold, and the jumps a runtime branch or loop does not support. Keep the two in
sync when either changes.

    Part 1  →  ## Names across a runtime branch or loop
    Part 2  →  ## Which statements run at runtime                 (const_expr)
    Part 3  →  ## Runtime `if`                                    (conditions; and, or and not)
    Part 4  →  ## Runtime `if`                                    (conditional expressions)
    Part 5  →  ## Loops                                           (fx.range; loop index and carried values)
    Part 6  →  ## Loops                                           (while)
    Part 7  →  ## `break`, `continue`, `return` and `else`
    Part 8  →  ## Comprehensions
    Part 9  →  # Control Flow                                     (introduction: helper functions)

Each rule is checked once, at the lowest tier that observes it. L0 and L1a cases run the AST
rewriters or trace through ``@flyc.jit`` and check the emitted IR and the values seen while
tracing. L2 cases check what only a run shows, the value each path leaves: their kernels give
each thread a different trip count or branch, so one launch covers a branch taken and not
taken, or a loop that runs zero and several times. The markers select the matching harness in
``conftest.py``. GPU availability is checked only by the L2 cases.
"""

import ast
import inspect
import sys
import types
from textwrap import dedent
from types import SimpleNamespace

import pytest
from lang_utils import source_ir

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, func, scf
from flydsl._mlir.ir import Context, FunctionType, InsertionPoint, IntegerType, Location, Module
from flydsl._mlir.passmanager import PassManager
from flydsl.compiler.ast_rewriter import ASTRewriter, InsertEmptyYieldForSCFFor
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.meta import capture_user_location, tracing_context
from flydsl.expr.numeric import Boolean, Int32, Int64, Uint32
from flydsl.expr.utils.arith import arith_const

try:
    import torch
except ImportError:
    torch = None

pytestmark = pytest.mark.l1a_compile_no_target_dialect

requires_gpu = pytest.mark.skipif(torch is None or not torch.cuda.is_available(), reason="requires GPU")


# ###########################################################################
# Shared fixtures & helpers
#   (docs/language/control_flow.md → helpers reused across the parts)
# ###########################################################################


_THREADS = 64


def _row(out, tid, width):
    """The pointer to thread ``tid``'s ``width`` int32 outputs in ``out``."""
    return out.iter + tid * width


def _device_rows(body, n, width):
    """Run ``body(out, n)`` as one block of ``_THREADS`` threads; return each thread's ``width`` outputs."""
    kernel = flyc.kernel(body)

    @flyc.jit
    def launch(out: fx.Tensor, n: fx.Int32):
        kernel(out, n).launch(grid=(1, 1, 1), block=(_THREADS, 1, 1))

    out = torch.zeros(_THREADS * width, dtype=torch.int32, device="cuda")
    launch(out, n)
    torch.cuda.synchronize()
    return out.view(_THREADS, width).tolist()


def _passed_out(src):
    """Run every rewriter over the function in `src`; return {dispatch: names it passes out}, a reused loop index
    under its own name."""
    node = ast.parse(dedent(src)).body[0]
    ctx = types.SimpleNamespace(python_globals={}, filename="<t>")
    for ctor in ASTRewriter.transformers:
        node = ctor(context=ctx, first_lineno=0).visit(node)
    # __loop_carried_N = i carries a reused loop index i.
    carried = {
        a.targets[0].id: a.value.id
        for a in ast.walk(node)
        if isinstance(a, ast.Assign) and isinstance(a.targets[0], ast.Name) and isinstance(a.value, ast.Name)
    }
    out = {}
    for call in ast.walk(node):
        name = getattr(call.func, "id", None) if isinstance(call, ast.Call) else None
        if name in ("scf_if_dispatch", "scf_for_dispatch", "scf_while_dispatch"):
            kw = {k.arg: ast.literal_eval(k.value) for k in call.keywords if k.arg == "result_names"}
            out[name] = [
                carried.get(n, n) if n.startswith("__loop_carried_") else n for n in kw.get("result_names", ())
            ]
    return out


# ###########################################################################
# Part 1 — Names across a runtime branch or loop
#   (docs/language/control_flow.md → ## Names across a runtime branch or loop)
# ###########################################################################


# ── Which names are carried ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    "src, dispatch, names",
    [
        # Every form of assignment counts; the target of an `except ... as` is unbound after its handler, as in Python.
        (
            "def k(n, a, b, c, d, x, w, e, err, m, lst, obj, q):\n"
            " if n > 0:\n"
            "  a, (b, c) = f()\n"
            "  d += 1\n"
            "  x: int = 1\n"
            "  with f() as w:\n"
            "   pass\n"
            "  try:\n"
            "   pass\n"
            "  except E as e:\n"
            "   err = e\n"
            "  y = (m := f())\n"
            "  lst[0] = 1\n"
            "  obj.a = 1\n"
            "  q.append(1)\n"
            " return a, b, c, d, x, w, e, err, m, lst, obj, q\n",
            "scf_if_dispatch",
            ["a", "b", "c", "d", "x", "w", "err", "m", "lst", "obj", "q"],
        ),
        # The target of an enclosing Python loop is defined before the runtime loop in its body.
        ("def k(n):\n for t in (1,):\n  for i in range(n):\n   t = 2\n return t\n", "scf_for_dispatch", ["t"]),
        # A comprehension binds its target in its own scope: the block does not assign it.
        (
            "def k(n):\n for t in range_constexpr(1):\n  pass\n if n > 0:\n  v = [t for t in range_constexpr(2)]\n"
            " return t\n",
            "scf_if_dispatch",
            [],
        ),
        ("def k(n):\n acc = 0\n for i in range(n):\n  acc = acc + i\n", "scf_for_dispatch", ["acc"]),
    ],
)
def test_carried_names_are_assigned_before_the_block_and_inside_it(src, dispatch, names):
    assert sorted(_passed_out(src)[dispatch]) == sorted(names)


# ── What they hold ───────────────────────────────────────────────────────────


def _int_before_a_loop(n: fx.Int32):
    acc = 0
    for i in range(n):
        assert type(acc) is fx.Int32
        acc = acc + 1
    assert type(acc) is fx.Int32


def _float_before_a_loop(n: fx.Int32):
    acc = 0.0
    for i in range(n):
        acc = acc + 1.0
    assert type(acc) is fx.Float32


def _int_inside_a_container(n: fx.Int32):
    d = {"count": 0, "vec": [0, n]}
    for i in range(n):
        d = {"count": d["count"] + 1, "vec": [d["vec"][0] + 1, d["vec"][1]]}
    assert type(d["count"]) is fx.Int32 and type(d["vec"][0]) is fx.Int32


def _int_assigned_in_a_branch(n: fx.Int32):
    x = n
    if n > 0:
        x = 7
    assert type(x) is fx.Int32


def _raw_ir_value(n: fx.Int32):
    v = (n + 1).ir_value()
    if n > 0:
        v = v + n
    assert type(v) is fx.Int32


@pytest.mark.parametrize(
    "body",
    [_int_before_a_loop, _float_before_a_loop, _int_inside_a_container, _int_assigned_in_a_branch, _raw_ir_value],
)
def test_python_scalars_and_raw_ir_values_become_dsl_values(body):
    source_ir(body, 1)


@pytest.mark.parametrize(
    "make, leaves",
    [
        (lambda v: [v, v], 2),
        (lambda v: (v, v, v), 3),
        (lambda v: {"a": v, "b": v}, 2),
        (lambda v: SimpleNamespace(x=v, y=v), 2),
        (lambda v: [{"a": (v, v)}, [v], SimpleNamespace(s=v)], 4),
    ],
    ids=["list", "tuple", "dict", "namespace", "nested"],
)
def test_containers_are_carried_leaf_by_leaf(make, leaves):
    def body(n: fx.Int32):
        state = make(n)
        if n > 0:
            state = make(n + 1)
        assert type(state) is type(make(n))

    assert f"-> ({', '.join(['i32'] * leaves)})" in source_ir(body, 1)


def test_carried_vector_keeps_its_shape():
    """Regression for #734: a carried `(4, 1)` vector came back flat, and the next `+=` broadcast it."""

    def body(n: fx.Int32):
        acc = fx.Vector.filled((4, 1), 1.0, fx.Float32)
        for _ in range(1, n):
            acc += fx.Vector.filled((4, 1), 1.0, fx.Float32)
        assert acc.shape == (4, 1)

    source_ir(body, 2)


@pytest.mark.parametrize(
    "before, after",
    [
        (lambda n: n, lambda n: fx.Int64(n)),
        (lambda n: [n, n], lambda n: [n]),
        (lambda n: [n], lambda n: [fx.Int64(n)]),
        (lambda n: {"a": n, "b": n}, lambda n: {"a": n, "c": n}),
    ],
    ids=["dtype", "length", "element-dtype", "keys"],
)
def test_carried_value_keeps_its_type(before, after):
    def body(n: fx.Int32):
        x = before(n)
        if n > 0:
            x = after(n)
        assert x is not None

    with pytest.raises(TypeError, match="does not match the region entry"):
        source_ir(body, 1)


def _none_before_an_if(n: fx.Int32):
    x = None
    if n > 0:
        x = n
    assert x is not None


def _none_before_a_for(n: fx.Int32):
    x = None
    for i in range(n):
        x = i
    assert x is not None


def _none_before_a_while(n: fx.Int32):
    x = None
    while n > 0:
        x = n
    assert x is not None


@pytest.mark.parametrize("body", [_none_before_an_if, _none_before_a_for, _none_before_a_while])
def test_carried_name_cannot_start_as_none(body):
    with pytest.raises(TypeError, match="None"):
        source_ir(body, 1)


def test_starting_value_picked_by_a_conditional_expression_is_carried():
    def body(n: fx.Int32, HAS_BIAS: fx.Constexpr[bool]):
        acc = n if HAS_BIAS else fx.Int32(0)
        for k in range(n):
            acc = acc + k
        assert type(acc) is fx.Int32

    assert "-> (i32)" in source_ir(body, 1, False)


def _empty_for(n: fx.Int32):
    for i in range(n):
        pass


def _empty_while(n: fx.Int32):
    while n > 0:
        pass


@pytest.mark.parametrize("body, op", [(_empty_for, "scf.for"), (_empty_while, "scf.while")])
def test_loop_that_passes_out_nothing_has_no_results(body, op):
    (line,) = [line for line in source_ir(body, 1).splitlines() if op in line]
    assert line.lstrip().startswith(op), line


@pytest.mark.l2_device
@pytest.mark.rocm_lower
@requires_gpu
def test_containers_hold_each_leaf_of_the_path_taken():
    """A branch updating a list in place leaves the other path's list alone, and dict and namespace leaves land by
    key whatever order a branch or loop body lists them in."""

    def body(out: fx.Tensor, n: fx.Int32):
        t = fx.thread_idx.x
        lst = [t, t + 1]
        d = {"a": t * 10, "b": t * 100}
        if t < n:
            lst[0] = t + 7
            d = {"b": d["b"] + 2, "a": d["a"] + 1}
        s = SimpleNamespace(k=t, v=(t, [t]))
        for i in range(t):
            s = SimpleNamespace(v=(s.v[0] + 1, [s.v[1][0] + 2]), k=s.k + 3)
        w = (t, {"c": fx.Int32(0)})
        while w[0] < n:
            w = (w[0] + 1, {"c": w[1]["c"] + 5})
        row = _row(out, t, 8)
        for j, value in enumerate((lst[0], lst[1], d["a"], d["b"], s.k, s.v[0], s.v[1][0], w[1]["c"])):
            fx.generic_store(row + j, value)

    def expected(t, n):
        first, a, b = (t + 7, t * 10 + 1, t * 100 + 2) if t < n else (t, t * 10, t * 100)
        return [first, t + 1, a, b, t + 3 * t, t + t, t + 2 * t, 5 * max(n - t, 0)]

    assert _device_rows(body, 20, 8) == [expected(t, 20) for t in range(_THREADS)]


@pytest.mark.l2_device
@pytest.mark.rocm_lower
@requires_gpu
def test_nested_blocks_carry_names_through_each_other():
    """A name an inner block assigns is carried by every block around it."""

    def body(out: fx.Tensor, n: fx.Int32):
        t = fx.thread_idx.x
        acc = fx.Int32(0)
        k = t
        while k > 0:
            if k % 2 == 0:
                acc = acc + 10
            for i in range(k):
                acc = acc + 1
            k = k - n
        total = fx.Int32(0)
        for i in range(t % 4):
            x = fx.Int32(3)
            while x > 0:
                total = total + 1
                x = x - 1
        row = _row(out, t, 2)
        fx.generic_store(row, acc)
        fx.generic_store(row + 1, total)

    def expected(t, n):
        acc = sum(k + (10 if k % 2 == 0 else 0) for k in range(t, 0, -n))
        return [acc, 3 * (t % 4)]

    assert _device_rows(body, 3, 2) == [expected(t, 3) for t in range(_THREADS)]


# ###########################################################################
# Part 2 — const_expr
#   (docs/language/control_flow.md → ## Which statements run at runtime)
# ###########################################################################


def test_const_expr_imported_in_a_kernel_factory():
    """`const_expr` imported in the factory is a free variable of the kernel; rewriting it away rebuilds the kernel,
    which keeps its other free variables and its annotations, so `BLOCK` stays a `Constexpr` parameter."""

    def make_kernel(offset):
        from flydsl.expr import const_expr

        @flyc.kernel
        def kernel(n: fx.Int32, BLOCK: fx.Constexpr[int]):
            val = n
            if const_expr(BLOCK == 64):
                val = val + offset
            if const_expr(False):
                val = n
            assert type(val) is fx.Int32

        return kernel

    kernel = make_kernel(7)

    def body(n: fx.Int32):
        kernel(n, 64).launch(grid=(1, 1, 1), block=(64, 1, 1))

    assert "scf.if" not in source_ir(body, 1)


def test_const_expr_branch_names_are_defined_after_it():
    def body(n: fx.Int32, HAS_BIAS: fx.Constexpr[bool]):
        if const_expr(HAS_BIAS):
            bias = n + 1
        acc = n
        for i in range(n):
            if const_expr(HAS_BIAS):
                acc = acc + bias
        assert type(acc) is fx.Int32

    text = source_ir(body, 1, True)
    assert "scf.if" not in text and "scf.for" in text


def test_const_expr_on_a_runtime_value_raises():
    def body(n: fx.Int32):
        if const_expr(n > 0):
            pass

    with pytest.raises(RuntimeError, match="dynamic"):
        source_ir(body, 1)


# ###########################################################################
# Part 3 — if
#   (docs/language/control_flow.md → ## Runtime `if`)
# ###########################################################################


# ── Condition known while tracing ────────────────────────────────────────────


@pytest.mark.parametrize("dtype, picked", [("f32", "then"), ("bf16", "else")])
def test_known_condition_traces_only_the_picked_branch(dtype, picked):
    traced = []

    def body(n: fx.Int32, dtype: fx.Constexpr[str]):
        x = n
        if dtype == "f32":
            traced.append("then")
            x = n + 1
        else:
            traced.append("else")
            x = n + 2
        assert type(x) is fx.Int32

    assert "scf.if" not in source_ir(body, 1, dtype)
    assert traced == [picked]


# ── Runtime if ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("raw", [False, True], ids=["boolean", "raw-ir-value"])
def test_runtime_condition_traces_both_branches(raw):
    traced = []

    def body(n: fx.Int32):
        x = n
        if (n > 0).ir_value() if raw else n > 0:
            traced.append("then")
            x = n + 1
        else:
            traced.append("else")
            x = n + 2
        assert type(x) is fx.Int32

    text = source_ir(body, 1)
    assert traced == ["then", "else"]
    assert "scf.if" in text and "-> (i32)" in text


def _if_on_an_int(n: fx.Int32):
    x = n
    if n:
        x = n + 1
    assert type(x) is fx.Int32


def _while_on_an_int(n: fx.Int32):
    k = n
    while k:
        k = k - 1


def _ifexp_on_a_float(n: fx.Int32):
    x = n if n.to(fx.Float32) else n + 1
    assert type(x) is fx.Int32


def _if_on_a_loop_index(n: fx.Int32):
    acc = n
    for i in range(n):
        if i:
            acc = acc + 1


def _while_on_a_python_float(n: fx.Int32):
    k = n
    while 0.0:
        k = k - 1


@pytest.mark.parametrize(
    "body, expected",
    [
        (_if_on_an_int, "arith.cmpi ne"),
        (_while_on_an_int, "arith.cmpi ne"),
        (_ifexp_on_a_float, "arith.cmpf une"),
        (_if_on_a_loop_index, "arith.cmpi ne"),
        (_while_on_a_python_float, "scf.condition(%false)"),
    ],
)
def test_number_as_a_condition_means_nonzero(body, expected):
    assert expected in source_ir(body, 1)


@pytest.mark.l2_device
@pytest.mark.rocm_lower
@requires_gpu
def test_runtime_if_results_hold_the_branch_taken():
    """A result holds the value the branch taken left; a branch that does not assign it, here a missing `else`,
    keeps the value from before; a store inside a branch runs only on that path."""

    def body(out: fx.Tensor, n: fx.Int32):
        t = fx.thread_idx.x
        row = _row(out, t, 3)
        a = t
        b = t
        if t < n:
            a = t + 100
        else:
            a = t + 200
        if t % 2 == 0:
            b = t * 10
        if t >= n:
            fx.generic_store(row + 2, t)
        fx.generic_store(row, a)
        fx.generic_store(row + 1, b)

    def expected(t, n):
        return [t + 100 if t < n else t + 200, t * 10 if t % 2 == 0 else t, t if t >= n else 0]

    assert _device_rows(body, 20, 3) == [expected(t, 20) for t in range(_THREADS)]


# ── and, or and not ──────────────────────────────────────────────────────────


def _chain(values, seen):
    def op(i):
        seen.append(i)
        return values[i]

    def all_of():
        return op(0) and op(1) and op(2) and op(3) and op(4) and op(5) and op(6) and op(7) and op(8)

    def any_of():
        return op(0) or op(1) or op(2) or op(3) or op(4) or op(5) or op(6) or op(7) or op(8)

    return ASTRewriter.transform(all_of), ASTRewriter.transform(any_of)


def _python_and(values):
    for i, value in enumerate(values):
        if not value:
            return value, list(range(i + 1))
    return values[-1], list(range(len(values)))


def _python_or(values):
    for i, value in enumerate(values):
        if value:
            return value, list(range(i + 1))
    return values[-1], list(range(len(values)))


@pytest.mark.l0_backend_agnostic
@pytest.mark.parametrize("set_bit", [None, 0, 3, 8])
def test_long_chains_match_python_and_evaluate_each_operand_once(set_bit):
    values = [i != set_bit for i in range(9)]
    seen = []
    all_of, any_of = _chain(values, seen)
    for rewritten, expected in ((all_of, _python_and(values)), (any_of, _python_or(values))):
        seen.clear()
        assert rewritten() == expected[0]
        assert seen == expected[1]


@pytest.mark.l0_backend_agnostic
def test_walrus_in_later_operand_binds_in_the_function():
    def f(x):
        return (x > 0 and (y := x + 1)), y

    # An operand whose truth is known folds away, so the chain is a Boolean rather than the
    # operand Python would return; the walrus still binds in the function.
    chain, bound = ASTRewriter.transform(f)(2)
    assert bool(chain) and bound == 3


def _walrus_in_a_dynamic_chain(a, b):
    return (a and (c := b)), c


@pytest.mark.l0_backend_agnostic
def test_walrus_binds_in_the_function_even_when_the_chain_is_dynamic():
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            a, b = (Boolean(arith_const(1, ir.IntegerType.get_signless(1))) for _ in range(2))
            chain, bound = ASTRewriter.transform(_walrus_in_a_dynamic_chain)(a, b)
        names = [op.operation.name for op in module.body.operations]
    assert bound is b
    assert isinstance(chain, Boolean)
    assert names.count("arith.andi") == 1


def _dynamic_chains(a, b, c, d):
    return (a and b and c and d), (a or b or c or d)


@pytest.mark.l0_backend_agnostic
def test_dynamic_chains_emit_one_op_per_later_operand():
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            operands = [Boolean(arith_const(1, ir.IntegerType.get_signless(1))) for _ in range(4)]
            ASTRewriter.transform(_dynamic_chains)(*operands)
        names = [op.operation.name for op in module.body.operations]
    assert names.count("arith.andi") == 3
    assert names.count("arith.ori") == 3


def _located_operand(a):
    return a and capture_user_location()  # operand


@pytest.mark.l0_backend_agnostic
def test_later_operand_reports_its_own_position_without_a_thunk_frame():
    fn = ASTRewriter.transform(_located_operand)
    source = _located_operand.__code__.co_filename
    with open(source) as f:
        line, text = next((i, t) for i, t in enumerate(f, 1) if t.rstrip().endswith("# operand"))
    col = text.index("capture_user_location") if sys.version_info >= (3, 11) else 0
    with ir.Context(), ir.Location.unknown(), tracing_context(fn):
        loc = fn(True)
    # The thunk lends its position to the function frame instead of adding a call-site level.
    assert str(loc) == f'loc("{source}":{line}:{col})'


def test_runtime_chained_comparison_compares_each_pair():
    def body(x: fx.Int32):
        assert type(0 <= x < 8) is fx.Boolean

    text = source_ir(body, 1)
    assert text.count("arith.cmpi") >= 2 and "arith.andi" in text


class _Traits:
    def __init__(self, check_m=True, check_k=True):
        self.CHECK_M = check_m
        self.CHECK_N = True
        self.GUARD_TAIL = True
        self.CHECK_K = check_k
        self.STAGES = 8
        self.BLOCK_N = None


def test_chain_decided_while_tracing_returns_the_operand_python_would():
    def body(n: fx.Int32, traits: fx.Constexpr):
        gate = traits.CHECK_N and traits.GUARD_TAIL
        assert gate is traits.GUARD_TAIL, f"a compile-time chain must return its last operand, got {gate!r}"
        stages = traits.STAGES and traits.CHECK_N
        assert stages is traits.CHECK_N, f"an int operand must not become the chain's value, got {stages!r}"
        # Ordinary Python `and` / `or` keeps its meaning: it picks a default, picks an element out
        # of a container, and leaves the right-hand side alone once a falsy operand decided it.
        assert (traits.BLOCK_N or 128) == 128, "`or` must hand back the default"
        assert ((7,) and (7,)[0]) == 7, "`and` must hand back the element, not the container"
        assert (() and ()[0]) == (), "a falsy operand must stop the chain before the subscript"
        assert (None and None.shape) is None, "a None operand must stop the chain before the attribute"
        assert (traits.STAGES or 0) == 8, "`or` must hand back the int"
        # A chain that reaches a run-time operand is an i1 predicate instead, whatever the operands were.
        row = (n >= 0) and traits.CHECK_N
        assert isinstance(row, fx.Boolean), f"a run-time chain must be a Boolean, got {type(row)}"
        assert str(row.ir_value().type) == "i1", f"the chain must be an i1, got {row.ir_value().type}"

    source_ir(body, 1, _Traits())


@pytest.mark.parametrize(
    "traits, andi",
    [(_Traits(), 3), (_Traits(check_k=False), 2), (_Traits(check_m=False), 0)],
    ids=["all-true", "seventh-false", "first-false"],
)
def test_chain_costs_one_op_per_runtime_operand_before_a_false_one(traits, andi):
    """Known operands cost nothing, and a known false operand decides the chain where it sits: the runtime operands
    before it still combine, and the ones after it are not evaluated."""

    def body(n: fx.Int32, traits: fx.Constexpr):
        in_bounds = n > 0
        mask = (
            traits.CHECK_M
            and in_bounds
            and traits.CHECK_N
            and in_bounds
            and traits.GUARD_TAIL
            and in_bounds
            and traits.CHECK_K
            and in_bounds
        )
        assert mask is not None

    assert source_ir(body, 1, traits).count("arith.andi") == andi


def test_runtime_operand_in_a_chain_is_kept():
    """A loop index next to a runtime switch is a runtime operand, so the chain keeps both comparisons."""

    def body(causal: fx.Int32, row: fx.Int32):
        total = fx.Int32(0)
        for key in range(8):
            weight = fx.Int32(1)
            if causal != 0 and key > row:
                weight = fx.Int32(0)
            total = total + weight
        assert type(total) is fx.Int32

    assert source_ir(body, 1, 3).count("arith.andi") == 1


# ###########################################################################
# Part 4 — Conditional expressions
#   (docs/language/control_flow.md → ## Runtime `if`)
# ###########################################################################


@pytest.mark.parametrize("flag", [True, False])
def test_known_condition_evaluates_only_the_picked_operand(flag):
    evaluated = []

    def pick(tag, value):
        evaluated.append(tag)
        return value

    def body(n: fx.Int32, flag: fx.Constexpr[bool]):
        assert type(pick("a", n + 1) if flag else pick("b", n + 2)) is fx.Int32

    assert "scf.if" not in source_ir(body, 1, flag)
    assert evaluated == ["a" if flag else "b"]


@pytest.mark.parametrize(
    "make, results", [(lambda v: v, "-> (i32)"), (lambda v: [v, v + 1], "-> (i32, i32)")], ids=["scalar", "list"]
)
def test_runtime_condition_yields_either_operand(make, results):
    evaluated = []

    def pick(tag, value):
        evaluated.append(tag)
        return value

    def body(n: fx.Int32):
        assert type(pick("a", make(n)) if n > 0 else pick("b", make(n + 2))) is type(make(n))

    text = source_ir(body, 1)
    assert set(evaluated) == {"a", "b"}
    assert "scf.if" in text and results in text


@pytest.mark.parametrize(
    "a, b", [(lambda n: n, lambda n: fx.Int64(n)), (lambda n: [n, n], lambda n: [n])], ids=["dtype", "length"]
)
def test_runtime_operands_must_have_the_same_type(a, b):
    def body(n: fx.Int32):
        assert (a(n) if n > 0 else b(n)) is not None

    with pytest.raises(TypeError, match="does not match the region entry"):
        source_ir(body, 1)


@pytest.mark.l2_device
@pytest.mark.rocm_lower
@requires_gpu
def test_runtime_conditional_expression_picks_per_thread():
    def body(out: fx.Tensor, n: fx.Int32):
        t = fx.thread_idx.x
        fx.generic_store(_row(out, t, 1), t + 100 if t < n else t + 200)

    assert _device_rows(body, 20, 1) == [[t + 100 if t < 20 else t + 200] for t in range(_THREADS)]


# ###########################################################################
# Part 5 — for loops
#   (docs/language/control_flow.md → ## Loops)
# ###########################################################################


# ── Runtime loops and Python iterables ───────────────────────────────────────


def test_python_iterable_loop_body_is_rewritten():
    """A loop over any other iterable stays a Python loop whose body is rewritten, whatever the iterable is named;
    a loop built by an SCF generator still gets the yield that ends its body."""
    module = ast.parse(dedent("""
        def s(n, tiles, tiles_for_block):
            acc = 0
            for t in tiles:
                for i in range(n):
                    acc = acc + t
            for t in tiles_for_block:
                acc = acc + t
            for i in scf.for_(0, n, 1):
                pass
            for k, i in enumerate(scf_range(n)):
                pass
            return acc
        """))
    rw = InsertEmptyYieldForSCFFor(context=types.SimpleNamespace(python_globals={}, filename="<t>"), first_lineno=0)
    text = ast.unparse(ast.fix_missing_locations(rw.visit(module.body[0])))
    assert "for t in tiles:" in text and "for t in tiles_for_block:" in text
    assert text.count("scf_for_dispatch(") == 1
    assert text.count("yield") == 2


def test_range_is_a_runtime_loop_even_with_python_int_bounds():
    traced = []

    def body(n: fx.Int32):
        acc = n
        for i in range(3):
            traced.append(isinstance(i, int))
            acc = acc + i
        assert type(acc) is fx.Int32

    assert "scf.for" in source_ir(body, 1)
    assert traced == [False]  # traced once, with a runtime index


def test_range_constexpr_unrolls_with_a_python_int_index():
    scales = (1, 2, 3)
    traced = []

    def body(n: fx.Int32):
        acc = n
        for i in range_constexpr(3):
            traced.append(i)
            acc = acc + scales[i]
        assert type(acc) is fx.Int32

    assert "scf.for" not in source_ir(body, 1)
    assert traced == [0, 1, 2]


def test_period_unrolled_inside_a_runtime_loop_selects_python_state():
    """Ping-pong state: a runtime loop stepped by the period, one period unrolled with range_constexpr."""
    picked = []

    def body(n: fx.Int32):
        bufs = ("buf0", "buf1")
        acc = fx.Int32(0)
        for kk in fx.range(0, n, 2):
            for sub in range_constexpr(2):
                k = kk + sub
                cur, nxt = bufs[sub], bufs[1 - sub]
                picked.append((cur, nxt))
                acc = acc + k
        assert type(acc) is fx.Int32

    assert source_ir(body, 4).count("scf.for") == 1
    assert picked == [("buf0", "buf1"), ("buf1", "buf0")]


# ── fx.range ─────────────────────────────────────────────────────────────────


def _for_dispatch_lowered_to_llvm(*, unroll=-1, unroll_full=False):
    """Build a single-iter-arg scf.for via dispatch and lower it with the scf->cf->llvm conversions of the ROCm
    pipeline, where the loop annotation must land on the back-edge for MLIR->LLVM translation to emit !llvm.loop."""
    with Context(), Location.unknown():
        module = Module.create()
        i32 = IntegerType.get_signless(32)
        with InsertionPoint(module.body):
            f = func.FuncOp("t", FunctionType.get([], [i32]))
            entry = f.add_entry_block()
            with InsertionPoint(entry):
                acc = Int32(arith.ConstantOp(i32, 0).result)

                def body_fn(iv, names, acc):
                    return {"acc": acc + Int32(arith.ConstantOp(i32, 1).result)}

                r = InsertEmptyYieldForSCFFor.scf_for_dispatch(
                    0,
                    8,
                    1,
                    body_fn,
                    result_names=("acc",),
                    result_values=(acc,),
                    unroll=unroll,
                    unroll_full=unroll_full,
                )
                func.ReturnOp([r.ir_value()])
        PassManager.parse("builtin.module(convert-scf-to-cf,convert-cf-to-llvm)").run(module.operation)
        return str(module)


@pytest.mark.l0_backend_agnostic
@pytest.mark.parametrize(
    "directive, annotation",
    [
        ({"unroll": 4}, "llvm.loop_unroll<count = 4 : i32>"),
        ({"unroll": 1}, "disable = true"),
        ({"unroll_full": True}, "llvm.loop_unroll<full = true>"),
        ({}, None),
    ],
    ids=["count", "disable", "full", "default"],
)
def test_unroll_directive_rides_the_loop_back_edge(directive, annotation):
    ir_text = _for_dispatch_lowered_to_llvm(**directive)
    if annotation is None:
        assert "loop_annotation" not in ir_text and "llvm.loop_unroll" not in ir_text
    else:
        assert annotation in ir_text
        assert any("llvm.br" in line and "loop_annotation" in line for line in ir_text.splitlines())


@pytest.mark.parametrize(
    "directive, error, match",
    [({"unroll": 4, "unroll_full": True}, ValueError, "mutually exclusive"), ({"unroll": "4"}, TypeError, "unroll")],
    ids=["exclusive", "non-constant"],
)
def test_unroll_directive_errors(directive, error, match):
    with pytest.raises(error, match=match):
        _for_dispatch_lowered_to_llvm(**directive)


def test_unroll_keywords_reach_the_loop_on_every_spelling():
    """unroll / unroll_full on range(...) and fx.range(...) reach the injected dispatch call and stay separate from
    the init routing."""

    def rewrite(fsrc):
        module = ast.parse(dedent(fsrc))
        ctx = types.SimpleNamespace(python_globals={}, filename="<t>")
        rw = InsertEmptyYieldForSCFFor(context=ctx, first_lineno=0)
        node = rw.visit(module.body[0])
        return ast.unparse(ast.fix_missing_locations(node))

    auto = rewrite("""
        def s(n):
            acc = 0
            for i in range(0, n, 1, unroll=4):
                acc = acc + 1
            return acc
        """)
    assert "scf_for_dispatch(" in auto
    assert "unroll=4" in auto

    init_path = rewrite("""
        def s(n):
            for i, (acc,) in range(0, n, 1, init=[0], unroll_full=True):
                acc = acc + 1
            return acc
        """)
    # init routes to scf_range; unroll rides alongside without disturbing it.
    assert "scf_range(" in init_path
    assert "init=[0]" in init_path
    assert "unroll_full=True" in init_path

    spelled = rewrite("""
        def s(n):
            acc = 0
            for i in fx.range(n, unroll_full=True):
                acc = acc + 1
            return acc
        """)
    # fx.range names the same loop as range.
    assert "scf_for_dispatch(0, n, 1" in spelled
    assert "unroll_full=True" in spelled


def test_init_carrying_loop_honors_unroll():
    with Context(), Location.unknown():
        module = Module.create()
        i32 = IntegerType.get_signless(32)
        with InsertionPoint(module.body):
            f = func.FuncOp("t", FunctionType.get([], []))
            entry = f.add_entry_block()
            with InsertionPoint(entry):
                zero = Int32(arith.ConstantOp(i32, 0).result)
                for _iv, _args in InsertEmptyYieldForSCFFor.scf_range(
                    0, 8, 1, init=[zero.ir_value()], unroll_full=True
                ):
                    scf.YieldOp(list(_args))
                func.ReturnOp([])
        assert module.operation.verify()
        assert "llvm.loop_unroll<full = true>" in str(module)


def test_fx_range_outside_a_for_statement():
    """Outside a rewritten loop fx.range raises."""
    for kwargs in ({}, {"unroll": 4}):
        with pytest.raises(RuntimeError, match="range_constexpr"):
            fx.range(4, **kwargs)


def test_range_constexpr_loop_ignores_the_binding_of_range():
    """A module that binds `range` to fx.range (e.g. a star import) keeps its range_constexpr loops."""
    module = ast.parse(dedent("""
        def s():
            acc = 0
            for i in range_constexpr(4):
                acc = acc + i
            return acc
        """))
    rw = InsertEmptyYieldForSCFFor(context=types.SimpleNamespace(python_globals={}, filename="<t>"), first_lineno=0)
    module.body[0] = rw.visit(module.body[0])
    scope = {"range": fx.range, "range_constexpr": fx.range_constexpr}
    exec(compile(ast.fix_missing_locations(module), "<t>", "exec"), scope)
    assert scope["s"]() == 6


# ── Loop index and loop-carried values ───────────────────────────────────────


def test_index_type_follows_the_bounds():
    """An Int64 bound makes the loop i64; a Uint32 bound is zero-extended and a Python int sign-extended."""
    with Context(), Location.unknown():
        module = Module.create()
        i32 = IntegerType.get_signless(32)
        i64 = IntegerType.get_signless(64)
        with InsertionPoint(module.body):
            f = func.FuncOp("t", FunctionType.get([i64, i32], [i64]))
            entry = f.add_entry_block()
            with InsertionPoint(entry):
                acc = Int64(arith.ConstantOp(i64, 0).result)

                def body_fn(iv, names, acc):
                    return {"acc": acc + Int64(iv)}

                start, stop = entry.arguments
                r = InsertEmptyYieldForSCFFor.scf_for_dispatch(
                    Int64(start), Uint32(stop), 1, body_fn, result_names=("acc",), result_values=(acc,)
                )
                func.ReturnOp([r.ir_value()])
        assert module.operation.verify()
        ir_text = str(module)
    loop = next(line for line in ir_text.splitlines() if "scf.for" in line)
    assert loop.rstrip().endswith(": i64 {")
    assert "arith.extui %arg1" in ir_text
    assert ir_text.count("arith.extsi") == 1


@pytest.mark.parametrize(
    "start_type, stop_type, index_type",
    [(None, Int32, Int32), (Int32, Uint32, Uint32), (Uint32, Int64, Int64)],
)
def test_index_has_the_type_the_bounds_promote_to(start_type, stop_type, index_type):
    """A Python int bound counts as Int32; a wider bound wins, and an unsigned one of the same width."""
    seen = []
    with Context(), Location.unknown():
        module = Module.create()
        with InsertionPoint(module.body):
            widths = [32 if start_type is None else start_type.width, stop_type.width]
            f = func.FuncOp("t", FunctionType.get([IntegerType.get_signless(w) for w in widths], []))
            entry = f.add_entry_block()
            with InsertionPoint(entry):
                start, stop = entry.arguments
                start = 0 if start_type is None else start_type(start)
                InsertEmptyYieldForSCFFor.scf_for_dispatch(
                    start, stop_type(stop), 1, lambda iv, names: seen.append(type(iv))
                )
                func.ReturnOp([])
        assert module.operation.verify()
    assert seen == [index_type]


@pytest.mark.l2_device
@pytest.mark.rocm_lower
@requires_gpu
def test_runtime_loop_carries_values_from_iteration_to_iteration():
    """Each iteration starts with the values the previous one left; after the loop they and the index hold the last
    iteration's values, or their values from before the loop when it runs zero times."""

    def body(out: fx.Tensor, n: fx.Int32):
        t = fx.thread_idx.x
        acc = fx.Int32(1)
        i = fx.Int32(-1)
        for i in range(0, t, n):
            acc = (acc * 3 + i) % 1009
        row = _row(out, t, 2)
        fx.generic_store(row, acc)
        fx.generic_store(row + 1, i)

    def expected(t, n):
        acc, i = 1, -1
        for i in range(0, t, n):
            acc = (acc * 3 + i) % 1009
        return [acc, i]

    assert _device_rows(body, 2, 2) == [expected(t, 2) for t in range(_THREADS)]


# ###########################################################################
# Part 6 — while
#   (docs/language/control_flow.md → ## Loops)
# ###########################################################################


def test_while_without_const_expr_is_a_runtime_loop():
    """Even with a condition known while tracing, so `i` is carried as a runtime Int32."""

    def body(n: fx.Int32):
        i = 0
        while i < 4:
            i += 1
        assert type(i) is fx.Int32

    assert "scf.while" in source_ir(body, 1)


def test_const_expr_while_runs_while_tracing():
    def body(n: fx.Int32):
        acc = n
        k = 0
        while const_expr(k < 3):
            acc = acc + 1
            k += 1
        assert type(k) is int

    text = source_ir(body, 1)
    assert "scf.while" not in text and text.count("arith.addi") == 3


@pytest.mark.l2_device
@pytest.mark.rocm_lower
@requires_gpu
def test_runtime_while_tests_its_condition_on_the_carried_values():
    """The condition is evaluated on the carried values before each iteration, so a false first test runs the body
    zero times."""

    def body(out: fx.Tensor, n: fx.Int32):
        t = fx.thread_idx.x
        k = t
        acc = fx.Int32(0)
        while k > 0:
            acc = (acc * 3 + k) % 1009
            k = k - n
        row = _row(out, t, 2)
        fx.generic_store(row, acc)
        fx.generic_store(row + 1, k)

    def expected(t, n):
        k, acc = t, 0
        while k > 0:
            acc, k = (acc * 3 + k) % 1009, k - n
        return [acc, k]

    assert _device_rows(body, 3, 2) == [expected(t, 3) for t in range(_THREADS)]


# ###########################################################################
# Part 7 — break, continue, return and else
#   (docs/language/control_flow.md → ## `break`, `continue`, `return` and `else`)
# ###########################################################################


def _rewrite(fn):
    """A rewritten copy of the module-level function *fn*."""
    return ASTRewriter.transform(types.FunctionType(fn.__code__, dict(fn.__globals__), fn.__name__))


def _where(fn, marker):
    """``file:line`` of the source line of *fn* that contains *marker*."""
    lines, first = inspect.getsourcelines(fn)
    (offset,) = [i for i, line in enumerate(lines) if marker in line]
    return f"{fn.__code__.co_filename}:{first + offset}"


def _trace_dynamic(fn, *args):
    """Call *fn* with a dynamic i32 operand followed by *args*, inside a function being built."""
    with Context(), Location.unknown():
        module = Module.create()
        i32 = IntegerType.get_signless(32)
        with InsertionPoint(module.body):
            f = func.FuncOp("trace_dynamic", FunctionType.get([i32], []))
            with InsertionPoint(f.add_entry_block()):
                fn(Int32(f.entry_block.arguments[0]), *args)
                func.ReturnOp([])
        assert module.operation.verify()
        return str(module)


def _pick(flag):
    if flag:
        return "A"
    return "B"


def _nested_returns(flag, inner, n, log):
    x = 1
    if flag:
        x = 2
        if inner:
            return x * 10
        for i in range_constexpr(n):
            if i == 2:
                return "loop"
    else:

        def helper():
            if flag is False:
                return "helper"
            return "unreachable"

        x = helper()
        if const_expr(inner):
            return None
    log.append(x)
    return x


def _handler_and_case_returns(flag, kind):
    if flag:
        try:
            {"ok": 1}[kind]
        except KeyError:
            return "except"
        match kind:
            case "never":
                pass
            case _:
                return "case"
    return "after"


def _counters_with_branch_return():
    hits, misses = 0, 0

    def record(flag):
        nonlocal hits, misses
        if flag:
            hits += 1
            misses += 10
            return hits, misses
        misses += 1
        return hits, misses

    return [record(True), record(False), record(True)]


def _return_under_dynamic_if(n):
    if n > 3:
        return n  # dynamic-if return
    return n + 1


def _return_in_dynamic_else(n):
    if n > 3:
        pass
    else:
        return  # dynamic-else return


def _return_under_static_if_in_dynamic_if(n, flag):
    if n > 3:
        if flag:
            return n  # nested return
        n = n + 1
    return n


def _return_in_dynamic_for(n):
    acc = Int32(0)
    for i in range(n):
        acc = acc + i
        return acc  # for return, carried


def _early_exit_in_dynamic_for(n):
    for i in range(n):
        return  # for return


def _return_in_dynamic_while(n):
    i = Int32(0)
    while i < n:
        i = i + 1
        return i  # while return


def test_branch_return_under_python_bool_condition_returns_from_function():
    pick = _rewrite(_pick)
    assert (pick(True), pick(False)) == ("A", "B")


def test_branch_return_through_nested_regions():
    fn = _rewrite(_nested_returns)
    log = []
    assert fn(True, True, 3, log) == 20
    assert fn(True, False, 3, log) == "loop"
    assert fn(True, False, 2, log) == 2
    assert fn(False, False, 3, log) == "helper"
    assert fn(False, True, 3, log) is None
    assert log == [2, "helper"]


def test_branch_return_from_except_handler_and_match_case():
    fn = _rewrite(_handler_and_case_returns)
    assert fn(True, "missing") == "except"
    assert fn(True, "ok") == "case"
    assert fn(False, "ok") == "after"


def test_branch_return_keeps_assignments_made_before_it():
    assert _rewrite(_counters_with_branch_return)() == [(1, 10), (1, 11), (2, 21)]


@pytest.mark.parametrize(
    "fn, marker, region",
    [
        (_return_under_dynamic_if, "# dynamic-if return", "dynamic value"),
        (_return_in_dynamic_else, "# dynamic-else return", "dynamic value"),
        (_return_in_dynamic_for, "# for return, carried", r"dynamic `for` loop body"),
        (_early_exit_in_dynamic_for, "# for return", r"dynamic `for` loop body"),
        (_return_in_dynamic_while, "# while return", r"dynamic `while` loop body"),
    ],
)
def test_return_in_dynamic_region_raises_with_location(fn, marker, region):
    with pytest.raises(NotImplementedError, match=region) as err:
        _trace_dynamic(_rewrite(fn))
    assert str(err.value).startswith(_where(fn, marker) + ": ")


def test_branch_return_not_reached_inside_dynamic_condition():
    fn = _rewrite(_return_under_static_if_in_dynamic_if)
    assert "scf.if" in _trace_dynamic(fn, False)
    with pytest.raises(NotImplementedError, match="dynamic value") as err:
        _trace_dynamic(fn, True)
    assert str(err.value).startswith(_where(_return_under_static_if_in_dynamic_if, "# nested return") + ": ")


@pytest.mark.parametrize("loop", ["for i in range(n):", "for i, (acc,) in range(0, n, 1, init=[0]):"])
def test_runtime_for_else_is_rejected(loop):
    rw = InsertEmptyYieldForSCFFor(context=types.SimpleNamespace(python_globals={}, filename="<t>"), first_lineno=0)
    fn = ast.parse(f"def k(n):\n {loop}\n  pass\n else:\n  pass\n").body[0]
    with pytest.raises(NotImplementedError, match="for...else"):
        rw.visit(fn)


def test_break_works_in_a_python_loop_under_const_expr():
    traced = []

    def body(n: fx.Int32):
        for i in range_constexpr(4):
            if const_expr(i == 2):
                break
            traced.append(i)

    source_ir(body, 1)
    assert traced == [0, 1]


def test_flag_in_the_while_condition_ends_a_runtime_loop_early():
    def body(n: fx.Int32):
        i = fx.Int32(0)
        found = fx.Int32(0)
        while i < n and found == 0:
            if i == 3:
                found = fx.Int32(1)
            else:
                i += 1
        assert type(i) is fx.Int32 and type(found) is fx.Int32

    text = source_ir(body, 5)
    assert "scf.while" in text and "-> (i32, i32)" in text


# ###########################################################################
# Part 8 — Comprehensions
#   (docs/language/control_flow.md → ## Comprehensions)
# ###########################################################################


def test_comprehension_runs_while_tracing_and_chooses_per_element_with_a_conditional_expression():
    def body(n: fx.Int32):
        offs = [n + i * 2 for i in range_constexpr(4)]
        offs = [v if v < 5 else fx.Int32(5) for v in offs]
        assert type(sum(offs)) is fx.Int32

    text = source_ir(body, 1)
    assert text.count("scf.if") == 4 and "scf.for" not in text


# ###########################################################################
# Part 9 — Helper functions
#   (docs/language/control_flow.md → # Control Flow, introduction)
# ###########################################################################


@flyc.jit
def _clamp_jit(x):
    y = x
    if x > 7:
        y = fx.Int32(7)
    return y


def _calls_a_nested_helper(n: fx.Int32):
    def clamp(x):
        y = x
        if x > 7:
            y = fx.Int32(7)
        return y

    assert type(clamp(n)) is fx.Int32


def _calls_a_jit_helper(n: fx.Int32):
    assert type(_clamp_jit(n)) is fx.Int32


@pytest.mark.parametrize("body", [_calls_a_nested_helper, _calls_a_jit_helper])
def test_helper_with_a_runtime_branch_defined_inside_or_decorated(body):
    assert "scf.if" in source_ir(body, 1)
