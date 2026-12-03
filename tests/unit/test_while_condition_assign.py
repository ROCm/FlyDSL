# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""An assignment expression (``:=``) in the condition of a dynamic ``while``.

The condition of an ``scf.while`` is traced into its before region. A name it binds with ``:=`` is carried:
``scf.condition`` forwards the assigned value, so the body and the code after the loop see it, as in Python.
"""

import inspect
import types

import pytest

from flydsl._mlir.dialects import func
from flydsl._mlir.ir import Context, FunctionType, InsertionPoint, IntegerType, Location, Module
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr.numeric import Int32


def _rewrite(fn):
    """A rewritten copy of the module-level function *fn*."""
    return ASTRewriter.transform(types.FunctionType(fn.__code__, dict(fn.__globals__), fn.__name__))


def _loop_of(fn):
    """Trace *fn* on one dynamic i32 operand and return ``(producers of the forwarded values, the return's
    producer, the names of the ops in the loop body)``: the names of the ops that define the values
    ``scf.condition`` forwards (``block`` for a block argument)."""
    with Context(), Location.unknown():
        module = Module.create()
        i32 = IntegerType.get_signless(32)
        with InsertionPoint(module.body):
            f = func.FuncOp("trace_dynamic", FunctionType.get([i32], [i32]))
            with InsertionPoint(f.add_entry_block()):
                result = fn(Int32(f.entry_block.arguments[0]))
                func.ReturnOp([result.ir_value()])
        assert module.operation.verify()
        (loop,) = [op for op in f.entry_block.operations if op.operation.name == "scf.while"]
        condition = loop.regions[0].blocks[0].operations[-1]
        assert condition.operation.name == "scf.condition"

        def producer(value):
            owner = value.owner
            return owner.name if hasattr(owner, "name") else "block"

        forwarded = [producer(v) for v in list(condition.operands)[1:]]
        returned = producer(f.entry_block.operations[-1].operands[0])
        body = [op.operation.name for op in loop.regions[1].blocks[0].operations]
        return forwarded, returned, body


def _do_while(n):
    acc = n - n + 1
    while (acc := acc * 3) < n:
        pass
    return acc


def _do_while_with_body(n):
    acc = n - n + 1
    steps = n - n
    while (acc := acc * 3) < n:
        steps = steps + acc
    return acc + steps


def _do_while_in_a_bool_op(n):
    acc = n - n + 1
    while (acc := acc * 3) < n and n > 0:
        pass
    return acc


def _unbound(n):
    while (fresh := n * 3) < n:
        pass
    return fresh


@pytest.mark.parametrize("fn", [_do_while, _do_while_in_a_bool_op])
def test_the_condition_forwards_what_it_assigns(fn):
    forwarded, returned, _ = _loop_of(_rewrite(fn))
    # the carried `acc` leaves the condition as the product, not as the block argument
    assert forwarded == ["arith.muli"]
    assert returned == "scf.while"


def test_the_body_and_the_condition_both_carry_their_variables():
    forwarded, _, body = _loop_of(_rewrite(_do_while_with_body))
    # `steps` is the body's, unchanged in the condition; `acc` is the condition's
    assert sorted(forwarded) == ["arith.muli", "block"]
    assert "arith.addi" in body


def test_a_name_first_bound_in_the_condition_is_refused():
    lines, first = inspect.getsourcelines(_unbound)
    (offset,) = [i for i, line in enumerate(lines) if ":=" in line]
    with pytest.raises(NotImplementedError, match="`fresh` is assigned with `:=`") as err:
        _rewrite(_unbound)
    assert str(err.value).startswith(f"{_unbound.__code__.co_filename}:{first + offset}: ")
