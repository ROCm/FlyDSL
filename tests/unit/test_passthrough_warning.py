# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""A bare ``passthrough`` value attribute is dropped by the lowering; it must say so."""

import warnings

import pytest

from flydsl._mlir import ir
from flydsl._mlir.dialects import func
from flydsl.compiler.kernel_function import _attach_attrs

pytestmark = [pytest.mark.l0_backend_agnostic]

ENTRIES = [["no-nans-fp-math", "true"]]


def _attach(value_attrs):
    with ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        with ir.Location.unknown(ctx):
            module = ir.Module.create()
            with ir.InsertionPoint(module.body):
                op = func.FuncOp("k", ir.FunctionType.get([], []))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                _attach_attrs(op.operation, None, value_attrs)
            return [str(w.message) for w in caught], {str(name): True for name in op.attributes}


def test_a_bare_passthrough_warns_and_names_the_working_attribute():
    messages, _ = _attach({"passthrough": ENTRIES})
    assert len(messages) == 1
    assert "'passthrough' has no effect" in messages[0]
    assert "llvm.passthrough" in messages[0]
    assert "fix:" in messages[0]


def test_the_attribute_is_still_attached():
    _, attrs = _attach({"passthrough": ENTRIES})
    assert "passthrough" in attrs


def test_the_prefixed_attribute_is_quiet():
    messages, attrs = _attach({"llvm.passthrough": ENTRIES})
    assert messages == []
    assert "llvm.passthrough" in attrs


def test_a_bare_passthrough_that_is_none_is_quiet():
    # The attention kernels write the entry only for some configurations; None attaches nothing.
    messages, _ = _attach({"passthrough": None})
    assert messages == []
