# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""set_llvm_option_{bool,int,str} accept only options of their own type and leave others unchanged."""

import pytest

from flydsl._mlir import ir
from flydsl._mlir._mlir_libs import _mlirDialectsFly as _fly
from flydsl.compiler.llvm_options import llvm_options

pytestmark = pytest.mark.l1a_compile_no_target_dialect

set_bool = _fly.set_llvm_option_bool
set_int = _fly.set_llvm_option_int
set_str = _fly.set_llvm_option_str


@pytest.mark.parametrize(
    "setter, name, first, second",
    [
        pytest.param(set_bool, "enable-post-misched", False, True, id="bool"),
        pytest.param(set_bool, "verify-dom-info", True, False, id="bool-external-storage"),
        pytest.param(set_int, "inline-threshold", -5, 7, id="int"),
        pytest.param(set_int, "misched-limit", 5, 2**31 - 1, id="unsigned"),
        pytest.param(set_str, "module-summary-dot-file", "a.dot", "b" * 100, id="str"),
    ],
)
def test_round_trip(setter, name, first, second):
    old = setter(name, first)
    try:
        previous = [setter(name, second), setter(name, old), setter(name, old)]
        assert previous == [first, second, old]
    finally:
        setter(name, old)


@pytest.mark.parametrize(
    "setter, name, value, wrong_setter, wrong_value, kind",
    [
        pytest.param(set_str, "module-summary-dot-file", "a.dot", set_int, 1, "an int", id="int-on-str"),
        pytest.param(set_str, "module-summary-dot-file", "a.dot", set_bool, True, "a bool", id="bool-on-str"),
        pytest.param(set_int, "inline-threshold", 7, set_str, "1", "a string", id="str-on-int"),
        pytest.param(set_int, "misched-limit", 7, set_int, -1, "an int", id="negative-on-unsigned"),
    ],
)
def test_mismatch_leaves_the_value(setter, name, value, wrong_setter, wrong_value, kind):
    old = setter(name, value)
    try:
        with pytest.raises(RuntimeError, match=f"'{name}' is not {kind} option"):
            wrong_setter(name, wrong_value)
        assert setter(name, old) == value
    finally:
        try:
            setter(name, old)
        except RuntimeError:
            _fly.reset_llvm_options()


@pytest.mark.parametrize(
    "setter, name, value",
    [
        pytest.param(set_str, "misched", "default", id="custom-parser"),
        pytest.param(set_bool, "enable-shrink-wrap", True, id="bool-or-default"),
        pytest.param(set_int, "tail-dup-limit", 1, id="unsigned-above-int-max"),
    ],
)
def test_unsupported_option_is_rejected(setter, name, value):
    try:
        with pytest.raises(RuntimeError, match=f"'{name}' is not an? (bool|int|string) option"):
            setter(name, value)
    except BaseException:
        _fly.reset_llvm_options()
        raise


def test_rejected_enum_option_is_unchanged(capfd):
    """debug-pass=Arguments makes code generation list its passes on stderr."""
    try:
        with pytest.raises(RuntimeError, match="'debug-pass' is not a string option"):
            set_str("debug-pass", "Arguments")
        with ir.Context() as ctx, ir.Location.unknown():
            ctx.load_all_available_dialects()
            module = ir.Module.parse("llvm.func @f() { llvm.return }")
            assert _fly._emit_host_object(module.operation, 0)
        assert "Pass Arguments" not in capfd.readouterr().err
    except BaseException:
        _fly.reset_llvm_options()
        raise


def test_llvm_options_restores_after_a_mismatch():
    old = set_int("inline-threshold", 7)
    try:
        with pytest.raises(RuntimeError, match="'misched' is not a string option"):
            with llvm_options({"inline-threshold": 9, "misched": "default"}):
                pass
        assert set_int("inline-threshold", old) == 7
    finally:
        set_int("inline-threshold", old)
