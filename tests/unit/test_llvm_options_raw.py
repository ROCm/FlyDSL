# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""llvm_options with RawValue: options set from their command-line spelling.

The scoping logic is tested against a fake ``_fly`` module that models LLVM's
option registry, so it needs no compiled extension. The bindings themselves are
tested at the end, against the real extension, with ``pre-RA-sched``: a parser
option the typed setters cannot read back.
"""

import json
import warnings

import pytest

from flydsl.compiler import llvm_options as lo
from flydsl.compiler.external_llvm import _format_llvm_cli_options

pytestmark = [pytest.mark.l0_backend_agnostic]


class _FakeFly:
    """LLVM's option registry: typed cl::opts, one parser option, defaults."""

    DEFAULTS = {"enable-post-misched": True, "slp-threshold": 0, "pre-RA-sched": "default"}
    PARSER_VALUES = {"default", "source", "list-burr"}

    def __init__(self):
        self.values = dict(self.DEFAULTS)
        self.raw_calls = []

    def _typed(self, name, value):
        if name not in self.values or name == "pre-RA-sched":
            raise RuntimeError(f"Unknown LLVM option: {name}")
        old, self.values[name] = self.values[name], value
        return old

    set_llvm_option_bool = _typed
    set_llvm_option_int = _typed
    set_llvm_option_str = _typed

    def set_llvm_library_option(self, name, value):
        return False

    def set_llvm_option_raw(self, name, value):
        self.raw_calls.append((name, value))
        if name not in self.values:
            return False
        if name == "pre-RA-sched" and value not in self.PARSER_VALUES:
            raise ValueError(f"Invalid value '{value}' for LLVM option '{name}'")
        self.values[name] = value
        return True

    def reset_llvm_options(self):
        self.values = dict(self.DEFAULTS)


@pytest.fixture
def fake_fly(monkeypatch):
    fake = _FakeFly()
    monkeypatch.setattr(lo, "_fly_module", fake)
    monkeypatch.setattr(lo, "_active_scopes", [])
    return fake


def test_raw_value_is_a_str():
    v = lo.RawValue("source")
    assert v == "source" and isinstance(v, str)
    assert repr(v) == "RawValue('source')"
    # Compile cache keys json.dumps the options dict.
    assert json.dumps({"pre-RA-sched": v}) == '{"pre-RA-sched": "source"}'
    # External LLVM codegen passes the options to mlir-opt as flags.
    assert _format_llvm_cli_options({"pre-RA-sched": v}) == ["--pre-RA-sched=source"]


def test_raw_value_set_and_reset(fake_fly):
    with lo.llvm_options({"pre-RA-sched": lo.RawValue("source")}):
        assert fake_fly.values["pre-RA-sched"] == "source"
    assert fake_fly.raw_calls == [("pre-RA-sched", "source")]
    assert fake_fly.values == _FakeFly.DEFAULTS


def test_raw_value_bypasses_typed_setters(fake_fly):
    # A raw value for a typed option goes through the raw setter too.
    with lo.llvm_options({"slp-threshold": lo.RawValue("1048576")}):
        assert fake_fly.values["slp-threshold"] == "1048576"
    assert fake_fly.raw_calls == [("slp-threshold", "1048576")]
    assert fake_fly.values["slp-threshold"] == 0


def test_raw_value_replays_enclosing_scopes(fake_fly):
    with lo.llvm_options({"enable-post-misched": False}):
        with lo.llvm_options({"pre-RA-sched": lo.RawValue("source")}):
            assert fake_fly.values["enable-post-misched"] is False
        # The inner scope reset everything; the outer option is back.
        assert fake_fly.values["enable-post-misched"] is False
        assert fake_fly.values["pre-RA-sched"] == "default"
    assert fake_fly.values == _FakeFly.DEFAULTS


def test_raw_value_in_enclosing_scope_survives_inner_typed_scope(fake_fly):
    with lo.llvm_options({"pre-RA-sched": lo.RawValue("source")}):
        with lo.llvm_options({"enable-post-misched": False}):
            pass
        assert fake_fly.values["pre-RA-sched"] == "source"
        with lo.llvm_options({"slp-threshold": lo.RawValue("7")}):
            pass
        # Replayed after the inner raw scope's reset.
        assert fake_fly.values["pre-RA-sched"] == "source"
    assert fake_fly.values == _FakeFly.DEFAULTS


def test_raw_value_unknown_option_warns(fake_fly):
    with pytest.warns(RuntimeWarning, match="Unknown LLVM option: no-such-option"):
        with lo.llvm_options({"no-such-option": lo.RawValue("1"), "enable-post-misched": False}):
            assert fake_fly.values["enable-post-misched"] is False
    assert fake_fly.values == _FakeFly.DEFAULTS


def test_raw_value_invalid_value_raises(fake_fly):
    with pytest.raises(ValueError, match="Invalid value"):
        with lo.llvm_options({"pre-RA-sched": lo.RawValue("no-such-scheduler")}):
            pass


def test_plain_str_still_uses_typed_setter(fake_fly):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with lo.llvm_options({"slp-threshold": 5}):
            assert fake_fly.values["slp-threshold"] == 5
    assert fake_fly.raw_calls == []
    assert fake_fly.values["slp-threshold"] == 0


def _real_fly():
    from flydsl._mlir._mlir_libs import _mlirDialectsFly

    if not hasattr(_mlirDialectsFly, "set_llvm_option_raw"):
        pytest.skip("extension built without set_llvm_option_raw")
    return _mlirDialectsFly


def test_binding_parser_option():
    _fly = _real_fly()
    try:
        assert _fly.set_llvm_option_raw("pre-RA-sched", "source") is True
        with pytest.raises(ValueError, match="Invalid value"):
            _fly.set_llvm_option_raw("pre-RA-sched", "no-such-scheduler")
        assert _fly.set_llvm_option_raw("this-option-does-not-exist-xyz", "1") is False
        # A library option through the same entry point.
        assert _fly.set_llvm_option_raw("disable-machine-licm", "true") is True
    finally:
        _fly.reset_llvm_options()


def test_binding_scope_with_typed_option():
    _fly = _real_fly()
    with lo.llvm_options({"pre-RA-sched": lo.RawValue("source"), "enable-post-misched": False}):
        assert _fly.set_llvm_option_bool("enable-post-misched", False) is False
    # Reset on exit: enable-post-misched is back at its default.
    assert _fly.set_llvm_option_bool("enable-post-misched", True) is True
