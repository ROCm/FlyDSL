# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""FLYDSL_COMPILE_OPT_LEVEL changes no generated code, so it is no part of a cache key and is said to be inert."""

import warnings

import pytest

from flydsl.compiler import jit_function

pytestmark = [pytest.mark.l0_backend_agnostic]


@pytest.fixture(autouse=True)
def _fresh_warning_state(monkeypatch):
    monkeypatch.setattr(jit_function, "_inert_env_warned", False)


def _values(**env):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        values = jit_function._cache_invalidating_env_values("gfx942")
    return values, [str(w.message) for w in caught]


def test_the_variable_is_not_in_the_cache_key(monkeypatch):
    monkeypatch.delenv("FLYDSL_COMPILE_OPT_LEVEL", raising=False)
    unset, _ = _values()
    monkeypatch.setenv("FLYDSL_COMPILE_OPT_LEVEL", "0")
    set_to_zero, _ = _values()
    assert unset == set_to_zero
    assert "FLYDSL_COMPILE_OPT_LEVEL" not in {name for name, _value in unset}


def test_a_variable_that_does_change_the_code_stays_in_the_key(monkeypatch):
    monkeypatch.delenv("FLYDSL_DEBUG_ENABLE_DEBUG_INFO", raising=False)
    before, _ = _values()
    monkeypatch.setenv("FLYDSL_DEBUG_ENABLE_DEBUG_INFO", "1")
    after, _ = _values()
    assert before != after


def test_setting_it_warns_once_with_a_cure(monkeypatch):
    monkeypatch.setenv("FLYDSL_COMPILE_OPT_LEVEL", "1")
    _, first = _values()
    _, second = _values()
    assert len(first) == 1 and second == []
    assert "FLYDSL_COMPILE_OPT_LEVEL is set and has no effect" in first[0]
    assert "fix:" in first[0]


def test_unset_it_is_quiet(monkeypatch):
    monkeypatch.delenv("FLYDSL_COMPILE_OPT_LEVEL", raising=False)
    _, messages = _values()
    assert messages == []
