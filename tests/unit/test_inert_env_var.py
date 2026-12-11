# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""FLYDSL_COMPILE_OPT_LEVEL changes no generated code, so it is no part of a cache key and is said to be inert.

And an option with choices names them when its value is not one of them.
"""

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
    for name in ("FLYDSL_COMPILE_OPT_LEVEL", "FLYDSL_DEBUG_ENABLE_DEBUG_INFO"):
        monkeypatch.delenv(name, raising=False)
    unset, _ = _values()
    monkeypatch.setenv("FLYDSL_COMPILE_OPT_LEVEL", "0")
    set_to_zero, _ = _values()
    assert unset == set_to_zero
    assert "FLYDSL_COMPILE_OPT_LEVEL" not in {name for name, _value in unset}
    # A variable that does change the code stays in the key.
    monkeypatch.setenv("FLYDSL_DEBUG_ENABLE_DEBUG_INFO", "1")
    assert _values()[0] != unset


def test_setting_it_warns_once_with_a_cure_and_unset_it_is_quiet(monkeypatch):
    monkeypatch.delenv("FLYDSL_COMPILE_OPT_LEVEL", raising=False)
    assert _values()[1] == []
    monkeypatch.setenv("FLYDSL_COMPILE_OPT_LEVEL", "1")
    _, first = _values()
    _, second = _values()
    assert len(first) == 1 and second == []
    assert "FLYDSL_COMPILE_OPT_LEVEL is set and has no effect" in first[0]
    assert "fix:" in first[0]


def test_an_option_with_choices_names_them_when_the_value_is_invalid(monkeypatch):
    from flydsl.utils.env import debug

    monkeypatch.setenv("FLYDSL_DEBUG_LOG_LEVEL", "LOUD")
    with pytest.raises(ValueError, match=r": 'LOUD'; it takes 'DEBUG', 'INFO', 'WARNING' or 'ERROR'\. fix: set one"):
        debug.log_level
