# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""User source locations for DSL operations and warnings."""

import importlib.machinery
import importlib.util
import sys
import types
from contextlib import contextmanager

import pytest

import flydsl.expr.meta as meta
from flydsl._mlir import ir
from flydsl.expr.meta import capture_user_location, deprecated, tracing_context

pytestmark = [pytest.mark.l0_backend_agnostic]


def _source_position(marker, call="capture_user_location"):
    """Line and column of *call* on the line ending in ``# <marker>`` (column 0 for None or before 3.11)."""
    with open(_SOURCE) as f:
        for line, text in enumerate(f, 1):
            if text.rstrip().endswith(f"# {marker}"):
                col = text.index(call) if call is not None and sys.version_info >= (3, 11) else 0
                return line, col
    raise AssertionError(f"no line ends in # {marker}")


def _printed(path):
    """*path* as MLIR prints it in a location, which escapes the backslashes of Windows paths."""
    return str(path).replace("\\", "\\\\")


def _capture_two():
    first = capture_user_location()  # first
    second = [capture_user_location()][0]  # second
    return first, second


def _boundary():
    return _inner_capture()  # boundary


def _inner_capture():
    return capture_user_location()  # inner


# The file the captures are reported in; it can differ from ``__file__`` when the checkout is reached
# through another path and the cached bytecode remembers the first one.
_SOURCE = _capture_two.__code__.co_filename


@pytest.fixture(autouse=True)
def _default_loc_depth(monkeypatch):
    # A depth of 1 drops the call-site chain these tests match on.
    monkeypatch.delenv("FLYDSL_DEBUG_MAX_LOC_DEPTH", raising=False)


def test_each_capture_records_its_own_line_and_column():
    with ir.Context(), ir.Location.unknown():
        locs = _capture_two()

    for loc, marker in zip(locs, ("first", "second")):
        line, col = _source_position(marker)
        assert str(loc).startswith(f'loc(callsite("{_printed(_SOURCE)}":{line}:{col} at ')


def test_identical_code_in_two_files_keeps_each_file(tmp_path):
    # Code objects with the same body and line numbers compare equal across files.
    helpers = []
    for name in ("a", "b"):
        path = tmp_path / f"{name}.py"
        path.write_text("def helper(fn):\n    return fn()\n")
        spec = importlib.util.spec_from_file_location(f"_capture_location_{name}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        helpers.append((module.helper, path))
    assert helpers[0][0].__code__ == helpers[1][0].__code__

    # One tracing scope, so both captures go through the same position cache.
    with ir.Context(), ir.Location.unknown(), tracing_context(_boundary):
        for helper, path in helpers:
            assert str(helper(capture_user_location)).startswith(f'loc(callsite("{_printed(path)}":2:')


def test_kernel_frame_is_kept_at_the_depth_limit(monkeypatch):
    monkeypatch.setenv("FLYDSL_DEBUG_MAX_LOC_DEPTH", "1")
    with ir.Context(), ir.Location.unknown(), tracing_context(_boundary):
        loc = str(_boundary())

    for marker, call in (("inner", "capture_user_location"), ("boundary", "_inner_capture")):
        line, col = _source_position(marker, call)
        assert f'"{_printed(_SOURCE)}":{line}:{col}' in loc, loc


def test_position_cache_lives_for_one_trace():
    with ir.Context(), ir.Location.unknown():
        with tracing_context(_boundary):
            _boundary()
            assert meta._tls.source_position_cache
        assert meta._tls.source_position_cache is None


def test_position_cache_is_per_trace_not_per_fastmath_scope():
    with ir.Context(), ir.Location.unknown(), tracing_context(fastmath=None):
        with tracing_context(_boundary):
            _boundary()
            cache = meta._tls.source_position_cache
            assert cache
            with tracing_context(_capture_two):
                assert meta._tls.source_position_cache is cache
        assert meta._tls.source_position_cache is None


def test_position_cache_is_dropped_when_a_trace_raises():
    with pytest.raises(RuntimeError):
        with tracing_context(_boundary):
            raise RuntimeError
    assert meta._tls.source_position_cache is None


@meta.dsl_loc_tracing  # definition
@deprecated("_old_api is deprecated; use _new_api")
def _old_api():
    return capture_user_location()  # body


def _call_old_api():
    return _old_api()  # call


@contextmanager
@deprecated("_old_scope is deprecated")
def _old_scope():
    yield


def test_warning_points_past_framework_frames_to_the_caller():
    with ir.Context(), ir.Location.unknown(), pytest.warns(FutureWarning, match="use _new_api") as record:
        _call_old_api()

    assert (record[0].filename, record[0].lineno) == (_SOURCE, _source_position("call", "_old_api")[0])


def test_definition_warning_and_location_point_to_the_wrapped_function():
    line = _source_position("definition", None)[0]
    with pytest.warns(UserWarning) as record:
        meta.warn_at_definition("invalid annotation", _old_api)

    assert (record[0].filename, record[0].lineno) == (_SOURCE, line)
    with ir.Context():
        assert meta.func_def_location(_old_api) == ir.Location.file(_SOURCE, line, 0)


def test_warning_points_past_standard_library_frames():
    with pytest.warns(FutureWarning) as record:
        with _old_scope():  # scope
            pass

    assert (record[0].filename, record[0].lineno) == (_SOURCE, _source_position("scope", None)[0])


def test_warning_keeps_user_module_shadowing_stdlib(tmp_path):
    path = str(tmp_path / "wave.py")
    old = deprecated("old is deprecated")(lambda: None)
    with pytest.warns(FutureWarning) as record:
        exec(compile("old()", path, "exec"), {"__name__": "wave", "old": old})

    assert (record[0].filename, record[0].lineno) == (path, 1)


def test_warning_from_import_machinery_points_at_the_import(monkeypatch):
    # `from package import name` reaches a module __getattr__ through importlib frames.
    package = types.ModuleType("flydsl._deprecated_alias_test")
    package.__path__ = []
    package.__getattr__ = deprecated("old_alias is deprecated")(lambda name: name)
    monkeypatch.setitem(sys.modules, package.__name__, package)

    with pytest.warns(FutureWarning) as record:
        from flydsl._deprecated_alias_test import old_alias  # import

    assert old_alias == "old_alias"
    assert {(w.filename, w.lineno) for w in record} == {(_SOURCE, _source_position("import", None)[0])}


def test_warning_in_a_module_without_source_does_not_raise():
    # The loader of `python -c`'s __main__ before Python 3.13; its get_source raises ImportError.
    old = deprecated("old is deprecated")(lambda: None)
    user_globals = {"__name__": "user_script", "__loader__": importlib.machinery.BuiltinImporter, "old": old}
    with pytest.warns(FutureWarning) as record:
        exec(compile("old()\n", "/nonexistent/user_script.py", "exec"), user_globals)

    assert (record[0].filename, record[0].lineno) == ("/nonexistent/user_script.py", 1)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_op_location_does_not_record_the_wrapper_frame():
    with ir.Context(), ir.Location.unknown(), tracing_context(_call_old_api):
        body = ir.Location.file(_SOURCE, *_source_position("body"))
        caller = ir.Location.file(_SOURCE, *_source_position("call", "_old_api"))
        assert _call_old_api() == ir.Location.callsite(body, [caller])
