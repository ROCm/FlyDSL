# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Pytest configuration for Fly DSL tests.

Supports both the new Fly dialect (build-fly/) and legacy build paths.
"""

import os
import sys
from pathlib import Path

import pytest

_repo_root = Path(__file__).resolve().parents[1]


def _fly_build_dir():
    """The build scripts/run_tests.sh tests: FLY_BUILD_DIR (relative to the repo root), else build-fly/."""
    build_dir = os.environ.get("FLY_BUILD_DIR")
    if not build_dir:
        return _repo_root / "build-fly"
    build_dir = Path(build_dir)
    return build_dir if build_dir.is_absolute() else _repo_root / build_dir


# New Fly dialect build
_fly_pkg_dir = _fly_build_dir() / "python_packages"
if _fly_pkg_dir.exists():
    _p = str(_fly_pkg_dir)
    _already = _p in sys.path or any(os.path.isdir(ep) and os.path.samefile(ep, _p) for ep in sys.path if ep)
    if not _already:
        sys.path.insert(0, _p)

# Legacy: .flydsl/build or build/
for _legacy in [
    _repo_root / ".flydsl" / "build" / "python_packages" / "flydsl",
    _repo_root / "build" / "python_packages" / "flydsl",
    _repo_root / "build" / "lib.linux-x86_64-cpython-312",
]:
    if _legacy.exists():
        _p = str(_legacy)
        if _p not in sys.path:
            sys.path.append(_p)
        break

# Legacy: in-tree flydsl source (for old API tests)
_src_py_dir = _repo_root / "flydsl" / "src"
if _src_py_dir.exists() and (_src_py_dir / "flydsl").exists():
    _p = str(_src_py_dir)
    if _p not in sys.path:
        sys.path.append(_p)

# Try importing new or old context setup
_ensure_extensions = None
try:
    from flydsl.compiler.context import ensure_flydsl_python_extensions

    _ensure_extensions = ensure_flydsl_python_extensions
except ImportError:
    pass

try:
    from flydsl._mlir.ir import Context, InsertionPoint, Location, Module
except ImportError:
    try:
        from _mlir.ir import Context, InsertionPoint, Location, Module
    except ImportError:
        Context = Location = Module = InsertionPoint = None


@pytest.fixture
def ctx():
    """Provide a fresh MLIR context for each test."""
    if Context is None:
        pytest.skip("MLIR Python bindings not available")
    with Context() as context:
        if _ensure_extensions:
            _ensure_extensions(context)
        with Location.unknown(context):
            module = Module.create()
            yield type(
                "MLIRContext",
                (),
                {
                    "context": context,
                    "module": module,
                    "location": Location.unknown(context),
                },
            )()


@pytest.fixture
def module(ctx):
    """Provide module from context."""
    return ctx.module


@pytest.fixture
def insert_point(ctx):
    """Provide insertion point for the module body."""
    with InsertionPoint(ctx.module.body):
        yield InsertionPoint.current


@pytest.fixture
def rocm_arch():
    """Resolve the target only for tests that require ROCm hardware."""
    from flydsl.runtime.device import get_rocm_arch

    try:
        return get_rocm_arch()
    except RuntimeError as error:
        pytest.skip(str(error))


def pytest_addoption(parser):
    """Add FlyDSL test-session options that map to env variables."""
    group = parser.getgroup("flydsl")
    group.addoption(
        "--flydsl-compile-backend",
        action="store",
        default=None,
        help="Set FLYDSL_COMPILE_BACKEND for this pytest session.",
    )
    group.addoption(
        "--flydsl-compile-arch",
        action="store",
        default=None,
        help="Set FLYDSL_GPU_ARCH for this pytest session.",
    )


def pytest_configure(config):
    """Apply FlyDSL env overrides from CLI options.

    Note: marker registration lives in pytest.ini (single source of truth).
    """
    backend = config.getoption("--flydsl-compile-backend")
    arch = config.getoption("--flydsl-compile-arch")
    # Intentionally set process-level env vars so downstream code (env.py)
    # picks them up. The pytest process exits after the session, so no cleanup needed.
    if backend:
        os.environ["FLYDSL_COMPILE_BACKEND"] = backend
    if arch:
        os.environ["FLYDSL_GPU_ARCH"] = arch

    # The session tests another build when a plugin (-p) or sitecustomize imported
    # flydsl before this conftest put the selected one on sys.path, or when
    # FLY_BUILD_DIR holds no package.
    flydsl = sys.modules.get("flydsl")
    selected = _fly_pkg_dir / "flydsl"
    if flydsl is not None and (selected.is_dir() or os.environ.get("FLY_BUILD_DIR")):
        loaded = Path(flydsl.__file__).parent
        if not (selected.is_dir() and os.path.samefile(loaded, selected)):
            config.issue_config_time_warning(
                pytest.PytestConfigWarning(f"testing flydsl from {loaded}, not from the selected {selected}"),
                stacklevel=2,
            )


def pytest_report_collectionfinish(config):
    # Unlike pytest_report_header, this line survives scripts/run_tests.sh's --no-header.
    try:
        import flydsl
    except ImportError as error:
        return f"flydsl: not importable ({error})"
    return f"flydsl: {flydsl.__version__} from {Path(flydsl.__file__).parent}"


def pytest_sessionfinish(session, exitstatus):
    """Prevent pytest from erroring on empty test files."""
    if exitstatus == 5:
        session.exitstatus = 0


# Test files that check Linux-only behaviour, or that only hold on POSIX,
# and therefore fail on Windows for reasons outside FlyDSL's Windows support.
_WINDOWS_SKIPS = {
    "test_llvm_extension_apply.py": "drives the Linux bash build scripts",
    "test_python_interpreter_pinning.py": "drives the Linux bash build scripts",
    "test_external_llvm_codegen.py": "fake tools are POSIX shebang scripts",
    "test_inject_asm.py": "redirects HOME; Windows reads USERPROFILE",
    "test_benchmark_output.py": "drives a bash script with a POSIX shell stub for python3",
}


def pytest_collection_modifyitems(config, items):
    if sys.platform != "win32":
        return
    for item in items:
        reason = _WINDOWS_SKIPS.get(item.path.name)
        if reason:
            # A skipif placed first: pytest evaluates skipif before skip marks, so the
            # tests' own skipif (no bash, no C compiler) would otherwise give the reason.
            item.add_marker(pytest.mark.skipif(True, reason=f"Windows: {reason}"), append=False)
