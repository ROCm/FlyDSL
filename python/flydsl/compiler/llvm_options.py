# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Scoped LLVM cl::opt control via context manager."""

import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Dict, Iterable, Union

_fly_module = None
_UNKNOWN_OPTION_PREFIX = "Unknown LLVM option"
#: Options of the compiles inside ``internal_llvm_options`` blocks, innermost last.
_INTERNAL = ContextVar("flydsl_internal_llvm_options", default=None)


def _get_fly_module():
    global _fly_module
    if _fly_module is None:
        from .._mlir._mlir_libs import _mlirDialectsFly

        _fly_module = _mlirDialectsFly
    return _fly_module


def _warn_unknown(name: str, err: RuntimeError) -> bool:
    """Return True (and warn) if err means the LLVM option is not registered."""
    if str(err).startswith(_UNKNOWN_OPTION_PREFIX):
        warnings.warn(
            f"{err}; ignoring it. The option may have been moved to TableGen "
            f"(not a cl::opt) in the LLVM version in use.",
            RuntimeWarning,
            stacklevel=3,
        )
        return True
    return False


@contextmanager
def llvm_options(opts: Dict[str, Union[bool, int, str]], required: Iterable[str] = ()):
    """Temporarily set LLVM cl::opt values, restoring originals on exit.

    Options that are not registered cl::opts in the linked LLVM are skipped
    with a RuntimeWarning instead of raising, except those named in
    ``required``: the compile depends on them, so a missing one, or one that
    does not take its value, raises.
    """
    _fly = _get_fly_module()
    required = frozenset(required)
    saved: list = []
    try:
        for name, value in opts.items():
            if isinstance(value, bool):
                setter, kind = _fly.set_llvm_option_bool, "bool"
            elif isinstance(value, int):
                setter, kind = _fly.set_llvm_option_int, "int"
            elif isinstance(value, str):
                setter, kind = _fly.set_llvm_option_str, "str"
            else:
                raise TypeError(
                    f"Unsupported type {type(value).__name__} for LLVM option '{name}'; " "use bool, int, or str"
                )
            try:
                old = setter(name, value)
            except RuntimeError as err:
                if name in required and str(err).startswith(_UNKNOWN_OPTION_PREFIX):
                    raise RuntimeError(
                        f"{err}. This compile depends on it; the LLVM that FlyDSL was built with "
                        "does not carry the extension that registers it."
                    ) from None
                if _warn_unknown(name, err):
                    continue
                raise
            saved.append((kind, name, old))
            # The setter returns the previous value: setting again reads back what LLVM holds now.
            if name in required and setter(name, value) != value:
                raise RuntimeError(f"LLVM option '{name}' did not take the value {value!r}; this compile depends on it")
        yield
    finally:
        for kind, name, old in reversed(saved):
            if kind == "bool":
                _fly.set_llvm_option_bool(name, old)
            elif kind == "int":
                _fly.set_llvm_option_int(name, old)
            else:
                _fly.set_llvm_option_str(name, old)


@contextmanager
def internal_llvm_options(opts: Dict[str, Union[bool, int, str]]):
    """Set LLVM options, ``amdgpu-fly-*`` names included, for every compile inside the block.

    For FlyDSL's own tools and tests only; no stability promise. The compile
    hint ``llvm_options`` refuses the switches of FlyDSL's LLVM extensions: a
    compile sets the ones it needs from what the kernel holds, and the rest
    are guards and test switches. These options are merged into the compile's
    LLVM options, and so into its cache key, over the hint and under the
    switches the compile requires.
    """
    token = _INTERNAL.set({**(_INTERNAL.get() or {}), **opts})
    try:
        yield
    finally:
        _INTERNAL.reset(token)


def current_internal_llvm_options() -> dict:
    """The options of the enclosing ``internal_llvm_options`` blocks; empty outside one."""
    return dict(_INTERNAL.get() or {})
