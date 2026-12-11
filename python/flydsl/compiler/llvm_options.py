# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Scoped LLVM option control via context manager.

Two kinds of LLVM options are supported:

* ``cl::opt`` options, set through the registry and restored to the value they
  had before the scope.
* LLVM *library options*: options LLVM has moved out of ``cl::opt`` into
  TableGen'd option structs (e.g. TargetPassConfig's ``disable-machine-licm``,
  ``disable-machine-sink`` and ``disable-machine-cse`` now live in
  ``llvm::CodeGenOptions``). Only ``cl::ParseCommandLineOptions`` reaches them,
  and their values cannot be read back. Leaving a scope that set one therefore
  resets LLVM's options to their defaults (``cl::ResetAllOptionOccurrences``)
  and re-applies the options of the enclosing ``llvm_options`` scopes.
"""

import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Dict, Iterable, List, Union

_fly_module = None
_UNKNOWN_OPTION_PREFIX = "Unknown LLVM option"
#: Options of the compiles inside ``internal_llvm_options`` blocks, innermost last.
_INTERNAL = ContextVar("flydsl_internal_llvm_options", default=None)

OptionValue = Union[bool, int, str]

# Options of the llvm_options scopes that are currently entered, outermost first.
_active_scopes: List[Dict[str, OptionValue]] = []


def _get_fly_module():
    global _fly_module
    if _fly_module is None:
        from .._mlir._mlir_libs import _mlirDialectsFly

        _fly_module = _mlirDialectsFly
    return _fly_module


def _setter_for(_fly, name: str, value):
    if isinstance(value, bool):
        return _fly.set_llvm_option_bool, "bool"
    if isinstance(value, int):
        return _fly.set_llvm_option_int, "int"
    if isinstance(value, str):
        return _fly.set_llvm_option_str, "str"
    raise TypeError(f"Unsupported type {type(value).__name__} for LLVM option '{name}'; " "use bool, int, or str")


def _library_value(value: OptionValue) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _apply(_fly, name: str, value: OptionValue, stacklevel: int, required: bool = False):
    """Set one option. Returns ("cl", kind, old), ("lib", None, None) or None if unknown.

    An unknown option that is ``required`` raises instead of warning.
    """
    setter, kind = _setter_for(_fly, name, value)
    try:
        return ("cl", kind, setter(name, value))
    except RuntimeError as err:
        if not str(err).startswith(_UNKNOWN_OPTION_PREFIX):
            raise
        unknown = str(err)
    if _fly.set_llvm_library_option(name, _library_value(value)):
        return ("lib", None, None)
    if required:
        raise RuntimeError(
            f"{unknown}. This compile depends on it; the LLVM that FlyDSL was built with "
            "does not carry the extension that registers it."
        )
    warnings.warn(
        f"Unknown LLVM option: {name}; ignoring it. It is neither a cl::opt nor an LLVM "
        f"library option in the LLVM version in use.",
        RuntimeWarning,
        stacklevel=stacklevel,
    )
    return None


@contextmanager
def llvm_options(opts: Dict[str, OptionValue], required: Iterable[str] = ()):
    """Temporarily set LLVM options, restoring the previous state on exit.

    Options that LLVM does not know (neither a cl::opt nor a library option)
    are skipped with a RuntimeWarning instead of raising, except those named in
    ``required``: the compile depends on them, so a missing one, or a cl::opt
    that does not take its value, raises.
    """
    _fly = _get_fly_module()
    required = frozenset(required)
    saved: list = []
    set_library_option = False
    try:
        for name, value in opts.items():
            applied = _apply(_fly, name, value, stacklevel=4, required=name in required)
            if applied is None:
                continue
            where, kind, old = applied
            if where == "cl":
                saved.append((kind, name, old))
                # The setter returns the previous value: setting again reads back what LLVM holds now.
                if name in required and _setter_for(_fly, name, value)[0](name, value) != value:
                    raise RuntimeError(
                        f"LLVM option '{name}' did not take the value {value!r}; this compile depends on it"
                    )
            else:
                set_library_option = True
        _active_scopes.append(opts)
        try:
            yield
        finally:
            _active_scopes.pop()
    finally:
        if set_library_option:
            # Library options cannot be read back, so return everything to the
            # LLVM defaults and replay the enclosing scopes.
            _fly.reset_llvm_options()
            for outer in _active_scopes:
                for name, value in outer.items():
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        _apply(_fly, name, value, stacklevel=4)
        else:
            for kind, name, old in reversed(saved):
                if kind == "bool":
                    _fly.set_llvm_option_bool(name, old)
                elif kind == "int":
                    _fly.set_llvm_option_int(name, old)
                else:
                    _fly.set_llvm_option_str(name, old)


@contextmanager
def internal_llvm_options(opts: Dict[str, OptionValue]):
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
