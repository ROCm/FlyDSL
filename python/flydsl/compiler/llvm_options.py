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
from typing import Dict, List, Union

_fly_module = None
_UNKNOWN_OPTION_PREFIX = "Unknown LLVM option"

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


def _apply(_fly, name: str, value: OptionValue, stacklevel: int):
    """Set one option. Returns ("cl", kind, old), ("lib", None, None) or None if unknown."""
    setter, kind = _setter_for(_fly, name, value)
    try:
        return ("cl", kind, setter(name, value))
    except RuntimeError as err:
        if not str(err).startswith(_UNKNOWN_OPTION_PREFIX):
            raise
    if _fly.set_llvm_library_option(name, _library_value(value)):
        return ("lib", None, None)
    warnings.warn(
        f"Unknown LLVM option: {name}; ignoring it. It is neither a cl::opt nor an LLVM "
        f"library option in the LLVM version in use.",
        RuntimeWarning,
        stacklevel=stacklevel,
    )
    return None


@contextmanager
def llvm_options(opts: Dict[str, OptionValue]):
    """Temporarily set LLVM options, restoring the previous state on exit.

    Options that LLVM does not know (neither a cl::opt nor a library option)
    are skipped with a RuntimeWarning instead of raising.
    """
    _fly = _get_fly_module()
    saved: list = []
    set_library_option = False
    try:
        for name, value in opts.items():
            applied = _apply(_fly, name, value, stacklevel=4)
            if applied is None:
                continue
            where, kind, old = applied
            if where == "cl":
                saved.append((kind, name, old))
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
