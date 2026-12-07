# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Scoped LLVM option control via context manager.

Two kinds of LLVM options are supported:

* ``cl::opt`` options, set through the registry and restored to the value they
  had before the scope.
* LLVM *CodeGenOptions*: options LLVM has moved out of ``cl::opt`` into a
  TableGen'd ``llvm::CodeGenOptions`` struct (e.g. ``disable-machine-licm``,
  ``disable-machine-sink``). These are set through the generated ``OptTable``
  and restored by snapshotting / restoring the entire struct.
"""

import warnings
from contextlib import contextmanager
from typing import Dict, Union

_fly_module = None
_UNKNOWN_OPTION_PREFIX = "Unknown LLVM option"

OptionValue = Union[bool, int, str]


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


def _codegen_value(value: OptionValue) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


@contextmanager
def llvm_options(opts: Dict[str, OptionValue]):
    """Temporarily set LLVM options, restoring the previous state on exit.

    Options that LLVM does not know (neither a cl::opt nor a CodeGenOption)
    are skipped with a RuntimeWarning instead of raising.
    """
    _fly = _get_fly_module()
    saved_cl: list = []
    codegen_snapshot = _fly.save_codegen_options()

    try:
        for name, value in opts.items():
            setter, kind = _setter_for(_fly, name, value)
            try:
                old = setter(name, value)
                saved_cl.append((kind, name, old))
                continue
            except RuntimeError as err:
                if not str(err).startswith(_UNKNOWN_OPTION_PREFIX):
                    raise

            rc = _fly.set_codegen_option(name, _codegen_value(value))
            if rc == 0:
                continue
            if rc == 2:
                raise ValueError(f"Invalid value '{value}' for LLVM CodeGenOption '{name}'")
            warnings.warn(
                f"Unknown LLVM option: {name}; ignoring it. It is neither a cl::opt "
                f"nor an LLVM CodeGenOption in the LLVM version in use.",
                RuntimeWarning,
                stacklevel=2,
            )
        yield
    finally:
        for kind, name, old in reversed(saved_cl):
            if kind == "bool":
                _fly.set_llvm_option_bool(name, old)
            elif kind == "int":
                _fly.set_llvm_option_int(name, old)
            else:
                _fly.set_llvm_option_str(name, old)
        _fly.restore_codegen_options(codegen_snapshot)
