# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# ruff: noqa: I001

__version__ = "0.5.5"

from .autotune import Config as Config, autotune as autotune

__all__ = [
    "__version__",
    "RegionError",
    "RegionWarning",
]


def __getattr__(name):
    if name in ("RegionError", "RegionWarning"):
        # Lazy: the compiler package loads the MLIR bindings.
        from .compiler import region_report

        return getattr(region_report, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
