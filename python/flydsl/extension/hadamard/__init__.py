# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Warp- and block-scope Fast Walsh-Hadamard Transform (FWHT) with target dispatch.

``fx.hadamard.<name>`` selects the target-accelerated implementation when one
exists; ``fx.hadamard.universal.<name>`` always runs the portable implementation.
"""

from __future__ import annotations

from .._dispatch import Dispatcher
from . import universal as universal
from .universal import BlockFWHT as _BlockFWHT
from .universal import warp_fwht

# FIXME(ROCm/FlyDSL#1376): Disabled until llvm/llvm-project#231721 lands; see universal.py.
# from .universal import warp_fwht_e4m3x4, warp_fwht_e5m2x4

__all__ = [
    "BlockFWHT",
    "warp_fwht",
    # FIXME(ROCm/FlyDSL#1376): Re-export once llvm/llvm-project#231721 lands.
    # "warp_fwht_e4m3x4",
    # "warp_fwht_e5m2x4",
]

_dispatch = Dispatcher(__name__, targets={"rocm": "rocdl"})
__getattr__ = _dispatch.load_target

# FIXME(ROCm/FlyDSL#1376): Include "warp_fwht_e4m3x4" and "warp_fwht_e5m2x4" once llvm/llvm-project#231721 lands.
_dispatch.dispatch_all(globals(), ["warp_fwht"])


class BlockFWHT(_BlockFWHT):
    __doc__ = _BlockFWHT.__doc__

    _dispatcher = _dispatch
