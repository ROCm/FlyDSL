# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""AMDGPU register class descriptors for :mod:`flydsl.experimental.register_allocation`.

The suffix is the width of one class member, which is also the unit of
placement numbers; the numbers are the ISA ``aN``, ``vN`` and ``sN``.

``VGPR32`` and ``AGPR32`` both hold per-lane values. MFMAs and memory loads and
stores take either class; every other vector instruction takes VGPRs only, so a
value in AGPRs reaches one through a ``v_accvgpr_read_b32`` per register. Place
in AGPRs the values that only MFMAs and memory instructions touch in the hot
loop; see "Choosing between VGPRs and AGPRs" in
docs/experimental/register_allocation.md.
"""

from .register import RegisterClass

__all__ = [
    "AGPR32",
    "VGPR32",
    "SGPR32",
]

AGPR32 = RegisterClass("amdgcn", "AGPR_32", 32)
VGPR32 = RegisterClass("amdgcn", "VGPR_32", 32)
SGPR32 = RegisterClass("amdgcn", "SGPR_32", 32)
