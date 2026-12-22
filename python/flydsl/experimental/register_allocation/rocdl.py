# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""AMDGPU register class descriptors for :mod:`flydsl.experimental.register_allocation`.

The suffix is the width of one class member, which is also the unit of
placement numbers; the numbers are the ISA ``aN``, ``vN`` and ``sN``.
"""

from .register import RegisterClass

__all__ = [
    "AGPR32",
    "VGPR32",
    "SGPR32",
]

VGPR32: RegisterClass = RegisterClass("amdgcn", "VGPR_32", 32)
"""The 32-bit vector registers ``v<n>`` (LLVM ``VGPR_32``); every vector instruction takes them, unlike ``AGPR32``.

On CDNA3 and CDNA4 (gfx942, gfx950) a wave addresses 256 VGPRs, and MFMAs and memory instructions
also take ``AGPR32``. Place here the values that arithmetic, conversions or compares read or write
in the hot loop, such as memory addresses or a few accumulators that the loop also scales or
converts; in ``AGPR32`` each such use costs a copy per register. The scale operands of the CDNA4
scaled MFMAs (``v_mfma_scale_*``) take VGPRs only.
"""

AGPR32: RegisterClass = RegisterClass("amdgcn", "AGPR_32", 32)
"""The CDNA3/CDNA4 32-bit accumulation registers ``a<n>`` (LLVM ``AGPR_32``); only MFMAs and memory instructions take them.

On CDNA3 and CDNA4 (gfx942, gfx950) an MFMA takes AGPRs for its A and B operands and its
accumulator, but not for the scale operands of a CDNA4 scaled MFMA (``v_mfma_scale_*``), and a
memory instruction takes them for its data, not its address. Any other vector instruction
reaches a value in AGPRs through a copy, one ``v_accvgpr_read_b32`` per register, and its result
goes back through ``v_accvgpr_write_b32``. Place here the values that only MFMAs and memory
instructions touch in the hot loop, such as accumulators between their MFMAs or operands that go
from a load to MFMAs; a use after the loop, such as converting the accumulator, copies once.

AGPRs and VGPRs share one budget of 512 registers per lane, and occupancy follows the total, so
moving values here does not raise occupancy; it gives room beyond the 256 VGPRs. Accumulators that
need most of a class therefore go here and leave the VGPRs to the operands.
"""


SGPR32: RegisterClass = RegisterClass("amdgcn", "SGPR_32", 32)
"""The 32-bit scalar registers ``s<n>`` (LLVM ``SGPR_32``); they hold values uniform across a wave."""
