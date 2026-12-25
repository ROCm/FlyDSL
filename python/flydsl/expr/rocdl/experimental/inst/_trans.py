# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Transcendental instructions (CDNA): reciprocal, reciprocal square root, base-2 exp/log, and square root.

All belong to the exclusive ``"transcendental"`` scheduling class (``0x400``), so :class:`ScheduleRegion` orders them
directly against MFMAs and memory instructions (e.g. interleaving ``V_EXP_F32`` with ``V_MFMA_*`` in FlashAttention).
"""

from ._core import Ods

TRANSCENDENTAL = {
    name: Ods(f"rocdl.{op}", names={"src0": "arg"})
    for name, op in (("exp2", "exp2"), ("log2", "log"), ("rcp", "rcp"), ("rsq", "rsq"), ("sqrt", "sqrt"))
}
