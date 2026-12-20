# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Transcendental instructions (CDNA): reciprocal, reciprocal square root, base-2 exp/log, and square root.

All belong to the exclusive ``"transcendental"`` scheduling class (``0x400``), so :class:`ScheduleRegion` orders them
directly against MFMAs and memory instructions (e.g. interleaving ``V_EXP_F32`` with ``V_MFMA_*`` in FlashAttention).
"""

from ._core import Arg, Instruction


def _trans(name, op, doc):
    return Instruction(
        name,
        op,
        args=(Arg("src", "f32", ods="arg"),),
        result="f32",
        doc=doc,
        sched="transcendental",
    )


V_EXP_F32 = _trans("V_EXP_F32", "rocdl.exp2", "Base-2 exponential ``2 ** src`` (f32).")
V_LOG_F32 = _trans("V_LOG_F32", "rocdl.log", "Base-2 logarithm ``log2(src)`` (f32).")
V_RCP_F32 = _trans("V_RCP_F32", "rocdl.rcp", "Reciprocal ``1.0 / src`` (f32).")
V_RSQ_F32 = _trans("V_RSQ_F32", "rocdl.rsq", "Reciprocal square root ``1.0 / sqrt(src)`` (f32).")
V_SQRT_F32 = _trans("V_SQRT_F32", "rocdl.sqrt", "Square root ``sqrt(src)`` (f32).")
