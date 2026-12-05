# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Loaders of the reference kernels that differ from the helpers under ``kernels/``.

Everything else a reference kernel uses is imported from ``kernels/`` unchanged, so that a difference in the
code object comes from the region form and from these helpers alone. Each helper asks the mode of the code it is
called in: in ``"manual"`` code it writes the region form; in ``"auto"`` code it calls the helper under
``kernels/``. A switch such as ``FLYDSL_REGION_MODE=auto`` compiles every manual region as ``"auto"``, so that
build is the one of the ``kernels/`` helpers.
"""

import flydsl.expr as fx
from flydsl.expr import range_constexpr, rocdl
from kernels.gemm.fp8_gemm_utils import G2SLoader
from kernels.gemm.fp8_gemm_utils import wait_barrier as _wait_barrier


def _manual() -> bool:
    return fx.region.current_mode() == "manual"


def wait_barrier(count):
    """Wait until at most ``count`` loads are outstanding, then the barrier."""
    if _manual():
        # The helper under kernels/ writes both as one inline-asm string; inside a manual region they are written
        # as two operations, so the report and the lock see each one.
        rocdl.s_waitcnt(vmcnt=count)
        rocdl.s_barrier()
    else:
        _wait_barrier(count)


class RegionG2SLoader(G2SLoader):
    """``G2SLoader`` whose loads into LDS take M0 from a write the kernel places itself.

    A load into LDS reads its LDS address from M0. Written by the compiler, M0 is set right in front of each
    load, and on gfx950 a hazard nop follows the write. ``write_m0`` lets the kernel write M0 for the first
    step of a load earlier, between the instructions that come before it, and ``load`` then passes that value on.
    In ``"auto"`` code ``write_m0`` writes nothing and returns ``None``, and the loads are those of ``G2SLoader``.
    """

    def write_m0(self, lds_dst, step=0):
        """Write M0 for ``step`` of a load into ``lds_dst``; give the result to ``load`` or ``load_one``."""
        if not _manual():
            # fx.rocdl.write_m0 is refused outside a manual region; there the copy writes M0 itself.
            return None
        # fx.copy(m0=) accepts only the dst object given to write_m0, so the two travel together; lds_dst and step
        # travel with them so that a load given the result can refuse one written for another place.
        dst = self._lds_dst_at(lds_dst, step)
        return lds_dst, step, dst, fx.rocdl.write_m0(dst)

    def load_one(self, lds_dst, k_offset, step, m0=None):
        if not _manual():
            super().load_one(lds_dst, k_offset, step)
            return
        written_for, written_step, dst, m0_value = self.write_m0(lds_dst, step) if m0 is None else m0
        if written_for is not lds_dst or written_step != step:
            raise ValueError(
                f"RegionG2SLoader: m0= was written for another lds_dst or step than this load (step {step}). "
                "fix: pass the result of write_m0() called with the same lds_dst and step"
            )
        src = fx.slice(self.gl_src, (None, fx.Int32(self.gl_offsets[step])))
        fx.copy(self.g2lds_atom, src, dst, soffset=fx.Int32(k_offset), m0=m0_value)

    def load(self, lds_dst, k_offset, m0=None):
        """Load every step; ``m0`` is the result of ``write_m0(lds_dst)`` for the first step, or ``None``."""
        if not _manual():
            super().load(lds_dst, k_offset)
            return
        for step in range_constexpr(self.n_load_steps):
            self.load_one(lds_dst, k_offset, step, m0 if step == 0 else None)
