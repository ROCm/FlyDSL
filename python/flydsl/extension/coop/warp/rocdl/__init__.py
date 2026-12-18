# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""ROCDL overrides for the warp-scope collectives.

The DPP/swizzle/permlane-swap overrides are gfx9-only. ``row_bcast`` and
``wave_shr`` are CDNA DPP controls that RDNA dropped in favour of ``row_share``
/ ``permlanex16``, which is a different sequence rather than a different
constant -- and one with much less to gain, since LLVM's own rewrite already
reaches pure DPP there. A few sequences also need ``row_newbcast``, which
gfx90a introduced; older gfx9 keeps the portable form for those. gfx950 adds
``v_permlane16_swap`` / ``v_permlane32_swap``, VALU moves across 16-lane rows
and 32-lane halves, and takes them where the other gfx9 targets cross rows on
the LDS pipe (``ds_swizzle`` / ``ds_bpermute``).

By contrast, ``vote`` (``warp_any``, ``warp_all``, ``warp_ballot``,
``warp_count``, ``warp_ballot_rank``) and ``warp_argmax`` / ``warp_argmin``
cover both wave32 and wave64 ROCm targets via wave-native ``ballot``,
``mbcnt``, ``ctpop``, and ``cttz``.

Each override covers the calls its sequence can take -- typically a
``ReductionOp`` or the default comparator over 32-bit scalars -- and hands
every other call to the portable implementation it displaces, which
``fx.coop.universal`` keeps reachable. The modules mirror the portable ones:

- ``reduce``: ``warp_reduce``, ``warp_argmax``/``warp_argmin``, and the
  head/tail segmented reductions.
- ``scan``: the scans and ``warp_broadcast``.
- ``vote``: ``warp_any``, ``warp_all``, ``warp_ballot``, ``warp_count``, and
  ``warp_ballot_rank``.
- ``reduce_batched``, ``bitonic_sort``, ``merge_sort``: the functions of the
  same names.
- ``exchange``: ``WarpExchange`` with the SHUFFLE algorithm.
"""

from . import bitonic_sort as _bitonic_sort
from . import exchange as _exchange
from . import merge_sort as _merge_sort
from . import reduce as _reduce
from . import reduce_batched as _reduce_batched
from . import scan as _scan
from . import vote as _vote
from .bitonic_sort import *
from .exchange import *
from .merge_sort import *
from .reduce import *
from .reduce_batched import *
from .scan import *
from .vote import *

__all__ = [
    *_reduce.__all__,
    *_scan.__all__,
    *_vote.__all__,
    *_reduce_batched.__all__,
    *_bitonic_sort.__all__,
    *_merge_sort.__all__,
    *_exchange.__all__,
]
