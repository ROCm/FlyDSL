# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# Modifications Copyright (C) 2026 Advanced Micro Devices, Inc.

"""Host entry for the FlyDSL implicit-GEMM convolution (no DSL).

x: (N, C, D, H, W) bf16 NCDHW by default, weight: (K, C/groups, T, R, S) bf16.
Returns (N, K, Do, Ho, Wo) bf16. Layouts NCDHW/NDHWC are independent.
"""

import functools
import os
import weakref
from contextlib import nullcontext
from typing import NamedTuple

import torch

from kernels.gemm.gemm_a16w16_gfx950 import (
    GEMM_A16W16_DTYPE_BF16,
    gemm_a16w16,
    make_gemm_a16w16_param_and_validate,
)
from kernels.gemm.gemm_a16w16_gfx950_utils import GFX950_DMA_BYTES, Im2colRows

from .conv3d_gfx950_utils import (
    BF16_BYTES,
    DEFAULT_TILE,
    LDG_VEC,
    MAX_DYN_DIVIDEND,
    SPLITK_AUTO_MAX_STAGING_BYTES,
    SPLITK_MAX_STAGING_BYTES,
    TILE_K,
    _as_stream,
    out_extent,
)
from .conv3d_im2col import PADDING_MODES
from .conv3d_implicit_gfx950 import (
    Conv3dImplicitParam,
    compile_conv3d_implicit,
)
from .conv3d_splitk_reduce import compile_splitk_reduce
from .conv3d_transpose import (
    TR_MAX_BIG_S,
    TR_VEC,
    compile_transpose_ncdhw_ndhwc,
)
from .conv_depthwise import compile_conv_depthwise, depthwise_supported

# Read once at import: FLYDSL_CONV3D_AUTOTUNE must be set before this module loads.
AUTOTUNE_ENABLED = os.environ.get("FLYDSL_CONV3D_AUTOTUNE", "0").lower() in ("1", "true", "yes")

# ---------------------------------------------------------------------------
# Which cards this op runs on
# ---------------------------------------------------------------------------

# TILE_K=32 is mfma_f32_16x16x32_bf16 (CDNA4). Allow-list so an unsupported
# card fails at the entry, including the 1x1 matmul path.
SUPPORTED_GFX = ("gfx950",)


@functools.lru_cache(maxsize=1)
def _get_gfx():
    """GPU arch string with feature suffixes stripped."""
    from flydsl.runtime.device import get_rocm_arch

    return get_rocm_arch().split(":", 1)[0]


@functools.lru_cache(maxsize=None)
def _get_cu_num(device=0):
    """CU count of ``device`` for tile/split-K heuristics.

    Prefer ``CU_NUM`` (same override aiter uses), then torch's
    ``multi_processor_count`` (256 on MI355X / gfx950).
    """
    cu = int(os.environ.get("CU_NUM", "0") or "0")
    if cu > 0:
        return cu
    try:
        return int(torch.cuda.get_device_properties(device).multi_processor_count)
    except Exception:  # noqa: BLE001
        return 256


def _check_supported_arch():
    """Refuse an arch whose MFMA this kernel is written against, before compiling."""
    gfx = _get_gfx()
    if gfx not in SUPPORTED_GFX:
        raise RuntimeError(
            f"flydsl_conv_implicit requires one of {list(SUPPORTED_GFX)}, got {gfx}. "
            f"Its MMA is mfma_f32_16x16x32_bf16 (TILE_K={TILE_K}), which is CDNA4 "
            f"only; use torch.nn.functional.conv{{1,2,3}}d on this device."
        )


def _is_matmul_shape(*, groups, kt, kh, kw, st, sh, sw, pt, ph, pw) -> bool:
    """1x1x1, unit stride, no pad: equivalent to a plain GEMM."""
    return groups == 1 and kt == kh == kw == 1 and st == sh == sw == 1 and pt == ph == pw == 0


# Runtime D/H/W so one artifact serves every resolution. Set 0 to compile per
# size (tiny fixed-shape workloads). BIG_IN/BIG_OUT/M-chunking stay static.
FLYDSL_CONV3D_DYN_HW = int(os.environ.get("FLYDSL_CONV3D_DYN_HW", "1"))


def _dyn_hw_ok(n, c_padded, d, h, w, k, npq, tile):
    """Whether variable-resolution can express this problem. Else per-shape compile."""
    if not FLYDSL_CONV3D_DYN_HW:
        return False
    # The magic-number reciprocals are derived for dividends under 2**31, and
    # every division the gather does is of a GEMM row or a remainder of one.
    if npq >= MAX_DYN_DIVIDEND:
        return False
    # BIG_IN / BIG_OUT swap in a different addressing scheme whose reach is
    # checked against the extents themselves, so leave those static.
    if n * c_padded * d * h * w > 0x7FFFFFFF:
        return False
    if k * npq * BF16_BYTES > 0x7FFFFFFF:
        return False
    # M chunking would need the chunk count as one more runtime value; it only
    # engages past ~16M tiles, which nothing here reaches.
    tile_m, _, wave_m, wave_n = tile
    block_threads = wave_m * wave_n * 64
    grid_m = (npq + tile_m - 1) // tile_m
    return grid_m <= 0xFFFFFFFF // block_threads


# Heuristic tile / WGM when neither ``tile`` nor autotune picks one.
TILE_LADDER = ((128, 128, 2, 4), (64, 64, 2, 2), (32, 32, 1, 2))

TILE_MIN_WAVES_PER_CU = 6

TILE_MIN_N_FILL = 0.75

# 256-wide N only where K/groups wastes none of it past one tile: a single tile
# for 192 <= kg <= 256 (>= TILE_MIN_N_FILL), whole multiples of it past that --
# those only with TILE_WIDE_MIN_K_TILES K tiles, as a short K is bound by the
# epilogue, which the wider tile does not speed up.
TILE_WIDE_N = (256, 256, 2, 4)
TILE_WIDE_MIN_K_TILES = 64

# The tile that fills the device on its own is kept when it puts this many
# blocks on every CU. Below that, a larger tile split over K wins if each split
# still runs SPLITK_PROMOTE_MIN_TILES_PER_SPLIT K tiles: fewer loads per MAC for
# one extra fp32 pass. With a short K the pass and the per-block setup do not pay.
TILE_KEEP_BLOCKS_PER_CU = 1.75
SPLITK_PROMOTE_MIN_TILES_PER_SPLIT = 64

# Auto split-K: when a tile's grid leaves the device short of
# TILE_MIN_WAVES_PER_CU, split K in powers of two until it is not, up to
# SPLITK_AUTO_MAX splits of at least SPLITK_MIN_TILES_PER_SPLIT K tiles each.
SPLITK_AUTO_MAX = 16
SPLITK_MIN_TILES_PER_SPLIT = 16

# L2 swizzle: needs >1 N-tile and enough blocks in flight.
WGM_L2_SWIZZLE = 8
WGM_MIN_BLOCKS_PER_CU = 4


def _blocks(npq, kg, groups, tile):
    tile_m, tile_n = tile[0], tile[1]
    return ((npq + tile_m - 1) // tile_m) * groups * ((kg + tile_n - 1) // tile_n)


def _waves(npq, kg, groups, tile):
    return _blocks(npq, kg, groups, tile) * tile[2] * tile[3]


def _auto_splitk(npq, crs, k, groups, tile, num_cu):
    """The fewest power-of-two K splits that give ``tile`` the device's worth of waves.

    Short of that only when the split runs out: SPLITK_AUTO_MAX, K tiles per
    split, or the workspace window a split nobody asked for may use.
    """
    if crs % TILE_K != 0:
        return 1
    k_tiles = crs // TILE_K
    waves = _waves(npq, k // groups, groups, tile)
    sk = 1
    while (
        waves * sk < TILE_MIN_WAVES_PER_CU * num_cu
        and 2 * sk <= SPLITK_AUTO_MAX
        and k_tiles // (2 * sk) >= SPLITK_MIN_TILES_PER_SPLIT
        # Not SPLITK_MAX_STAGING_BYTES: the top half of that window is only
        # addressable through the unsigned reinterpretation the constant
        # documents, and a split nobody asked for does not go there.
        and 2 * sk * npq * k * 4 <= SPLITK_AUTO_MAX_STAGING_BYTES
    ):
        sk *= 2
    return sk


def _pick_tile(npq, k, groups, device, crs=None):
    """The heuristic tile; ``crs`` (the GEMM K) lets it count on split-K."""
    kg = k // groups
    num_cu = _get_cu_num(device)
    target = TILE_MIN_WAVES_PER_CU * num_cu

    # Largest first. A tile of the ladder wider than kg is still worth its masked
    # columns: it keeps more waves per block and halves the A traffic per output
    # element. Below TILE_MIN_N_FILL the wasted columns take over.
    wide_n = TILE_WIDE_N[1]
    long_k = crs is None or crs // TILE_K >= TILE_WIDE_MIN_K_TILES
    tiles = [TILE_WIDE_N] if (kg % wide_n == 0 and long_k) or wide_n * TILE_MIN_N_FILL <= kg <= wide_n else []
    tiles += [t for t in TILE_LADDER if kg >= t[1] * TILE_MIN_N_FILL] or [TILE_LADDER[-1]]

    def split(tile):
        return 1 if crs is None else _auto_splitk(npq, crs, k, groups, tile, num_cu)

    alone = next((t for t in tiles if _waves(npq, kg, groups, t) >= target), None)
    if alone is None:
        # Nothing fills the device by itself: the largest tile split-K fills it.
        return next((t for t in tiles if _waves(npq, kg, groups, t) * split(t) >= target), tiles[-1])
    if crs is None or _blocks(npq, kg, groups, alone) >= TILE_KEEP_BLOCKS_PER_CU * num_cu:
        return alone
    for tile in tiles[: tiles.index(alone)]:
        sk = split(tile)
        if _waves(npq, kg, groups, tile) * sk >= target and crs // TILE_K // sk >= SPLITK_PROMOTE_MIN_TILES_PER_SPLIT:
            return tile
    return alone


def _pick_wgm(npq, k, groups, tile, device):
    """L2 swizzle grouping for the chosen tile; see WGM_L2_SWIZZLE."""
    kg = k // groups
    if (kg + tile[1] - 1) // tile[1] < 2:
        return 1
    if _blocks(npq, kg, groups, tile) < WGM_MIN_BLOCKS_PER_CU * _get_cu_num(device):
        return 1
    return WGM_L2_SWIZZLE


def _dispatch(exe, *args, stream=None):
    """Run a builder's launcher, pre-compiling on first use.

    ``extra_args`` are the trailing scalars a variable-resolution conv3d takes
    on top of its tensors; empty for every other kernel. ``exe.compile``
    appends them itself, so they are only spelled out on the steady-state call.
    """
    cf = getattr(exe, "_cf", None)
    if cf is None:
        exe._cf = exe.compile(*args, stream=stream)
        return
    cf(*args, *getattr(exe, "extra_args", ()), _as_stream(stream))


def _ncdhw_to_ndhwc(x, stream):
    """Fast NCDHW->NDHWC via the tiled transpose kernel; falls back to torch."""
    n, c, t, h, w = x.shape
    s = t * h * w
    big = n * c * s > 0x7FFFFFFF
    if not (x.is_contiguous() and x.dtype == torch.bfloat16 and c % TR_VEC == 0):
        return x.permute(0, 2, 3, 4, 1).contiguous()
    if big and s > TR_MAX_BIG_S:
        return x.permute(0, 2, 3, 4, 1).contiguous()
    out = torch.empty((n, t, h, w, c), device=x.device, dtype=x.dtype)
    exe = compile_transpose_ncdhw_ndhwc(n, c, s)
    _dispatch(exe, out, x, stream=torch.cuda.current_stream() if stream is None else stream)
    return out


# Packing and casting are asynchronous. Reuse each copy only on its producer
# stream so that stream ordering covers both initialization and later reads.
_WEIGHT_CACHE = {}


def _pad_channels(c):
    return (c + LDG_VEC - 1) // LDG_VEC * LDG_VEC


LAYOUTS = {
    3: ("NCDHW", "NDHWC"),
    2: ("NCHW", "NHWC"),
    1: ("NCW", "NWC"),
}


def _check_layouts(rank, input_layout, output_layout):
    names = LAYOUTS[rank]
    for what, v in (("input_layout", input_layout), ("output_layout", output_layout)):
        assert v in names, f"{what} must be one of {names}, got {v!r}"


def _shape_ncdhw(x, ndhwc):
    """Unpack a 5-D input in either layout to (n, c, d, h, w)."""
    if ndhwc:
        n, d, h, w, c = x.shape
    else:
        n, c, d, h, w = x.shape
    return n, c, d, h, w


def _pad_spatial(x, ndhwc, pads, mode="constant"):
    """Pad (D, H, W) with torch's (w_lo, w_hi, h_lo, h_hi, d_lo, d_hi) ordering."""
    if mode == "constant":
        return torch.nn.functional.pad(x, ((0, 0) + pads) if ndhwc else pads), ndhwc
    if ndhwc:
        x = x.permute(0, 4, 1, 2, 3)
    return torch.nn.functional.pad(x, pads, mode=mode), False


def _evict_weight(key, _ref):
    """weakref callback: drop the entry the dead weight was pinning."""
    ent = _WEIGHT_CACHE.get(key)
    if ent is not None and ent[0]() is None:
        del _WEIGHT_CACHE[key]


def clear_weight_cache():
    """Drop all packed weights and converted biases after writes through ``.data``."""
    _WEIGHT_CACHE.clear()


def _pack_weight(w, cp):
    c = w.shape[1]
    wsrc = torch.nn.functional.pad(w, (0, 0, 0, 0, 0, 0, 0, cp - c)) if cp != c else w
    return wsrc.permute(0, 2, 3, 4, 1).contiguous().flatten(1)


def _prep_weight(w, cp=None):
    """Pack (K, C, T, R, S) -> (K, T*R*S*Cpad), memoized on the source weight.

    ``cp`` overrides the padded channel count (default: C rounded up to LDG_VEC).
    """
    cp = _pad_channels(w.shape[1]) if cp is None else cp
    # Inference tensors have no version counter to invalidate a cached copy.
    if w.is_inference():
        return _pack_weight(w, cp)
    anchor = w._base if w._base is not None else w
    key = (w.data_ptr(), cp, torch.cuda.current_stream(w.device).cuda_stream)
    stamp = (w._version, tuple(w.shape), w.stride(), w.dtype)
    ent = _WEIGHT_CACHE.get(key)
    if ent is not None and ent[0]() is anchor and ent[2] == stamp:
        return ent[1]
    wk = _pack_weight(w, cp)
    _WEIGHT_CACHE[key] = (
        weakref.ref(anchor, functools.partial(_evict_weight, key)),
        wk,
        stamp,
    )
    return wk


def _prep_bias(b, dtype=torch.float32):
    """The bias in ``dtype``, memoized like ``_prep_weight``: the cast is a launch per call.

    Keep fp32 biases in fp32 through accumulation.
    """
    if b.dtype == dtype and b.is_contiguous():
        return b
    if b.is_inference():
        return b.to(dtype).contiguous()
    anchor = b._base if b._base is not None else b
    key = ("bias", b.data_ptr(), dtype, torch.cuda.current_stream(b.device).cuda_stream)
    stamp = (b._version, tuple(b.shape), b.stride(), b.dtype)
    ent = _WEIGHT_CACHE.get(key)
    if ent is not None and ent[0]() is anchor and ent[2] == stamp:
        return ent[1]
    bf = b.to(dtype).contiguous()
    _WEIGHT_CACHE[key] = (
        weakref.ref(anchor, functools.partial(_evict_weight, key)),
        bf,
        stamp,
    )
    return bf


def _ncdhw_strides(t, ndhwc):
    """Element strides of a 5-D tensor in (N, C, D, H, W) order, whichever layout it is in."""
    s = t.stride()
    return (s[0], s[4], s[1], s[2], s[3]) if ndhwc else tuple(s)


def _conv_depthwise(x, weight, bias, in_ndhwc, out_ndhwc, out_ext, stride, pad, dil, stream):
    """C/groups == 1: the direct stencil kernel, not an implicit GEMM padded 8x on C."""
    x = x.contiguous()
    n, c, d, h, w = _shape_ncdhw(x, in_ndhwc)
    k, _, kt, kh, kw = weight.shape
    do, ho, wo = out_ext
    y = torch.empty((n, do, ho, wo, k) if out_ndhwc else (n, k, do, ho, wo), device=x.device, dtype=torch.bfloat16)
    has_bias = bias is not None
    bias_arg = _prep_bias(bias) if has_bias else torch.empty(1, device=x.device, dtype=torch.float32)
    exe = compile_conv_depthwise(
        n,
        k,
        k // c,
        d,
        h,
        w,
        do,
        ho,
        wo,
        kt,
        kh,
        kw,
        stride,
        pad,
        dil,
        _ncdhw_strides(x, in_ndhwc),
        _ncdhw_strides(y, out_ndhwc),
        has_bias,
    )
    _dispatch(
        exe, y, x, weight.contiguous(), bias_arg, stream=torch.cuda.current_stream() if stream is None else stream
    )
    return y


# A 1x1 conv's bias is a second pass over y as long as the GEMM itself on these
# memory-bound shapes, so with a bias the conv runs as one ``gemm_a16w16`` with the
# bias in its epilogue. C must be whole K tiles of that kernel: GEMM1X1_K_TILE, or
# twice that for the 256x256 half-tile-interleaved config. 256x256 is used when
# both GEMM extents reach GEMM1X1_WIDE_MIN and its grid covers the device; a
# side too thin for TILE_MIN_N_FILL of 128 gets 64 instead; 64x64 when even
# 128x128 would leave half the CUs idle, and 128x128 otherwise.
GEMM1X1_K_TILE = 64
GEMM1X1_WIDE_MIN = 512
# gemm_a16w16 addresses each operand through one buffer descriptor; past 2 GiB
# the conv stays on torch.matmul (a 7.5 GiB input faults).
GEMM1X1_MAX_BYTES = 0x7FFFFFFF


class _GemmTile(NamedTuple):
    block_m: int
    block_n: int
    m_waves: int = 2
    n_waves: int = 2
    use_half_tile_interleaved: bool = False


_GEMM_WIDE = _GemmTile(256, 256, 2, 4, True)
_GEMM_MID = _GemmTile(128, 128)
_GEMM_SMALL = _GemmTile(64, 64)


def _gemm_tiles(m, n, hti_ok):
    """Include the heuristic tile, even on thin and underfilled grids."""
    if hti_ok and min(m, n) >= 128:
        yield _GEMM_WIDE
    yield _GEMM_MID
    if min(m, n) < TILE_MIN_N_FILL * _GEMM_MID.block_m:
        yield _GemmTile(64, 128) if m < n else _GemmTile(128, 64)
    yield _GEMM_SMALL


def _pointwise_tiles(m, n, hti_ok):
    yield from _gemm_tiles(m, n, hti_ok)
    if m <= 32:
        # One or two MFMA rows per wave for small channel counts.
        yield _GemmTile(16, 128, 1, 2)
        yield _GemmTile(32, 128, 1, 2)
        yield _GemmTile(32, 64, 1, 2)
    elif min(m, n) >= 128:
        yield _GemmTile(64, 128)
        yield _GemmTile(128, 64)


def _gemm_bias(bias):
    if bias is None:
        return None
    return _prep_bias(bias, torch.bfloat16 if bias.dtype == torch.bfloat16 else torch.float32)


def _dma_compatible(matrix, alignment=GFX950_DMA_BYTES):
    """Check a row-major operand before choosing the vectorized GEMM."""
    return (
        matrix.stride(-1) == 1
        and matrix.data_ptr() % alignment == 0
        and matrix.stride(-2) * matrix.element_size() % alignment == 0
    )


def _gemm_blocks(rows, cols, cfg):
    return -(-rows // cfg.block_m) * -(-cols // cfg.block_n)


def _conv1x1(x, wm, bias, in_ndhwc, out_ndhwc, sizes, stream, tune):
    """Tune eligible 1x1 GEMMs against the torch matmul fallback."""
    n, d, h, w = sizes
    k, c = wm.shape
    dhw = d * h * w
    b = _gemm_bias(bias)

    def _torch():
        if in_ndhwc:
            y = _matmul_bias(x.reshape(n * dhw, c), wm.t(), b).reshape(n, d, h, w, k)
            return y if out_ndhwc else y.permute(0, 4, 1, 2, 3).contiguous()
        xs = x.reshape(c, dhw) if n == 1 else x.reshape(n, c, dhw)
        y = _matmul_bias(wm, xs, None if b is None else b.view(k, 1)).reshape(n, k, d, h, w)
        return y.permute(0, 2, 3, 4, 1).contiguous() if out_ndhwc else y

    # NC(D)HW can zero-fill B rows beyond C. In NDHWC they belong to the next pixel.
    rows, cols = (n * dhw, k) if out_ndhwc else (k, dhw)
    pad_k = c % GEMM1X1_K_TILE != 0
    if (bias is None and not tune) or in_ndhwc != out_ndhwc or (out_ndhwc and pad_k) or cols % 4 or not n:
        return _torch()
    packed_c = -(-c // GEMM1X1_K_TILE) * GEMM1X1_K_TILE
    if max(n * c * dhw, n * k * dhw, k * packed_c) * BF16_BYTES > GEMM1X1_MAX_BYTES:
        return _torch()
    x = x.contiguous()
    xs = x.view(n * dhw, c) if out_ndhwc else x.view(n, c, dhw)
    if not _dma_compatible(xs, GFX950_DMA_BYTES if out_ndhwc else 8) or (not pad_k and not _dma_compatible(wm)):
        return _torch()

    hti_c = -(-c // (2 * GEMM1X1_K_TILE)) * (2 * GEMM1X1_K_TILE)

    def _run(cfg):
        if out_ndhwc:
            y = gemm_a16w16(xs, wm.t(), bias=b, layout="nt", user_kwargs=cfg._asdict(), stream=stream)
            return y.view(n, d, h, w, k)
        a = wm
        if pad_k:
            a = _prep_weight(wm.view(k, c, 1, 1, 1), cp=hti_c if cfg.use_half_tile_interleaved else packed_c)
        y = torch.empty((n, k, d, h, w), device=x.device, dtype=x.dtype)
        for i in range(n):
            gemm_a16w16(
                a,
                xs[i],
                out=y[i],
                bias=b,
                bias_on_m=True,
                layout="nn",
                user_kwargs=cfg._asdict(),
                stream=stream,
                b_k_zero_fill=pad_k,
            )
        return y

    # Only the full-tile pipeline supports narrower row-major B loads.
    wide_b = out_ndhwc or (cols % 8 == 0 and _dma_compatible(xs))
    hti_ok = wide_b and (pad_k or c == hti_c) and k * hti_c * BF16_BYTES <= GEMM1X1_MAX_BYTES
    if tune:
        from kernels.conv.conv3d_autotune import autotune_conv3d

        candidates = [("torch",)] + [("gemm", *cfg) for cfg in _pointwise_tiles(rows, cols, hti_ok)]
        shape = (*sizes, c, k, out_ndhwc, None if b is None else str(b.dtype))

        def _run_candidate(candidate):
            return _torch() if candidate[0] == "torch" else _run(_GemmTile(*candidate[1:]))

        best = autotune_conv3d("bf16_1x1", shape, "bf16", candidates, x.device, _run_candidate)
        return _run_candidate(best)

    num_cu = _get_cu_num(x.device)
    if min(rows, cols) >= GEMM1X1_WIDE_MIN and hti_ok and _gemm_blocks(rows, cols, _GEMM_WIDE) >= num_cu:
        cfg = _GEMM_WIDE
    elif not wide_b and rows <= 32:
        cfg = _GemmTile(16 if rows <= 16 else 32, 128, 1, 2)
    elif min(rows, cols) < TILE_MIN_N_FILL * _GEMM_MID.block_m:
        cfg = _GemmTile(64, 128) if rows < cols else _GemmTile(128, 64)
    elif _gemm_blocks(rows, cols, _GEMM_MID) >= num_cu // 2:
        cfg = _GEMM_MID
    else:
        cfg = _GEMM_SMALL
    return _run(cfg)


# Convolutions whose GEMM fills the device run on ``gemm_a16w16`` with the input
# gathered im2col-style straight from NDHWC (``Im2colRows``): its 64-deep K tiles
# and half-tile-interleaved pipeline outrun this module's kernel there. C must be
# whole 64-wide K tiles, so a tile never straddles two filter taps. The 256x256
# config is used when both GEMM extents fill a whole tile and its grid fills the
# device; else 128x128 when the output channels fill TILE_MIN_N_FILL of a tile
# and the grid still puts TILE_KEEP_BLOCKS_PER_CU blocks on every CU. Smaller
# grids stay on the implicit kernel, where a 256-wide tile split over K does
# better than a 128x128 grid of about one block per CU.
IM2COL_GEMM_K_TILE = 64


def _im2col_tiles(x2, w_packed, bias, out_ndhwc, rows, tune):
    """Filter gathered GEMMs by operand constraints before looking up a winner."""
    k = w_packed.shape[0]
    if not out_ndhwc and rows.n != 1:
        return ()
    m, n = (rows.rows, k) if out_ndhwc else (k, rows.rows)
    if n % 4 or max(rows.x_elems, m * n, k * rows.cols) * BF16_BYTES > GEMM1X1_MAX_BYTES:
        return ()
    if x2.stride(0) != rows.c or not _dma_compatible(x2) or not _dma_compatible(w_packed):
        return ()
    hti_ok = (rows.cols // IM2COL_GEMM_K_TILE) % 2 == 0
    if tune:
        # Let the sweep decide whether a partially occupied grid is worthwhile.
        return tuple(_gemm_tiles(m, n, hti_ok))

    num_cu = _get_cu_num(x2.device)
    wide, mid = _GEMM_WIDE, _GEMM_MID
    if hti_ok and min(m, n) >= wide.block_m and _gemm_blocks(m, n, wide) >= num_cu:
        cfg = wide
    elif k >= TILE_MIN_N_FILL * mid.block_m and _gemm_blocks(m, n, mid) >= TILE_KEEP_BLOCKS_PER_CU * num_cu:
        cfg = mid
    else:
        return ()
    kwargs = dict(block_k=IM2COL_GEMM_K_TILE, stages=2, split_k=1, k_waves=1, group_m=0, **cfg._asdict())
    kwargs.update(
        a_is_transposed=False,
        b_is_transposed=True,
        in_dtype_id=GEMM_A16W16_DTYPE_BF16,
        out_dtype_id=GEMM_A16W16_DTYPE_BF16,
        has_bias=bias is not None,
        bias_on_m=not out_ndhwc,
        gather_a=tuple(rows) if out_ndhwc else (),
        gather_b=() if out_ndhwc else tuple(rows),
    )
    return (cfg,) if make_gemm_a16w16_param_and_validate(m, n, rows.cols, kwargs) is not None else ()


def _conv_im2col_gemm(x2, w_packed, bias, out_ndhwc, rows, stream, tile):
    """Gather A for NDHWC output or B for single-sample NC(D)HW output."""
    k = w_packed.shape[0]
    cfg = tile._asdict()
    b = _gemm_bias(bias)
    if out_ndhwc:
        y = gemm_a16w16(x2, w_packed.t(), bias=b, layout="nt", user_kwargs=cfg, stream=stream, im2col_a=rows)
        return y.view(rows.n, rows.do, rows.ho, rows.wo, k)
    y = gemm_a16w16(
        w_packed, x2.t(), bias=b, bias_on_m=True, layout="nt", user_kwargs=cfg, stream=stream, im2col_b=rows
    )
    return y.view(1, k, rows.do, rows.ho, rows.wo)


def _is_patch_shape(*, groups, c, kt, kh, kw, st, sh, sw, pt, ph, pw, dt, dh, dw) -> bool:
    """Non-overlapping patches whose C the gather would pad: im2col is a reshape, so a plain GEMM."""
    return (
        groups == 1
        and c % LDG_VEC != 0
        and (st, sh, sw) == (kt, kh, kw)
        and pt == ph == pw == 0
        and dt == dh == dw == 1
    )


def _matmul_bias(a, b, bias):
    """Add fp32 bias before rounding the matrix product to bf16."""
    if bias is None:
        return torch.matmul(a, b)
    if bias.dtype == torch.float32:
        if a.ndim == b.ndim == 2:
            y = torch.mm(a, b, out_dtype=torch.float32)
        else:
            batch = a.shape[0] if a.ndim == 3 else b.shape[0]
            y = torch.bmm(a.expand(batch, -1, -1), b.expand(batch, -1, -1), out_dtype=torch.float32)
        return y.add_(bias).to(a.dtype)
    if a.ndim == b.ndim == 2:
        return torch.addmm(bias, a, b)
    return torch.matmul(a, b).add_(bias)


def _conv_patch_gemm(x, weight, bias, in_ndhwc, out_ndhwc, out_ext):
    """Patchify conv as one GEMM over the (patch, C*T*R*S) im2col matrix."""
    n, c, d, h, w = _shape_ncdhw(x, in_ndhwc)
    k, _, kt, kh, kw = weight.shape
    do, ho, wo = out_ext
    # Rows past the last whole patch are not read; reshape copies only when the
    # permute leaves the patch elements non-contiguous.
    if in_ndhwc:
        a = x[:, : do * kt, : ho * kh, : wo * kw].reshape(n, do, kt, ho, kh, wo, kw, c)
        a = a.permute(0, 1, 3, 5, 7, 2, 4, 6)
    else:
        a = x[:, :, : do * kt, : ho * kh, : wo * kw].reshape(n, c, do, kt, ho, kh, wo, kw)
        a = a.permute(0, 2, 4, 6, 1, 3, 5, 7)
    dhw = do * ho * wo
    a = a.reshape(n * dhw, c * kt * kh * kw)
    wm = weight.reshape(k, c * kt * kh * kw)
    b = _gemm_bias(bias)
    if out_ndhwc or dhw == 1:
        # (patch, K) is already NDHWC, and NCDHW too when a sample is one patch.
        y = _matmul_bias(a, wm.t(), b)
        y = y.view(n, do, ho, wo, k)
        return y if out_ndhwc else y.permute(0, 4, 1, 2, 3).contiguous()
    y = _matmul_bias(wm, a.view(n, dhw, -1).transpose(1, 2), None if b is None else b.view(1, k, 1))
    return y.view(n, k, do, ho, wo)


def _conv_c1_gemm(x, weight, bias, out_ndhwc, sw, pw):
    """One input channel in 1-D: the windows are a strided view of x, so a plain GEMM.

    The gather would pad C=1 to its 8-wide vector, so 7/8 of its loads and of
    its K axis would be zeros.
    """
    n = x.shape[0]
    k, kw = weight.shape[0], weight.shape[-1]
    xr = x.reshape(n, -1)
    if pw:
        xr = torch.nn.functional.pad(xr, (pw, pw))
    a = xr.unfold(1, kw, sw)
    wo = a.shape[1]
    wm = weight.reshape(k, kw)
    b = _gemm_bias(bias)
    if out_ndhwc:
        y = _matmul_bias(a, wm.t(), b)
        return y.view(n, 1, 1, wo, k)
    y = _matmul_bias(wm, a.transpose(1, 2), None if b is None else b.view(1, k, 1))
    return y.view(n, k, 1, 1, wo)


def _resolve_splitk(splitk, npq, crs, k, device, tile=DEFAULT_TILE, groups=1):
    """K splits to launch."""
    k_tiles = (crs + TILE_K - 1) // TILE_K
    if splitk is None:
        # Not SPLITK_MAX_STAGING_BYTES: the top half of that window is only
        # addressable through the unsigned reinterpretation the constant
        # documents, and a split nobody asked for does not go there.
        ws_limit = SPLITK_AUTO_MAX_STAGING_BYTES
        sk = _auto_splitk(npq, crs, k, groups, tile, _get_cu_num(device))
    else:
        ws_limit = SPLITK_MAX_STAGING_BYTES
        sk = max(1, splitk)
    while sk > 1 and (k_tiles % sk != 0 or sk * npq * k * 4 > ws_limit):
        sk -= 1
    return sk


def _as_tuple(v, rank, name):
    if isinstance(v, int):
        return (v,) * rank
    t = tuple(v)
    if len(t) == 1:
        return t * rank
    assert len(t) == rank, f"{name} must be an int or a sequence of 1 or {rank} ints, got {tuple(v)}"
    return t


def _resolve_padding(padding, kernel, stride, dilation):
    """Normalize torch's ``padding`` argument to a (low, high) pair of per-axis triples."""
    if not isinstance(padding, str):
        p = _as_tuple(padding, 3, "padding")
        assert min(p) >= 0, f"negative padding is not supported, got (pt, ph, pw) = {p}"
        return p, p
    if padding == "valid":
        return (0, 0, 0), (0, 0, 0)
    if padding != "same":
        raise ValueError(f"padding string must be 'same' or 'valid', got {padding!r}")
    assert all(
        s == 1 for s in stride
    ), f"padding='same' is not supported for strided convolutions, got stride {tuple(stride)}"
    total = [dl * (kn - 1) for kn, dl in zip(kernel, dilation)]
    return tuple(t // 2 for t in total), tuple(t - t // 2 for t in total)


def _conv3d_impl(
    x,
    weight,
    bias=None,
    stride=1,
    padding=0,
    dilation=1,
    groups=1,
    padding_mode="zeros",
    splitk=None,
    stream=None,
    tile=None,
    wgm=None,
    autotune=None,
    input_layout="NCDHW",
    output_layout="NCDHW",
):
    _check_layouts(3, input_layout, output_layout)

    in_ndhwc = input_layout == "NDHWC"
    out_ndhwc = output_layout == "NDHWC"
    n, c, d, h, w = _shape_ncdhw(x, in_ndhwc)
    k, wc, kt, kh, kw = weight.shape

    for name, t in (("x", x), ("weight", weight), ("bias", bias)):
        assert t is None or t.is_cuda, f"flydsl_conv_implicit needs GPU tensors; {name} is on {t.device}"
    assert (
        x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16
    ), f"flydsl_conv_implicit is a bf16-only kernel; got x={x.dtype}, weight={weight.dtype}"
    assert bias is None or (bias.dim() == 1 and bias.numel() == k), (
        f"bias must be a 1-D tensor of {k} elements, one per output channel; " f"got shape {tuple(bias.shape)}"
    )
    groups = int(groups)
    assert groups >= 1, f"groups must be >= 1, got {groups}"
    assert c % groups == 0, f"in-channels {c} not divisible by groups {groups}"
    assert k % groups == 0, f"out-channels {k} not divisible by groups {groups}"
    assert wc == c // groups, f"weight in-channels {wc} != C/groups = {c // groups}"
    st, sh, sw = _as_tuple(stride, 3, "stride")

    assert min(st, sh, sw) >= 1, f"non-positive stride is not supported, got (st, sh, sw) = {(st, sh, sw)}"
    dt, dh, dw = _as_tuple(dilation, 3, "dilation")
    assert min(dt, dh, dw) >= 1, f"dilation must be >= 1, got {(dt, dh, dw)}"
    pad_lo, pad_hi = _resolve_padding(padding, (kt, kh, kw), (st, sh, sw), (dt, dh, dw))
    pt, ph, pw = pad_lo
    assert padding_mode in PADDING_MODES, f"padding_mode must be one of {PADDING_MODES}, got {padding_mode!r}"

    if padding_mode in ("reflect", "circular"):
        for ax, (p, ext) in enumerate(zip(map(max, pad_lo, pad_hi), (d, h, w))):
            if padding_mode == "reflect":
                assert p < ext, f"reflect padding {p} must be < input extent {ext} on spatial axis {ax}"
            else:
                assert p <= ext, f"circular padding {p} must be <= input extent {ext} on spatial axis {ax}"

    if pad_lo != pad_hi:
        if padding_mode == "zeros":
            x, in_ndhwc = _pad_spatial(x, in_ndhwc, (0, pad_hi[2] - pw, 0, pad_hi[1] - ph, 0, pad_hi[0] - pt))
        else:
            x, in_ndhwc = _pad_spatial(
                x,
                in_ndhwc,
                (pw, pad_hi[2], ph, pad_hi[1], pt, pad_hi[0]),
                mode=padding_mode,
            )
            pt = ph = pw = 0
        n, c, d, h, w = _shape_ncdhw(x, in_ndhwc)

    inline_pad = padding_mode != "zeros" and bool(pt or ph or pw)
    # Whether the kernel's 64-bit BIG_IN address path would engage for this input;
    # it supports only zero padding, so any other mode is padded on the host first.
    cp = _pad_channels(c // groups) * groups
    big_in = n * cp * (d + 2 * pt) * (h + 2 * ph) * (w + 2 * pw) > 0x7FFFFFFF
    if inline_pad and big_in:
        x, in_ndhwc = _pad_spatial(x, in_ndhwc, (pw, pw, ph, ph, pt, pt), mode=padding_mode)
        n, c, d, h, w = _shape_ncdhw(x, in_ndhwc)
        pt = ph = pw = 0
        inline_pad = False
    pad_mode = padding_mode if inline_pad else "zeros"

    tune = AUTOTUNE_ENABLED if autotune is None else autotune
    allow_gemm = tile is None and splitk is None and wgm is None and groups == 1
    # Post-normalisation pads, so "same"→0 lands here.
    if _is_matmul_shape(groups=groups, kt=kt, kh=kh, kw=kw, st=st, sh=sh, sw=sw, pt=pt, ph=ph, pw=pw):
        return _conv1x1(x, weight.reshape(k, c), bias, in_ndhwc, out_ndhwc, (n, d, h, w), stream, tune and allow_gemm)

    do = out_extent(d, pt, dt, kt, st)
    ho = out_extent(h, ph, dh, kh, sh)
    wo = out_extent(w, pw, dw, kw, sw)
    assert min(do, ho, wo) >= 1, f"dilated filter is larger than the padded input: output ({do}, {ho}, {wo})"
    npq = n * do * ho * wo

    if n == 0:
        empty = (0, do, ho, wo, k) if out_ndhwc else (0, k, do, ho, wo)
        return torch.empty(empty, device=x.device, dtype=torch.bfloat16)

    # Shapes the implicit GEMM would mostly spend on channel padding. Pads here
    # are zeros-only: a reflect/circular pad still inline is left to the kernel.
    if not inline_pad:
        if wc == 1 and groups > 1 and depthwise_supported(n * c * d * h * w, npq * k, kt * kh * kw):
            return _conv_depthwise(
                x, weight, bias, in_ndhwc, out_ndhwc, (do, ho, wo), (st, sh, sw), (pt, ph, pw), (dt, dh, dw), stream
            )
        if _is_patch_shape(
            groups=groups, c=c, kt=kt, kh=kh, kw=kw, st=st, sh=sh, sw=sw, pt=pt, ph=ph, pw=pw, dt=dt, dh=dh, dw=dw
        ):
            return _conv_patch_gemm(x, weight, bias, in_ndhwc, out_ndhwc, (do, ho, wo))
        if groups == 1 and c == 1 and d == h == 1 and kt == kh == 1 and pt == ph == 0 and dw == 1:
            return _conv_c1_gemm(x, weight, bias, out_ndhwc, sw, pw)

    cg = c // groups
    cgp = _pad_channels(cg)
    c_in = c
    if cgp != cg:
        if in_ndhwc:
            x = torch.nn.functional.pad(x.reshape(n, d, h, w, groups, cg), (0, cgp - cg))
            x = x.reshape(n, d, h, w, groups * cgp)
        else:
            x = torch.nn.functional.pad(x.reshape(n, groups, cg, d, h, w), (0, 0, 0, 0, 0, 0, 0, cgp - cg))
            x = x.reshape(n, groups * cgp, d, h, w)
    c = groups * cgp
    crs = cgp * kt * kh * kw

    # Both kernels consume the same packed operands. Prepare them only once per sweep.
    x_ndhwc = x.contiguous() if in_ndhwc else _ncdhw_to_ndhwc(x, stream)
    w_packed = _prep_weight(weight)
    gemm_tiles = ()
    if allow_gemm and not inline_pad and c_in % IM2COL_GEMM_K_TILE == 0:
        rows = Im2colRows(n, c, d, h, w, do, ho, wo, kt, kh, kw, st, sh, sw, pt, ph, pw, dt, dh, dw)
        x2 = x_ndhwc.view(-1, c)
        gemm_tiles = _im2col_tiles(x2, w_packed, bias, out_ndhwc, rows, tune)
        if gemm_tiles and not tune:
            return _conv_im2col_gemm(x2, w_packed, bias, out_ndhwc, rows, stream, gemm_tiles[0])

    launch_stream = torch.cuda.current_stream() if stream is None else stream
    has_bias = bias is not None
    bias_arg = None
    out_shape = (n, do, ho, wo, k) if out_ndhwc else (n, k, do, ho, wo)

    def _run(the_tile, the_wgm=1):
        nonlocal bias_arg
        if bias_arg is None:
            bias_arg = _prep_bias(bias) if has_bias else torch.empty(1, device=x.device, dtype=torch.float32)
        sk = _resolve_splitk(splitk, npq, crs, k, x.device, the_tile, groups)
        if sk > 1:
            # One output-shaped fp32 slice per split, each written whole by its
            # split, so nothing needs zeroing; the reduction sums them into y.
            y = torch.empty((sk, npq * k), device=x.device, dtype=torch.float32)
        else:
            y = torch.empty(out_shape, device=x.device, dtype=torch.bfloat16)
        dyn_hw = _dyn_hw_ok(n, groups * _pad_channels(c_in // groups), d, h, w, k, npq, the_tile)
        exe = compile_conv3d_implicit(
            Conv3dImplicitParam(
                n=n,
                c=c,
                d=d,
                h=h,
                w=w,
                k=k,
                kt=kt,
                kh=kh,
                kw=kw,
                st=st,
                sh=sh,
                sw=sw,
                pt=pt,
                ph=ph,
                pw=pw,
                dt=dt,
                dh=dh,
                dw=dw,
                pad_mode=pad_mode,
                has_bias=has_bias,
                splitk=sk,
                tile=tuple(the_tile),
                wgm=the_wgm,
                groups=groups,
                out_ndhwc=out_ndhwc,
                dyn_hw=dyn_hw,
            )
        )
        _dispatch(exe, y, x_ndhwc, w_packed, bias_arg, stream=launch_stream)
        if sk == 1:
            return y
        # Time the complete convolution, including the split-K reduction.
        out = torch.empty(out_shape, device=x.device, dtype=torch.bfloat16)
        reduce_exe = compile_splitk_reduce(sk, k, out_ndhwc, has_bias, npq * k, do * ho * wo)
        _dispatch(reduce_exe, out, y, bias_arg, stream=launch_stream)
        return out

    forced_wgm = None if wgm is None else max(1, int(wgm))
    if tile is not None:
        return _run(tuple(tile), forced_wgm or 1)
    if tune:
        from kernels.conv.conv3d_autotune import BF16_CANDIDATES, WGM_VALUES, autotune_conv3d

        wgms = WGM_VALUES if forced_wgm is None else (forced_wgm,)
        candidates = [(t, v) for t in BF16_CANDIDATES for v in wgms]
        candidates.extend(("im2col", *cfg) for cfg in gemm_tiles)
        shape = (n, c_in, d, h, w, k, kt, kh, kw, st, sh, sw, pt, ph, pw, dt, dh, dw, pad_mode)
        shape += (None if bias is None else str(bias.dtype), groups, in_ndhwc, out_ndhwc, splitk)

        def _run_candidate(candidate):
            if candidate[0] == "im2col":
                return _conv_im2col_gemm(x2, w_packed, bias, out_ndhwc, rows, stream, _GemmTile(*candidate[1:]))
            return _run(*candidate)

        best = autotune_conv3d("bf16", shape, "bf16", candidates, x.device, _run_candidate)
        return _run_candidate(best)

    chosen_tile = _pick_tile(npq, k, groups, x.device, crs)
    return _run(chosen_tile, forced_wgm or _pick_wgm(npq, k, groups, chosen_tile, x.device))


def _conv2d_impl(
    x,
    weight,
    bias=None,
    stride=1,
    padding=0,
    dilation=1,
    input_layout="NCHW",
    output_layout="NCHW",
    **kwargs,
):
    assert x.dim() == 4 and weight.dim() == 4, "conv2d expects (N,C,H,W) / (K,C,R,S)"
    _check_layouts(2, input_layout, output_layout)
    sh, sw = _as_tuple(stride, 2, "stride")
    dh, dw = _as_tuple(dilation, 2, "dilation")

    if isinstance(padding, str):
        p3 = padding
    else:
        ph, pw = _as_tuple(padding, 2, "padding")
        p3 = (0, ph, pw)
    k, wc, r, s = weight.shape

    if input_layout == "NHWC":
        n, h, w, c = x.shape
        x5, in5 = x.reshape(n, 1, h, w, c), "NDHWC"
    else:
        n, c, h, w = x.shape
        x5, in5 = x.reshape(n, c, 1, h, w), "NCDHW"
    out5 = "NDHWC" if output_layout == "NHWC" else "NCDHW"
    w5 = weight.reshape(k, wc, 1, r, s)
    y5 = _conv3d_impl(
        x5,
        w5,
        bias=bias,
        stride=(1, sh, sw),
        padding=p3,
        dilation=(1, dh, dw),
        input_layout=in5,
        output_layout=out5,
        **kwargs,
    )
    if output_layout == "NHWC":
        return y5.reshape(y5.shape[0], y5.shape[2], y5.shape[3], y5.shape[4])
    return y5.reshape(y5.shape[0], y5.shape[1], y5.shape[3], y5.shape[4])


def _conv1d_impl(
    x,
    weight,
    bias=None,
    stride=1,
    padding=0,
    dilation=1,
    input_layout="NCW",
    output_layout="NCW",
    **kwargs,
):
    assert x.dim() == 3 and weight.dim() == 3, "conv1d expects (N,C,W) / (K,C,S)"
    _check_layouts(1, input_layout, output_layout)
    (sw,) = _as_tuple(stride, 1, "stride")
    (dw,) = _as_tuple(dilation, 1, "dilation")
    if isinstance(padding, str):
        p3 = padding
    else:
        p3 = (0, 0, _as_tuple(padding, 1, "padding")[0])
    k, wc, s = weight.shape
    if input_layout == "NWC":
        n, w, c = x.shape
        x5, in5 = x.reshape(n, 1, 1, w, c), "NDHWC"
    else:
        n, c, w = x.shape
        x5, in5 = x.reshape(n, c, 1, 1, w), "NCDHW"
    out5 = "NDHWC" if output_layout == "NWC" else "NCDHW"
    w5 = weight.reshape(k, wc, 1, 1, s)
    y5 = _conv3d_impl(
        x5,
        w5,
        bias=bias,
        stride=(1, 1, sw),
        padding=p3,
        dilation=(1, 1, dw),
        input_layout=in5,
        output_layout=out5,
        **kwargs,
    )
    if output_layout == "NWC":
        return y5.reshape(y5.shape[0], y5.shape[3], y5.shape[4])
    return y5.reshape(y5.shape[0], y5.shape[1], y5.shape[4])


def flydsl_conv_implicit(x, weight, bias=None, stride=1, padding=0, dilation=1, **kwargs):
    """Implicit-GEMM conv; rank from ``weight.dim() - 2`` (1/2/3).

    Layouts are independent: NCDHW/NDHWC (or NCHW/NHWC, NCW/NWC). Weight stays
    KC*. NDHWC input skips the pre-transpose. Split-K partials are reduced
    directly in the requested output layout.

    ``padding``: int, per-axis tuple, ``"valid"``, or ``"same"`` (stride 1).
    ``autotune=True`` benchmarks eligible gathered GEMMs against implicit kernels
    and eligible pointwise GEMMs against PyTorch. Winners are cached per shape.
    ``groups``: C and K must divide; depthwise (C/groups==1) runs ``conv_depthwise``.
    Raises ``RuntimeError`` outside ``SUPPORTED_GFX``.

    Packed weights and converted biases are cached per tensor and stream
    and rebuilt when the source tensor's ``_version`` changes. Writes through
    ``.data`` do not bump ``_version``, so call ``clear_weight_cache()`` after
    such writes. Inference tensors have no version counter and bypass the cache.
    """
    _check_supported_arch()
    spatial_rank = weight.dim() - 2
    if spatial_rank not in (1, 2, 3):
        raise ValueError(f"flydsl_conv_implicit supports 1D/2D/3D; got filter rank {weight.dim()}")
    unbatched = x.dim() == weight.dim() - 1
    if unbatched:
        x = x.unsqueeze(0)
    assert x.dim() == weight.dim(), f"x rank {x.dim()} != weight rank {weight.dim()}"
    impl = {3: _conv3d_impl, 2: _conv2d_impl, 1: _conv1d_impl}[spatial_rank]
    # do_bench records events on the current PyTorch stream. Enqueue torch
    # candidates, input packing and FlyDSL kernels on that same stream.
    stream = kwargs.get("stream")
    context = nullcontext()
    if stream is not None:
        raw = stream.value if hasattr(stream, "_is_stream_param") else stream
        if raw is None:
            raw = torch.cuda.default_stream(x.device)
        elif isinstance(raw, int):
            raw = torch.cuda.ExternalStream(raw, device=x.device)
        elif not isinstance(raw, torch.cuda.Stream):
            raw = torch.cuda.ExternalStream(raw.cuda_stream, device=x.device)
        context = torch.cuda.stream(raw)
    with context:
        y = impl(x, weight, bias=bias, stride=stride, padding=padding, dilation=dilation, **kwargs)
    return y.squeeze(0) if unbatched else y


# Back-compat alias for the pre-port FlyDSL public name.
conv3d_implicit = flydsl_conv_implicit
