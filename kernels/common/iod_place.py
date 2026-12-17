# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""IOD-local placement of a dense GEMM's B ([N, K], 2-byte elements) on gfx1250.

On SPX + NPS1 a byte at ``addr`` is homed on IOD ``a14 ^ a17 ^ a20 ^ a23 ^ a26``.
In a physically contiguous allocation of at least 128 MiB, which the driver
aligns to 128 MiB, those bits are the offset's, so every 16 KiB granule's home
follows from its offset. Cluster ``cid`` of a launch runs on domain
``((cid + c) & 7) >> 2``, ``c`` the launch rotation read from HW_ID2
(``launch_rotation``); domain d runs on home d ^ 1.

The placed B is made of granules of 64 rows x tile_k elements (16 KiB at
tile_k 128). The n-tiles split in halves: tile ``tn`` belongs to domain
``tn // (NT / 2)``, and its granule ``g`` of k-tile ``kt`` is domain-local
granule ``q = ((tn % (NT / 2)) * KT + kt) * GPT + g``, at physical granule
``2 q + origin_half(q, d)`` of the allocation.
"""

import ctypes

import torch

GRAN = 16384
GRAN_ROWS = 64
PERIOD = 128 << 20
_HIP_DEVICE_MALLOC_CONTIGUOUS = 0x4


def origin_half(q, d):
    """Which granule of pair q, from a 128 MiB-aligned origin, is homed on the
    IOD of domain d (home = d ^ 1)."""
    return (d ^ 1 ^ (q >> 2) ^ (q >> 5) ^ (q >> 8) ^ (q >> 11)) & 1


def supported(N, K, tile_n, tile_k, cluster_n, eb=2):
    nt = N // tile_n
    return (
        tile_k * eb * GRAN_ROWS == GRAN
        and tile_n % GRAN_ROWS == 0
        and N % tile_n == 0
        and K % tile_k == 0
        and nt % (8 * cluster_n) == 0
    )


class _DeviceBytes:
    def __init__(self, ptr, nbytes):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


_HIP = None


def _hip():
    global _HIP
    if _HIP is None:
        import glob
        import os

        cands = [
            *glob.glob(os.path.join(os.path.dirname(torch.__file__), "lib", "libamdhip64.so*")),
            *glob.glob("/opt/rocm*/lib/libamdhip64.so*"),
            "libamdhip64.so",
        ]
        for c in cands:
            try:
                _HIP = ctypes.CDLL(c)
                break
            except OSError:
                continue
        if _HIP is None:
            raise OSError("libamdhip64.so not found")
    return _HIP


def contiguous_empty(nbytes, device=None):
    """[nbytes] uint8 in a physically contiguous allocation of at least PERIOD
    bytes. The flag is best effort: a fragmented heap costs locality, not
    correctness."""
    import weakref

    hip = _hip()
    ptr = ctypes.c_void_p()
    with torch.cuda.device(device):
        rc = hip.hipExtMallocWithFlags(
            ctypes.byref(ptr),
            ctypes.c_size_t(max(PERIOD, int(nbytes))),
            ctypes.c_uint(_HIP_DEVICE_MALLOC_CONTIGUOUS),
        )
    if rc != 0 or not ptr.value:
        raise MemoryError(f"hipExtMallocWithFlags(contiguous) failed: hipError {rc}")
    holder = _DeviceBytes(ptr.value, int(nbytes))
    p = ptr.value
    weakref.finalize(holder, lambda: hip.hipFree(ctypes.c_void_p(p))).atexit = False
    return torch.as_tensor(holder, device=device)


def granule_slots(N, K, tile_n, tile_k, eb=2, device="cuda"):
    """[NT * KT * GPT] physical granule of each (tn, kt, g) block, in that order."""
    nt, kt_n, gpt = N // tile_n, K // tile_k, tile_n // GRAN_ROWS
    half = nt // 2
    tn = torch.arange(nt, device=device, dtype=torch.int64).view(nt, 1, 1)
    kt = torch.arange(kt_n, device=device, dtype=torch.int64).view(1, kt_n, 1)
    g = torch.arange(gpt, device=device, dtype=torch.int64).view(1, 1, gpt)
    d = tn // half
    q = ((tn % half) * kt_n + kt) * gpt + g
    return (2 * q + origin_half(q, d)).reshape(-1)


def place(b, tile_n, tile_k, contiguous=True, chunk_rows=8192):
    """B [N, K] (2-byte, row major) packed into a fresh allocation in the
    placed layout; returns that uint8 tensor (same byte count)."""
    N, K = b.shape
    eb = b.element_size()
    nbytes = N * K * eb
    out = contiguous_empty(nbytes, b.device) if contiguous else torch.empty(nbytes, dtype=torch.uint8, device=b.device)
    slots = granule_slots(N, K, tile_n, tile_k, eb, b.device)
    kt_n, gpt = K // tile_k, tile_n // GRAN_ROWS
    dst = out.view(-1, GRAN)
    src = b.view(torch.uint8).view(N // tile_n, gpt, GRAN_ROWS, kt_n, tile_k * eb)
    nt_chunk = max(1, chunk_rows // tile_n)
    for t0 in range(0, N // tile_n, nt_chunk):
        t1 = min(N // tile_n, t0 + nt_chunk)
        blk = src[t0:t1].permute(0, 3, 1, 2, 4).reshape(-1, GRAN)
        dst[slots[t0 * kt_n * gpt : t1 * kt_n * gpt]] = blk
    return out
