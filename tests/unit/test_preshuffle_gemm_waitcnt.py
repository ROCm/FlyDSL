# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Verify gfx950 s_waitcnt encoding and DMA issue order in preshuffle_gemm."""

from pathlib import Path

import pytest
import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from kernels.gemm.preshuffle_gemm import compile_preshuffle_gemm

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]


def _barrier_segments(isa_text: str) -> list[list[str]]:
    """Split kernel ISA into comment-stripped instruction lists preceding each s_barrier."""
    segments: list[list[str]] = []
    cur: list[str] = []
    for raw in isa_text.splitlines():
        line = raw.split(";")[0].split("//")[0].strip()
        if not line or line.startswith("."):
            continue
        if line.startswith("s_barrier"):
            segments.append(cur)
            cur = []
        else:
            cur.append(line)
    return segments


def _compile_isa_segments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    lds_stage: int,
    in_dtype: str,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    N: int,
    K: int,
) -> list[list[str]]:
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path))
    monkeypatch.setenv("FLYDSL_DEBUG_DUMP_ASM", "1")
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")

    launch_fn = compile_preshuffle_gemm(
        N=N,
        K=K,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        in_dtype=in_dtype,
        out_dtype="bf16",
        use_async_copy=True,
        lds_stage=lds_stage,
    )
    M = tile_m * 2
    is_8bit = in_dtype in ("fp8", "int8")
    in_torch_dtype = torch.int8 if is_8bit else (torch.bfloat16 if in_dtype == "bf16" else torch.float16)
    c = torch.empty(M * N, dtype=torch.bfloat16, device="cpu")
    a = torch.empty(M * K, dtype=in_torch_dtype, device="cpu")
    b = torch.empty(N * K, dtype=in_torch_dtype, device="cpu")
    sa = torch.empty(M if is_8bit else 0, dtype=torch.float32, device="cpu")
    sb = torch.empty(N if is_8bit else 0, dtype=torch.float32, device="cpu")
    bias = torch.empty(0, dtype=torch.bfloat16, device="cpu")

    flyc.compile(launch_fn, c, a, b, sa, sb, bias, M, N, fx.Stream(None), compile_only=True)
    (isa_file,) = tmp_path.rglob("*_final_isa.s")
    return _barrier_segments(isa_file.read_text(encoding="utf-8"))


@pytest.mark.parametrize("lds_stage", [1, 2])
@pytest.mark.parametrize(
    "in_dtype,tile_m,tile_n,tile_k,N,K,expected_a_loads,expected_b_loads",
    [
        ("fp8", 64, 128, 256, 1024, 1024, 4, 8),
        ("fp8", 64, 256, 256, 1024, 1024, 4, 16),
        ("fp8", 64, 192, 512, 1536, 2048, 8, 24),
        ("fp8", 16, 256, 512, 1024, 2048, 2, 32),
        ("bf16", 64, 256, 256, 1024, 1024, 8, 32),
    ],
)
def test_preshuffle_async_copy_waitcnt_codegen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lds_stage: int,
    in_dtype: str,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    N: int,
    K: int,
    expected_a_loads: int,
    expected_b_loads: int,
):
    """Ensure async-copy preshuffle GEMM encodes VM-only s_waitcnt and preserves A/B load order.

    Regression test for #1683:
    - Prologue (both stage counts) and two-stage prefetch iterations issue A DMA before B loads
      and wait with ``s_waitcnt vmcnt(num_b_loads)`` rather than passing ``num_b_loads`` as a raw
      ``s_waitcnt`` bitfield (which decoded 16 and 32 as ``vmcnt(0) expcnt(...) lgkmcnt(0)``).
    - Single-stage iterations issue B before the first barrier and A DMA after it, so the barrier
      wait after A DMA must drain to ``s_waitcnt vmcnt(0)`` without spurious ``expcnt``/``lgkmcnt``.
    """
    segments = _compile_isa_segments(
        tmp_path,
        monkeypatch,
        lds_stage=lds_stage,
        in_dtype=in_dtype,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        N=N,
        K=K,
    )
    assert len(segments) >= 3

    expected_vm_wait = f"s_waitcnt vmcnt({min(expected_b_loads, 62)})"

    # Prologue (before barrier #0): A DMA must strictly precede B loads so vmcnt(num_b_loads)
    # drains every A DMA while leaving all B loads in flight.
    prologue = segments[0]
    pro_a = [i for i, op in enumerate(prologue) if op.startswith("buffer_load_") and "lds" in op]
    pro_b = [i for i, op in enumerate(prologue) if op.startswith("buffer_load_") and "lds" not in op]
    pro_waits = [op for op in prologue if op.startswith("s_waitcnt")]
    assert len(pro_a) == expected_a_loads
    assert len(pro_b) == expected_b_loads
    assert max(pro_a) < min(pro_b), "Prologue hoisted B loads ahead of A LDS DMA"
    # SIInsertWaitcnts may merge a pending kernarg s_load wait (lgkmcnt(0)) into the
    # prologue barrier wait, but expcnt must stay untouched and vmcnt must match num_b_loads.
    assert pro_waits[-1] in (expected_vm_wait, f"{expected_vm_wait} lgkmcnt(0)")

    if lds_stage == 2:
        prefetch_segs = [
            seg for seg in segments[1:] if any(op.startswith("buffer_load_") and "lds" in op for op in seg)
        ]
        assert len(prefetch_segs) >= 2
        for seg in prefetch_segs:
            a_pos = [i for i, op in enumerate(seg) if op.startswith("buffer_load_") and "lds" in op]
            b_pos = [i for i, op in enumerate(seg) if op.startswith("buffer_load_") and "lds" not in op]
            waits = [op for op in seg if op.startswith("s_waitcnt")]
            assert len(a_pos) == expected_a_loads
            assert len(b_pos) == expected_b_loads
            assert max(a_pos) < min(b_pos), "Two-stage loop hoisted B loads ahead of A LDS DMA"
            assert waits[-1] == expected_vm_wait
    else:
        # Single-stage main loop alternates: [B loads before mid-barrier], [A DMA + vmcnt(0) before end-barrier].
        tail_segs = segments[1:]
        assert len(tail_segs) >= 2 and len(tail_segs) % 2 == 0
        for b_seg, a_seg in zip(tail_segs[0::2], tail_segs[1::2]):
            b_seg_a = [op for op in b_seg if op.startswith("buffer_load_") and "lds" in op]
            b_seg_b = [op for op in b_seg if op.startswith("buffer_load_") and "lds" not in op]
            a_seg_a = [op for op in a_seg if op.startswith("buffer_load_") and "lds" in op]
            a_seg_b = [op for op in a_seg if op.startswith("buffer_load_") and "lds" not in op]
            a_waits = [op for op in a_seg if op.startswith("s_waitcnt")]
            assert len(b_seg_a) == 0 and len(b_seg_b) == expected_b_loads
            assert len(a_seg_a) == expected_a_loads and len(a_seg_b) == 0
            assert a_waits[-1] == "s_waitcnt vmcnt(0)"
