# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Correctness tests for the QSA sparse-decode attention kernel (gfx950).

Each query row attends its own top-k selected pool positions, mapped through
``req_to_token``; entries outside ``[0, seq_lens[row])`` are skipped and a row
with no valid entry produces zeros. The reference is fp64 from the semantics.

Inputs are zero-mean with per-row and per-dimension magnitudes, so a dropped
K/V step or token changes the output instead of averaging out. The output
buffer is pre-filled with NaN, so an element the kernel never writes stays NaN.
Cases cover partial top-k tails, ``-1`` padding and holes, positions at
``seq_len``, a NaN pool slot 0 that no valid position maps to, the single-split
and split+reduce paths, int32/int64 index dtypes, and the Qwen3.8-Flash-Next
served decode shapes.
"""

import pytest
import torch

pytestmark = [pytest.mark.l2_device, pytest.mark.rocm_lower]

if not torch.cuda.is_available():
    pytest.skip("ROCm GPU is required", allow_module_level=True)

from flydsl.runtime.device import get_rocm_arch  # noqa: E402

_ARCH = str(get_rocm_arch())
if not _ARCH.startswith("gfx950"):
    pytest.skip(f"QSA sparse decode needs gfx950 MFMA/transposed-LDS reads, got {_ARCH}", allow_module_level=True)

from kernels.attention.qsa_sparse_decode import (  # noqa: E402
    HEAD_DIM,
    flydsl_qsa_sparse_decode,
    recommended_num_splits,
)

SCALE = HEAD_DIM**-0.5
# bf16 output (8-bit mantissa) against the fp64 reference: one output rounding
# step plus the fp32 online-softmax accumulation.
ATOL = 2.0**-6
RTOL = 2.0**-4


def _pool(num_slots, num_kv_heads, kv_dtype, seed):
    """Zero-mean bf16/fp8 KV pool with per-slot and per-dim magnitudes; slot 0 is NaN."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    dim_scale = torch.logspace(-0.5, 0.5, HEAD_DIM, device="cuda")
    slot_scale = torch.logspace(-0.3, 0.3, num_slots, device="cuda")[:, None, None]
    cache = []
    for _ in range(2):
        x = torch.randn(num_slots, num_kv_heads, HEAD_DIM, generator=gen, device="cuda", dtype=torch.float32)
        x = (x - x.mean(dim=-1, keepdim=True)) * dim_scale * slot_scale
        cache.append(x.to(kv_dtype))
    k_cache, v_cache = cache
    k_cache[0] = float("nan")
    v_cache[0] = float("nan")
    return k_cache, v_cache


def _make_inputs(rows, num_q_heads, num_kv_heads, topk, kv_dtype, num_slots, ctx, seed, rows_per_req):
    """Pool, request map and per-row selections with every masking case the kernel honors."""
    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(seed)
    dim_scale = torch.logspace(-0.5, 0.5, HEAD_DIM, device=dev)
    row_scale = torch.logspace(-0.3, 0.3, max(rows, 1), device=dev)[:rows, None, None]
    q = torch.randn(rows, num_q_heads, HEAD_DIM, generator=gen, device=dev, dtype=torch.float32)
    q = ((q - q.mean(dim=-1, keepdim=True)) * dim_scale * row_scale).to(torch.bfloat16)
    k_cache, v_cache = _pool(num_slots, num_kv_heads, kv_dtype, seed)

    assert ctx < num_slots, "context must fit the pool"
    num_reqs = max(1, -(-rows // rows_per_req))
    # Each request owns `ctx` distinct pool slots (never slot 0, which is NaN).
    req_to_token = torch.stack(
        [torch.randperm(num_slots - 1, generator=gen, device=dev)[:ctx] + 1 for _ in range(num_reqs)]
    )
    req_to_token = req_to_token.to(torch.int32).contiguous()
    row_req = (torch.arange(rows, device=dev) // rows_per_req).to(torch.int32)
    # Rows see prefixes of the request context, including a short row and an empty row.
    low = min(ctx, max(2, topk // 2))
    seq_lens = torch.randint(low, ctx, (rows,), generator=gen, device=dev, dtype=torch.int32)
    if rows > 1:
        seq_lens[0] = 0  # empty row -> zeros
        seq_lens[1] = min(ctx, 3)  # short row -> almost everything masked
    if rows > 2:
        seq_lens[2] = 1  # exactly one valid position
    indices = torch.full((rows, topk), -1, dtype=torch.int32, device=dev)
    for r in range(rows):
        seq_len = int(seq_lens[r])
        count = 0 if seq_len == 0 else min(topk, max(1, ((r + 1) * 977) % topk + 1), seq_len)
        if count:
            picked = torch.randperm(seq_len, generator=gen, device=dev)[:count].sort().values
            indices[r, :count] = picked.to(torch.int32)
            if count > 4:
                indices[r, count // 2] = -1  # hole: the tile bound must follow the last valid token
            if count < topk:
                indices[r, count] = seq_len  # in-range tensor value, masked by seq_len
    return q, k_cache, v_cache, req_to_token, row_req, indices, seq_lens


def _gather_f64(cache, slots):
    """cache[slots] in fp64; fp8 is indexed through its bytes (not every build indexes fp8)."""
    if cache.dtype == torch.bfloat16:
        return cache[slots].double()
    return cache.view(torch.uint8)[slots].view(cache.dtype).double()


def _reference(q, k_cache, v_cache, req_to_token, row_req, indices, seq_lens, scale):
    """fp64 softmax over each row's valid selections; a row with none is zero."""
    rows, num_q_heads, _ = q.shape
    num_kv_heads = k_cache.shape[1]
    group = num_q_heads // num_kv_heads
    out = torch.zeros(rows, num_q_heads, HEAD_DIM, dtype=torch.float64, device=q.device)
    qf = q.double()
    for r in range(rows):
        pos = indices[r].long()
        pos = pos[(pos >= 0) & (pos < int(seq_lens[r]))]
        if pos.numel() == 0:
            continue
        slots = req_to_token[int(row_req[r]), pos].long()
        kk = _gather_f64(k_cache, slots)
        vv = _gather_f64(v_cache, slots)
        for g in range(num_kv_heads):
            heads = slice(g * group, (g + 1) * group)
            probs = torch.softmax((qf[r, heads] @ kk[:, g].T) * scale, dim=-1)
            out[r, heads] = probs @ vv[:, g]
    return out


def _check(out, ref, msg):
    assert out.shape == ref.shape, f"{msg}: shape {tuple(out.shape)} != {tuple(ref.shape)}"
    assert torch.isfinite(out).all(), f"{msg}: non-finite output (an unwritten element stayed NaN)"
    err = (out.double() - ref).abs()
    bound = ATOL + RTOL * ref.abs()
    worst = (err / bound).max().item() if err.numel() else 0.0
    assert worst <= 1.0, f"{msg}: error/bound {worst:.3f}, max abs error {err.max().item():.3e}"


def _run(inputs, num_splits):
    """Call the kernel into a NaN-prefilled output and check it against the fp64 reference."""
    q = inputs[0]
    out = torch.full_like(q, float("nan"))
    result = flydsl_qsa_sparse_decode(*inputs, SCALE, num_splits=num_splits, out=out)
    assert result.data_ptr() == out.data_ptr()
    _check(result, _reference(*inputs, SCALE), msg=f"rows={q.shape[0]} heads={q.shape[1]} splits={num_splits}")
    return result


@pytest.mark.parametrize(
    "rows, num_q_heads, num_kv_heads, topk, kv_dtype, num_splits",
    [
        (1, 24, 2, 2051, torch.bfloat16, None),  # Qwen3.8 TP1 decode, one row
        (4, 24, 2, 65, torch.float8_e4m3fn, 1),  # partial top-k tail, single split writes directly
        (5, 24, 2, 700, torch.float8_e4m3fn, 1),  # single split, partial top-k tail
        (7, 3, 1, 512, torch.bfloat16, None),  # Qwen3.8 TP8 (3 query heads over 1 KV head)
        (3, 16, 1, 33, torch.bfloat16, 2),  # largest GQA group (16), two splits
        (5, 24, 2, 1, torch.float8_e4m3fn, None),  # topk=1
        (6, 24, 2, 700, torch.float8_e4m3fn, 4),  # split+reduce path, partial tail
    ],
)
def test_masking_matches_fp64_reference(rows, num_q_heads, num_kv_heads, topk, kv_dtype, num_splits):
    num_slots = 8192
    ctx = 4096
    inputs = _make_inputs(
        rows, num_q_heads, num_kv_heads, topk, kv_dtype, num_slots, ctx, seed=rows * 31 + topk, rows_per_req=4
    )
    if num_splits is None:
        num_splits = recommended_num_splits(rows, num_kv_heads, topk, inputs[0].device)
    out = _run(inputs, num_splits)
    if rows > 1:
        assert torch.count_nonzero(out[0]) == 0, "an empty row must produce zeros"


@pytest.mark.parametrize(
    "rows, num_slots, ctx",
    [
        (4, 88768, 60000),  # Qwen3.8-Flash-Next TP1 decode: one 4-row verify request
        pytest.param(
            48, 204288, 100000, marks=pytest.mark.large_shape, id="48x204288"
        ),  # 12 requests x 4 rows on a 204k-slot pool
    ],
)
@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_served_decode_shape(rows, num_slots, ctx, kv_dtype):
    num_q_heads, num_kv_heads, topk = 24, 2, 2051
    inputs = _make_inputs(
        rows, num_q_heads, num_kv_heads, topk, kv_dtype, num_slots, ctx, seed=rows + num_slots, rows_per_req=4
    )
    splits = recommended_num_splits(rows, num_kv_heads, topk, inputs[0].device)
    out = torch.full_like(inputs[0], float("nan"))
    result = flydsl_qsa_sparse_decode(*inputs, SCALE, num_splits=splits, out=out)
    _check(result, _reference(*inputs, SCALE), msg=f"served rows={rows} slots={num_slots} {kv_dtype}")


def test_single_split_and_split_reduce_agree():
    inputs = _make_inputs(5, 24, 2, 700, torch.float8_e4m3fn, 8192, 2048, seed=7, rows_per_req=1)
    ref = _reference(*inputs, SCALE)
    single = _run(inputs, 1)
    split = _run(inputs, 4)
    # Both arms write bf16; the two paths may differ only by accumulation order.
    assert (single.double() - split.double()).abs().max().item() <= 2.0 * (ATOL + RTOL * ref.abs().max().item())


def test_int64_row_and_seq_len_dtypes():
    q, k, v, req_to_token, row_req, indices, seq_lens = _make_inputs(
        5, 24, 2, 256, torch.bfloat16, 4096, 1024, seed=11, rows_per_req=2
    )
    inputs = (q, k, v, req_to_token, row_req.long(), indices, seq_lens.long())
    out = torch.full_like(q, float("nan"))
    result = flydsl_qsa_sparse_decode(*inputs, SCALE, num_splits=4, out=out)
    _check(result, _reference(*inputs, SCALE), msg="int64 row_req and seq_lens")


def test_empty_rows_and_zero_topk():
    q = torch.randn(3, 24, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(64, 2, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(64, 2, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    req_to_token = torch.arange(64, dtype=torch.int32, device="cuda").view(1, -1)
    row_req = torch.zeros(3, dtype=torch.int32, device="cuda")
    seq_lens = torch.zeros(3, dtype=torch.int32, device="cuda")
    out = torch.full_like(q, float("nan"))
    result = flydsl_qsa_sparse_decode(
        q,
        k,
        v,
        req_to_token,
        row_req,
        torch.full((3, 16), -1, dtype=torch.int32, device="cuda"),
        seq_lens,
        SCALE,
        num_splits=2,
        out=out,
    )
    assert torch.count_nonzero(result) == 0, "rows with no valid position must be zeros"
    assert torch.isfinite(result).all()

    zero_topk = flydsl_qsa_sparse_decode(
        q,
        k,
        v,
        req_to_token,
        row_req,
        torch.empty((3, 0), dtype=torch.int32, device="cuda"),
        seq_lens,
        SCALE,
        num_splits=1,
    )
    assert zero_topk.shape == q.shape and torch.count_nonzero(zero_topk) == 0


def test_cuda_graph_replay_tracks_new_inputs():
    rows, num_q_heads, num_kv_heads, topk = 8, 24, 2, 512
    first = _make_inputs(rows, num_q_heads, num_kv_heads, topk, torch.bfloat16, 8192, 4096, seed=0, rows_per_req=4)
    second = _make_inputs(rows, num_q_heads, num_kv_heads, topk, torch.bfloat16, 8192, 4096, seed=1, rows_per_req=4)
    live = tuple(t.clone() for t in first)
    splits = recommended_num_splits(rows, num_kv_heads, topk, live[0].device)
    out = torch.full_like(live[0], float("nan"))

    def run():
        return flydsl_qsa_sparse_decode(*live, SCALE, num_splits=splits, out=out)

    run()  # compile outside capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for dst, src in zip(live, second):
        dst.copy_(src)
    graph.replay()
    torch.cuda.synchronize()
    _check(out, _reference(*second, SCALE), msg="graph replay")


def test_non_gfx950_refused(monkeypatch):
    import kernels.attention.qsa_sparse_decode as kq

    monkeypatch.setattr(kq, "_is_gfx950", lambda: False)
    with pytest.raises(RuntimeError, match="requires gfx950"):
        kq.build_sparse_decode_attn(
            group_size=15,
            topk=64,
            softmax_scale=SCALE,
            single_split=True,
            row_req_i64=False,
            seq_lens_i64=False,
            kv_fp8=False,
        )
    with pytest.raises(RuntimeError, match="requires gfx950"):
        kq.build_sparse_decode_reduce(group_size=15, num_splits=1)
    q, k, v, req_to_token, row_req, indices, seq_lens = _make_inputs(
        4, 15, 1, 128, torch.bfloat16, 4096, 1024, seed=5, rows_per_req=2
    )
    with pytest.raises(ValueError, match="requires a ROCm gfx950 device"):
        kq.flydsl_qsa_sparse_decode(q, k, v, req_to_token, row_req, indices, seq_lens, SCALE, num_splits=2)


def test_argument_checks():
    q, k, v, req_to_token, row_req, indices, seq_lens = _make_inputs(
        4, 24, 2, 128, torch.bfloat16, 4096, 1024, seed=3, rows_per_req=2
    )

    def call(**overrides):
        args = {
            "q": q,
            "k_cache": k,
            "v_cache": v,
            "req_to_token": req_to_token,
            "row_req_pool_indices": row_req,
            "indices": indices,
            "seq_lens": seq_lens,
            "softmax_scale": SCALE,
            "num_splits": 4,
        }
        args.update(overrides)
        return flydsl_qsa_sparse_decode(**args)

    q_128 = q[..., :128].contiguous()
    k_128 = torch.empty(64, 2, 128, dtype=torch.bfloat16, device="cuda")
    k_fp8 = k.to(torch.float8_e4m3fn)
    k_1head = torch.empty(64, 1, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    k_5head = torch.empty(64, 5, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    strided = torch.empty(64, 2, HEAD_DIM, dtype=torch.bfloat16, device="cuda")[::2]

    for overrides in [
        {"q": q.half()},
        {"q": q.transpose(0, 1).contiguous().transpose(0, 1)},
        {"q": q_128, "k_cache": k_128, "v_cache": k_128},
        {"k_cache": k.half(), "v_cache": v.half()},
        {"k_cache": k_fp8, "v_cache": v},
        {"k_cache": k_1head, "v_cache": k_1head},  # GQA group 24 > 16
        {"k_cache": k_5head, "v_cache": k_5head},  # 24 query heads over 5 KV heads
        {"k_cache": strided, "v_cache": strided},
        {"q": q.cpu(), "k_cache": k.cpu(), "v_cache": v.cpu()},
        {"indices": indices.long()},
        {"indices": indices[:3]},
        {"indices": indices.t().contiguous().t()},
        {"req_to_token": req_to_token.long()},
        {"row_req_pool_indices": row_req[:3]},
        {"row_req_pool_indices": row_req.float()},
        {"seq_lens": seq_lens[:3]},
        {"out": torch.empty_like(q).transpose(0, 1).contiguous().transpose(0, 1)},
        {"out": torch.empty(q.shape, dtype=torch.half, device="cuda")},
    ]:
        with pytest.raises(ValueError):
            call(**overrides)
