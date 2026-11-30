# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Correctness for the token-granular (page size 1) ragged PA decode kernel."""

from __future__ import annotations

import pytest
import torch

from flydsl.runtime.device import get_rocm_arch
from kernels.attention import pa_decode_ragged_fast as ragged_module
from kernels.attention.pa_decode_ragged_fast import (
    can_use_pa_decode_ragged_fast,
    pa_decode_ragged_fast,
)

_ARCH = get_rocm_arch()
pytestmark = [
    pytest.mark.l2_device,
    pytest.mark.rocm_lower,
    pytest.mark.skipif(
        not _ARCH.startswith("gfx950"),
        reason=f"pa_decode_ragged_fast is gfx950-only, got {_ARCH}",
    ),
]

TOL = 0.01  # task bound: t * (|ref| + rms / 2)


def _tensors(lengths, heads, kv_heads, head_dim, seed, device):
    """A sparse slot pool with one free slot in every eight used ones, plus planted keys."""
    gen = torch.Generator(device=device).manual_seed(seed)
    group = heads // kv_heads
    lengths_t = torch.tensor(lengths, dtype=torch.int32, device=device)
    batch = lengths_t.numel()
    indptr = torch.zeros(batch + 1, dtype=torch.int32, device=device)
    indptr[1:] = torch.cumsum(lengths_t, 0)
    used = int(indptr[-1])
    pool = 1 + used + used // 8 + 1
    indices = (1 + torch.randperm(pool - 1, generator=gen, device=device)[:used]).to(torch.int32)
    query = torch.randn(batch, heads, head_dim, generator=gen, device=device).to(torch.bfloat16)
    keys = torch.randn(pool, kv_heads, head_dim, generator=gen, device=device).to(torch.bfloat16)
    values = torch.randn(pool, kv_heads, head_dim, generator=gen, device=device).to(torch.bfloat16)
    # Plant keys aligned with the queries so the output is O(1) instead of averaging to zero.
    for b in range(batch):
        n = int(lengths_t[b])
        rows = indices[int(indptr[b]) + torch.tensor([0, n - 1], device=device)].long()
        for g in range(kv_heads):
            mean = query[b, g * group : (g + 1) * group].float().mean((0, 1))
            keys[rows, g] = (4.0 * head_dim**0.5 * mean / mean.norm()).to(torch.bfloat16)
    return {"query": query, "keys": keys, "values": values, "kv_indptr": indptr, "kv_indices": indices}


def _reference(inputs, heads, kv_heads, head_dim):
    indptr = inputs["kv_indptr"].tolist()
    group = heads // kv_heads
    out = torch.empty(inputs["query"].shape, dtype=torch.float64, device=inputs["query"].device)
    for b in range(len(indptr) - 1):
        rows = inputs["kv_indices"][indptr[b] : indptr[b + 1]].long()
        k = inputs["keys"][rows].double()
        v = inputs["values"][rows].double()
        q = inputs["query"][b].double()
        for g in range(kv_heads):
            logits = torch.einsum("jd,kd->jk", q[g * group : (g + 1) * group], k[:, g]) * head_dim**-0.5
            out[b, g * group : (g + 1) * group] = torch.einsum("jk,kd->jd", logits.softmax(-1), v[:, g])
    return out


def _bound(inputs, ref, heads, kv_heads):
    group = heads // kv_heads
    rms = inputs["values"].double().square().mean(dim=(0, 2)).sqrt().repeat_interleave(group)[None, :, None]
    return TOL * (ref.abs() + rms / 2)


def _check(out, inputs, heads, kv_heads, head_dim):
    torch.cuda.synchronize()
    ref = _reference(inputs, heads, kv_heads, head_dim)
    bound = _bound(inputs, ref, heads, kv_heads)
    assert torch.isfinite(out).all()
    assert ((out.double() - ref).abs() <= bound).all()


@pytest.mark.parametrize(
    ("lengths", "heads", "kv_heads"),
    [
        ([65536], 8, 1),
        ([32768, 32768, 32768], 16, 2),
        ([19832, 38854, 60680, 37216, 15618, 59092, 22348, 29017], 8, 1),
        ([1, 1], 8, 1),
        ([4096] * 64, 8, 1),
        ([32768, 32768], 8, 8),  # group 1
        ([32768, 32768], 16, 1),  # group 16
        ([16384, 16384], 8, 1),  # exact 16K average gate
        ([65536, 1, 1, 1], 8, 1),  # mixed lengths, average clears the gate
    ],
)
def test_matches_fp64_reference(lengths, heads, kv_heads):
    device = torch.device("cuda")
    inputs = _tensors(lengths, heads, kv_heads, 256, seed=len(lengths) * 17 + lengths[0], device=device)
    out = torch.empty_like(inputs["query"])
    pa_decode_ragged_fast(
        out,
        inputs["query"],
        inputs["keys"],
        inputs["values"],
        inputs["kv_indptr"],
        inputs["kv_indices"],
    )
    _check(out, inputs, heads, kv_heads, 256)


def test_entry_accepts_4d_cache_view():
    device = torch.device("cuda")
    inputs = _tensors([32768, 32768], 8, 1, 256, seed=31, device=device)
    out = torch.empty_like(inputs["query"])
    assert can_use_pa_decode_ragged_fast(
        out,
        inputs["query"],
        inputs["keys"].view(-1, 1, 1, 256),
        inputs["values"].view(-1, 1, 1, 256),
        inputs["kv_indptr"],
        inputs["kv_indices"],
    )
    pa_decode_ragged_fast(
        out,
        inputs["query"],
        inputs["keys"].view(-1, 1, 1, 256),
        inputs["values"].view(-1, 1, 1, 256),
        inputs["kv_indptr"],
        inputs["kv_indices"],
    )
    _check(out, inputs, 8, 1, 256)


def _small(heads, kv_heads, head_dim, rows, num_seqs=1):
    device = torch.device("cuda")
    assert rows % num_seqs == 0
    query = torch.randn(rows, heads, head_dim, device=device).to(torch.bfloat16)
    keys = torch.randn(max(rows, 1), kv_heads, head_dim, device=device).to(torch.bfloat16)
    values = torch.randn_like(keys)
    per_seq = rows // num_seqs
    indptr = torch.arange(num_seqs + 1, dtype=torch.int32, device=device) * per_seq
    indices = torch.arange(rows, dtype=torch.int32, device=device)
    return query, keys, values, indptr, indices


@pytest.mark.parametrize(
    "case", ["arch", "empty_indices", "non_contiguous", "head_dim", "query_length", "group", "sequences"]
)
def test_refuses_unsupported_launch(monkeypatch, case):
    device = torch.device("cuda")
    if case == "arch":
        inputs = _tensors([32768, 32768], 8, 1, 256, seed=43, device=device)
        args = (
            torch.empty_like(inputs["query"]),
            inputs["query"],
            inputs["keys"],
            inputs["values"],
            inputs["kv_indptr"],
            inputs["kv_indices"],
        )
        monkeypatch.setattr(ragged_module, "get_rocm_arch", lambda: "gfx942")
    elif case == "empty_indices":
        query, keys, values, indptr, _ = _small(8, 1, 256, 1)
        args = (
            torch.empty_like(query),
            query,
            keys,
            values,
            indptr,
            torch.empty(0, dtype=torch.int32, device=device),
        )
    elif case == "non_contiguous":
        inputs = _tensors([32768, 32768], 8, 1, 256, seed=41, device=device)
        query, keys, values = inputs["query"], inputs["keys"], inputs["values"]
        query_nc = query[:, ::2, :]
        args = (torch.empty_like(query_nc), query_nc, keys, values, inputs["kv_indptr"], inputs["kv_indices"])
        assert not can_use_pa_decode_ragged_fast(*args)
        big = torch.empty(query.shape[0], 2 * query.shape[1], 256, dtype=torch.bfloat16, device=device)
        args = (big[:, ::2, :], query, keys, values, inputs["kv_indptr"], inputs["kv_indices"])
    else:
        heads, kv_heads, head_dim, rows = {
            "head_dim": (8, 1, 128, 1),
            "query_length": (8, 1, 256, 2),
            "group": (17, 1, 256, 1),
            "sequences": (8, 1, 256, 65),
        }[case]
        num_seqs = rows if case == "sequences" else 1
        query, keys, values, indptr, indices = _small(heads, kv_heads, head_dim, rows, num_seqs=num_seqs)
        args = (torch.empty_like(query), query, keys, values, indptr, indices)
    assert not can_use_pa_decode_ragged_fast(*args)
    with pytest.raises(AssertionError):
        pa_decode_ragged_fast(*args)


def test_repeated_launches_match_reference():
    device = torch.device("cuda")
    inputs = _tensors([16384, 20000], 8, 1, 256, seed=51, device=device)
    ref = _reference(inputs, 8, 1, 256)
    bound = _bound(inputs, ref, 8, 1)
    out = torch.empty_like(inputs["query"])
    for _ in range(20):
        out.fill_(float("nan"))
        pa_decode_ragged_fast(
            out,
            inputs["query"],
            inputs["keys"],
            inputs["values"],
            inputs["kv_indptr"],
            inputs["kv_indices"],
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out).all()
        assert ((out.double() - ref).abs() <= bound).all()
