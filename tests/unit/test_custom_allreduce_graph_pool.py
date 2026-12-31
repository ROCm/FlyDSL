# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Regression tests for FlyDSLAllreduce CUDA-graph pointer pool isolation (#1493)."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from kernels.comm.custom_all_reduce import FlyDSLAllreduce

pytestmark = [pytest.mark.l2_device]


def _make_stubbed_allreduce(
    monkeypatch,
    *,
    world_size: int = 4,
    rank: int = 1,
    graph_ptrs_capacity: int | None = 16,
):
    """Construct FlyDSLAllreduce on one GPU with IPC/collectives stubbed and real CUDAGraph capture."""
    if not torch.cuda.is_available():
        pytest.skip("GPU required for CUDAGraph capture-pool test")

    device = torch.device("cuda:0")
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(FlyDSLAllreduce, "_alloc_uncached", classmethod(lambda cls, size: 0x1000_0000))
    monkeypatch.setattr(FlyDSLAllreduce, "_free_device_mem", classmethod(lambda cls, ptr: None))
    monkeypatch.setattr(FlyDSLAllreduce, "_get_alloc_base_ptr", classmethod(lambda cls, dev_ptr: int(dev_ptr) & ~0xFFF))
    monkeypatch.setattr(
        FlyDSLAllreduce,
        "_get_mem_handle_bytes",
        classmethod(lambda cls, base_ptr: int(base_ptr).to_bytes(8, "little").ljust(64, b"\x00")),
    )
    opened_handles: list[int] = []

    def _fake_open(cls, handle_bytes: bytes) -> int:
        base = int.from_bytes(handle_bytes[:8], "little") + 0x0100_0000
        opened_handles.append(base)
        return base

    closed_handles: list[int] = []
    monkeypatch.setattr(FlyDSLAllreduce, "_open_mem_handle", classmethod(_fake_open))
    monkeypatch.setattr(FlyDSLAllreduce, "_close_mem_handle", classmethod(lambda cls, ptr: closed_handles.append(ptr)))

    def _fake_gather(group, shard_data):
        # Simulate world_size ranks sending identical handle/offset structures with distinct rank tags.
        if isinstance(shard_data, list):
            out = []
            for r in range(world_size):
                rank_entries = []
                for hb, off in shard_data:
                    base = int.from_bytes(hb[:8], "little") + r * 0x1_0000
                    rank_entries.append((base.to_bytes(8, "little").ljust(64, b"\x00"), off))
                out.append(rank_entries)
            return out
        hb, off = shard_data
        out = []
        for r in range(world_size):
            base = int.from_bytes(hb[:8], "little") + r * 0x1_0000
            out.append((base.to_bytes(8, "little").ljust(64, b"\x00"), off))
        return out

    monkeypatch.setattr(FlyDSLAllreduce, "_gather_object_list_via_broadcast", staticmethod(_fake_gather))

    # Record a real GPU copy inside the CUDAGraph reading gpu_in_ptrs_array into a verification sink
    # so any overwrite of gpu_in_ptrs_array during replay shows up immediately in recorded_sinks.
    recorded_sinks: dict[int, torch.Tensor] = {}

    def _fake_run_kernel(
        self,
        N: int,
        dtype_str: str,
        *,
        gpu_in_ptrs_array=None,
        gpu_out_ptrs_array=None,
        inp_ptr: int = 0,
        out_ptr: int = 0,
        use_write_mode: bool = False,
        stream_ptr: int | None = None,
    ):
        ptrs_tensor = gpu_out_ptrs_array if use_write_mode else gpu_in_ptrs_array
        if ptrs_tensor is None:
            raise RuntimeError("expected non-null graph ptrs tensor")
        sink = recorded_sinks.get(out_ptr)
        if sink is not None:
            sink.copy_(ptrs_tensor)

    monkeypatch.setattr(FlyDSLAllreduce, "_run_kernel", _fake_run_kernel)

    kwargs = dict(
        group=None,
        device=device,
        max_size=1 << 20,
        world_size=world_size,
        rank=rank,
        full_nvlink=True,
    )
    if graph_ptrs_capacity is not None:
        kwargs["graph_ptrs_capacity"] = graph_ptrs_capacity
    ar = FlyDSLAllreduce(**kwargs)
    return ar, device, recorded_sinks, opened_handles, closed_handles


def test_cudagraph_ptrs_isolated_from_capture_pool_and_re_captures(monkeypatch):
    """Reproduces #1493: intra-graph freed blocks and subsequent shared-pool captures must not overwrite ptr arrays."""
    ar, dev, recorded_sinks, opened_handles, closed_handles = _make_stubbed_allreduce(
        monkeypatch, world_size=4, rank=1, graph_ptrs_capacity=None
    )

    x1 = torch.full((2560,), 1.0, dtype=torch.bfloat16, device=dev)
    x2 = torch.full((2560,), 2.0, dtype=torch.bfloat16, device=dev)
    x3 = torch.full((2560,), 3.0, dtype=torch.bfloat16, device=dev)
    y1 = torch.empty_like(x1)
    y2 = torch.empty_like(x2)
    y3 = torch.empty_like(x3)

    sink1 = torch.zeros(8, dtype=torch.int64, device=dev)
    sink2 = torch.zeros(8, dtype=torch.int64, device=dev)
    sink3 = torch.zeros(8, dtype=torch.int64, device=dev)
    recorded_sinks[y1.data_ptr()] = sink1
    recorded_sinks[y2.data_ptr()] = sink2
    recorded_sinks[y3.data_ptr()] = sink3

    g1 = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with ar.capture():
        with torch.cuda.graph(g1, stream=s):
            ar.custom_all_reduce(x1, out=y1)
            # Duplicate call on x1 in the same capture must reuse slot 0 rather than claiming a second slot.
            ar.custom_all_reduce(x1, out=y1)
            scratch = torch.ones(8, dtype=torch.int64, device=dev)
            _kept = torch.empty(4096, dtype=torch.uint8, device=dev)
            freed_ptr = scratch.data_ptr()
            del scratch
            ar.custom_all_reduce(x2, out=y2)

    assert ar._graph_ptrs_cursor == 2
    x2_ptrs_addr = ar._graph_ptrs_cache[x2.data_ptr()].data_ptr()
    assert x2_ptrs_addr != freed_ptr, "x2 pointer array must not be allocated from the graph capture pool"
    expected_x1_ptrs = ar._graph_ptrs_cache[x1.data_ptr()].cpu().tolist()
    expected_x2_ptrs = ar._graph_ptrs_cache[x2.data_ptr()].cpu().tolist()
    assert expected_x2_ptrs[1] == int(x2.data_ptr())

    # Capture a second graph sharing g1's memory pool; allocate 8-int64 blocks inside g2 to ensure
    # nothing from g1's pointer arrays was released back into the shared pool when capture() reset _graph_ptrs_cache.
    g2 = torch.cuda.CUDAGraph()
    s.wait_stream(torch.cuda.current_stream())
    with ar.capture():
        with torch.cuda.graph(g2, pool=g1.pool(), stream=s):
            _clobber = [torch.full((8,), 99, dtype=torch.int64, device=dev) for _ in range(16)]
            ar.custom_all_reduce(x3, out=y3)

    assert ar._graph_ptrs_cursor == 3
    expected_x3_ptrs = ar._graph_ptrs_cache[x3.data_ptr()].cpu().tolist()

    # Check each replay independently after zeroing sinks so every launch is verified on its own.
    for _ in range(2):
        sink3.zero_()
        torch.cuda.synchronize()
        g2.replay()
        torch.cuda.synchronize()
        assert sink3.cpu().tolist() == expected_x3_ptrs

        sink1.zero_()
        sink2.zero_()
        torch.cuda.synchronize()
        g1.replay()
        torch.cuda.synchronize()
        assert sink1.cpu().tolist() == expected_x1_ptrs
        assert sink2.cpu().tolist() == expected_x2_ptrs

    ar.close()
    # 3 init buffers (meta, input, output) + 3 captured tensors, across 3 peer ranks = 18 handles
    assert len(closed_handles) == (3 + 3) * 3
    assert set(closed_handles) == set(opened_handles)
    with pytest.raises(RuntimeError, match="closed"):
        ar._get_or_create_graph_ptrs(x1, True)


def test_cudagraph_ptrs_capacity_exhaustion_rolls_back(monkeypatch):
    """Overflowing graph_ptrs_capacity raises a clear RuntimeError and rolls back the cursor."""
    ar, dev, recorded_sinks, _, _ = _make_stubbed_allreduce(monkeypatch, world_size=4, rank=0, graph_ptrs_capacity=1)
    x1 = torch.ones(2560, dtype=torch.bfloat16, device=dev)
    x2 = torch.ones(2560, dtype=torch.bfloat16, device=dev)
    y1 = torch.empty_like(x1)
    sink1 = torch.zeros(8, dtype=torch.int64, device=dev)
    recorded_sinks[y1.data_ptr()] = sink1

    with pytest.raises(RuntimeError, match="graph pointer buffer exhausted"):
        with ar.capture():
            # Exercise _get_or_create_graph_ptrs directly so we don't leave a half-captured CUDAGraph active.
            ar._get_or_create_graph_ptrs(x1, True)
            ar._get_or_create_graph_ptrs(x2, True)

    # Failed capture must roll back cursor and clear pending state so a valid 1-tensor capture still works.
    assert ar._graph_ptrs_cursor == 0
    assert ar._graph_ipc_unreg_list == []
    assert ar._graph_ptrs_cache == {}

    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with ar.capture():
        with torch.cuda.graph(g, stream=s):
            ar.custom_all_reduce(x1, out=y1)

    assert ar._graph_ptrs_cursor == 1
    g.replay()
    torch.cuda.synchronize()
    assert sink1.cpu().tolist()[0] == int(x1.data_ptr())
    ar.close()
