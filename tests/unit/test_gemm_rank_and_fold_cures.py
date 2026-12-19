# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""A GEMM of one atom whose accumulator view holds fewer values than the atom is named at the call."""

import pytest
import torch

import flydsl.compiler as flyc
import flydsl.expr as fx

# Two stock gfx942 atoms: the accumulator of the first is ((4,1),1,1), of the second ((4,4),1,1), so a tuple index
# drops nothing on the first and 12 of 16 elements on the second.
_ATOMS = {16: (16, 16, 4, fx.Float32, torch.float32), 32: (32, 32, 8, fx.Float16, torch.float16)}


def _launch(variant, atom):
    """One wave, one MFMA atom; ``variant`` picks the operands of the one fx.gemm."""
    tile_m, tile_n, tile_k, ab_type, _ = _ATOMS[atom]

    @flyc.kernel
    def rank_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        tid = fx.thread_idx.x
        A = fx.rocdl.make_buffer_tensor(A)
        B = fx.rocdl.make_buffer_tensor(B)
        C = fx.rocdl.make_buffer_tensor(C)
        mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(tile_m, tile_n, tile_k, ab_type))
        tiled_mma = fx.make_tiled_mma(mma_atom, fx.make_layout((1, 1, 1), (0, 0, 0)))
        thr_mma = tiled_mma.thr_slice(tid)
        copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
        thr_copy_C = fx.make_tiled_copy_C(copy_atom, tiled_mma).get_slice(tid)
        frag_A = thr_mma.make_fragment_A(A)
        frag_B = thr_mma.make_fragment_B(B)
        frag_C = thr_mma.make_fragment_C(C)
        frag_C.fill(0)
        a, b, acc = frag_A[None, 0, 0], frag_B[None, 0, 0], frag_C[None, 0, 0]
        acc = fx.make_view(fx.get_iter(acc), fx.coalesce(acc.layout))
        if fx.const_expr(variant == "c_indexed_with_a_tuple"):
            acc = frag_C[(None, 0), 0, 0]
        fx.gemm(mma_atom, acc, a, b, acc)
        fx.copy(copy_atom, thr_copy_C.retile(frag_C), thr_copy_C.partition_S(C), pred=None)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        A = fx.Tensor(fx.make_view(fx.get_iter(A), fx.make_layout((tile_m, tile_k), (tile_k, 1))))
        B = fx.Tensor(fx.make_view(fx.get_iter(B), fx.make_layout((tile_n, tile_k), (tile_k, 1))))
        C = fx.Tensor(fx.make_view(fx.get_iter(C), fx.make_layout((tile_m, tile_n), (tile_n, 1))))
        rank_kernel(A, B, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return launch


@pytest.fixture
def compile_variant(monkeypatch, tmp_path):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("COMPILE_ONLY", raising=False)

    def compile_(variant, atom=16):
        tile_m, tile_n, tile_k, _, ab_dtype = _ATOMS[atom]
        host = [
            torch.zeros((tile_m, tile_k), dtype=ab_dtype),
            torch.zeros((tile_n, tile_k), dtype=ab_dtype),
            torch.zeros((tile_m, tile_n)),
        ]
        return flyc.compile(_launch(variant, atom), *host, compile_only=True)

    return compile_


def test_a_c_of_one_atom_with_fewer_values_than_the_accumulator_is_named_at_the_call(compile_variant):
    # The 32x32 atom holds 16 values per thread; the tuple index keeps 4 of them.
    with pytest.raises(ValueError, match="GEMM of one atom: D has 4 values, but the atom's accumulator holds 16 "):
        compile_variant("c_indexed_with_a_tuple", 32)
    assert compile_variant("c_viewed_as_one_mode", 32)
