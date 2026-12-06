# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""The GEMM rank error and the `and` / `or` fold warning say what to write instead, and what they say compiles."""

import warnings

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
        table = {"a": 1}
        if fx.const_expr(variant == "or_on_a_trace_value"):
            table["b"] = table.get("b") or "default"
        if fx.const_expr(variant == "decided_at_trace_time"):
            pick = table.get("b")
            if fx.const_expr(pick is None):
                pick = "default"
            table["b"] = pick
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
        if fx.const_expr(variant != "c_slice_of_a_nested_mode"):
            acc = fx.make_view(fx.get_iter(acc), fx.coalesce(acc.layout))
        if fx.const_expr(variant == "c_indexed_with_a_tuple"):
            acc = frag_C[(None, 0), 0, 0]
        if fx.const_expr(variant in ("b_of_two_modes", "b_viewed_as_one_mode")):
            b = fx.make_view(fx.get_iter(b), fx.make_layout((1, 1), (1, 1)))
        if fx.const_expr(variant == "b_viewed_as_one_mode"):
            b = fx.make_view(fx.get_iter(b), fx.coalesce(b.layout))
        if fx.const_expr(variant == "a_sliced_by_k"):
            fx.gemm(mma_atom, frag_C, frag_A[None, None, 0], frag_B, frag_C)
        elif fx.const_expr(variant == "a_of_one_atom"):
            fx.gemm(mma_atom, frag_C, a, frag_B, frag_C)
        elif fx.const_expr(variant == "whole"):
            fx.gemm(mma_atom, frag_C, frag_A, frag_B, frag_C)
        else:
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


_ONE_ATOM_CURE = (
    "rank 1: view a slice whose modes are contiguous as one mode, such as a B slice `(16,2):(1,16)`, which becomes "
    "`32:1`: `fx.make_view(fx.get_iter(b), fx.coalesce(b.layout))`; when the part to drop has one element, as in a C "
    "slice `(4,1):(1,0)`, a tuple index also works: `frag_C[(None, 0), m, n]`"
)
_TILED_CURE = (
    "pass A and B both of rank 2 or both of rank 3, with C and D of rank 3, as thr_mma.make_fragment_A/B/C make them"
)


def _rank_error(compile_variant, variant, atom=16):
    with pytest.raises(ValueError, match="GEMM requires rank-1 fragments") as error:
        compile_variant(variant, atom)
    return str(error.value)


def test_a_b_slice_of_two_modes_is_named_and_viewed_as_one_mode_it_compiles(compile_variant):
    text = _rank_error(compile_variant, "b_of_two_modes")
    assert "D rank 1 Layout<4:1>, A rank 1 Layout<1:0>, B rank 2 Layout<(1,1):(1,1)>, C rank 1" in text
    assert text.endswith(f"fix: for one atom, make B {_ONE_ATOM_CURE}")
    assert compile_variant("b_viewed_as_one_mode")


@pytest.mark.parametrize("atom", [16, 32])
def test_a_c_slice_of_a_nested_mode_is_named_and_viewed_as_one_mode_it_compiles(compile_variant, atom):
    text = _rank_error(compile_variant, "c_slice_of_a_nested_mode", atom)
    c_layout = {16: "Layout<(4,1):(1,0)>", 32: "Layout<(4,4):(1,4)>"}[atom]
    assert f"D rank 2 {c_layout}" in text and f"C rank 2 {c_layout}" in text
    assert text.endswith(f"fix: for one atom, make D and C {_ONE_ATOM_CURE}")
    assert compile_variant("c_viewed_as_one_mode", atom)


def test_a_tuple_index_compiles_where_the_part_it_drops_has_one_element(compile_variant):
    assert compile_variant("c_indexed_with_a_tuple", 16)


def test_whole_fragments_of_other_ranks_are_told_the_ranks_the_fragments_have(compile_variant):
    text = _rank_error(compile_variant, "a_sliced_by_k")
    assert "D rank 3" in text and "A rank 2" in text and "B rank 3" in text
    assert text.endswith(f"fix: {_TILED_CURE}")
    assert compile_variant("whole")


def test_a_slice_among_whole_fragments_is_told_both_forms(compile_variant):
    text = _rank_error(compile_variant, "a_of_one_atom")
    assert text.endswith(f"fix: for the whole tile, {_TILED_CURE}; for one atom, make D and B and C {_ONE_ATOM_CURE}")


def test_a_c_of_one_atom_with_fewer_values_than_the_accumulator_is_named_at_the_call(compile_variant):
    # The 32x32 atom holds 16 values per thread; the tuple index keeps 4 of them.
    with pytest.raises(ValueError, match="GEMM of one atom") as error:
        compile_variant("c_indexed_with_a_tuple", 32)
    assert str(error.value) == (
        "GEMM of one atom: D has 4 values, but the atom's accumulator holds 16 per thread. fix: pass the whole "
        "accumulator of one atom, made rank 1: `fx.make_view(fx.get_iter(acc), fx.coalesce(acc.layout))` of "
        "`acc = frag_C[None, m, n]`"
    )
    assert compile_variant("c_viewed_as_one_mode", 32)


def _fold_warnings(compile_variant, variant):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        compile_variant(variant)
    return [str(w.message) for w in seen if "`and` / `or` folds" in str(w.message)]


def test_an_or_on_a_trace_time_value_warns_with_the_form_that_does_not(compile_variant):
    none_text, str_text = _fold_warnings(compile_variant, "or_on_a_trace_value")
    assert none_text.startswith("`and` / `or` folds a NoneType operand by its Python truth")
    assert str_text.endswith(
        "which a kernel cannot lower if the chain reaches the device. fix: decide on such a value at trace time, "
        "outside the chain, such as `x = table.get(key)` and then `if fx.const_expr(x is None): x = default`"
    )
    assert _fold_warnings(compile_variant, "decided_at_trace_time") == []
