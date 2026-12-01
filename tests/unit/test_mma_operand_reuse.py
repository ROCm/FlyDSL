# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Operand-reuse hints are per call: one MMA atom, a different hint on each ``fx.gemm``."""

import pytest

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir._mlir_libs._mlirDialectsFlyROCDL import MmaOpGFX1250_WMMAType
from flydsl._mlir.dialects import func, gpu
from flydsl._mlir.passmanager import PassManager

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]

PIPELINES = {
    # Without the inference pass, every hint in the IR is one the caller wrote.
    "ssa": (
        "builtin.module(fly-layout-lowering,canonicalize,fly-convert-atom-call-to-ssa-form,"
        "fly-promote-regmem-to-vectorssa,canonicalize,convert-fly-to-rocdl,canonicalize)"
    ),
    "memory": "builtin.module(fly-layout-lowering,canonicalize,convert-fly-to-rocdl,canonicalize)",
    # The pipeline the compiler actually runs: absent hints are inferred first.
    "inferred": (
        "builtin.module(fly-layout-lowering,canonicalize,fly-convert-atom-call-to-ssa-form,"
        "fly-promote-regmem-to-vectorssa,canonicalize,fly-rocdl-infer-wmma-reuse,"
        "convert-fly-to-rocdl,canonicalize)"
    ),
}
F8, F32 = fx.Float8E4M3FN, fx.Float32
ACC = 8  # accumulator values per lane of a 16x16 tile


def _scaled():
    """MX-scaled WMMA and its A/B values per lane."""
    return fx.rocdl.WMMAScale(16, 16, 128, F8, F8, F32), 64


def _plain():
    """Plain fp8 WMMA and its A/B values per lane."""
    return MmaOpGFX1250_WMMAType.get(16, 16, 64, F8.ir_type, F8.ir_type, F32.ir_type), 32


def _mfma():
    """An MMA op whose instruction has no operand-reuse hint."""
    return fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, F8), 32


def _walk(op):
    yield op
    for region in op.regions:
        for block in region.blocks:
            for child in block.operations:
                yield from _walk(child.operation)


def _kernel(results, body):
    """A module holding one kernel that returns the `results` accumulators `body()` yields."""
    module = ir.Module.create()
    with ir.InsertionPoint(module.body):
        device = gpu.GPUModuleOp("test")
        with ir.InsertionPoint(device.operation.regions[0].blocks.append()):
            acc_type = ir.VectorType.get([ACC], F32.ir_type)
            function = gpu.GPUFuncOp(ir.FunctionType.get([], [acc_type] * results), sym_name="kernel")
            with ir.InsertionPoint(function.add_entry_block()):
                gpu.ReturnOp([d.load().ir_value() for d in body()])
    assert module.operation.verify()
    return module


def _fragment(shape, dtype, value):
    tensor = fx.make_rmem_tensor(shape, dtype)
    tensor.fill(value)
    return tensor


def _wmma_hints(module, pipeline):
    """(reuseA, reuseB) of every WMMA the module lowers to, in program order."""
    PassManager.parse(PIPELINES[pipeline]).run(module.operation)
    return [
        tuple(bool(ir.IntegerAttr(op.attributes[name]).value) for name in ("reuseA", "reuseB"))
        for op in _walk(module.operation)
        if op.name.startswith("rocdl.wmma")
    ]


@pytest.mark.parametrize("call", [fx.gemm, fx.mma_atom_call])
@pytest.mark.parametrize("atom_op", [_scaled, _plain])
@pytest.mark.parametrize("pipeline", ["ssa", "memory"])
def test_calls_on_one_atom_carry_their_own_hints(call, atom_op, pipeline):
    hints = [(False, False), (True, False), (False, True), (True, True)]
    with ir.Context(), ir.Location.unknown():
        mma_op, values = atom_op()

        def body():
            atom = fx.make_mma_atom(mma_op)
            for reuse_a, reuse_b in hints:
                d = _fragment(ACC, F32, 0.0)
                call(
                    atom,
                    d,
                    _fragment(values, F8, 1.0),
                    _fragment(values, F8, 1.0),
                    d,
                    reuse_a=reuse_a,
                    reuse_b=reuse_b,
                )
                yield d

        module = _kernel(len(hints), body)
        fly_ir = str(module)
        assert fly_ir.count("fly.make_mma_atom") == 1
        assert "reuse" not in str(mma_op)
        # A written hint is recorded either way round, so all four calls carry both.
        assert fly_ir.count("reuseA = ") == fly_ir.count("reuseB = ") == len(hints)
        assert fly_ir.count("{reuseA = true, reuseB = true}") == 1
        assert _wmma_hints(module, pipeline) == hints


def test_a_call_that_leaves_the_hints_out_prints_none():
    with ir.Context(), ir.Location.unknown():
        mma_op, values = _scaled()

        def body():
            d = _fragment(ACC, F32, 0.0)
            fx.gemm(fx.make_mma_atom(mma_op), d, _fragment(values, F8, 1.0), _fragment(values, F8, 1.0), d)
            yield d

        # Absent, not false: the attribute is what the inference pass fills in.
        assert "reuse" not in str(_kernel(1, body))
        # Absent lowers to off, and a lone call has nothing before it to reuse from.
        assert _wmma_hints(_kernel(1, body), "ssa") == [(False, False)]
        assert _wmma_hints(_kernel(1, body), "inferred") == [(False, False)]


def _tiled_operands(mma_op, values, m, n, k):
    """Rank-3 A/B over (m, k) and (n, k) tiles, and the C/D accumulator over (m, n)."""
    tiled = fx.make_tiled_mma(fx.make_mma_atom(mma_op), fx.make_layout((1, 1, 1), (1, 1, 1)))
    a = _fragment((values, m, k), F8, 1.0)
    b = _fragment((values, n, k), F8, 1.0)
    d = _fragment((ACC, m, n), F32, 0.0)
    return tiled, d, a, b


@pytest.mark.parametrize("callback", [False, True])
@pytest.mark.parametrize("operand,m,n", [("a", 1, 3), ("b", 3, 1)])
def test_tiled_gemm_copies_hints_to_every_atom_call(callback, operand, m, n):
    with ir.Context(), ir.Location.unknown():
        mma_op, values = _scaled()

        def body():
            tiled, d, a, b = _tiled_operands(mma_op, values, m, n, 1)
            fx.gemm(
                tiled,
                d,
                a,
                b,
                d,
                atom_callback=(lambda atom, mnk: atom) if callback else None,
                **{f"reuse_{operand}": True},
            )
            for tile in range(m * n):
                yield d[None, tile % m, tile // m]

        module = _kernel(m * n, body)
        assert _wmma_hints(module, "ssa") == [(operand == "a", operand == "b")] * (m * n)


@pytest.mark.parametrize("callback", [False, True])
@pytest.mark.parametrize(
    "operand,m,n,k",
    [("a", 2, 1, 1), ("a", 1, 1, 2), ("b", 1, 2, 1), ("b", 1, 1, 2)],
)
def test_gemm_rejects_a_forced_hint_over_several_operand_tiles(callback, operand, m, n, k):
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        visits = []

        def atom_callback(atom, mnk):
            visits.append(mnk)
            return atom

        with ir.InsertionPoint(module.body):
            mma_op, values = _scaled()
            tiled, d, a, b = _tiled_operands(mma_op, values, m, n, k)
            with pytest.raises(ValueError, match=f"reuse_{operand} forces the hint onto every atom call"):
                fx.gemm(
                    tiled,
                    d,
                    a,
                    b,
                    d,
                    atom_callback=atom_callback if callback else None,
                    **{f"reuse_{operand}": True},
                )
        assert not visits
        assert not any(op.name in ("fly.gemm", "fly.mma_atom_call") for op in _walk(module.operation))


@pytest.mark.parametrize(
    "tiles,expected", [((1, 4), ".HHH"), ((2, 3), ".HH.HH"), ((1, 1), ".")], ids=["one-run", "two-runs", "single-call"]
)
def test_inference_marks_every_call_whose_predecessor_shares_the_operand(tiles, expected):
    """A multi-tile gemm needs no hint of its own: A is fixed across the inner loop."""
    m, n = tiles
    with ir.Context(), ir.Location.unknown():
        mma_op, values = _scaled()

        def body():
            tiled, d, a, b = _tiled_operands(mma_op, values, m, n, 1)
            # Distinct data per tile, so no two fragments fold into one value.
            for tile in range(m):
                a[None, tile, 0].fill(float(tile + 1))
            for tile in range(n):
                b[None, tile, 0].fill(float(10 + tile))
            fx.gemm(tiled, d, a, b, d)
            for tile in range(m * n):
                yield d[None, tile % m, tile // m]

        module = _kernel(m * n, body)
        assert "reuse" not in str(module)
        marks = "".join("H" if reuse_a else "." for reuse_a, _ in _wmma_hints(module, "inferred"))
        assert marks == expected


def test_inference_leaves_a_written_hint_alone():
    """A kernel that clears the hint keeps it cleared, even where inference would set it."""
    with ir.Context(), ir.Location.unknown():
        mma_op, values = _scaled()

        def body():
            atom = fx.make_mma_atom(mma_op)
            a, b = _fragment(values, F8, 1.0), _fragment(values, F8, 2.0)
            for reuse_a in (None, False, None):
                d = _fragment(ACC, F32, 0.0)
                fx.mma_atom_call(atom, d, a, b, d, reuse_a=reuse_a)
                yield d

        module = _kernel(3, body)
        # Calls 2 and 3 both follow a call reading the same A; the written false wins on 2.
        assert [a for a, _ in _wmma_hints(module, "inferred")] == [False, False, True]


@pytest.mark.parametrize("call", [fx.gemm, fx.mma_atom_call])
@pytest.mark.parametrize("pipeline", ["ssa", "memory"])
def test_atom_without_the_hint_rejects_it(call, pipeline):
    with ir.Context(), ir.Location.unknown():
        mma_op, values = _mfma()

        def body():
            d = _fragment(4, F32, 0.0)
            call(fx.make_mma_atom(mma_op), d, _fragment(values, F8, 1.0), _fragment(values, F8, 1.0), d, reuse_a=True)
            return []

        module = _kernel(0, body)
        with pytest.raises(ir.MLIRError, match="operand-reuse hints are not supported by MMA op"):
            PassManager.parse(PIPELINES[pipeline]).run(module.operation)


def test_hint_is_fixed_while_tracing():
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            function = func.FuncOp("kernel", ([ir.IntegerType.get_signless(1)], []))
            with ir.InsertionPoint(function.add_entry_block()):
                mma_op, values = _scaled()
                d = _fragment(ACC, F32, 0.0)
                a, b = _fragment(values, F8, 1.0), _fragment(values, F8, 1.0)
                with pytest.raises(RuntimeError, match="dynamic"):
                    fx.gemm(fx.make_mma_atom(mma_op), d, a, b, d, reuse_a=fx.Boolean(function.arguments[0]))
        assert not any(op.name == "fly.gemm" for op in _walk(module.operation))
