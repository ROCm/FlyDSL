# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

import pytest

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr.rocdl.experimental.inst import cdna3, cdna4

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]


@pytest.fixture(autouse=True)
def instruction_module():
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            yield
        module.operation.verify()


@pytest.mark.parametrize(
    "load, unsigned, signed",
    [(cdna3.BUFFER_LOAD_UBYTE, fx.Uint8, fx.Int8), (cdna4.BUFFER_LOAD_USHORT, fx.Uint16, fx.Int16)],
)
def test_unsigned_buffer_load(load, unsigned, signed):
    rsrc = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<8>"))
    value = load(rsrc, 0)
    assert isinstance(value, unsigned)
    assert fx.Int32(value).ir_value().owner.name == "arith.extui"
    assert isinstance(load(rsrc, 0, dtype=signed), signed)


def test_scalar_mfma_fragments():
    x = fx.make_rmem_tensor(1, fx.Float32)
    acc = fx.make_rmem_tensor(4, fx.Float32)
    mfma = cdna3.V_MFMA_F32_16X16X4_F32
    assert mfma(x, x, acc, out=acc) is None
    with pytest.raises(TypeError, match="expected f32"):
        mfma(fx.make_rmem_tensor(1, fx.Int32), x, acc)


def test_mfma_atom_formats():
    assert cdna3.V_MFMA_F32_16X16X32_FP8_BF8.mma_op == fx.rocdl.cdna3.MFMA(
        16, 16, 32, fx.Float8E4M3FNUZ, fx.Float8E5M2FNUZ, fx.Float32
    )
    assert cdna4.V_MFMA_F32_16X16X32_FP8_BF8.mma_op == fx.rocdl.cdna4.MFMA(
        16, 16, 32, fx.Float8E4M3FN, fx.Float8E5M2, fx.Float32
    )


@pytest.mark.parametrize("mn, k", [(16, 64), (32, 32)])
def test_cdna4_i8_mfma_layouts(mn, k):
    inst = getattr(cdna4, f"V_MFMA_I32_{mn}X{mn}X{k}_I8")
    atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA(mn, mn, k, fx.Int8, fx.Int32))
    assert inst.layout_A_tv.type == atom.layout_A_tv.type
    assert inst.layout_B_tv.type == atom.layout_B_tv.type
    assert inst.layout_C_tv.type == atom.layout_C_tv.type
