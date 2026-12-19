# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

import pytest

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr.rocdl.experimental.inst import cdna3, cdna4

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]


@pytest.fixture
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
def test_unsigned_buffer_load(instruction_module, load, unsigned, signed):
    rsrc = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<8>"))
    value = load(rsrc, 0)
    assert isinstance(value, unsigned)
    assert fx.Int32(value).ir_value().owner.name == "arith.extui"
    assert isinstance(load(rsrc, 0, dtype=signed), signed)


def test_scalar_mfma_fragments(instruction_module):
    x = fx.make_rmem_tensor(1, fx.Float32)
    acc = fx.make_rmem_tensor(4, fx.Float32)
    mfma = cdna3.V_MFMA_F32_16X16X4_F32
    assert mfma(x, x, acc, out=acc) is None
    with pytest.raises(TypeError, match="expected f32"):
        mfma(fx.make_rmem_tensor(1, fx.Int32), x, acc)


def test_mfma_atom_formats(instruction_module):
    assert cdna3.V_MFMA_F32_16X16X32_FP8_BF8.mma_op == fx.rocdl.cdna3.MFMA(
        16, 16, 32, fx.Float8E4M3FNUZ, fx.Float8E5M2FNUZ, fx.Float32
    )
    assert cdna4.V_MFMA_F32_16X16X32_FP8_BF8.mma_op == fx.rocdl.cdna4.MFMA(
        16, 16, 32, fx.Float8E4M3FN, fx.Float8E5M2, fx.Float32
    )


@pytest.mark.parametrize("mn, k", [(16, 64), (32, 32)])
def test_cdna4_i8_mfma_layouts(instruction_module, mn, k):
    inst = getattr(cdna4, f"V_MFMA_I32_{mn}X{mn}X{k}_I8")
    atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA(mn, mn, k, fx.Int8, fx.Int32))
    assert inst.layout_A_tv.type == atom.layout_A_tv.type
    assert inst.layout_B_tv.type == atom.layout_B_tv.type
    assert inst.layout_C_tv.type == atom.layout_C_tv.type


def test_narrow_float_bitcasts_avoid_llvm_bitcast(instruction_module):
    """Narrow floats (f8/f6/f4/e8m0) are not LLVM dialect types; scalar and vector
    bitcasts must lower through arith.bitcast / vector.bitcast."""
    rsrc = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<8>"))
    fp8_s = cdna4.BUFFER_LOAD_UBYTE(rsrc, 0, dtype=fx.Float8E4M3FN)
    assert fp8_s.ir_value().owner.name == "arith.bitcast"
    cdna4.BUFFER_STORE_BYTE(fp8_s, rsrc, 0)

    fp8_v = cdna4.BUFFER_LOAD_DWORDX4(rsrc, 0, dtype=fx.Vector[fx.Float8E4M3FN, 16])
    assert fp8_v.ir_value().owner.name == "vector.bitcast"

    e8m0_v = cdna4.BUFFER_LOAD_DWORD(rsrc, 0, dtype=fx.Vector[fx.Float8E8M0FNU, 4])
    assert e8m0_v.ir_value().owner.name == "vector.bitcast"

    for elem_a, elem_b in (
        (fx.Float8E4M3FN, fx.Float8E5M2),
        (fx.Float6E2M3FN, fx.Float6E3M2FN),
        (fx.Float4E2M1FN, fx.Float4E2M1FN),
    ):
        a = fx.make_rmem_tensor(32, elem_a)
        b = fx.make_rmem_tensor(32, elem_b)
        acc = fx.make_rmem_tensor(4, fx.Float32)
        out = cdna4.V_MFMA_SCALE_F32_16X16X128_F8F6F4(a, b, acc, e8m0_v, e8m0_v)
        assert out is not None


@pytest.mark.parametrize(
    "elem_dtype, load_bytes",
    [
        (fx.Float8E4M3FN, 32),
        (fx.Float6E2M3FN, 24),
        (fx.Float4E2M1FN, 16),
    ],
)
def test_narrow_float_inst_compiles_on_gfx950(monkeypatch, tmp_path, elem_dtype, load_bytes):
    """End-to-end gfx950 codegen for narrow-float scalar/vector loads and scaled MFMA."""
    import flydsl.compiler as flyc

    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    monkeypatch.setenv("FLYDSL_DUMP_IR", "1")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path))

    @flyc.kernel(known_block_size=[64, 1, 1])
    def scaled_k(src: fx.Pointer, scale_src: fx.Pointer, dst: fx.Pointer):
        tid = fx.Int32(fx.thread_idx.x)
        r_src = fx.rocdl.make_buffer_ptr(src)
        r_sc = fx.rocdl.make_buffer_ptr(scale_src)
        r_dst = fx.rocdl.make_buffer_ptr(dst)

        # Scalar narrow-float load + store
        s8 = cdna4.BUFFER_LOAD_UBYTE(r_src, tid, dtype=fx.Float8E4M3FN)
        cdna4.BUFFER_STORE_BYTE(s8, r_dst, tid)

        # Build 32-element narrow-float register fragment so bitcasts cannot fold away
        frag = fx.make_rmem_tensor((32,), elem_dtype)
        if load_bytes == 32:
            lo = cdna4.BUFFER_LOAD_DWORDX4(r_src, tid * 32, dtype=fx.Vector[elem_dtype, 16])
            hi = cdna4.BUFFER_LOAD_DWORDX4(r_src, tid * 32 + 16, dtype=fx.Vector[elem_dtype, 16])
            for i in fx.range_constexpr(16):
                frag[i] = lo[i]
                frag[16 + i] = hi[i]
        elif load_bytes == 24:
            lo = cdna4.BUFFER_LOAD_DWORDX3(r_src, tid * 24, dtype=fx.Vector[elem_dtype, 16])
            hi = cdna4.BUFFER_LOAD_DWORDX3(r_src, tid * 24 + 12, dtype=fx.Vector[elem_dtype, 16])
            for i in fx.range_constexpr(16):
                frag[i] = lo[i]
                frag[16 + i] = hi[i]
        else:
            v = cdna4.BUFFER_LOAD_DWORDX4(r_src, tid * 16, dtype=fx.Vector[elem_dtype, 32])
            for i in fx.range_constexpr(32):
                frag[i] = v[i]

        sc = cdna4.BUFFER_LOAD_DWORD(r_sc, tid * 4, dtype=fx.Vector[fx.Float8E8M0FNU, 4])
        acc = fx.Vector[fx.Float32, 4].from_elements([fx.Float32(0.0)] * 4)
        out = cdna4.V_MFMA_SCALE_F32_16X16X128_F8F6F4(frag, frag, acc, sc, sc)
        cdna4.BUFFER_STORE_DWORDX4(out, r_dst, tid * 16)

    @flyc.jit
    def launch(src: fx.Pointer, scale_src: fx.Pointer, dst: fx.Pointer):
        scaled_k(src, scale_src, dst).launch(grid=(1, 1, 1), block=(64, 1, 1))

    ptr = flyc.from_c_void_p(fx.Uint8, 0)
    flyc.compile(launch, ptr, ptr, ptr, compile_only=True)
    isa_files = list(tmp_path.rglob("*final_isa.s"))
    assert isa_files and "v_mfma_scale_f32_16x16x128_f8f6f4" in isa_files[0].read_text()
