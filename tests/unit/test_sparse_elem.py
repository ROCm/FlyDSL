# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Unit tests for CuTe-style sparsity (``fx.SparseElem``) in FlyDSL."""

from __future__ import annotations

import contextlib
import re
from fractions import Fraction

import pytest

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import func


@contextlib.contextmanager
def _ir_context():
    with ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        with ir.Location.unknown(ctx):
            module = ir.Module.create()
            with ir.InsertionPoint(module.body):
                yield ctx, module


@pytest.mark.l1a_compile_no_target_dialect
def test_sparse_elem_descriptor_and_ir_type():
    s2_f16 = fx.SparseElem(2, fx.Float16)
    assert s2_f16 == fx.SparseElem[2, fx.Float16]
    assert hash(s2_f16) == hash(fx.SparseElem(2, fx.Float16))
    assert s2_f16.sparsity == 2
    assert s2_f16.raw_type is fx.Float16
    assert s2_f16.raw_width == 16
    assert s2_f16.width == 8
    assert s2_f16.sizeof_bits == 8
    assert fx.sizeof_bits(s2_f16) == 8
    assert fx.sizeof_bits(fx.Float16) == 16
    assert repr(s2_f16) == "SparseElem(2, Float16)"

    s16_u8 = fx.SparseElem(16, fx.Uint8)
    assert s16_u8.raw_width == 8
    assert s16_u8.width == Fraction(1, 2)
    assert fx.sizeof_bits(s16_u8) == Fraction(1, 2)
    assert int(1024 * fx.sizeof_bits(s16_u8)) // 8 == 64

    with _ir_context():
        ir_ty = s2_f16.ir_type
        assert isinstance(ir_ty, fx.SparseElemType)
        assert str(ir_ty) == "!fly.sparse_elem<2, f16>"
        assert ir_ty.sparsity == 2
        assert ir_ty.raw_elem_type == fx.Float16.ir_type
        assert ir_ty.raw_width == 16
        assert ir_ty.width == 8
        assert s16_u8.ir_type.width == Fraction(1, 2)
        assert fx.SparseElem(2, ir.F16Type.get()) == s2_f16

        # si4 / ui4 round-trip cleanly through Numeric.from_ir_type
        assert fx.SparseElem(2, ir.IntegerType.get_signed(4)) == fx.SparseElem(2, fx.Int4)
        assert fx.SparseElem(2, ir.IntegerType.get_unsigned(4)) == fx.SparseElem(2, fx.Uint4)

        fma_ty = fx.MmaAtomType.get(fx.UniversalFMA(fx.Float32))
        assert fma_ty.val_type_a == fx.Float32.ir_type
        assert fma_ty.val_type_b == fx.Float32.ir_type
        assert fma_ty.val_type_c == fx.Float32.ir_type
        assert fma_ty.val_type_d == fx.Float32.ir_type
        assert fma_ty.val_type_e is None
        assert fma_ty.tv_layout_e is None

        i0, l8 = ir.IntegerType.get_signless(0), fx.make_layout(8, 1)
        for exc, fn, args in (
            (ValueError, fx.sizeof_bits, (i0,)),
            (ValueError, fx.SparseElemType.get, (2, i0)),
            (ValueError, fx.PointerType.get, (i0, fx.AddressSpace.Global)),
            (ValueError, fx.MemRefType.get, (i0, fx.LayoutType.get(4, 1), fx.AddressSpace.Global)),
            (ValueError, fx.CopyAtomType.get, (fx.UniversalCopy128b(), -1)),
            (ir.MLIRError, ir.Type.parse, ("!fly.sparse_elem<2, i0>",)),
            (TypeError, fx.SparseElem, (2, ir.IndexType.get())),
            (TypeError, fx.recast_layout, (l8, fx.Index, fx.Int32)),
            (TypeError, fx.make_copy_atom, (fx.UniversalCopy128b(), fx.Index)),
            (ValueError, fx.SparseElem, (1, fx.Float16)),
            (ValueError, fx.SparseElem, (0, fx.Float16)),
            (TypeError, fx.SparseElem, (2, fx.Index)),
        ):
            with pytest.raises(exc):
                fn(*args)
    with pytest.raises(TypeError):
        fx.SparseElem[2]


@pytest.mark.l1a_compile_no_target_dialect
@pytest.mark.parametrize(
    ("raw_type", "ir_name", "width", "roundtrip_raw_type"),
    [
        (fx.Float32, "f32", 32, fx.Float32),
        (fx.Float16, "f16", 16, fx.Float16),
        (fx.BFloat16, "bf16", 16, fx.BFloat16),
        (fx.Float8E4M3FN, "f8E4M3FN", 8, fx.Float8E4M3FN),
        (fx.Float6E2M3FN, "f6E2M3FN", 6, fx.Float6E2M3FN),
        (fx.Float4E2M1FN, "f4E2M1FN", 4, fx.Float4E2M1FN),
        (fx.Int8, "i8", 8, fx.Int8),
        (fx.Uint8, "i8", 8, fx.Int8),
        (fx.Int4, "i4", 4, fx.Int4),
        (fx.Uint4, "i4", 4, fx.Int4),
        (fx.Boolean, "i1", 1, fx.Boolean),
    ],
)
def test_sparse_elem_all_scalar_dtypes(raw_type, ir_name, width, roundtrip_raw_type):
    s2 = fx.SparseElem(2, raw_type)
    assert s2.sparsity == 2
    assert s2.raw_type is raw_type
    assert s2.raw_width == width
    expected_eff_width = width // 2 if width % 2 == 0 else Fraction(width, 2)
    assert s2.width == expected_eff_width

    with _ir_context() as (_, module):
        assert str(s2.ir_type) == f"!fly.sparse_elem<2, {ir_name}>"
        assert fx.SparseElem(2, raw_type.ir_type) == fx.SparseElem(2, roundtrip_raw_type)

        # Recast dense -> 2:4 sparse doubles logical extent for every scalar width.
        l_dense = fx.make_layout(16, 1)
        l_sparse = fx.recast_layout(l_dense, raw_type, s2)
        assert str(l_sparse.type) == "!fly.layout<32:1>"

        # CopyAtom carries raw_type.width and sparsity=2.
        copy_bits = 128 if 128 % width == 0 else 96  # 6-bit types divide 96 bits evenly
        copy_op = fx.UniversalCopy128b() if copy_bits == 128 else fx.UniversalCopy(copy_bits)
        atom = fx.make_copy_atom(copy_op, s2)
        assert atom.val_bits == width
        assert atom.sparsity == 2
        expected_logical = (copy_bits // width) * 2
        assert str(atom.layout_src_tv.type) == f"!fly.layout<(1,{expected_logical}):(0,1)>"

        # Register allocation holds cosize / 2 physical elements of raw_type.
        fn = func.FuncOp(f"test_rmem_{raw_type.__name__}", ir.FunctionType.get([], []))
        with ir.InsertionPoint(fn.add_entry_block()):
            frag = fx.make_rmem_tensor(32, s2)
            assert frag.dtype == fx.SparseElem(2, roundtrip_raw_type)
            vec = frag.load(raw_type)
            assert vec.dtype is raw_type
            assert vec.shape == (16,)
            func.ReturnOp([])
        assert module.operation.verify()


@pytest.mark.l1a_compile_no_target_dialect
def test_sparse_recast_layout_and_copy_atom():
    with _ir_context():
        # Dense f16 8:1 -> SparseElem(2, Float16) 16:1 (effective width 16/2 = 8 bits)
        l_dense = fx.make_layout(8, 1)
        l_sparse = fx.recast_layout(l_dense, fx.Float16, fx.SparseElem(2, fx.Float16))
        assert str(l_sparse.type) == "!fly.layout<16:1>"

        # Round-trip SparseElem(2, Float16) -> dense f16
        l_back = fx.recast_layout(l_sparse, fx.SparseElem(2, fx.Float16), fx.Float16)
        assert str(l_back.type) == "!fly.layout<8:1>"

        # Sub-1-bit rational effective width: SparseElem(16, Int8) = 1/2 bit/logical elem
        l_bits = fx.make_layout(64, 1)
        l_meta = fx.recast_layout(l_bits, 1, fx.SparseElem(16, fx.Int8))
        assert str(l_meta.type) == "!fly.layout<128:1>"

        # UniversalCopy128b for SparseElem(2, Float16): 128 bits = 8 physical f16 = 16 logical elems
        atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.SparseElem(2, fx.Float16))
        assert atom.val_bits == 16
        assert atom.sparsity == 2
        assert str(atom.type) == "!fly.copy_atom<!fly.universal_copy<128>, 16, 2>"
        assert str(atom.layout_src_tv.type) == "!fly.layout<(1,16):(0,1)>"
        assert str(atom.layout_dst_tv.type) == "!fly.layout<(1,16):(0,1)>"

        # 1-bit-per-logical-element metadata copy atom: 16b copy = 16 logical bits of SparseElem(8, Int8)
        meta_atom = fx.make_copy_atom(fx.UniversalCopy16b(), fx.SparseElem(8, fx.Int8))
        assert meta_atom.val_bits == 8
        assert meta_atom.sparsity == 8
        assert str(meta_atom.layout_src_tv.type) == "!fly.layout<(1,16):(0,1)>"


@pytest.mark.l1a_compile_no_target_dialect
def test_sparse_rmem_tensor_and_pointer_properties():
    with _ir_context() as (_, module):
        fn = func.FuncOp("test_sparse_rmem", ir.FunctionType.get([], []))
        with ir.InsertionPoint(fn.add_entry_block()):
            s2_f16 = fx.SparseElem(2, fx.Float16)
            frag = fx.make_rmem_tensor(16, s2_f16)
            assert frag.dtype == s2_f16
            assert frag.iter.dtype == s2_f16
            assert str(frag.type) == "!fly.memref<!fly.sparse_elem<2, f16>, register, 16:1>"

            frag_like = fx.make_fragment_like(frag)
            assert frag_like.dtype == s2_f16

            # Vector load returns 8 physical f16 values for 16 logical SparseElem(2, Float16)
            vec = frag.load()
            assert vec.dtype is fx.Float16
            assert vec.shape == (8,)
            frag_like.store(vec)
            frag.fill(fx.Float16(0.0))

            # Recast sparse pointer to raw f16 pointer and back (including scalar ir.Type and swizzle preservation)
            raw_ptr = fx.recast_iter(fx.Float16, frag.iter)
            assert raw_ptr.dtype is fx.Float16
            raw_ptr_ir = fx.recast_iter(ir.F16Type.get(), frag.iter)
            assert raw_ptr_ir.dtype is fx.Float16
            sparse_ptr = fx.make_sparse_ptr(2, raw_ptr)
            assert sparse_ptr.dtype == s2_f16
            assert fx.make_sparse_ptr(1, raw_ptr) is raw_ptr
            with pytest.raises(TypeError, match="non-sparse pointer"):
                fx.make_sparse_ptr(2, sparse_ptr)
            with pytest.raises(ValueError, match="sparsity >= 1"):
                fx.make_sparse_ptr(0, raw_ptr)
            with pytest.raises(ValueError, match="sparsity >= 1"):
                fx.make_sparse_ptr(True, raw_ptr)

            # Tensor-level CuTe recast: SparseElem(2, Float16) 16:1 <-> Int32 4:1
            frag_i32 = fx.recast(fx.Int32, frag)
            assert frag_i32.dtype is fx.Int32
            assert str(frag_i32.layout.type) == "!fly.layout<4:1>"
            frag_back = frag_i32.recast(s2_f16)
            assert frag_back.dtype == s2_f16
            assert str(frag_back.layout.type) == "!fly.layout<16:1>"

            # Unsigned load interpretation on signless integer sparse storage
            frag_u8 = fx.make_rmem_tensor(16, fx.SparseElem(2, fx.Uint8))
            assert frag_u8.dtype == fx.SparseElem(2, fx.Int8)
            vec_u8 = frag_u8.load(fx.Uint8)
            assert vec_u8.dtype is fx.Uint8
            assert vec_u8.shape == (8,)
            with pytest.raises(TypeError, match="concrete fixed-width Numeric"):
                fx.memref_load_vec(frag_u8, dtype=fx.Integer)

            # Scalar access on sparse tensors/pointers is rejected cleanly
            with pytest.raises(TypeError, match="sparse"):
                frag.iter.load()
            with pytest.raises(TypeError, match="sparse"):
                fx.ptr_load(frag.iter, result_type=s2_f16)
            with pytest.raises(TypeError, match="sparse"):
                frag.iter.store(1.0)
            with pytest.raises(TypeError, match="sparse"):
                frag.iter.store(fx.Float16(1.0))
            with pytest.raises(TypeError, match="sparse"):
                _ = frag[0]
            with pytest.raises(TypeError, match="sparse"):
                frag[0] = fx.Float16(1.0)

            func.ReturnOp([])
        assert module.operation.verify()


@pytest.mark.l1b_target_dialect
@pytest.mark.rocm_lower
def test_sparse_buffer_tensor_physical_num_records(monkeypatch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx1201")
    with _ir_context() as (_, module):
        s2_f16 = fx.SparseElem(2, fx.Float16)
        ptr_ty = fx.PointerType.get(s2_f16.ir_type, fx.AddressSpace.Global, alignment=16)
        fn = func.FuncOp("test_sparse_buf", ir.FunctionType.get([ptr_ty], []))
        with ir.InsertionPoint(fn.add_entry_block()):
            g_ptr = fx.Pointer(fn.arguments[0])
            # 16 x 32 = 512 logical f16s -> 256 physical f16s = 512 bytes (NOT 1024 bytes)
            g_tensor = fx.make_view(g_ptr, fx.make_layout((16, 32), stride=(32, 1)))
            buf_tensor = fx.rocdl.make_buffer_tensor(g_tensor, max_size=False)
            assert buf_tensor.dtype == s2_f16
            func.ReturnOp([])
        assert module.operation.verify()
        ir_text = str(module)
        # 512 logical elements * (16 / (8 * 2)) = 512 bytes passed directly as i64 num_records to fly.make_ptr.
        assert re.search(r"(%[A-Za-z0-9_]+)\s*=\s*arith\.constant 512 : i64\b.*fly\.make_ptr\(.*\1", ir_text, re.S)
        assert "1024" not in ir_text


@pytest.mark.l1b_target_dialect
@pytest.mark.rocm_lower
def test_sparse_buffer_tensor_dynamic_64bit_no_int32_overflow(monkeypatch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx1201")
    with _ir_context() as (_, module):
        s8_i8 = fx.SparseElem(8, fx.Int8)
        ptr_ty = fx.PointerType.get(s8_i8.ir_type, fx.AddressSpace.Global, alignment=16)
        i32_ty = ir.IntegerType.get_signless(32)
        fn = func.FuncOp("test_sparse_buf_large", ir.FunctionType.get([ptr_ty, i32_ty], []))
        with ir.InsertionPoint(fn.add_entry_block()):
            g_ptr = fx.Pointer(fn.arguments[0])
            m_dyn = fx.Int32(fn.arguments[1])
            g_tensor = fx.make_view(g_ptr, fx.make_layout((m_dyn, 16384), stride=(16384, 1)))
            _ = fx.rocdl.make_buffer_tensor(g_tensor, max_size=False)
            func.ReturnOp([])
        assert module.operation.verify()
        ir_text = str(module)
        # cosize is widened to i64 BEFORE the i64 bit-width multiply/divide chain.
        assert re.search(r"(%[A-Za-z0-9_]+)\s*=\s*arith\.extsi\s+%[A-Za-z0-9_]+\s*:\s*i32 to i64", ir_text)
        assert re.search(r"arith\.(muli|shli)\s+%[A-Za-z0-9_]+,\s*%[A-Za-z0-9_]+\s*:\s*i64", ir_text)
        assert re.search(r"arith\.(divsi|shrsi)\s+%[A-Za-z0-9_]+,\s*%[A-Za-z0-9_]+\s*:\s*i64", ir_text)


@pytest.mark.l1a_compile_no_target_dialect
def test_recast_negative_stride_base_offset_adjustment():
    with _ir_context() as (_, module):
        s2_f16 = fx.SparseElem(2, fx.Float16)
        s2_f6 = fx.SparseElem(2, fx.Float6E2M3FN)
        ptr_f16_rmem_ty = fx.PointerType.get(fx.Float16.ir_type, fx.AddressSpace.Register)
        ptr_i8_rmem_ty = fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Register)
        ptr_sp_rmem_ty = fx.PointerType.get(s2_f16.ir_type, fx.AddressSpace.Register)
        ptr_f16_gmem_ty = fx.PointerType.get(fx.Float16.ir_type, fx.AddressSpace.Global, alignment=16)
        ptr_f32_gmem_ty = fx.PointerType.get(fx.Float32.ir_type, fx.AddressSpace.Global, alignment=4)
        ptr_f6_rmem_ty = fx.PointerType.get(s2_f6.ir_type, fx.AddressSpace.Register)
        ptr_dense_f6_rmem_ty = fx.PointerType.get(fx.Float6E2M3FN.ir_type, fx.AddressSpace.Register)
        i32 = ir.IntegerType.get_signless(32)
        fn = func.FuncOp(
            "test_recast_neg_stride",
            ir.FunctionType.get(
                [
                    ptr_f16_rmem_ty,
                    ptr_i8_rmem_ty,
                    ptr_sp_rmem_ty,
                    ptr_f16_gmem_ty,
                    ptr_f32_gmem_ty,
                    ptr_f6_rmem_ty,
                    ptr_dense_f6_rmem_ty,
                    i32,
                ],
                [],
            ),
        )
        with ir.InsertionPoint(fn.add_entry_block()):
            ptr_f16, ptr_i8, ptr_sp, ptr_g_f16, ptr_g_f32, ptr_f6, ptr_dense_f6 = (
                fx.Pointer(fn.arguments[i]) for i in range(7)
            )
            dyn_i32 = fx.Int32(fn.arguments[7])

            t_f16 = fx.make_view(ptr_f16, fx.make_layout((8, 4), stride=(-1, 8)))
            t_f32 = fx.recast(fx.Float32, t_f16)
            assert t_f32.dtype is fx.Float32
            assert str(t_f32.layout.type) == "!fly.layout<(4,4):(-1,4)>"
            assert t_f32.iter.alignment == 4

            t_i8 = fx.make_view(ptr_i8, fx.make_layout((16, 4), stride=(-1, 16)))
            t_i32 = fx.recast(fx.Int32, t_i8)
            assert t_i32.dtype is fx.Int32
            assert str(t_i32.layout.type) == "!fly.layout<(4,4):(-1,4)>"
            assert t_i32.iter.alignment == 4

            t_sp_pkt = fx.make_view(ptr_sp, fx.make_layout(((2, 8), 4), stride=((1, -2), 16)))
            t_sp_to_f32 = fx.recast(fx.Float32, t_sp_pkt)
            assert t_sp_to_f32.dtype is fx.Float32
            assert str(t_sp_to_f32.layout.type) == "!fly.layout<((1,4),4):((1,-1),4)>"
            assert t_sp_to_f32.iter.alignment == 4

            t_down = fx.recast(fx.Float16, t_f32)
            assert t_down.dtype is fx.Float16
            assert str(t_down.layout.type) == "!fly.layout<(8,4):(-1,8)>"
            assert t_down.iter.alignment == 2

            t_g_down = fx.recast(fx.Float16, fx.make_view(ptr_g_f32, fx.make_layout((4, 4), stride=(-1, 4))))
            assert t_g_down.dtype is fx.Float16
            assert str(t_g_down.layout.type) == "!fly.layout<(8,4):(-1,8)>"
            assert t_g_down.iter.alignment == 2

            # Non-integer rational recast (f6 -> f8, ratio = 4/3): d=-8 needs no shift, d=-4 shifts +2 f8.
            t_f6_to_f8_noshift = fx.recast(
                fx.Float8E4M3FN, fx.make_view(ptr_dense_f6, fx.make_layout((4, 2), stride=(1, -8)))
            )
            assert str(t_f6_to_f8_noshift.layout.type) == "!fly.layout<(3,2):(1,-6)>"
            t_f6_to_f8_shift = fx.recast(
                fx.Float8E4M3FN, fx.make_view(ptr_dense_f6, fx.make_layout((4, 2), stride=(1, -4)))
            )
            assert str(t_f6_to_f8_shift.layout.type) == "!fly.layout<(1,6):(1,-1)>"

            t_g_outer_neg = fx.make_view(ptr_g_f16, fx.make_layout((2, 8), stride=(1, -4)))
            t_g_f32 = fx.recast(fx.Float32, t_g_outer_neg)
            assert str(t_g_f32.layout.type) == "!fly.layout<(1,8):(1,-2)>"
            assert t_g_f32.iter.alignment == 16

            t_g_misaligned = fx.make_view(ptr_g_f16, fx.make_layout((8, 4), stride=(-1, 8)))
            with pytest.raises(ValueError, match="alignment must be a positive multiple of element byte size"):
                fx.recast(fx.Float32, t_g_misaligned)

            dyn_l = fx.make_layout(fx.make_int_tuple(dyn_i32 * fx.Int32(2)), stride=-1)
            comp_l = fx.make_composed_layout(fx.static(fx.SwizzleType.get(3, 4, 3)), 0, t_f16.layout)
            for dst_ty, src_t, pat in (
                (fx.Int8, fx.make_view(ptr_f6, fx.make_layout(8, stride=-1)), "integer multiple"),
                (
                    fx.Float8E4M3FN,
                    fx.make_view(ptr_dense_f6, fx.make_layout((2, 4), stride=(1, -2))),
                    "integer multiple",
                ),
                (fx.Float16, fx.make_view(ptr_sp, fx.make_layout(4, stride=-1)), "old_type.sparsity"),
                (s2_f16, fx.make_view(ptr_f16, fx.make_layout((4, 4), stride=(-1, 4))), "new_type.sparsity"),
                (fx.Float32, fx.make_view(ptr_f16, dyn_l), "static leaf shape"),
                (fx.Float32, fx.make_view(ptr_f16, comp_l), "ComposedLayout"),
            ):
                with pytest.raises(ValueError, match=pat):
                    fx.recast(dst_ty, src_t)

            func.ReturnOp([])
        assert module.operation.verify()
        ir_text = str(module)
        for o in (-1, -3, -2, 1, 2):
            assert re.search(rf"fly\.add_offset\([^)]+\)\s*:\s*\([^)]*!fly\.int_tuple<{o}>\)", ir_text)
        assert not any(op in ir_text for op in ("fly.get_shape", "fly.get_stride", "fly.get_leaves"))


@pytest.mark.l1a_compile_no_target_dialect
def test_sparse_swizzle_preservation_array_pointer_and_constexpr():
    import flydsl.compiler as flyc

    s2_f16 = fx.SparseElem(2, fx.Float16)
    s8_i8 = fx.SparseElem(8, fx.Int8)

    # Array[SparseElem, N] matches CuTe ArrayEngine<sparse_elem<S, T>, N> physical byte footprint.
    arr_a = fx.Array[s2_f16, 1024]
    assert arr_a.__dsl_size_of__() == 1024  # (1024 // 2) * 2 bytes
    arr_e = fx.Array[s8_i8, 1024]
    assert arr_e.__dsl_size_of__() == 128  # (1024 // 8) * 1 byte
    with pytest.raises(ValueError, match="divisible by sparsity"):
        _ = fx.Array[s2_f16, 3]
    with pytest.raises(ValueError, match="power of two"):
        _ = fx.Array[s2_f16, 16, 6]

    # Pointer[SparseElem, space] and flyc.from_c_void_p(SparseElem, ...)
    ptr_alias = fx.Pointer[s2_f16, fx.AddressSpace.Global, 16]
    assert ptr_alias.__dsl_size_of__() == 8
    jit_ptr = flyc.from_c_void_p(s2_f16, 0x1000, assumed_align=16)
    assert jit_ptr.alignment == 16

    # Constexpr[SparseElem] cache-key signature
    sig_f16 = fx.Constexpr.value_signature(s2_f16)
    sig_bf16 = fx.Constexpr.value_signature(fx.SparseElem(2, fx.BFloat16))
    assert sig_f16 != sig_bf16
    with pytest.raises(TypeError, match="SparseElem"):
        fx.Constexpr.value_signature(object())

    with _ir_context() as (_, module):
        fn = func.FuncOp("test_swizzle_recast_and_array", ir.FunctionType.get([], []))
        with ir.InsertionPoint(fn.add_entry_block()):
            smem_raw = fx.get_dyn_shared()
            swizzled = fx.apply_swizzle(smem_raw, fx.static(fx.SwizzleType.get(3, 4, 3)))
            smem_sparse = fx.recast_iter(s2_f16, swizzled)
            assert "S<3,4,3>" in str(smem_sparse.type)
            smem_back = fx.recast_iter(fx.Float16, smem_sparse)
            assert "S<3,4,3>" in str(smem_back.type)

            # Array[SparseElem, N].__peek_from_ptr__ yields a SparseElem Tensor view
            smem_arr = arr_a.__peek_from_ptr__(smem_raw)
            smem_tile = smem_arr.view(fx.make_layout((16, 64), stride=(64, 1)))
            assert smem_tile.dtype == s2_f16
            func.ReturnOp([])
        assert module.operation.verify()
        assert jit_ptr.__get_ir_types__()[0] == fx.PointerType.get(s2_f16.ir_type, fx.AddressSpace.Global, 16)
