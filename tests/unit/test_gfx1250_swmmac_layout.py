# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Host construction, verifier rejection, ThrVal pins, and TiledMma/TiledCopy tests for gfx1250 SWMMAC."""

from __future__ import annotations

import re

import pytest

import flydsl  # noqa: F401  preload comgr
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir._mlir_libs._mlirDialectsFlyROCDL import MmaOpGFX1250_SWMMACType
from flydsl._mlir.dialects import fly_rocdl, gpu  # noqa: F401  register dialect
from flydsl._mlir.dialects.fly import MmaAtomType
from flydsl._mlir.passmanager import PassManager

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]

_LOWERING_PIPELINE = (
    "builtin.module("
    "fly-canonicalize,"
    "fly-layout-lowering,"
    "fly-convert-atom-call-to-ssa-form,"
    "fly-promote-regmem-to-vectorssa,"
    "convert-fly-to-rocdl,"
    "canonicalize,"
    "cse)"
)


def _parse(src: str):
    return ir.Type.parse(src)


def test_gfx1250_swmmac_all_13_ops_construct_and_val_types():
    with ir.Context(), ir.Location.unknown():
        f16 = ir.F16Type.get()
        bf16 = ir.BF16Type.get()
        f32 = ir.F32Type.get()
        fp8 = ir.Float8E4M3FNType.get()
        bf8 = ir.Float8E5M2Type.get()
        i8 = ir.IntegerType.get_signless(8)
        i32 = ir.IntegerType.get_signless(32)

        fp_configs = [
            (64, f16, f16, f32),
            (64, f16, f16, f16),
            (64, bf16, bf16, f32),
            (64, bf16, bf16, bf16),
            *[(128, a, b, acc) for a in (fp8, bf8) for b in (fp8, bf8) for acc in (f32, f16)],
        ]
        assert len(fp_configs) == 12

        for k, a, b, acc in fp_configs:
            t = MmaOpGFX1250_SWMMACType.get(16, 16, k, a, b, acc)
            assert _parse(str(t)) == t
            assert "reuseA = false, reuseB = false" in str(t)
            atom = MmaAtomType.get(t)
            assert str(atom.val_type_a) == f"!fly.sparse_elem<2, {a}>"
            assert atom.val_type_b == b
            assert atom.val_type_c == acc
            assert atom.val_type_d == acc
            assert str(atom.val_type_e) == "!fly.sparse_elem<8, i8>"
            assert atom.tv_layout_e != atom.tv_layout_a

        # Test reuseA/reuseB round-trip assembly parsing/printing.
        t_iu8 = MmaOpGFX1250_SWMMACType.get(
            16, 16, 128, i8, i8, i32, sign_a=True, sign_b=False, clamp=True, reuse_a=True, reuse_b=True
        )
        assert _parse(str(t_iu8)) == t_iu8
        assert "reuseA = true, reuseB = true" in str(t_iu8)
        atom_iu8 = MmaAtomType.get(t_iu8)
        assert str(atom_iu8.val_type_a) == "!fly.sparse_elem<2, i8>"
        assert str(atom_iu8.val_type_e) == "!fly.sparse_elem<8, i8>"

        t_reuse_b_only = MmaOpGFX1250_SWMMACType.get(16, 16, 64, f16, f16, f32, reuse_a=False, reuse_b=True)
        assert "reuseA = false, reuseB = true" in str(t_reuse_b_only)
        assert _parse(str(t_reuse_b_only)) == t_reuse_b_only


def test_gfx1250_swmmac_thrval_layouts():
    """Pin exact GFX1250 SWMMAC layouts: interleaved (K/4, 2) A/B, contiguous K/2 E, and contiguous 8-elem C/D."""
    with ir.Context(), ir.Location.unknown():
        f16 = ir.F16Type.get()
        bf16 = ir.BF16Type.get()
        f32 = ir.F32Type.get()
        fp8 = ir.Float8E4M3FNType.get()
        i8 = ir.IntegerType.get_signless(8)
        i32 = ir.IntegerType.get_signless(32)

        for elem, acc in ((f16, f32), (f16, f16), (bf16, f32), (bf16, bf16)):
            atom = MmaAtomType.get(MmaOpGFX1250_SWMMACType.get(16, 16, 64, elem, elem, acc))
            assert str(atom.tv_layout_a) == "!fly.layout<((16,2),(16,2)):((1,256),(16,512))>"
            assert str(atom.tv_layout_b) == "!fly.layout<((16,2),(16,2)):((1,256),(16,512))>"
            assert str(atom.tv_layout_e) == "!fly.layout<((16,2),32):((1,512),16)>"
            assert str(atom.tv_layout_c) == "!fly.layout<((16,2),8):((16,8),1)>"

        for elem, acc, sign in ((fp8, f32, False), (fp8, f16, False), (i8, i32, True)):
            atom = MmaAtomType.get(MmaOpGFX1250_SWMMACType.get(16, 16, 128, elem, elem, acc, sign_a=sign, sign_b=sign))
            assert str(atom.tv_layout_a) == "!fly.layout<((16,2),(32,2)):((1,512),(16,1024))>"
            assert str(atom.tv_layout_b) == "!fly.layout<((16,2),(32,2)):((1,512),(16,1024))>"
            assert str(atom.tv_layout_e) == "!fly.layout<((16,2),64):((1,1024),16)>"
            assert str(atom.tv_layout_c) == "!fly.layout<((16,2),8):((16,8),1)>"


def test_gfx1250_swmmac_arch_dispatch_and_get_checked(monkeypatch):
    with ir.Context(), ir.Location.unknown():
        monkeypatch.setattr("flydsl.expr.rocdl.universal.get_rocm_arch", lambda: "gfx1250")
        t = fx.rocdl.SWMMAC(16, 16, 128, fx.Float8E4M3FN, fx.Float16, elem_ty_b=fx.Float8E5M2, reuse_a=True)
        assert "gfx1250.swmmac<16x16x128" in str(t)
        assert "reuseA = true" in str(t)

        # Default accumulator is i32 for integer inputs and f32 for float inputs,
        # and sign_a/sign_b infer signedness from Int8 / Uint8 when omitted.
        t_i8_inferred = fx.rocdl.SWMMAC(16, 16, 128, fx.Int8)
        assert "-> i32" in str(t_i8_inferred)
        assert "signA = true, signB = true" in str(t_i8_inferred)

        t_iu8 = fx.rocdl.SWMMAC(16, 16, 128, fx.Int8, sign_a=True, sign_b=True)
        assert t_iu8 == t_i8_inferred

        t_u8 = fx.rocdl.SWMMAC(16, 16, 128, fx.Uint8)
        assert "-> i32" in str(t_u8)
        assert "signA = false, signB = false" in str(t_u8)

        t_mixed_su = fx.rocdl.SWMMAC(16, 16, 128, fx.Int8, elem_ty_b=fx.Uint8)
        assert "signA = true, signB = false" in str(t_mixed_su)

        t_f16 = fx.rocdl.SWMMAC(16, 16, 64, fx.Float16)
        assert "-> f32" in str(t_f16)

        # Reject contradictory sign flags and unsigned accumulators.
        with pytest.raises(ValueError, match=r"sign_a=True contradicts integer element type Uint8"):
            fx.rocdl.SWMMAC(16, 16, 128, fx.Uint8, sign_a=True)
        with pytest.raises(ValueError, match=r"sign_b=False contradicts integer element type Int8"):
            fx.rocdl.SWMMAC(16, 16, 128, fx.Int8, sign_b=False)
        with pytest.raises(ValueError, match=r"unsigned accumulator Uint32 is unsupported"):
            fx.rocdl.SWMMAC(16, 16, 128, fx.Int8, fx.Uint32)

        # Checked Python binding raises ValueError instead of aborting.
        f16 = ir.F16Type.get()
        f32 = ir.F32Type.get()
        with pytest.raises(ValueError, match=r"requires M=N=16"):
            MmaOpGFX1250_SWMMACType.get(32, 16, 64, f16, f16, f32)

        monkeypatch.setattr("flydsl.expr.rocdl.universal.get_rocm_arch", lambda: "gfx950")
        with pytest.raises(ValueError, match="SWMMAC is not available on target arch"):
            fx.rocdl.SWMMAC(16, 16, 64, fx.Float16, fx.Float32)


def _build_swmmac_gpu_module(m_tile: int, n_tile: int, k_tile: int, elem_a, elem_b, elem_acc, body_fn):
    module = ir.Module.create()
    with ir.InsertionPoint(module.body):
        gpu_mod = gpu.GPUModuleOp("gfx1250_swmmac_mod")
        gpu_mod.bodyRegion.blocks.append()
        with ir.InsertionPoint(gpu_mod.bodyRegion.blocks[0]):
            sa = fx.SparseElem(2, elem_a)
            se = fx.SparseElem(8, fx.Int8)
            p_a = fx.PointerType.get(sa.ir_type, fx.AddressSpace.Global, alignment=16)
            p_e = fx.PointerType.get(se.ir_type, fx.AddressSpace.Global, alignment=8)
            p_b = fx.PointerType.get(elem_b.ir_type, fx.AddressSpace.Global, alignment=16)
            p_c = fx.PointerType.get(elem_acc.ir_type, fx.AddressSpace.Global, alignment=16)
            fn = gpu.GPUFuncOp(ir.FunctionType.get([p_a, p_e, p_b, p_c], []), "swmmac_1250", kernel=True)
            entry = fn.add_entry_block()
            with ir.InsertionPoint(entry):
                gA = fx.make_view(entry.arguments[0], fx.make_layout((m_tile, k_tile), (k_tile, 1)))
                gE = fx.make_view(entry.arguments[1], fx.make_layout((m_tile, k_tile), (k_tile, 1)))
                gB = fx.make_view(entry.arguments[2], fx.make_layout((n_tile, k_tile), (k_tile, 1)))
                gC = fx.make_view(entry.arguments[3], fx.make_layout((m_tile, n_tile), (n_tile, 1)))
                body_fn(fx.thread_idx.x, sa, se, gA, gE, gB, gC)
                gpu.ReturnOp([])
    return module


def _trace_arg_loads(lowered: str, root_arg: str) -> tuple[set[str], list[str]]:
    ptrs = {root_arg}
    for lhs, base in re.findall(r"(%[\w.$]+)\s*=\s*llvm\.getelementptr\b[^\n]*?(%[\w.$]+)\[", lowered):
        if base in ptrs:
            ptrs.add(lhs)
    loads = re.findall(r"llvm\.load\s+(%[\w.$]+)\s*:\s*!llvm\.ptr<1>\s*->\s*([^\n]+)", lowered)
    return ptrs, [ty.strip() for ptr, ty in loads if ptr in ptrs]


@pytest.mark.parametrize(
    "k_atom,m_tile,n_tile,k_tile,waves_mn,elem_a,elem_b,elem_acc,expected_op",
    [
        (64, 16, 16, 64, (1, 1), fx.Float16, fx.Float16, fx.Float32, "rocdl.swmmac.f32.16x16x64.f16"),
        (64, 32, 32, 128, (2, 2), fx.BFloat16, fx.BFloat16, fx.BFloat16, "rocdl.swmmac.bf16.16x16x64.bf16"),
        (
            128,
            16,
            16,
            128,
            (1, 1),
            fx.Float8E4M3FN,
            fx.Float8E5M2,
            fx.Float32,
            '"llvm.amdgcn.swmmac.f32.16x16x128.fp8.bf8"',
        ),
        (
            128,
            16,
            16,
            128,
            (1, 1),
            fx.Float8E4M3FN,
            fx.Float8E4M3FN,
            fx.Float16,
            '"llvm.amdgcn.swmmac.f16.16x16x128.fp8.fp8"',
        ),
        (128, 16, 16, 128, (1, 1), fx.Int8, fx.Int8, fx.Int32, '"llvm.amdgcn.swmmac.i32.16x16x128.iu8"'),
    ],
    ids=["f16_k64", "bf16_k64_multiwave", "fp8_bf8_k128_f32", "fp8_fp8_k128_f16", "iu8_k128"],
)
def test_gfx1250_swmmac_tiled_mma_and_copy_a_e_end_to_end(
    monkeypatch, k_atom, m_tile, n_tile, k_tile, waves_mn, elem_a, elem_b, elem_acc, expected_op
):
    """CuTe make_fragment_A/E + make_tiled_copy_A/E over (M, K) SparseElem(8, Int8) E lower with zero allocas."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx1250")
    k_steps, copy_e_bits = k_tile // k_atom, k_atom // 2
    with ir.Context(), ir.Location.unknown():

        def _emit(tid, sa, se, gA, gE, gB, gC):
            mma_atom = fx.make_mma_atom(fx.rocdl.SWMMAC(16, 16, k_atom, elem_a, elem_acc, elem_ty_b=elem_b))
            wm, wn = waves_mn
            tiled_mma = fx.make_tiled_mma(mma_atom, fx.make_layout((wm, wn, 1), (1, wm, 0)))
            thr_mma = tiled_mma.thr_slice(tid)

            frag_A = thr_mma.make_fragment_A(gA)
            frag_E = thr_mma.make_fragment_E(gE)
            frag_B = thr_mma.make_fragment_B(gB)
            frag_C = thr_mma.make_fragment_C(gC)

            copy_a = fx.make_copy_atom(fx.UniversalCopy(128), sa)
            copy_e = fx.make_copy_atom(fx.UniversalCopy(copy_e_bits), se)
            copy_b = fx.make_copy_atom(fx.UniversalCopy(128), elem_b)
            copy_c = fx.make_copy_atom(fx.UniversalCopy(elem_acc.width), elem_acc)

            tc_A = fx.make_tiled_copy_A(copy_a, tiled_mma).get_slice(tid)
            tc_E = fx.make_tiled_copy_E(copy_e, tiled_mma).get_slice(tid)
            tc_B = fx.make_tiled_copy_B(copy_b, tiled_mma).get_slice(tid)
            tc_C = fx.make_tiled_copy_C(copy_c, tiled_mma).get_slice(tid)

            fx.copy(copy_a, tc_A.partition_S(gA), tc_A.retile(frag_A))
            fx.copy(copy_e, tc_E.partition_S(gE), tc_E.retile(frag_E))
            fx.copy(copy_b, tc_B.partition_S(gB), tc_B.retile(frag_B))
            fx.copy(copy_c, tc_C.partition_S(gC), tc_C.retile(frag_C))
            fx.gemm(tiled_mma, frag_C, [frag_A, frag_E], frag_B, frag_C)
            fx.copy(copy_c, tc_C.retile(frag_C), tc_C.partition_D(gC))

        module = _build_swmmac_gpu_module(m_tile, n_tile, k_tile, elem_a, elem_b, elem_acc, _emit)
        assert module.operation.verify()
        PassManager.parse(_LOWERING_PIPELINE).run(module.operation)
        assert module.operation.verify()
        lowered = str(module)
        assert "llvm.alloca" not in lowered
        assert lowered.count(expected_op) == k_steps

        # Verify metadata E (%arg1) lowers to 1 contiguous half-wave load per K step
        # vs 2 interleaved 128-bit loads per K step on %arg0.
        e_ptrs, e_load_types = _trace_arg_loads(lowered, "%arg1")
        assert e_load_types == [f"vector<{copy_e_bits // 8}xi8>"] * k_steps
        _, a_load_types = _trace_arg_loads(lowered, "%arg0")
        assert len(a_load_types) == 2 * k_steps
        if k_steps == 2:
            # Second K=64 metadata step advances by 64 logical bits = 8 physical bytes on an E GEP derived from %arg1.
            assert any(b in e_ptrs for b in re.findall(r"llvm\.getelementptr\b[^\n]*?(%[\w.$]+)\[8\]", lowered))


def test_gfx1250_swmmac_rejects_partition_a_metadata_end_to_end(monkeypatch):
    """End-to-end negative test: partition_A + make_fragment_like on metadata E is rejected before SSA promotion."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx1250")
    with ir.Context(), ir.Location.unknown():

        def _emit_bad(tid, sa, se, gA, gE, gB, gC):
            mma_atom = fx.make_mma_atom(fx.rocdl.SWMMAC(16, 16, 64, fx.Float16, fx.Float32))
            tiled_mma = fx.make_tiled_mma(mma_atom, fx.make_layout((1, 1, 1), (0, 0, 0)))
            thr_mma = tiled_mma.thr_slice(tid)

            frag_A = thr_mma.make_fragment_A(gA)
            frag_E_bad = fx.make_fragment_like(thr_mma.partition_A(gE))
            frag_B = thr_mma.make_fragment_B(gB)
            frag_C = thr_mma.make_fragment_C(gC)

            copy_a = fx.make_copy_atom(fx.UniversalCopy(128), sa)
            copy_e_bad = fx.make_copy_atom(fx.UniversalCopy(16), se)
            copy_b = fx.make_copy_atom(fx.UniversalCopy(128), fx.Float16)

            tc_A = fx.make_tiled_copy_A(copy_a, tiled_mma).get_slice(tid)
            tc_E_bad = fx.make_tiled_copy_A(copy_e_bad, tiled_mma).get_slice(tid)
            tc_B = fx.make_tiled_copy_B(copy_b, tiled_mma).get_slice(tid)

            fx.copy(copy_a, tc_A.partition_S(gA), tc_A.retile(frag_A))
            fx.copy(copy_e_bad, tc_E_bad.partition_S(gE), tc_E_bad.retile(frag_E_bad))
            fx.copy(copy_b, tc_B.partition_S(gB), tc_B.retile(frag_B))
            fx.gemm(tiled_mma, frag_C, [frag_A, frag_E_bad], frag_B, frag_C)

        module = _build_swmmac_gpu_module(16, 16, 64, fx.Float16, fx.Float16, fx.Float32, _emit_bad)
        with pytest.raises(ir.MLIRError, match="GFX1250 SWMMAC metadata fragment has interleaved A layout"):
            PassManager.parse(_LOWERING_PIPELINE).run(module.operation)
