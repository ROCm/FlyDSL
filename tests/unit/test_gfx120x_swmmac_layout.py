# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Host construction, verifier rejection, ThrVal pins, and TiledMma/TiledCopy tests for gfx120x SWMMAC.

No GPU required. Tests both MLIR assembly parsing (``ir.Type.parse``) and checked Python construction.
"""

from __future__ import annotations

import re

import pytest

import flydsl  # noqa: F401  preload comgr
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir._mlir_libs._mlirDialectsFlyROCDL import MmaOpGFX120X_SWMMACType
from flydsl._mlir.dialects import fly_rocdl, gpu  # noqa: F401  register dialect
from flydsl._mlir.dialects.fly import MmaAtomType
from flydsl._mlir.passmanager import PassManager
from flydsl.compiler import jit_function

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


def test_swmmac_fp_and_integer_construct():
    with ir.Context(), ir.Location.unknown():
        f16 = ir.F16Type.get()
        bf16 = ir.BF16Type.get()
        fp8 = ir.Float8E4M3FNType.get()
        bf8 = ir.Float8E5M2Type.get()
        f32 = ir.F32Type.get()
        i4 = ir.IntegerType.get_signless(4)
        i8 = ir.IntegerType.get_signless(8)
        i32 = ir.IntegerType.get_signless(32)

        for elem_a, elem_b, acc in (
            (f16, f16, f32),
            (f16, f16, f16),
            (bf16, bf16, f32),
            (bf16, bf16, bf16),
            (fp8, fp8, f32),
            (fp8, bf8, f32),
            (bf8, fp8, f32),
            (bf8, bf8, f32),
        ):
            t = MmaOpGFX120X_SWMMACType.get(16, 16, 32, elem_a, elem_b, acc)
            assert "16x16x32" in str(t)
            assert _parse(str(t)) == t
            atom = MmaAtomType.get(t)
            assert str(atom.val_type_a) == f"!fly.sparse_elem<2, {elem_a}>"
            assert atom.val_type_b == elem_b
            assert atom.val_type_c == acc
            assert atom.val_type_d == acc
            assert str(atom.val_type_e) == "!fly.sparse_elem<8, i8>"
            assert atom.tv_layout_e == atom.tv_layout_a

        for k, elem_a, elem_b in (
            (32, i8, i8),
            (32, i4, i4),
            (64, i4, i4),
        ):
            t = MmaOpGFX120X_SWMMACType.get(16, 16, k, elem_a, elem_b, i32, sign_a=True, sign_b=False, clamp=True)
            assert f"16x16x{k}" in str(t)
            assert "signA = true" in str(t)
            assert "clamp = true" in str(t)
            assert _parse(str(t)) == t
            atom = MmaAtomType.get(t)
            assert str(atom.val_type_a) == f"!fly.sparse_elem<2, {elem_a}>"
            assert str(atom.val_type_e) == "!fly.sparse_elem<8, i8>"
            assert atom.tv_layout_e == atom.tv_layout_a


@pytest.mark.parametrize(
    "src,expected_msg",
    [
        (
            "!fly_rocdl.gfx120x.swmmac<32x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>",
            r"GFX120X SWMMAC requires M=N=16, got 32x16",
        ),
        (
            "!fly_rocdl.gfx120x.swmmac<16x16x16, (f16, f16) -> f32, signA = false, signB = false, clamp = false>",
            r"GFX120X SWMMAC floating-point forms require M=N=16, K=32, got 16x16x16",
        ),
        (
            "!fly_rocdl.gfx120x.swmmac<16x16x64, (bf16, bf16) -> f32, signA = false, signB = false, clamp = false>",
            r"GFX120X SWMMAC floating-point forms require M=N=16, K=32, got 16x16x64",
        ),
        (
            "!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, bf16) -> f32, signA = false, signB = false, clamp = false>",
            r"unsupported GFX120X SWMMAC configuration",
        ),
        (
            "!fly_rocdl.gfx120x.swmmac<16x16x32, (f8E4M3FN, f8E4M3FN) -> f16, "
            "signA = false, signB = false, clamp = false>",
            r"unsupported GFX120X SWMMAC configuration",
        ),
        (
            "!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> bf16, signA = false, signB = false, clamp = false>",
            r"unsupported GFX120X SWMMAC configuration",
        ),
        (
            "!fly_rocdl.gfx120x.swmmac<16x16x32, (bf16, bf16) -> f16, signA = false, signB = false, clamp = false>",
            r"unsupported GFX120X SWMMAC configuration",
        ),
        (
            "!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> f16, signA = true, signB = false, clamp = false>",
            r"floating-point path does not accept signA/signB/clamp",
        ),
        (
            "!fly_rocdl.gfx120x.swmmac<16x16x32, (bf16, bf16) -> f32, signA = true, signB = false, clamp = false>",
            r"floating-point path does not accept signA/signB/clamp",
        ),
        (
            "!fly_rocdl.gfx120x.swmmac<16x16x16, (i8, i8) -> i32, signA = false, signB = false, clamp = false>",
            r"GFX120X SWMMAC IU8 requires K=32, got 16x16x16",
        ),
        (
            "!fly_rocdl.gfx120x.swmmac<16x16x16, (i4, i4) -> i32, signA = false, signB = false, clamp = false>",
            r"GFX120X SWMMAC IU4 requires K=32 or K=64, got 16x16x16",
        ),
        (
            "!fly_rocdl.gfx120x.swmmac<16x16x32, (ui8, ui8) -> i32, signA = false, signB = false, clamp = false>",
            r"unsupported GFX120X SWMMAC configuration",
        ),
        (
            "!fly_rocdl.gfx120x.swmmac<16x16x32, (si8, si8) -> i32, signA = true, signB = true, clamp = false>",
            r"unsupported GFX120X SWMMAC configuration",
        ),
        (
            "!fly_rocdl.gfx120x.swmmac<16x16x64, (ui4, ui4) -> i32, signA = false, signB = false, clamp = false>",
            r"unsupported GFX120X SWMMAC configuration",
        ),
        (
            "!fly_rocdl.gfx120x.swmmac<16x16x64, (si4, si4) -> i32, signA = true, signB = true, clamp = false>",
            r"unsupported GFX120X SWMMAC configuration",
        ),
    ],
)
def test_swmmac_verifier_diagnostics(src: str, expected_msg: str):
    with ir.Context(), ir.Location.unknown():
        with pytest.raises(Exception, match=expected_msg):
            _parse(src)


def test_swmmac_python_get_checked_raises_value_error(monkeypatch):
    monkeypatch.setattr("flydsl.expr.rocdl.universal.get_rocm_arch", lambda: "gfx1201")
    with ir.Context(), ir.Location.unknown():
        f16 = ir.F16Type.get()
        f32 = ir.F32Type.get()
        ui8 = ir.IntegerType.get_unsigned(8)
        i32 = ir.IntegerType.get_signless(32)
        with pytest.raises(ValueError, match=r"requires M=N=16"):
            MmaOpGFX120X_SWMMACType.get(32, 16, 32, f16, f16, f32)
        with pytest.raises(ValueError, match=r"floating-point path does not accept signA/signB/clamp"):
            fx.rocdl.SWMMAC(16, 16, 32, fx.Float16, fx.Float32, sign_a=True)
        with pytest.raises(ValueError, match=r"unsupported GFX120X SWMMAC configuration"):
            MmaOpGFX120X_SWMMACType.get(16, 16, 32, ui8, ui8, i32)


@pytest.mark.parametrize("elem,k", [("i4", 32), ("i4", 64), ("i8", 32)])
@pytest.mark.parametrize("acc", ["si32", "ui32"])
def test_swmmac_rejects_signed_accumulator_types(elem: str, k: int, acc: str):
    with ir.Context(), ir.Location.unknown():
        with pytest.raises(Exception, match="unsupported GFX120X SWMMAC configuration"):
            _parse(
                f"!fly_rocdl.gfx120x.swmmac<16x16x{k}, ({elem}, {elem}) -> {acc}, "
                "signA = false, signB = false, clamp = false>"
            )


def test_swmmac_arch_dispatch_and_kwargs(monkeypatch):
    with ir.Context(), ir.Location.unknown():
        monkeypatch.setattr("flydsl.expr.rocdl.universal.get_rocm_arch", lambda: "gfx1201")
        t = fx.rocdl.SWMMAC(
            16,
            16,
            32,
            fx.Float8E4M3FN,
            fx.Float32,
            elem_ty_b=fx.Float8E5M2,
        )
        assert "f8E4M3FN, f8E5M2" in str(t)

        # DSL Integer classes infer signA/signB from signedness and default accumulator to i32.
        t_i8 = fx.rocdl.SWMMAC(16, 16, 32, fx.Int8)
        assert "-> i32, signA = true, signB = true, clamp = false" in str(t_i8)
        t_u8 = fx.rocdl.SWMMAC(16, 16, 32, fx.Uint8)
        assert "-> i32, signA = false, signB = false, clamp = false" in str(t_u8)
        t_mix8 = fx.rocdl.SWMMAC(16, 16, 32, fx.Int8, elem_ty_b=fx.Uint8, clamp=True)
        assert "-> i32, signA = true, signB = false, clamp = true" in str(t_mix8)
        t_i4 = fx.rocdl.SWMMAC(16, 16, 64, fx.Int4)
        assert "-> i32, signA = true, signB = true, clamp = false" in str(t_i4)
        t_u4 = fx.rocdl.SWMMAC(16, 16, 64, fx.Uint4)
        assert "-> i32, signA = false, signB = false, clamp = false" in str(t_u4)

        # Raw signless MLIR integer types default signA/signB to False and accept explicit overrides.
        raw_i8 = ir.IntegerType.get_signless(8)
        assert "signA = false, signB = false" in str(fx.rocdl.SWMMAC(16, 16, 32, raw_i8))
        assert "signA = true, signB = false" in str(fx.rocdl.SWMMAC(16, 16, 32, raw_i8, sign_a=True))

        # Contradicting sign_a/sign_b vs DSL Integer signedness and unsigned accumulators fail closed.
        with pytest.raises(ValueError, match="sign_a=True contradicts integer operand type Uint8"):
            fx.rocdl.SWMMAC(16, 16, 32, fx.Uint8, sign_a=True)
        with pytest.raises(ValueError, match="sign_b=False contradicts integer operand type Int4"):
            fx.rocdl.SWMMAC(16, 16, 64, fx.Uint4, elem_ty_b=fx.Int4, sign_b=False)
        with pytest.raises(ValueError, match="unsigned accumulator Uint32 is unsupported"):
            fx.rocdl.SWMMAC(16, 16, 32, fx.Int8, fx.Uint32)
        with pytest.raises(ValueError, match="signless i32 accumulator"):
            fx.rocdl.SWMMAC(16, 16, 64, fx.Uint4, ir.IntegerType.get_unsigned(32))

        for bad_kw in ({"reuse_a": True}, {"reuse_b": True}, {"mod_c": 1}):
            with pytest.raises(TypeError, match="unexpected keyword argument"):
                fx.rocdl.SWMMAC(16, 16, 32, fx.Float16, fx.Float32, **bad_kw)
        with pytest.raises(TypeError, match="sign_a must be a bool or None"):
            fx.rocdl.SWMMAC(16, 16, 32, fx.Int8, sign_a=1)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="clamp must be a bool"):
            fx.rocdl.SWMMAC(16, 16, 32, fx.Int8, clamp=1)  # type: ignore[arg-type]

        for unsupported_arch in ("gfx942", "gfx950", "gfx1100", "gfx1250"):
            monkeypatch.setattr("flydsl.expr.rocdl.universal.get_rocm_arch", lambda a=unsupported_arch: a)
            with pytest.raises(ValueError, match="SWMMAC is not available on target arch"):
                fx.rocdl.SWMMAC(16, 16, 32, fx.Float16, fx.Float32)


@pytest.fixture
def gfx120_frontend(monkeypatch):
    monkeypatch.setenv("FLYDSL_COMPILE_BACKEND", "rocm")
    monkeypatch.setenv("FLYDSL_RUNTIME_KIND", "rocm")
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx1201")
    monkeypatch.setenv("COMPILE_ONLY", "1")
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    monkeypatch.setattr(jit_function, "_flydsl_key", lambda: "test-flydsl-key-swmmac")

    def compile_only(cls, asm, **_kwargs):
        module = ir.Module.parse(asm)
        assert module.operation.verify()
        return module

    monkeypatch.setattr(jit_function.MlirCompiler, "compile", classmethod(compile_only))


def _pin_printed_layouts(k: int, elem_a, elem_b, acc, *, sign: bool = False):
    t = MmaOpGFX120X_SWMMACType.get(16, 16, k, elem_a, elem_b, acc, sign_a=sign, sign_b=sign)
    atom = MmaAtomType.get(t)
    assert str(atom.tv_layout_e) == str(atom.tv_layout_a)
    return str(atom.tv_layout_a), str(atom.tv_layout_b), str(atom.tv_layout_c)


def test_swmmac_16bit_thrval_rdna4_interleaved(gfx120_frontend):
    """RDNA4 f16/bf16 SWMMAC interleaves 8-element K blocks across half-waves."""
    with ir.Context(), ir.Location.unknown():
        f16 = ir.F16Type.get()
        bf16 = ir.BF16Type.get()
        f32 = ir.F32Type.get()
        for elem, acc in ((f16, f32), (f16, f16), (bf16, f32), (bf16, bf16)):
            a, b, c = _pin_printed_layouts(32, elem, elem, acc)
            assert a == "!fly.layout<((16,2),(8,2)):((1,128),(16,256))>"
            assert b == "!fly.layout<((16,2),(8,2)):((1,128),(16,256))>"
            assert c == "!fly.layout<((16,2),8):((16,8),1)>"
            # Must not use gfx1250's (4,2):(2,1) 16-bit C/D val-mode layout.
            assert "(4,2)" not in c

    @flyc.jit
    def pin():
        atom = fx.make_mma_atom(fx.rocdl.SWMMAC(16, 16, 32, fx.Float16, fx.Float32))
        tiled = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (0, 0, 0)))
        layout_a = atom.layout_A_tv
        layout_e = tiled.tv_layout_E_tiled
        layout_b = atom.layout_B_tv
        layout_c = atom.layout_C_tv
        for lane in fx.range_constexpr(32):
            l16, g = lane % 16, lane // 16
            for b_blk in fx.range_constexpr(2):
                for v0 in fx.range_constexpr(8):
                    expected_k = 16 * b_blk + 8 * g + v0
                    assert layout_a((l16, g), (v0, b_blk)).get_static_leaf_int == l16 + expected_k * 16
                    assert layout_e(lane, 8 * b_blk + v0).get_static_leaf_int == l16 + expected_k * 16
                    assert layout_b((l16, g), (v0, b_blk)).get_static_leaf_int == l16 + expected_k * 16
            for v in fx.range_constexpr(8):
                assert layout_c((l16, g), v).get_static_leaf_int == l16 * 16 + 8 * g + v

    pin()


def test_swmmac_fp8_iu8_iu4_thrval_rdna4_contiguous(gfx120_frontend):
    """RDNA4 fp8/bf8/iu8 (K=32) and iu4 (K=32/64) use contiguous half-wave K slices."""
    with ir.Context(), ir.Location.unknown():
        fp8 = ir.Float8E4M3FNType.get()
        bf8 = ir.Float8E5M2Type.get()
        f32 = ir.F32Type.get()
        i8 = ir.IntegerType.get_signless(8)
        i4 = ir.IntegerType.get_signless(4)
        i32 = ir.IntegerType.get_signless(32)

        for elem_a, elem_b, acc, sign in (
            (fp8, fp8, f32, False),
            (fp8, bf8, f32, False),
            (i8, i8, i32, True),
            (i4, i4, i32, True),
        ):
            a, b, c = _pin_printed_layouts(32, elem_a, elem_b, acc, sign=sign)
            assert a == "!fly.layout<((16,2),16):((1,256),16)>"
            assert b == "!fly.layout<((16,2),16):((1,256),16)>"
            assert c == "!fly.layout<((16,2),8):((16,8),1)>"

        a64, b64, c64 = _pin_printed_layouts(64, i4, i4, i32, sign=True)
        assert a64 == "!fly.layout<((16,2),32):((1,512),16)>"
        assert b64 == "!fly.layout<((16,2),32):((1,512),16)>"
        assert c64 == "!fly.layout<((16,2),8):((16,8),1)>"

    @flyc.jit
    def pin():
        atom = fx.make_mma_atom(fx.rocdl.SWMMAC(16, 16, 64, fx.Int4, fx.Int32))
        tiled = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (0, 0, 0)))
        layout_a = atom.layout_A_tv
        layout_e = tiled.tv_layout_E_tiled
        layout_b = atom.layout_B_tv
        for lane in fx.range_constexpr(32):
            l16, g = lane % 16, lane // 16
            for v in fx.range_constexpr(32):
                expected = l16 + (32 * g + v) * 16
                assert layout_a((l16, g), v).get_static_leaf_int == expected
                assert layout_e(lane, v).get_static_leaf_int == expected
                assert layout_b((l16, g), v).get_static_leaf_int == expected

    pin()


def _trace_arg_loads_and_const_offsets(lowered: str, arg_name: str) -> tuple[list[str], list[int]]:
    """Trace transitive GEPs rooted at ``arg_name`` and return ``(load_lines, sub_gep_const_offsets)``."""
    derived_ptrs = {arg_name}
    const_offsets: list[int] = []
    for line in lowered.splitlines():
        s = line.strip()
        m = re.match(r"(%\S+)\s*=\s*llvm\.getelementptr\s+(%\S+)\[([^\]]+)\].*->\s*!llvm\.ptr<1>,\s*i8", s)
        if m and m.group(2) in derived_ptrs:
            derived_ptrs.add(m.group(1))
            idx_str = m.group(3).strip()
            if idx_str.lstrip("-").isdigit():
                const_offsets.append(int(idx_str))
    loads = [
        line.strip()
        for line in lowered.splitlines()
        if any(f"llvm.load {ptr} : !llvm.ptr<1> ->" in line for ptr in derived_ptrs - {arg_name})
    ]
    return loads, const_offsets


def _lower_swmmac_kernel(
    monkeypatch,
    *,
    m_tile: int,
    n_tile: int,
    k_tile: int,
    waves_mn: tuple[int, int],
    elem_a,
    elem_b,
    elem_acc,
    k_atom: int,
    copy_a_bits: int,
    copy_e_bits: int,
    copy_b_bits: int,
    copy_c_bits: int,
    sign_a: bool | None = None,
    sign_b: bool | None = None,
):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx1201")
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            gpu_mod = gpu.GPUModuleOp("swmmac_tiled_mod")
            gpu_mod.bodyRegion.blocks.append()
            with ir.InsertionPoint(gpu_mod.bodyRegion.blocks[0]):
                sa = fx.SparseElem(2, elem_a)
                se = fx.SparseElem(8, fx.Int8)
                p_a = fx.PointerType.get(sa.ir_type, fx.AddressSpace.Global, alignment=16)
                p_e = fx.PointerType.get(se.ir_type, fx.AddressSpace.Global, alignment=4)
                p_b = fx.PointerType.get(elem_b.ir_type, fx.AddressSpace.Global, alignment=16)
                p_c = fx.PointerType.get(elem_acc.ir_type, fx.AddressSpace.Global, alignment=16)
                fn = gpu.GPUFuncOp(ir.FunctionType.get([p_a, p_e, p_b, p_c], []), "swmmac_tiled", kernel=True)
                entry = fn.add_entry_block()
                with ir.InsertionPoint(entry):
                    tid = fx.thread_idx.x
                    gA = fx.make_view(entry.arguments[0], fx.make_layout((m_tile, k_tile), (k_tile, 1)))
                    gE = fx.make_view(entry.arguments[1], fx.make_layout((m_tile, k_tile), (k_tile, 1)))
                    gB = fx.make_view(entry.arguments[2], fx.make_layout((n_tile, k_tile), (k_tile, 1)))
                    gC = fx.make_view(entry.arguments[3], fx.make_layout((m_tile, n_tile), (n_tile, 1)))

                    mma_atom = fx.make_mma_atom(
                        fx.rocdl.SWMMAC(
                            16,
                            16,
                            k_atom,
                            elem_a,
                            elem_acc,
                            elem_ty_b=elem_b,
                            sign_a=sign_a,
                            sign_b=sign_b,
                        )
                    )
                    wm, wn = waves_mn
                    tiled_mma = fx.make_tiled_mma(mma_atom, fx.make_layout((wm, wn, 1), (1, wm, 0)))
                    thr_mma = tiled_mma.thr_slice(tid)

                    frag_A = thr_mma.make_fragment_A(gA)
                    frag_E = thr_mma.make_fragment_E(gE)
                    frag_B = thr_mma.make_fragment_B(gB)
                    frag_C = thr_mma.make_fragment_C(gC)

                    copy_a = fx.make_copy_atom(fx.UniversalCopy(copy_a_bits), sa)
                    copy_e = fx.make_copy_atom(fx.UniversalCopy(copy_e_bits), se)
                    copy_b = fx.make_copy_atom(fx.UniversalCopy(copy_b_bits), elem_b)
                    copy_c = fx.make_copy_atom(fx.UniversalCopy(copy_c_bits), elem_acc)

                    tc_A = fx.make_tiled_copy_A(copy_a, tiled_mma).get_slice(tid)
                    tc_E = fx.make_tiled_copy_E(copy_e, tiled_mma).get_slice(tid)
                    tc_B = fx.make_tiled_copy_B(copy_b, tiled_mma).get_slice(tid)
                    tc_C = fx.make_tiled_copy_C(copy_c, tiled_mma).get_slice(tid)

                    fx.copy(copy_a, tc_A.partition_S(gA), tc_A.retile(frag_A))
                    fx.copy(copy_e, tc_E.partition_S(gE), tc_E.retile(frag_E))
                    fx.copy(copy_b, tc_B.partition_S(gB), tc_B.retile(frag_B))
                    fx.copy(copy_c, tc_C.partition_S(gC), tc_C.retile(frag_C))
                    fx.gemm(tiled_mma, frag_C, [frag_A, frag_E], frag_B, frag_C)
                    fx.copy(copy_c, tc_C.retile(frag_C), tc_C.partition_S(gC))
                    gpu.ReturnOp([])
        assert module.operation.verify()
        PassManager.parse(_LOWERING_PIPELINE).run(module.operation)
        assert module.operation.verify()
        return str(module)


@pytest.mark.parametrize(
    "elem_a,elem_b,elem_acc,k_atom,copy_a_bits,copy_e_bits,copy_b_bits,copy_c_bits,sign,expected_op",
    [
        (fx.Float16, fx.Float16, fx.Float32, 32, 64, 8, 128, 32, None, "rocdl.swmmac.f32.16x16x32.f16"),
        (fx.BFloat16, fx.BFloat16, fx.BFloat16, 32, 64, 8, 128, 16, None, "rocdl.swmmac.bf16.16x16x32.bf16"),
        (
            fx.Float8E4M3FN,
            fx.Float8E5M2,
            fx.Float32,
            32,
            64,
            16,
            128,
            32,
            None,
            "rocdl.swmmac.f32.16x16x32.fp8.bf8",
        ),
        (fx.Int8, fx.Int8, fx.Int32, 32, 64, 16, 128, 32, None, "rocdl.swmmac.i32.16x16x32.iu8"),
        (fx.Int4, fx.Int4, fx.Int32, 64, 64, 32, 128, 32, None, "rocdl.swmmac.i32.16x16x64.iu4"),
    ],
    ids=["f16_interleaved", "bf16_interleaved", "fp8_bf8_contig", "iu8_contig", "iu4_k64_contig"],
)
def test_swmmac_tiled_mma_and_copy_a_end_to_end(
    monkeypatch,
    elem_a,
    elem_b,
    elem_acc,
    k_atom,
    copy_a_bits,
    copy_e_bits,
    copy_b_bits,
    copy_c_bits,
    sign,
    expected_op,
):
    """Generic make_fragment_A + make_tiled_copy_A + SparseElem(8, Int8) E lower with zero allocas."""
    lowered = _lower_swmmac_kernel(
        monkeypatch,
        m_tile=16,
        n_tile=16,
        k_tile=k_atom,
        waves_mn=(1, 1),
        elem_a=elem_a,
        elem_b=elem_b,
        elem_acc=elem_acc,
        k_atom=k_atom,
        copy_a_bits=copy_a_bits,
        copy_e_bits=copy_e_bits,
        copy_b_bits=copy_b_bits,
        copy_c_bits=copy_c_bits,
        sign_a=sign,
        sign_b=sign,
    )
    assert "llvm.alloca" not in lowered
    assert expected_op in lowered

    # Pin lowered metadata E (%arg1) byte-scaled GEPs, loads, and i32 selector normalization.
    e_loads, e_const_offsets = _trace_arg_loads_and_const_offsets(lowered, "%arg1")
    expected_e_loads = (k_atom // 2) // copy_e_bits
    assert len(e_loads) == expected_e_loads

    if k_atom == 32:
        # 16-bit metadata per lane (2 bytes) is zero-extended to i32.
        assert re.search(r"llvm\.zext\s+%\S+\s*:\s*i16 to i32", lowered) is not None
        if copy_e_bits == 8:
            # Interleaved f16/bf16 reads two 8-elem K blocks separated by 16 logical elems = +2 i8 bytes.
            assert e_const_offsets == [2]
        else:
            assert e_const_offsets == []
            assert "-> vector<2xi8>" in e_loads[0]
    else:
        # K=64 contiguous half-wave loads a single 32-bit (4-byte) metadata slice per lane with no i16->i32 zext.
        assert e_const_offsets == []
        assert "-> vector<4xi8>" in e_loads[0]
        assert re.search(r"llvm\.zext\s+%\S+\s*:\s*i16 to i32", lowered) is None


def test_swmmac_multiwave_multik_tiled_mma(monkeypatch):
    """2x2 waves (32x32 output) over 2 K-tiles (K=64) emit two SWMMAC ops per wave with zero allocas."""
    lowered = _lower_swmmac_kernel(
        monkeypatch,
        m_tile=32,
        n_tile=32,
        k_tile=64,
        waves_mn=(2, 2),
        elem_a=fx.Float16,
        elem_b=fx.Float16,
        elem_acc=fx.Float32,
        k_atom=32,
        copy_a_bits=64,
        copy_e_bits=8,
        copy_b_bits=128,
        copy_c_bits=32,
    )
    assert "llvm.alloca" not in lowered
    assert lowered.count("rocdl.swmmac.f32.16x16x32.f16") == 2

    # 32x64 SparseElem(8, Int8) metadata has 8 bytes/row; across 2 K-tiles each lane issues 4 i8 loads
    # (base +0/+2 for K-tile 0 and +4/+6 for K-tile 1) and 2 i16->i32 zero-extensions.
    e_loads, e_const_offsets = _trace_arg_loads_and_const_offsets(lowered, "%arg1")
    assert len(e_loads) == 4
    assert e_const_offsets == [2, 4, 6]
    assert len(re.findall(r"llvm\.zext\s+%\S+\s*:\s*i16 to i32", lowered)) == 2
