# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Host construction, verifier rejection, CDNA3/4 ISA ThrVal equivalence, and TiledMma/TiledCopy tests for SMFMAC."""

import pytest

import flydsl  # noqa: F401  preload comgr
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import fly_rocdl, gpu  # noqa: F401  register dialect
from flydsl._mlir.dialects.fly import MmaAtomType
from flydsl._mlir.dialects.fly_rocdl import MmaOpCDNA3_SMFMACType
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


def _flatten_int_tuple(it) -> list[int]:
    if it.is_leaf:
        return [it.get_static_leaf_int]
    out: list[int] = []
    for i in range(it.rank):
        out.extend(_flatten_int_tuple(it.at(i)))
    return out


def _eval_sub_mode(shape_it, stride_it, flat_idx: int) -> int:
    pos, rem = 0, flat_idx
    for s, d in zip(_flatten_int_tuple(shape_it), _flatten_int_tuple(stride_it)):
        pos += (rem % s) * d
        rem //= s
    assert rem == 0
    return pos


def _eval_tv_layout(layout_ty, thr_idx: int, val_idx: int) -> int:
    shape, stride = layout_ty.shape, layout_ty.stride
    return _eval_sub_mode(shape.at(0), stride.at(0), thr_idx) + _eval_sub_mode(shape.at(1), stride.at(1), val_idx)


def _isa_smfmac_sparse_loc(family: str, m: int, k: int, row: int, q: int, s: int) -> tuple[int, int, int]:
    """CDNA3/CDNA4 V_SMFMAC ISA mapping from sparse (row, quad q, slot s) to (lane, selector nibble, A elem)."""
    if family in ("cdna3_f16", "cdna4_f16"):
        groups_per_lane = 2 if family == "cdna3_f16" else 4
        return ((q // groups_per_lane) * m + row, q % groups_per_lane, (2 * q + s) % (2 * groups_per_lane))
    if family == "cdna3_8b":
        half_groups = k // 8
        return (
            ((q % half_groups) // 2) * m + row,
            2 * (q // half_groups) + (q % 2),
            4 * (q // half_groups) + (2 * q + s) % 4,
        )
    assert family == "cdna4_8b"
    if m == 16:
        lane_group = 2 * (q // 16) + ((q // 4) % 2)
        nibble = 2 * ((q // 8) % 2) + 4 * ((q % 4) // 2) + (q % 2)
        byte = 4 * (2 * ((q // 2) % 2) + ((q // 8) % 2)) + (2 * q + s) % 4
        return (lane_group * m + row, nibble, byte)
    assert m == 32
    lane_group = q // 8
    nibble = (q % 2) + 2 * ((q // 4) % 2) + 4 * ((q // 2) % 2)
    byte = 4 * (2 * ((q // 2) % 2) + ((q // 4) % 2)) + (2 * q + s) % 4
    return (lane_group * m + row, nibble, byte)


def _isa_smfmac_dense_loc(family: str, n: int, k_idx: int, col: int) -> tuple[int, int]:
    """CDNA3/CDNA4 V_SMFMAC ISA mapping from dense B (k_idx, col) to (lane, B elem)."""
    if family == "cdna3_f16":
        if n == 16:
            return ((k_idx // 8) * 16 + col, k_idx % 8)
        return (16 * ((col // 16) + 2 * (k_idx // 8)) + (col % 16), k_idx % 8)
    if n == 16:
        return (16 * ((k_idx % 32) // 8) + col, 8 * (k_idx // 32) + (k_idx % 8))
    assert n == 32
    return (32 * ((k_idx % 16) // 8) + col, 8 * (k_idx // 16) + (k_idx % 8))


def _isa_mfma_output_loc(m: int, row: int, col: int) -> tuple[int, int]:
    """CDNA3/CDNA4 MFMA/SMFMAC ISA mapping from output C/D (row, col) to (lane, VGPR elem)."""
    multirows = 64 // m
    elems_per_group = (m * m) // 4
    blocks_per_reg = (64 + elems_per_group - 1) // elems_per_group
    reg = (row // (4 * multirows)) * 4 + (row % 4)
    lane = ((row // 4) % multirows) * blocks_per_reg * m + col
    return (lane, reg)


def test_smfmac_all_28_ops_construct_val_types_and_isa_equivalence():
    with ir.Context(), ir.Location.unknown():
        f16, bf16, f32 = ir.F16Type.get(), ir.BF16Type.get(), ir.F32Type.get()
        i8, i32 = ir.IntegerType.get_signless(8), ir.IntegerType.get_signless(32)
        fnuz = (ir.Float8E4M3FNUZType.get(), ir.Float8E5M2FNUZType.get())
        ocp = (ir.Float8E4M3FNType.get(), ir.Float8E5M2Type.get())

        cdna3_configs = [
            (16, 16, 32, f16, f16, f32, "cdna3_f16"),
            (32, 32, 16, f16, f16, f32, "cdna3_f16"),
            (16, 16, 32, bf16, bf16, f32, "cdna3_f16"),
            (32, 32, 16, bf16, bf16, f32, "cdna3_f16"),
            (16, 16, 64, i8, i8, i32, "cdna3_8b"),
            (32, 32, 32, i8, i8, i32, "cdna3_8b"),
            *[(16, 16, 64, a, b, f32, "cdna3_8b") for a in fnuz for b in fnuz],
            *[(32, 32, 32, a, b, f32, "cdna3_8b") for a in fnuz for b in fnuz],
        ]
        cdna4_configs = [
            (16, 16, 64, f16, f16, f32, "cdna4_f16"),
            (32, 32, 32, f16, f16, f32, "cdna4_f16"),
            (16, 16, 64, bf16, bf16, f32, "cdna4_f16"),
            (32, 32, 32, bf16, bf16, f32, "cdna4_f16"),
            (16, 16, 128, i8, i8, i32, "cdna4_8b"),
            (32, 32, 64, i8, i8, i32, "cdna4_8b"),
            *[(16, 16, 128, a, b, f32, "cdna4_8b") for a in ocp for b in ocp],
            *[(32, 32, 64, a, b, f32, "cdna4_8b") for a in ocp for b in ocp],
        ]
        assert len(cdna3_configs) == 14 and len(cdna4_configs) == 14

        family_layouts: dict[tuple[str, int, int], tuple] = {}
        for m, n, k, a, b, acc, family in cdna3_configs + cdna4_configs:
            t = MmaOpCDNA3_SMFMACType.get(m, n, k, a, b, acc)
            assert ir.Type.parse(str(t)) == t
            assert "abid" not in str(t)
            atom = MmaAtomType.get(t)
            assert str(atom.val_type_a) == f"!fly.sparse_elem<2, {a}>"
            assert atom.val_type_b == b
            assert atom.val_type_c == acc and atom.val_type_d == acc
            assert str(atom.val_type_e) == "!fly.sparse_elem<8, i8>"
            assert atom.tv_layout_e == atom.tv_layout_a

            layouts = (atom.tv_layout_a, atom.tv_layout_b, atom.tv_layout_c, atom.tv_layout_e)
            key = (family, m, k)
            if key in family_layouts:
                assert family_layouts[key] == layouts
                continue
            family_layouts[key] = layouts

            # Exhaustive bijection + CDNA3/CDNA4 ISA coordinate equivalence across the 8 distinct layout families.
            seen_a: set[int] = set()
            for row in range(m):
                for q in range(k // 4):
                    for s in range(2):
                        lane, nibble, elem = _isa_smfmac_sparse_loc(family, m, k, row, q, s)
                        assert elem // 2 == nibble
                        for sub0 in range(2):
                            k_coord = 4 * q + 2 * s + sub0
                            pos_a = _eval_tv_layout(atom.tv_layout_a, lane, 2 * elem + sub0)
                            pos_e = _eval_tv_layout(atom.tv_layout_e, lane, 4 * nibble + 2 * s + sub0)
                            assert pos_a == row + k_coord * m and pos_e == pos_a
                            seen_a.add(pos_a)
            assert len(seen_a) == m * k

            seen_b = {
                _eval_tv_layout(atom.tv_layout_b, *_isa_smfmac_dense_loc(family, n, k_coord, col))
                for col in range(n)
                for k_coord in range(k)
                if _eval_tv_layout(atom.tv_layout_b, *_isa_smfmac_dense_loc(family, n, k_coord, col))
                == col + k_coord * n
            }
            assert len(seen_b) == n * k

            seen_c = {
                _eval_tv_layout(atom.tv_layout_c, *_isa_mfma_output_loc(m, row, col))
                for row in range(m)
                for col in range(n)
                if _eval_tv_layout(atom.tv_layout_c, *_isa_mfma_output_loc(m, row, col)) == row + col * m
            }
            assert len(seen_c) == m * n

        assert len(family_layouts) == 8
        t_sel = MmaOpCDNA3_SMFMACType.get(16, 16, 32, f16, f16, f32, abid=2)
        assert "abid = 2" in str(t_sel) and ir.Type.parse(str(t_sel)) == t_sel


def test_smfmac_thrval_layouts_pinned_strings():
    """Pin exact printed ThrVal layout strings across all 8 hardware layout families."""
    with ir.Context(), ir.Location.unknown():
        f16, f32 = ir.F16Type.get(), ir.F32Type.get()
        fp8, fnuz = ir.Float8E4M3FNType.get(), ir.Float8E4M3FNUZType.get()
        i8, i32 = ir.IntegerType.get_signless(8), ir.IntegerType.get_signless(32)

        L = lambda s: f"!fly.layout<{s}>"  # noqa: E731
        c16, c32 = L("((16,4),(4,1)):((16,4),(1,16))"), L("((32,2),(4,4)):((32,4),(1,8))")
        cases = [
            (16, 32, f16, f32, L("((16,4),8):((1,128),16)"), L("((16,4),8):((1,128),16)"), c16),
            (32, 16, f16, f32, L("((32,2),8):((1,256),32)"), L("((32,2),8):((1,256),32)"), c32),
            (16, 64, f16, f32, L("((16,4),16):((1,256),16)"), L("((16,4),(8,2)):((1,128),(16,512))"), c16),
            (32, 32, f16, f32, L("((32,2),16):((1,512),32)"), L("((32,2),(8,2)):((1,256),(32,512))"), c32),
            (16, 64, fnuz, f32, L("((16,4),(8,2)):((1,128),(16,512))"), L("((16,4),(8,2)):((1,128),(16,512))"), c16),
            (32, 32, i8, i32, L("((32,2),(8,2)):((1,256),(32,512))"), L("((32,2),(8,2)):((1,256),(32,512))"), c32),
            (
                16,
                128,
                fp8,
                f32,
                L("((16,2,2),(8,2,2)):((1,256,1024),(16,512,128))"),
                L("((16,4),(8,4)):((1,128),(16,512))"),
                c16,
            ),
            (
                32,
                64,
                i8,
                i32,
                L("((32,2),(8,2,2)):((1,1024),(32,512,256))"),
                L("((32,2),(8,4)):((1,256),(32,512))"),
                c32,
            ),
        ]
        for mn, k, elem, acc, expected_a, expected_b, expected_c in cases:
            atom = MmaAtomType.get(MmaOpCDNA3_SMFMACType.get(mn, mn, k, elem, elem, acc))
            assert str(atom.tv_layout_a) == expected_a and str(atom.tv_layout_e) == expected_a
            assert str(atom.tv_layout_b) == expected_b and str(atom.tv_layout_c) == expected_c


def test_smfmac_cdna3_cdna4_and_universal_dispatch_and_guards(monkeypatch):
    with ir.Context(), ir.Location.unknown():
        f16, f32 = ir.F16Type.get(), ir.F32Type.get()
        # Checked Python binding raises ValueError instead of aborting.
        with pytest.raises(ValueError, match=r"requires M=N=16 or M=N=32, got 32x16"):
            MmaOpCDNA3_SMFMACType.get(32, 16, 32, f16, f16, f32)

        monkeypatch.setattr("flydsl.expr.rocdl.universal.get_rocm_arch", lambda: "gfx950")
        t_u = fx.rocdl.SMFMAC(16, 16, 64, fx.Float8E4M3FN, fx.Float8E5M2, fx.Float32)
        assert "16x16x64" in str(t_u) and "f8E4M3FN, f8E5M2" in str(t_u)
        assert "-> i32" in str(fx.rocdl.SMFMAC(16, 16, 64, fx.Int8))
        with pytest.raises(ValueError, match="SMFMAC on gfx950"):
            fx.rocdl.SMFMAC(16, 16, 64, fx.Float8E4M3FNUZ)

        monkeypatch.setattr("flydsl.expr.rocdl.universal.get_rocm_arch", lambda: "gfx942")
        with pytest.raises(ValueError, match="SMFMAC on gfx950"):
            fx.rocdl.cdna4.SMFMAC(16, 16, 64, fx.Float8E4M3FNUZ)
        t3_u = fx.rocdl.SMFMAC(16, 16, 64, fx.Float8E4M3FNUZ, fx.Float8E5M2FNUZ, fx.Float32)
        assert "f8E4M3FNUZ, f8E5M2FNUZ" in str(t3_u)
        with pytest.raises(ValueError, match="SMFMAC on gfx942"):
            fx.rocdl.SMFMAC(16, 16, 64, fx.Float8E4M3FN)
        with pytest.raises(ValueError, match="SMFMAC on gfx942"):
            fx.rocdl.SMFMAC(16, 16, 64, fx.Float16)

        # Empty active arch (FLYDSL_GPU_ARCH="") falls through directly to C++ type verifier.
        monkeypatch.setattr("flydsl.expr.rocdl.universal.get_rocm_arch", lambda: "")
        assert "16x16x64" in str(fx.rocdl.SMFMAC(16, 16, 64, fx.Float8E4M3FNUZ))
        assert "16x16x128" in str(fx.rocdl.SMFMAC(16, 16, 128, fx.Float8E4M3FN))

        # Reject unsigned Uint8 / Uint32 and non-int abid.
        for fn in (fx.rocdl.SMFMAC, fx.rocdl.cdna3.SMFMAC, fx.rocdl.cdna4.SMFMAC):
            for args in ((fx.Uint8,), (fx.Int8, fx.Uint32)):
                with pytest.raises(ValueError, match="unsigned"):
                    fn(16, 16, 64, *args)
            with pytest.raises(TypeError, match="abid must be an int"):
                fn(16, 16, 32, fx.Float16, abid=True)  # type: ignore[arg-type]

        monkeypatch.setattr("flydsl.expr.rocdl.universal.get_rocm_arch", lambda: "gfx1201")
        with pytest.raises(ValueError, match="SMFMAC is not available on target arch"):
            fx.rocdl.SMFMAC(16, 16, 32, fx.Float16)

        # Explicit cdna3.SMFMAC and cdna4.SMFMAC work regardless of ambient arch.
        assert "f8E4M3FNUZ, f8E5M2FNUZ" in str(
            fx.rocdl.cdna3.SMFMAC(16, 16, 64, fx.Float8E4M3FNUZ, fx.Float8E5M2FNUZ, fx.Float32)
        )
        assert "16x16x128" in str(fx.rocdl.cdna4.SMFMAC(16, 16, 128, fx.Float8E4M3FN, fx.Float8E5M2, fx.Float32))


@pytest.mark.parametrize(
    "arch,mn,k_atom,waves_mn,k_steps,elem_a,elem_b,elem_acc,copy_a_bits,copy_e_bits,copy_b_bits,expected_op",
    [
        ("gfx942", 16, 32, (1, 1), 1, fx.Float16, fx.Float16, fx.Float32, 64, 8, 128, "rocdl.smfmac.f32.16x16x32.f16"),
        (
            "gfx942",
            32,
            16,
            (1, 1),
            1,
            fx.BFloat16,
            fx.BFloat16,
            fx.Float32,
            64,
            8,
            128,
            "rocdl.smfmac.f32.32x32x16.bf16",
        ),
        (
            "gfx942",
            16,
            64,
            (1, 1),
            1,
            fx.Float8E4M3FNUZ,
            fx.Float8E5M2FNUZ,
            fx.Float32,
            32,
            8,
            64,
            "rocdl.smfmac.f32.16x16x64.fp8.bf8",
        ),
        (
            "gfx950",
            16,
            64,
            (1, 1),
            1,
            fx.Float16,
            fx.Float16,
            fx.Float32,
            128,
            16,
            128,
            "rocdl.smfmac.f32.16x16x64.f16",
        ),
        (
            "gfx950",
            16,
            128,
            (1, 1),
            1,
            fx.Float8E4M3FN,
            fx.Float8E5M2,
            fx.Float32,
            32,
            8,
            64,
            "rocdl.smfmac.f32.16x16x128.fp8.bf8",
        ),
        ("gfx950", 32, 64, (2, 2), 2, fx.Int8, fx.Int8, fx.Int32, 32, 8, 64, "rocdl.smfmac.i32.32x32x64.i8"),
    ],
    ids=[
        "cdna3_16x16x32_f16",
        "cdna3_32x32x16_bf16",
        "cdna3_16x16x64_fp8_bf8",
        "cdna4_16x16x64_f16",
        "cdna4_16x16x128_fp8_bf8",
        "cdna4_multiwave_32x32x64_i8",
    ],
)
def test_smfmac_tiled_mma_and_copy_a_e_end_to_end(
    monkeypatch,
    arch,
    mn,
    k_atom,
    waves_mn,
    k_steps,
    elem_a,
    elem_b,
    elem_acc,
    copy_a_bits,
    copy_e_bits,
    copy_b_bits,
    expected_op,
):
    """Generic make_fragment_A/E + make_tiled_copy_A/E + SparseElem(8, Int8) E lower with zero allocas."""
    monkeypatch.setattr("flydsl.expr.rocdl.universal.get_rocm_arch", lambda: arch)
    wm, wn = waves_mn
    m_tile, n_tile, k_tile = mn * wm, mn * wn, k_atom * k_steps
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            gpu_mod = gpu.GPUModuleOp("smfmac_tiled_mod")
            gpu_mod.bodyRegion.blocks.append()
            with ir.InsertionPoint(gpu_mod.bodyRegion.blocks[0]):
                sa = fx.SparseElem(2, elem_a)
                se = fx.SparseElem(8, fx.Int8)
                p_a = fx.PointerType.get(sa.ir_type, fx.AddressSpace.Global, alignment=16)
                p_e = fx.PointerType.get(se.ir_type, fx.AddressSpace.Global, alignment=4)
                p_b = fx.PointerType.get(elem_b.ir_type, fx.AddressSpace.Global, alignment=16)
                p_c = fx.PointerType.get(elem_acc.ir_type, fx.AddressSpace.Global, alignment=16)
                fn = gpu.GPUFuncOp(ir.FunctionType.get([p_a, p_e, p_b, p_c], []), "smfmac_tiled", kernel=True)
                entry = fn.add_entry_block()
                with ir.InsertionPoint(entry):
                    tid = fx.thread_idx.x
                    gA = fx.make_view(entry.arguments[0], fx.make_layout((m_tile, k_tile), (k_tile, 1)))
                    gE = fx.make_view(entry.arguments[1], fx.make_layout((m_tile, k_tile), (k_tile, 1)))
                    gB = fx.make_view(entry.arguments[2], fx.make_layout((n_tile, k_tile), (k_tile, 1)))
                    gC = fx.make_view(entry.arguments[3], fx.make_layout((m_tile, n_tile), (n_tile, 1)))

                    mma_atom = fx.make_mma_atom(fx.rocdl.SMFMAC(mn, mn, k_atom, elem_a, elem_b, elem_acc))
                    tiled_mma = fx.make_tiled_mma(mma_atom, fx.make_layout((wm, wn, 1), (1, wm, 0)))
                    thr_mma = tiled_mma.thr_slice(tid)

                    frag_A = thr_mma.make_fragment_A(gA)
                    frag_E = thr_mma.make_fragment_E(gE)
                    frag_B = thr_mma.make_fragment_B(gB)
                    frag_C = thr_mma.make_fragment_C(gC)

                    copy_a = fx.make_copy_atom(fx.UniversalCopy(copy_a_bits), sa)
                    copy_e = fx.make_copy_atom(fx.UniversalCopy(copy_e_bits), se)
                    copy_b = fx.make_copy_atom(fx.UniversalCopy(copy_b_bits), elem_b)
                    copy_c = fx.make_copy_atom(fx.UniversalCopy(32), elem_acc)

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
                    gpu.ReturnOp([])
        assert module.operation.verify()
        PassManager.parse(_LOWERING_PIPELINE).run(module.operation)
        assert module.operation.verify()
        lowered = str(module)
        assert "llvm.alloca" not in lowered
        assert lowered.count(expected_op) == (k_tile // k_atom)
        # Verify E metadata fragment was loaded at exact physical width and normalized to i32.
        k_per_lane = k_atom // (64 // mn)
        if k_per_lane == 8:
            assert lowered.count(": i8 to i32") == (k_tile // k_atom)
        elif k_per_lane == 16:
            assert lowered.count(": i16 to i32") == (k_tile // k_atom)
        else:
            assert lowered.count(": vector<4xi8> to i32") == (k_tile // k_atom)
