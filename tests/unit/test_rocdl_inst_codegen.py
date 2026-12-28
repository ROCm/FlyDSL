# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""LLVM ISA codegen verification for ``flydsl.expr.rocdl.experimental.inst`` (cdna3 / cdna4)
and transcendental / packed-bf16 wrappers."""

import re

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, llvm, rocdl
from flydsl._mlir.passmanager import PassManager
from flydsl.compiler.backends.rocm import amdgpu_triple, rocm_toolkit_path
from flydsl.expr.rocdl.experimental.inst import ScheduleRegion, _core, cdna3, cdna4

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]

_DYN_GEP = -2147483648

# Instructions whose AMDGPU ISA spelling differs from ``name.lower()``.
_ISA_PATTERNS = {
    "BUFFER_LOAD_UBYTE_LDS": r"buffer_load_ubyte\b[^\n]*\blds\b",
    "BUFFER_LOAD_USHORT_LDS": r"buffer_load_ushort\b[^\n]*\blds\b",
    "BUFFER_LOAD_DWORD_LDS": r"buffer_load_dword\b[^\n]*\blds\b",
    "BUFFER_LOAD_DWORDX3_LDS": r"buffer_load_dwordx3\b[^\n]*\blds\b",
    "BUFFER_LOAD_DWORDX4_LDS": r"buffer_load_dwordx4\b[^\n]*\blds\b",
    # VOP2 accumulator forms (v_dot*c_*) are selected when c is tied to vdst.
    "V_DOT2_F32_F16": r"v_dot2c?_f32_f16",
    "V_DOT2_F32_BF16": r"v_dot2c?_f32_bf16",
    "V_DOT2_I32_I16": r"v_dot2c?_i32_i16",
    "V_DOT4_I32_I8": r"v_dot4c?_i32_i8",
    "V_DOT8_I32_I4": r"v_dot8c?_i32_i4",
}

# Narrow-float vector bitcasts through llvm.bitcast are tracked separately (#1634).
_NARROW_FLOAT_MFMA_SKIP = ("V_MFMA_SCALE_",)


def _decode_gpu_binary_asm(module):
    for op in module.body.operations:
        if op.operation.name == "gpu.binary":
            text = str(ir.ArrayAttr(op.operation.attributes["objects"])[0])
            start = text.index('assembly = "') + len('assembly = "')
            end = text.rindex('"')
            return re.sub(r"\\([0-9A-Fa-f]{2})", lambda m: chr(int(m.group(1), 16)), text[start:end])
    raise AssertionError("gpu.binary object with assembly not found")


def _split_asm_by_kernel(asm):
    sections = {}
    cur = None
    buf = []
    for line in asm.splitlines():
        stripped = line.strip()
        if stripped.startswith("k_") and stripped.endswith(":"):
            if cur is not None:
                sections[cur] = "\n".join(buf)
            cur = stripped[:-1]
            buf = []
        elif cur is not None:
            buf.append(line)
    if cur is not None:
        sections[cur] = "\n".join(buf)
    return sections


def _compile_all_insts(mod, arch):
    """Compile normal memory, matrix, conversion and lane operations with dynamic operands."""
    triple = amdgpu_triple(arch)
    checked = []
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        module.operation.attributes["gpu.container_module"] = ir.UnitAttr.get()
        with ir.InsertionPoint(module.body):
            gm = gpu.GPUModuleOp(
                "inst_sweep",
                targets=ir.ArrayAttr.get(
                    [ir.Attribute.parse(f'#rocdl.target<O = 2, triple = "{triple}", chip = "{arch}", abi = "600">')]
                ),
            )
            gm_blk = gm.bodyRegion.blocks.append()
            with ir.InsertionPoint(gm_blk):
                ptr1 = ir.Type.parse("!llvm.ptr<1>")
                ptr3 = ir.Type.parse("!llvm.ptr<3>")
                ptr8 = ir.Type.parse("!llvm.ptr<8>")
                i8 = ir.IntegerType.get_signless(8)
                i16 = ir.IntegerType.get_signless(16)
                i32 = ir.IntegerType.get_signless(32)
                i64 = ir.IntegerType.get_signless(64)
                fn_ty = ir.TypeAttr.get(ir.Type.parse("!llvm.func<void (!llvm.ptr<1>, !llvm.ptr<1>, i32)>"))

                for name, inst in mod._instructions.items():
                    if not isinstance(inst.normal, (_core.Ods, _core.Ir)):
                        continue
                    if inst.sched is None and not name.startswith("S_BUFFER_"):
                        continue
                    if name.startswith(("V_SMFMAC_", "V_PK_MUL_")) or (inst.form.alias and inst.sched == "valu"):
                        continue
                    if name.startswith("GLOBAL_") and inst.sched != "ldsdma":
                        continue
                    if name.startswith(_NARROW_FLOAT_MFMA_SKIP) or (
                        name.startswith("V_MFMA_") and ("FP8" in name or "BF8" in name)
                    ):
                        continue
                    checked.append(name)
                    fn = llvm.LLVMFuncOp(f"k_{name}", fn_ty)
                    fn.operation.attributes["rocdl.kernel"] = ir.UnitAttr.get()
                    fn.operation.attributes["gpu.kernel"] = ir.UnitAttr.get()
                    blk = fn.body.blocks.append(ptr1, ptr1, i32)
                    with ir.InsertionPoint(blk):
                        in_ptr, out_ptr, uniform_off = blk.arguments
                        tid = rocdl.workitem_id_x(i32)
                        by_name = {a.name: a for a in inst.args}
                        call_args = []
                        byte_off = 0
                        for a in inst.args:
                            spec_or_tuple = a.type if a.like is None else by_name[a.like].type
                            spec = spec_or_tuple[0] if isinstance(spec_or_tuple, tuple) else spec_or_tuple
                            ty = spec.ir_type
                            if spec is _core.Ptr.BUFFER:
                                v = rocdl.make_buffer_rsrc(
                                    ptr8,
                                    in_ptr,
                                    arith.ConstantOp(i16, 0).result,
                                    arith.ConstantOp(i64, 0xFFFFFFFF).result,
                                    arith.ConstantOp(i32, (7 << 12) | (4 << 15)).result,
                                )
                            elif spec is _core.Ptr.LDS:
                                addr = (
                                    uniform_off
                                    if inst.sched == "ldsdma"
                                    else arith.addi(uniform_off, arith.muli(tid, arith.ConstantOp(i32, 16).result))
                                )
                                v = llvm.inttoptr(ptr3, addr)
                            elif spec is _core.Ptr.GLOBAL:
                                v = llvm.getelementptr(ptr1, in_ptr, [tid], [_DYN_GEP], i8, 0)
                            elif a.name == "soffset" or (name == "V_READLANE_B32" and a.name == "src1"):
                                v = uniform_off
                            else:
                                off = arith.addi(
                                    arith.ConstantOp(i32, byte_off).result,
                                    arith.muli(tid, arith.ConstantOp(i32, 64).result),
                                )
                                gep = llvm.getelementptr(ptr1, in_ptr, [off], [_DYN_GEP], i8, 0)
                                v = llvm.load(ty, gep)
                                byte_off += 128
                            call_args.append(v)
                        call_kwargs = {
                            imm.name: (False if imm.kind is fx.Boolean else 0)
                            for imm in inst.imms
                            if imm.fixed is None and imm.default is _core.REQUIRED
                        }
                        res = inst(*call_args, **call_kwargs)
                        if res is not None:
                            llvm.store(_core.unwrap(_core.as_ir_value(res)), out_ptr)
                        llvm.return_()

        module.operation.verify()
        toolkit = rocm_toolkit_path()
        tk_opt = f'toolkit="{toolkit}"' if toolkit else ""
        pm = PassManager.parse(
            "builtin.module(convert-arith-to-llvm,convert-vector-to-llvm,"
            f"reconcile-unrealized-casts,gpu-module-to-binary{{format=isa {tk_opt}}})"
        )
        pm.run(module.operation)
        sections = _split_asm_by_kernel(_decode_gpu_binary_asm(module))

    return checked, sections


@pytest.mark.parametrize("mod, arch", [(cdna3, "gfx942"), (cdna4, "gfx950")])
def test_normal_insts_compile_to_expected_isa(mod, arch):
    checked, sections = _compile_all_insts(mod, arch)
    assert {"BUFFER_LOAD_DWORD", "V_MFMA_F32_16X16X16_BF16", "V_READFIRSTLANE_B32"} <= set(checked)
    missing = []
    for name in checked:
        asm = sections.get(f"k_{name}", "")
        pattern = _ISA_PATTERNS.get(name, re.escape(name.lower()))
        if not re.search(pattern, asm):
            missing.append(name)
    assert not missing, f"{arch}: ISA mnemonic missing for {missing}"


def test_transcendental_schedule_region_interleaves_with_mfma(tmp_path, monkeypatch):
    import torch

    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    monkeypatch.setenv("FLYDSL_DUMP_IR", "1")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path))

    @flyc.kernel(known_block_size=[64, 1, 1])
    def k_interleave(a_buf: fx.Tensor, x_buf: fx.Tensor, out_buf: fx.Tensor):
        tid = fx.Int32(fx.thread_idx.x)
        ra = fx.get_iter(fx.rocdl.make_buffer_tensor(a_buf))
        rx = fx.get_iter(fx.rocdl.make_buffer_tensor(x_buf))
        ro = fx.get_iter(fx.rocdl.make_buffer_tensor(out_buf))
        a = cdna4.BUFFER_LOAD_DWORDX4(ra, tid * 16, dtype=fx.Vector[fx.BFloat16, 8])
        x0 = cdna4.BUFFER_LOAD_DWORD(rx, tid * 4, dtype=fx.Float32)
        x1 = cdna4.BUFFER_LOAD_DWORD(rx, (tid + 64) * 4, dtype=fx.Float32)
        acc = fx.Vector[fx.Float32, 4].from_elements([fx.Float32(0.0)] * 4)
        with ScheduleRegion(mode="group"):
            acc = cdna4.V_MFMA_F32_16X16X32_BF16(a, a, acc)
            e0 = cdna4.V_EXP_F32(x0)
            acc = cdna4.V_MFMA_F32_16X16X32_BF16(a, a, acc)
            e1 = cdna4.V_EXP_F32(x1)
            r0 = cdna4.V_RCP_F32(e0 + e1)
        cdna4.BUFFER_STORE_DWORD(acc[0] + r0, ro, tid * 4)

    @flyc.jit
    def launch(a: fx.Tensor, x: fx.Tensor, out: fx.Tensor):
        k_interleave(a, x, out).launch(grid=(1, 1, 1), block=(64, 1, 1))

    flyc.compile(
        launch,
        flyc.from_torch_tensor(torch.empty(64 * 8, dtype=torch.bfloat16)),
        flyc.from_torch_tensor(torch.empty(128, dtype=torch.float32)),
        flyc.from_torch_tensor(torch.empty(64, dtype=torch.float32)),
        compile_only=True,
    )
    origin = next(tmp_path.rglob("00_origin.mlir")).read_text()
    assert "rocdl.sched.group.barrier transcendental, 1, 0" in origin

    isa = next(tmp_path.rglob("*final_isa.s")).read_text()
    seq = [
        "mfma" if ln.strip().startswith("v_mfma_") else ("exp" if ln.strip().startswith("v_exp_f32") else "rcp")
        for ln in isa.splitlines()
        if ln.strip().startswith(("v_mfma_", "v_exp_f32", "v_rcp_f32"))
    ]
    assert seq == ["mfma", "exp", "mfma", "exp", "rcp"]


def test_transcendental_and_cvt_pk_bf16_gpu_accuracy(tmp_path, monkeypatch):
    import torch

    from flydsl.runtime.device import get_rocm_arch

    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    monkeypatch.setenv("FLYDSL_DUMP_IR", "1")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path))

    @flyc.kernel(known_block_size=[64, 1, 1])
    def k_ops(x_buf: fx.Tensor, out_f32: fx.Tensor, out_bf16: fx.Tensor):
        tid = fx.Int32(fx.thread_idx.x)
        rx = fx.get_iter(fx.rocdl.make_buffer_tensor(x_buf))
        rf = fx.get_iter(fx.rocdl.make_buffer_tensor(out_f32))
        rb = fx.get_iter(fx.rocdl.make_buffer_tensor(out_bf16))
        x = cdna4.BUFFER_LOAD_DWORD(rx, tid * 4, dtype=fx.Float32)
        e = cdna4.V_EXP_F32(src0=x)
        lg = cdna4.V_LOG_F32(e)
        rcp = cdna4.V_RCP_F32(e)
        rsq = cdna4.V_RSQ_F32(e)
        sq = cdna4.V_SQRT_F32(e)
        cdna4.BUFFER_STORE_DWORD(lg + rcp + rsq + sq, rf, tid * 4)
        pk = cdna4.V_CVT_PK_BF16_F32(src0=e, src1=rcp)
        cdna4.BUFFER_STORE_DWORD(pk, rb, tid * 4)

    @flyc.jit
    def launch(x: fx.Tensor, out_f32: fx.Tensor, out_bf16: fx.Tensor):
        k_ops(x, out_f32, out_bf16).launch(grid=(1, 1, 1), block=(64, 1, 1))

    monkeypatch.delenv("FLYDSL_GPU_ARCH", raising=False)
    if torch.cuda.is_available() and get_rocm_arch().startswith("gfx950"):
        x = torch.linspace(-2.0, 4.0, 64, dtype=torch.float32, device="cuda")
        out_f32 = torch.zeros(64, dtype=torch.float32, device="cuda")
        out_bf16 = torch.zeros(128, dtype=torch.bfloat16, device="cuda")
        exe = flyc.compile(launch, x, out_f32, out_bf16)
        exe(x, out_f32, out_bf16)
        torch.cuda.synchronize()
        e_ref = torch.exp2(x)
        ref_f32 = torch.log2(e_ref) + (1.0 / e_ref) + torch.rsqrt(e_ref) + torch.sqrt(e_ref)
        ref_bf16 = torch.stack([e_ref, 1.0 / e_ref], dim=-1).reshape(-1).to(torch.bfloat16)
        assert torch.allclose(out_f32, ref_f32, rtol=1e-5, atol=1e-5)
        assert torch.equal(out_bf16, ref_bf16)
    else:
        monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
        flyc.compile(
            launch,
            flyc.from_torch_tensor(torch.empty(64, dtype=torch.float32)),
            flyc.from_torch_tensor(torch.empty(64, dtype=torch.float32)),
            flyc.from_torch_tensor(torch.empty(128, dtype=torch.bfloat16)),
            compile_only=True,
        )

    isa = next(tmp_path.rglob("*final_isa.s")).read_text()
    for mnem in ("v_exp_f32", "v_log_f32", "v_rcp_f32", "v_rsq_f32", "v_sqrt_f32", "v_cvt_pk_bf16_f32"):
        assert mnem in isa, f"expected {mnem} in gfx950 ISA"
