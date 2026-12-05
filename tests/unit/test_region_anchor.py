# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""``reg.anchor``: a value kept in a VGPR at a point of the source, at no number.

Compile-only (host pointers are compile placeholders), so no device is needed.
"""

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir._mlir_libs import _mlirDialectsFly
from flydsl._mlir.dialects import vector
from flydsl.compiler import jit_function
from flydsl.compiler.backends.rocm import REGION_MODES_LLVM_SWITCH
from flydsl.experimental import register_allocation as reg
from flydsl.expr.utils.arith import _to_raw as raw

torch = pytest.importorskip("torch")


def _has_region_modes_switch() -> bool:
    try:
        previous = _mlirDialectsFly.set_llvm_option_bool(REGION_MODES_LLVM_SWITCH, False)
        _mlirDialectsFly.set_llvm_option_bool(REGION_MODES_LLVM_SWITCH, previous)
        return True
    except RuntimeError:
        return False


pytestmark = [
    pytest.mark.l1b_target_dialect,
    pytest.mark.rocm_lower,
    pytest.mark.skipif(not _has_region_modes_switch(), reason="LLVM built without the fly-region-modes extension"),
]

_TIED = '"=v,0"'
#: What a test traces: "where" the anchor is, "read" what the instruction behind it reads.
_CFG = {}


@pytest.fixture
def compile_kernel(monkeypatch, tmp_path):
    """compile(**cfg) -> (compiled, the IR text the compiler was given)."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for switch in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(switch, raising=False)
    real = jit_function.MlirCompiler.compile.__func__
    seen = {"ir": ""}

    def spy(cls, *args, **kwargs):
        seen["ir"] = args[0]
        return real(cls, *args, **kwargs)

    monkeypatch.setattr(jit_function.MlirCompiler, "compile", classmethod(spy))

    def compile(**cfg):
        _CFG.clear()
        _CFG.update(cfg)
        _launch._mem_cache.clear()
        buf = torch.zeros(512, dtype=torch.int32)
        ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
        return flyc.compile(_launch, ptr, ptr, compile_only=True), seen["ir"]

    return compile


def _pair(a, b):
    i32 = ir.IntegerType.get_signless(32)
    return vector.from_elements(ir.VectorType.get([2], i32), [raw(a), raw(b)])


def _word(v, i):
    return fx.Int32(vector.extract(raw(v), [], [i]))


# Plain helpers: Python decides at trace time what is traced.
def _in_front(v):
    if _CFG["where"] == "front":
        return reg.anchor(v, reg.rocdl.VGPR32)
    if _CFG["where"] == "list":
        return reg.anchor([_word(v, 0), _word(v, 1)], reg.rocdl.VGPR32)
    return v


def _in_region(v):
    if _CFG["where"] == "list":
        a, b = v
        return fx.rocdl.mir("V_ADD_U32_e64", a, b, 0, type=fx.Int32, out=reg.rocdl.VGPR32[30])
    if _CFG["where"] == "made":
        # Made in the region without out=: the anchor would be its only "placement".
        v = fx.rocdl.mir("V_ADD_U32_e64", _word(v, 0), _word(v, 1), 0, type=fx.Int32)
        w = reg.anchor(v, reg.rocdl.VGPR32)
        return fx.rocdl.mir("V_ADD_U32_e64", w, w, 0, type=fx.Int32, out=reg.rocdl.VGPR32[30])
    w = reg.anchor(v, reg.rocdl.VGPR32) if _CFG["where"] == "check" else v
    other = v if _CFG.get("read") == "unanchored" else w
    return fx.rocdl.mir("V_ADD_U32_e64", _word(w, 0), _word(other, 1), 0, type=fx.Int32, out=reg.rocdl.VGPR32[30])


@flyc.kernel
def _kernel(A: fx.Pointer, C: fx.Pointer):
    tid = fx.thread_idx.x
    v = _pair(A[tid], A[tid + 64])
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
    v = _in_front(v)
    with fx.region("body", mode="manual", compiler="check", hazards="fix"):
        z = _in_region(v)
    C[tid] = z


@flyc.jit
def _launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
    _kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)


def _region(compiled) -> dict:
    (report,) = compiled.region_reports().values()
    (region,) = report["regions"]
    return region


def test_outside_a_check_region_an_anchor_is_one_empty_tied_asm():
    """The asm the kernels wrote by hand: one value, or one asm for a list, with each output tied to its input."""
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            f32 = ir.F32Type.get()
            v16 = ir.VectorType.get([16], f32)
            from flydsl._mlir.dialects import arith

            x = arith.constant(f32, 1.0)
            y = arith.constant(v16, ir.DenseElementsAttr.get_splat(v16, ir.FloatAttr.get(f32, 2.0)))
            one = reg.anchor(x, reg.rocdl.VGPR32)
            pair = reg.anchor((y, y), reg.rocdl.VGPR32)
        assert one.type == f32 and isinstance(pair, list) and [p.type for p in pair] == [v16, v16]
        text = str(module)
    assert text.count("llvm.inline_asm") == 2
    assert text.count(_TIED) == 1 and text.count('"=v,=v,0,1"') == 1
    assert "llvm.struct<(vector<16xf32>, vector<16xf32>)>" in text


def test_in_a_check_region_an_anchor_adds_no_instruction(compile_kernel):
    """A two-word value that enters the region: a class hint per word, no asm, no instruction, no nop."""
    compiled, text = compile_kernel(where="check")
    assert _TIED not in text and text.count("rocdl.sched.vgpr") >= 2
    region = _region(compiled)
    assert region["status"] == "ok" and region["instructions"] == 1
    assert region.get("nops", 0) == 0 and region.get("waits", 0) == 0
    # A list in front of the region gives a list back, read in the region.
    compiled, text = compile_kernel(where="list")
    assert text.count(_TIED) == 0 and '"=v,=v,0,1"' in text
    assert _region(compiled)["status"] == "ok"


def test_inline_asm_stays_refused_in_a_check_region(compile_kernel, monkeypatch):
    """Positive control of the one above: the asm form of the anchor is what a check region refuses."""

    def asm_anchor(v, _cls):
        from flydsl._mlir.dialects import llvm

        v = raw(v)
        return llvm.inline_asm(v.type, [v], "", "=v,0", has_side_effects=True)

    monkeypatch.setattr(reg, "anchor", asm_anchor)
    with pytest.raises(ValueError, match='is compiler="check" and holds no inline asm'):
        compile_kernel(where="check")


def test_a_value_read_again_without_its_anchor_is_refused(compile_kernel):
    with pytest.raises(ValueError, match="the value anchored at line \\d+ is read again without the anchor") as no:
        compile_kernel(where="check", read="unanchored")
    assert "Read the anchored value from there on, or anchor in front of the region" in str(no.value)


def test_an_anchor_is_not_a_placement(compile_kernel):
    with pytest.raises(ValueError, match="is made in the region and has no register: an anchor is not a placement"):
        compile_kernel(where="made")


def test_anchor_takes_a_vgpr_class_and_whole_words():
    with ir.Context(), ir.Location.unknown():
        from flydsl._mlir.dialects import arith

        with pytest.raises(ValueError, match="anchor takes rocdl.VGPR32"):
            reg.anchor(None, reg.rocdl.SGPR32)
        with pytest.raises(ValueError, match="anchor of an empty list"):
            reg.anchor([], reg.rocdl.VGPR32)
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            half = arith.constant(ir.F16Type.get(), 1.0)
            with pytest.raises(ValueError, match="takes whole 32-bit words, got f16"):
                reg.register._pin_words(half)
