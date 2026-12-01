#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Operand-reuse hints on a run of WMMAs that share one operand.

One atom serves the whole run. The hint says the WMMA issued before this one
reads the same operand, so the compiler sets it for every call but the first of
the run; a kernel can also write it per call, which is what the ``written``
marking below does.

  test_hints_reach_the_marked_instructions   any host, compiles for gfx1250 and
                                             reads the final ISA and LLVM IR
  test_hinted_run_matches_reference          gfx1250 hardware, checks the values
"""

import re

import pytest

import flydsl  # noqa: F401 -- preload comgr before torch/HIP loads LLVM
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.runtime.device import get_rocm_arch

try:
    import torch
except ImportError:
    torch = None

pytestmark = [pytest.mark.rocm_lower]

if torch is None:
    pytest.skip("torch not available.", allow_module_level=True)

WAVE_SIZE = 32
M = N = 16
RUN = 4  # WMMAs sharing the operand
# None asks the compiler to infer every call (off by default, see _compile); a tuple is
# written onto the calls as given.
INFERRED = None
UNHINTED = (False,) * RUN
WRITTEN = (False,) + (True,) * (RUN - 2) + (False,)
# What inference produces for a run that shares one operand: every call but the first.
INFERRED_MARKS = [False] + [True] * (RUN - 1)
# Scale word of four E8M0 bytes, each exponent 127 == 1.0.
UNIT_SCALES = 0x7F7F7F7F
# K of the 16x16 fp8 form each atom lowers to.
FORM_K = {"scaled": 128, "plain": 64}


def _mma_atom(form):
    """The 16x16 fp8 atom of `form`; called while a kernel is traced."""
    f8, f32 = fx.Float8E4M3FN, fx.Float32
    if form == "scaled":
        atom = fx.make_mma_atom(fx.rocdl.WMMAScale(M, N, FORM_K[form], f8, f8, f32))
        return atom.set_value({"scale_a": fx.Int32(UNIT_SCALES), "scale_b": fx.Int32(UNIT_SCALES)})
    return fx.make_mma_atom(fx.rocdl.WMMA(M, N, FORM_K[form], f8, f32))


def _compile(form, shared, hints):
    """D[t] = A[t] @ B[t].T for t in range(RUN), where the `shared` operand is one fragment."""
    k = FORM_K[form]
    f8, f32 = fx.Float8E4M3FN, fx.Float32
    varying = "b" if shared == "a" else "a"

    @flyc.kernel
    def kernel(X: fx.Tensor, S: fx.Tensor, C: fx.Tensor):
        tid = fx.thread_idx.x
        gX = fx.make_view(fx.get_iter(fx.rocdl.make_buffer_tensor(X)), fx.make_layout((16, k, RUN), (k, 1, 16 * k)))
        gS = fx.make_view(fx.get_iter(fx.rocdl.make_buffer_tensor(S)), fx.make_layout((16, k), (k, 1)))
        gC = fx.make_view(fx.get_iter(fx.rocdl.make_buffer_tensor(C)), fx.make_layout((M, N, RUN), (N, 1, M * N)))

        mma_atom = _mma_atom(form)
        tiled_mma = fx.make_tiled_mma(mma_atom, fx.make_layout((1, 1, 1), (0, 0, 0)))
        thr_mma = tiled_mma.thr_slice(tid)
        copy_ab = fx.make_copy_atom(fx.rocdl.BufferCopy(f8.width), f8)
        copy_c = fx.make_copy_atom(fx.rocdl.BufferCopy(f32.width), f32)
        thr_copy = {
            "a": fx.make_tiled_copy_A(copy_ab, tiled_mma).get_slice(tid),
            "b": fx.make_tiled_copy_B(copy_ab, tiled_mma).get_slice(tid),
        }
        thr_copy_C = fx.make_tiled_copy_C(copy_c, tiled_mma).get_slice(tid)
        make_fragment = {"a": thr_mma.make_fragment_A, "b": thr_mma.make_fragment_B}

        frag_S = make_fragment[shared](gS)
        fx.copy(copy_ab, thr_copy[shared].partition_S(gS), thr_copy[shared].retile(frag_S))
        frags_X, frags_C = [], []
        for t in fx.range_constexpr(RUN):
            gX_t = gX[None, None, t]
            frag_X = make_fragment[varying](gX_t)
            fx.copy(copy_ab, thr_copy[varying].partition_S(gX_t), thr_copy[varying].retile(frag_X))
            frag_C = thr_mma.make_fragment_C(gC[None, None, t])
            frag_C.fill(0)
            frags_X.append(frag_X)
            frags_C.append(frag_C)

        # The run: one atom, the hint inferred or written per call.
        for t in fx.range_constexpr(RUN):
            operands = {shared: frag_S, varying: frags_X[t]}
            hint = {} if hints is None else {f"reuse_{shared}": hints[t]}
            fx.gemm(mma_atom, frags_C[t], operands["a"], operands["b"], frags_C[t], **hint)

        for t in fx.range_constexpr(RUN):
            fx.copy(copy_c, thr_copy_C.retile(frags_C[t]), thr_copy_C.partition_S(gC[None, None, t]))

    @flyc.jit
    def launch(X: fx.Tensor, S: fx.Tensor, C: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        kernel(X, S, C).launch(grid=(1, 1, 1), block=(WAVE_SIZE, 1, 1), stream=stream)

    # The inference is off by default because the backend reorders WMMAs; this kernel is a
    # single straight run of four, which it leaves alone, so the hint can be asked for here.
    if hints is INFERRED:
        launch.compile_hints["infer_wmma_operand_reuse"] = True
    return launch


def _operands(form, device):
    """Small integers, exact in fp8 and in the f32 accumulator."""
    k = FORM_K[form]
    torch.manual_seed(1410)
    x = (torch.randn(RUN, 16, k) * 3).round().clamp(-8, 8).to(torch.float8_e4m3fn).to(device)
    s = (torch.randn(16, k) * 3).round().clamp(-8, 8).to(torch.float8_e4m3fn).to(device)
    c = torch.zeros(RUN, M, N, dtype=torch.float32, device=device)
    return x, s, c


def _compile_and_dump(monkeypatch, dump_dir, form, shared, hints):
    """Compile for gfx1250 without running; return (final ISA, LLVM IR) of the kernel."""
    for name, value in {
        "FLYDSL_GPU_ARCH": "gfx1250",
        "COMPILE_ONLY": "1",
        "FLYDSL_RUNTIME_ENABLE_CACHE": "0",
        "FLYDSL_DUMP_IR": "1",
        "FLYDSL_DUMP_DIR": str(dump_dir),
    }.items():
        monkeypatch.setenv(name, value)
    _compile(form, shared, hints)(*_operands(form, "cpu"))
    (isa,) = dump_dir.rglob("*_final_isa.s")
    (llvm_ir,) = dump_dir.rglob("*_llvm_ir.ll")
    return isa.read_text(), llvm_ir.read_text()


def _wmma_instructions(isa):
    """(mnemonic, A registers, B registers, modifiers) of every WMMA, in program order."""
    instructions = []
    for line in isa.splitlines():
        mnemonic, _, operands = line.strip().partition(" ")
        if not mnemonic.startswith("v_wmma"):
            continue
        fields = [field.strip() for field in operands.split(",")]
        last_operand, *modifiers = fields[-1].split()
        fields[-1] = last_operand
        instructions.append((mnemonic, fields[1], fields[2], modifiers))
    return instructions


@pytest.mark.l1b_target_dialect
@pytest.mark.parametrize("form", ["scaled", "plain"])
@pytest.mark.parametrize("shared", ["a", "b"])
@pytest.mark.parametrize("hints", [INFERRED, WRITTEN], ids=["inferred", "written"])
def test_hints_reach_the_marked_instructions(monkeypatch, tmp_path, form, shared, hints):
    isa, llvm_ir = _compile_and_dump(monkeypatch, tmp_path / "hinted", form, shared, hints)
    wmmas = _wmma_instructions(isa)
    assert len(wmmas) == RUN
    assert len({mnemonic for mnemonic, *_ in wmmas}) == 1

    # Inference marks every call of the run but the first; a written marking lands as given.
    expected = INFERRED_MARKS if hints is None else hints
    assert [modifiers for *_, modifiers in wmmas] == [[f"matrix_{shared}_reuse"] if hint else [] for hint in expected]

    # Every WMMA of the run reads the shared operand from the same registers, and
    # gets the same value there: one SSA value feeds all the calls.
    registers = {(a if shared == "a" else b) for _, a, b, _ in wmmas}
    assert len(registers) == 1
    calls = [line for line in llvm_ir.splitlines() if "call" in line and "@llvm.amdgcn.wmma" in line]
    assert len(calls) == RUN
    values = {re.findall(r"<\d+ x i32> (%\w+)", line)["ab".index(shared)] for line in calls}
    assert len(values) == 1

    # The hints change nothing else: without the modifiers it is the unhinted kernel.
    unhinted, _ = _compile_and_dump(monkeypatch, tmp_path / "unhinted", form, shared, UNHINTED)
    assert "_reuse" not in unhinted
    assert isa.replace(f" matrix_{shared}_reuse", "") == unhinted


@pytest.mark.l1b_target_dialect
@pytest.mark.parametrize("form", ["scaled", "plain"])
@pytest.mark.parametrize("shared", ["a", "b"])
def test_nothing_is_hinted_without_being_asked(monkeypatch, tmp_path, form, shared):
    """The inference is off unless a kernel asks for it: a run that would be hinted is not."""
    launch = _compile(form, shared, INFERRED)
    del launch.compile_hints["infer_wmma_operand_reuse"]
    for name, value in {
        "FLYDSL_GPU_ARCH": "gfx1250",
        "COMPILE_ONLY": "1",
        "FLYDSL_RUNTIME_ENABLE_CACHE": "0",
        "FLYDSL_DUMP_IR": "1",
        "FLYDSL_DUMP_DIR": str(tmp_path),
    }.items():
        monkeypatch.setenv(name, value)
    launch(*_operands(form, "cpu"))
    (isa,) = tmp_path.rglob("*_final_isa.s")
    assert len(_wmma_instructions(isa.read_text())) == RUN
    assert "_reuse" not in isa.read_text()


@pytest.mark.l2_device
@pytest.mark.parametrize("form", ["scaled", "plain"])
@pytest.mark.parametrize("shared", ["a", "b"])
@pytest.mark.parametrize("hints", [UNHINTED, WRITTEN, INFERRED], ids=["unhinted", "written", "inferred"])
def test_hinted_run_matches_reference(form, shared, hints):
    """D[t] must equal A[t] @ B[t].T with the hints as without them.

    ``unhinted`` is the control: a kernel that fails there fails for a reason
    other than the hints.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm not available.")
    arch = str(get_rocm_arch() or "")
    if "gfx1250" not in arch:
        pytest.skip(f"WMMA operand-reuse hints require gfx1250, got {arch}")

    x, s, c = _operands(form, "cuda")
    _compile(form, shared, hints)(x, s, c, stream=torch.cuda.current_stream())
    torch.cuda.synchronize()

    x32, s32 = x.float().cpu(), s.float().cpu()
    ref = torch.stack([(s32 @ x32[t].T) if shared == "a" else (x32[t] @ s32.T) for t in range(RUN)])
    torch.testing.assert_close(c.cpu(), ref, atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
