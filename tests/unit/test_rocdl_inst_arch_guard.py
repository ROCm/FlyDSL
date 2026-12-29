# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Target architecture guards for ``flydsl.expr.rocdl.experimental.inst``."""

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr.rocdl.experimental.inst import cdna3, cdna4

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]


def test_every_exported_inst_declares_consistent_arches():
    cdna3_objs = {getattr(cdna3, name) for name in cdna3.__all__}
    cdna4_objs = {getattr(cdna4, name) for name in cdna4.__all__}

    for name in cdna3.__all__:
        inst = getattr(cdna3, name)
        expected = ("gfx942", "gfx950") if inst in cdna4_objs else ("gfx942",)
        assert inst.arches == expected, f"cdna3.{name}: expected {expected}, got {inst.arches}"

    for name in cdna4.__all__:
        inst = getattr(cdna4, name)
        expected = ("gfx942", "gfx950") if inst in cdna3_objs else ("gfx950",)
        assert inst.arches == expected, f"cdna4.{name}: expected {expected}, got {inst.arches}"


def _compile_kernel(monkeypatch, arch, fn):
    import torch

    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")

    @flyc.jit
    def launch(buf: fx.Tensor):
        fn(buf).launch(grid=(1, 1, 1), block=(64, 1, 1))

    flyc.compile(launch, flyc.from_torch_tensor(torch.empty(256, dtype=torch.int32)), compile_only=True)


def test_rejects_cdna3_fnuz_fp8_mfma_on_gfx950(monkeypatch):
    # cdna3 FP8 MFMAs lower to the same MLIR op as cdna4 but expect FNUZ bits;
    # without the guard, compiling for gfx950 succeeds and silently misinterprets
    # FNUZ bits as OCP FP8 (e.g. 0x40 = 1.0 in FNUZ becomes 2.0 in OCP -> 4x dot).
    @flyc.kernel(known_block_size=[64, 1, 1])
    def k(buf: fx.Tensor):
        r = fx.get_iter(fx.rocdl.make_buffer_tensor(buf))
        a = cdna3.BUFFER_LOAD_DWORDX2(r, fx.Int32(0), dtype=fx.Vector[fx.Float8E4M3FNUZ, 8])
        acc = fx.Vector[fx.Float32, 4].from_elements([fx.Float32(0.0)] * 4)
        out = cdna3.V_MFMA_F32_16X16X32_FP8_FP8(a, a, acc)
        cdna3.BUFFER_STORE_DWORDX4(out, r, fx.Int32(0))

    with pytest.raises(ValueError, match=r"cdna3\.V_MFMA_F32_16X16X32_FP8_FP8.*gfx950.*gfx942"):
        _compile_kernel(monkeypatch, "gfx950", k)


def test_rejects_cdna4_ocp_fp8_mfma_on_gfx942(monkeypatch):
    @flyc.kernel(known_block_size=[64, 1, 1])
    def k(buf: fx.Tensor):
        r = fx.get_iter(fx.rocdl.make_buffer_tensor(buf))
        a = cdna4.BUFFER_LOAD_DWORDX2(r, fx.Int32(0), dtype=fx.Vector[fx.Float8E4M3FN, 8])
        acc = fx.Vector[fx.Float32, 4].from_elements([fx.Float32(0.0)] * 4)
        out = cdna4.V_MFMA_F32_16X16X32_FP8_FP8(a, a, acc)
        cdna4.BUFFER_STORE_DWORDX4(out, r, fx.Int32(0))

    with pytest.raises(ValueError, match=r"cdna4\.V_MFMA_F32_16X16X32_FP8_FP8.*gfx942.*gfx950"):
        _compile_kernel(monkeypatch, "gfx942", k)


def test_rejects_cdna4_only_ops_on_gfx942(monkeypatch):
    @fx.struct
    class Smem:
        buf: fx.Array[fx.Int32, 256, 16]

    @flyc.kernel(known_block_size=[64, 1, 1])
    def k_tr(buf: fx.Tensor):
        smem = fx.SharedAllocator().allocate(Smem).peek()
        _ = cdna4.DS_READ_B64_TR_B16(smem.buf.ptr)

    @flyc.kernel(known_block_size=[64, 1, 1])
    def k_dma16(buf: fx.Tensor):
        smem = fx.SharedAllocator().allocate(Smem).peek()
        r = fx.get_iter(fx.rocdl.make_buffer_tensor(buf))
        cdna4.BUFFER_LOAD_DWORDX4_LDS(r, smem.buf.ptr, fx.Int32(0))

    @flyc.kernel(known_block_size=[64, 1, 1])
    def k_wide_bf16(buf: fx.Tensor):
        a = fx.make_rmem_tensor(8, fx.BFloat16)
        c = fx.make_rmem_tensor(4, fx.Float32)
        cdna4.V_MFMA_F32_16X16X32_BF16(a, a, c, out=c)

    with pytest.raises(ValueError, match=r"cdna4\.DS_READ_B64_TR_B16.*gfx942.*gfx950"):
        _compile_kernel(monkeypatch, "gfx942", k_tr)
    with pytest.raises(ValueError, match=r"cdna4\.BUFFER_LOAD_DWORDX4_LDS.*gfx942.*gfx950"):
        _compile_kernel(monkeypatch, "gfx942", k_dma16)
    with pytest.raises(ValueError, match=r"cdna4\.V_MFMA_F32_16X16X32_BF16.*gfx942.*gfx950"):
        _compile_kernel(monkeypatch, "gfx942", k_wide_bf16)


def test_rejects_cdna3_xf32_on_gfx950(monkeypatch):
    @flyc.kernel(known_block_size=[64, 1, 1])
    def k_xf32(buf: fx.Tensor):
        a = fx.make_rmem_tensor(2, fx.Float32)
        c = fx.make_rmem_tensor(4, fx.Float32)
        cdna3.V_MFMA_F32_16X16X8_XF32(a, a, c, out=c)

    with pytest.raises(ValueError, match=r"cdna3\.V_MFMA_F32_16X16X8_XF32.*gfx950.*gfx942"):
        _compile_kernel(monkeypatch, "gfx950", k_xf32)


@pytest.mark.parametrize("arch", ["gfx1100", "gfx1201", "gfx1250", "gfx1250-strict"])
def test_rejects_cdna_mfma_on_non_cdna_targets(monkeypatch, arch):
    @flyc.kernel(known_block_size=[64, 1, 1])
    def k_mfma(buf: fx.Tensor):
        a = fx.make_rmem_tensor(4, fx.BFloat16)
        c = fx.make_rmem_tensor(4, fx.Float32)
        cdna3.V_MFMA_F32_16X16X16_BF16(a, a, c, out=c)

    with pytest.raises(ValueError, match=rf"V_MFMA_F32_16X16X16_BF16.*{arch}.*gfx942, gfx950"):
        _compile_kernel(monkeypatch, arch, k_mfma)


def test_allows_matching_target_cross_compile_and_gpu(monkeypatch):
    import torch

    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")

    @flyc.kernel(known_block_size=[64, 1, 1])
    def k_cdna3(buf: fx.Tensor):
        tid = fx.Int32(fx.thread_idx.x)
        r = fx.get_iter(fx.rocdl.make_buffer_tensor(buf))
        a = fx.make_rmem_tensor(2, fx.Float32)
        c = fx.make_rmem_tensor(4, fx.Float32)
        cdna3.V_MFMA_F32_16X16X8_XF32(a, a, c, out=c)
        cdna3.BUFFER_STORE_DWORDX4(c, r, tid * 16)

    _compile_kernel(monkeypatch, "gfx942", k_cdna3)

    @flyc.kernel(known_block_size=[64, 1, 1])
    def k_cdna4(src: fx.Tensor, dst: fx.Tensor):
        tid = fx.Int32(fx.thread_idx.x)
        rs = fx.get_iter(fx.rocdl.make_buffer_tensor(src))
        rd = fx.get_iter(fx.rocdl.make_buffer_tensor(dst))
        a = cdna4.BUFFER_LOAD_DWORDX4(rs, tid * 16, dtype=fx.Vector[fx.BFloat16, 8])
        acc = fx.Vector[fx.Float32, 4].from_elements([fx.Float32(0.0)] * 4)
        out = cdna4.V_MFMA_F32_16X16X32_BF16(a, a, acc)
        cdna4.BUFFER_STORE_DWORDX4(out, rd, tid * 16)

    @flyc.jit
    def launch_cdna4(src: fx.Tensor, dst: fx.Tensor):
        k_cdna4(src, dst).launch(grid=(1, 1, 1), block=(64, 1, 1))

    from flydsl.runtime.device import get_rocm_arch

    monkeypatch.delenv("FLYDSL_GPU_ARCH", raising=False)
    if torch.cuda.is_available() and get_rocm_arch().startswith("gfx950"):
        src = torch.ones(64 * 8, dtype=torch.bfloat16, device="cuda")
        dst = torch.zeros(64 * 4, dtype=torch.float32, device="cuda")
        exe = flyc.compile(launch_cdna4, src, dst)
        exe(src, dst)
        torch.cuda.synchronize()
        assert torch.allclose(dst, torch.full_like(dst, 32.0))
    else:
        monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
        flyc.compile(
            launch_cdna4,
            flyc.from_torch_tensor(torch.empty(64 * 8, dtype=torch.bfloat16)),
            flyc.from_torch_tensor(torch.empty(64 * 4, dtype=torch.float32)),
            compile_only=True,
        )
