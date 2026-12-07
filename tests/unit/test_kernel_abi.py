# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""What a kernel descriptor sets up, written in FlyDSL.

The work-item ids and the work-group ids y and z, and VGPR indexing (``s_set_gpr_idx_on``) written as a
dynamic vector index. Checked in the kernel descriptor (parsed from the ELF) and on the device (gfx942).
"""

import struct

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import vector

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]

_needs_device = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm not available")


@pytest.fixture(autouse=True)
def _gfx942_fresh_cache(monkeypatch, tmp_path):
    if not torch.cuda.is_available():
        monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))


def _sections(elf: bytes) -> dict:
    """``{name: (file offset, size, address)}`` of an ELF64 file."""
    shoff = int.from_bytes(elf[0x28:0x30], "little")
    entsize, count, names = (int.from_bytes(elf[o : o + 2], "little") for o in (0x3A, 0x3C, 0x3E))
    headers = []
    for i in range(count):
        h = elf[shoff + i * entsize : shoff + (i + 1) * entsize]
        headers.append(struct.unpack_from("<IIQQQQ", h))  # name, type, flags, addr, offset, size
    strtab = headers[names][4]
    result = {}
    for name, _type, _flags, addr, offset, size in headers:
        end = elf.index(b"\0", strtab + name)
        result[elf[strtab + name : end].decode()] = (offset, size, addr)
    return result


def _descriptor(elf: bytes) -> dict:
    """The fields of the kernel descriptor (the ``.kd`` symbol) this test reads."""
    sections = _sections(elf)
    sym_off, sym_size, _ = sections[".symtab"]
    str_off = sections[".strtab"][0]
    headers = list(sections.values())
    for at in range(sym_off, sym_off + sym_size, 24):
        name, _info, _other, shndx, value, _size = struct.unpack_from("<IBBHQQ", elf, at)
        end = elf.index(b"\0", str_off + name)
        if elf[str_off + name : end].endswith(b".kd"):
            offset, _, addr = headers[shndx]
            kd = elf[offset + value - addr : offset + value - addr + 64]
            break
    else:
        raise AssertionError("no .kd symbol")
    (rsrc2,) = struct.unpack_from("<I", kd, 52)
    return {
        "workgroup_id": tuple((rsrc2 >> b) & 1 for b in (7, 8, 9)),
        "vgpr_workitem_id": (rsrc2 >> 11) & 3,
    }


def _launcher(kernel, grid=(1, 1, 1), block=(64, 1, 1)):
    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=grid, block=block, stream=stream)

    return launch


def _compile(kernel, **launch):
    buf = torch.zeros(64, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    (elf,) = flyc.compile(_launcher(kernel, **launch), ptr, ptr, compile_only=True).binaries().values()
    return elf


def _run(kernel, a_values=(0,), n_out=64, **launch):
    a = torch.tensor(list(a_values), dtype=torch.int32, device="cuda")
    out = torch.full((n_out,), -1, dtype=torch.int32, device="cuda")
    _launcher(kernel, **launch)(
        flyc.from_c_void_p(fx.Int32, a.data_ptr()), flyc.from_c_void_p(fx.Int32, out.data_ptr())
    )
    torch.cuda.synchronize()
    return out.tolist()


# ---------------------------------------------------------------------------------------------------------
# Work-item and work-group ids


@flyc.kernel
def _plain_kernel(A: fx.Pointer, C: fx.Pointer):
    C[fx.thread_idx.x] = fx.Int32(1)


@flyc.kernel
def _ids_kernel(A: fx.Pointer, C: fx.Pointer):
    x, y, z = (fx.Int32(v) for v in (fx.thread_idx.x, fx.thread_idx.y, fx.thread_idx.z))
    linear = x + y * 8 + z * 32
    C[linear] = fx.Int32(fx.block_idx.y) * 16 + fx.Int32(fx.block_idx.z)


def test_workitem_ids_and_group_ids_enable_their_registers():
    d = _descriptor(_compile(_ids_kernel, block=(8, 4, 2), grid=(1, 3, 2)))
    assert d["vgpr_workitem_id"] == 2 and d["workgroup_id"] == (1, 1, 1)
    assert _descriptor(_compile(_plain_kernel))["vgpr_workitem_id"] == 0  # control


@flyc.kernel
def _vgpr_index_kernel(A: fx.Pointer, C: fx.Pointer):
    tid = fx.Int32(fx.thread_idx.x)
    n = fx.Int32(A[0])  # uniform
    v = fx.Vector.from_elements([tid * 16 + j for j in range(16)], fx.Int32)
    C[tid * 2] = v[n]  # s_set_gpr_idx_on n, gpr_idx(SRC0); v_mov_b32 v_dst, v_base
    w = vector.insert(fx.Int32(-7).ir_value(), v, [fx.Index(n + 1).ir_value()], [ir.ShapedType.get_dynamic_size()])
    C[tid * 2 + 1] = fx.Vector(w)[5]  # s_set_gpr_idx_on n + 1, gpr_idx(DST); v_mov_b32 v_base, -7


@_needs_device
def test_vgpr_indexing_is_a_dynamic_vector_index():
    out = _run(_vgpr_index_kernel, (4,), n_out=128)
    assert out == [v for t in range(64) for v in (t * 16 + 4, -7)]
    control = _run(_vgpr_index_kernel, (2,), n_out=128)  # another index, other elements
    assert control == [v for t in range(64) for v in (t * 16 + 2, t * 16 + 5)]
