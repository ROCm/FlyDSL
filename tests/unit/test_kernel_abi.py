# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""What a kernel descriptor sets up, written in FlyDSL, as a kernel reversed from assembly needs it.

The floating-point mode hints (``float_denorm_mode_32``, ``float_denorm_mode_16_64``, ``ieee_mode``,
``dx10_clamp``), the user SGPR getters (``fx.rocdl.dispatch_ptr``, ``queue_ptr``, ``dispatch_id``), the packed
work-item ids, the work-group ids y and z, a declared private segment (``fx.rocdl.private_segment``), constant
data in the code object (``fx.rocdl.global_constant``) and the rewrite of VGPR indexing (``s_set_gpr_idx_on``)
as a dynamic vector index. All names are provisional. Checked in the kernel descriptor (parsed from the ELF)
and on the device (gfx942).
"""

import struct

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm, vector
from flydsl.compiler.kernel_function import CompilationContext

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]

_needs_device = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm not available")
R = fx.rocdl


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


def _text(elf: bytes) -> bytes:
    offset, size, _ = _sections(elf)[".text"]
    return elf[offset : offset + size]


def _load32(address):
    """The 32-bit word at the constant-memory address ``address`` (an ``fx.Int64``)."""
    pointer = llvm.inttoptr(llvm.PointerType.get(4), address.ir_value())
    return fx.Int32(llvm.load(ir.IntegerType.get_signless(32), pointer))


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
    private, kernarg = struct.unpack_from("<II", kd, 4)
    rsrc1, rsrc2, props = struct.unpack_from("<IIH", kd, 48)
    return {
        "private_segment_fixed_size": private,
        "kernarg_size": kernarg,
        "float_denorm_mode_32": (rsrc1 >> 16) & 3,
        "float_denorm_mode_16_64": (rsrc1 >> 18) & 3,
        "dx10_clamp": (rsrc1 >> 21) & 1,
        "ieee_mode": (rsrc1 >> 23) & 1,
        "enable_private_segment": rsrc2 & 1,
        "user_sgpr_count": (rsrc2 >> 1) & 0x1F,
        "workgroup_id": tuple((rsrc2 >> b) & 1 for b in (7, 8, 9)),
        "vgpr_workitem_id": (rsrc2 >> 11) & 3,
        "dispatch_ptr": (props >> 1) & 1,
        "queue_ptr": (props >> 2) & 1,
        "kernarg_segment_ptr": (props >> 3) & 1,
        "dispatch_id": (props >> 4) & 1,
    }


def _launcher(kernel, grid=(1, 1, 1), block=(64, 1, 1)):
    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=grid, block=block, stream=stream)

    return launch


def _compile(kernel, hints=None, **launch):
    buf = torch.zeros(64, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    with CompilationContext.compile_hints(hints or {}):
        (elf,) = flyc.compile(_launcher(kernel, **launch), ptr, ptr, compile_only=True).binaries().values()
    return elf


def _run(kernel, a_values=(0,), n_out=64, hints=None, **launch):
    a = torch.tensor(list(a_values), dtype=torch.int32, device="cuda")
    out = torch.full((n_out,), -1, dtype=torch.int32, device="cuda")
    with CompilationContext.compile_hints(hints or {}):
        _launcher(kernel, **launch)(
            flyc.from_c_void_p(fx.Int32, a.data_ptr()), flyc.from_c_void_p(fx.Int32, out.data_ptr())
        )
    torch.cuda.synchronize()
    return out.tolist()


# ---------------------------------------------------------------------------------------------------------
# Floating-point mode


def _f32(x):
    return struct.unpack("<i", struct.pack("<f", x))[0]


@flyc.kernel
def _fp_kernel(A: fx.Pointer, C: fx.Pointer):
    tid = fx.thread_idx.x
    denormal = fx.Int32(A[0]).bitcast(fx.Float32)
    one = fx.Int32(A[1]).bitcast(fx.Float32)
    snan = fx.Int32(A[2]).bitcast(fx.Float32)
    qnan = fx.Int32(A[3]).bitcast(fx.Float32)
    if tid == 0:
        C[0] = (denormal * one).bitcast(fx.Int32)  # v_mul_f32: FP_DENORM
        C[1] = R.mir("V_MAX_F32_e64", snan, one, type=fx.Float32).bitcast(fx.Int32)  # IEEE
        C[2] = R.mir("V_ADD_F32_e64", 0, qnan, 0, one, 1, 0, type=fx.Float32).bitcast(fx.Int32)  # clamp: DX10_CLAMP


_ASM_FP_MODE = {"float_denorm_mode_32": 0, "ieee_mode": False, "dx10_clamp": False}
_FP_INPUTS = (1, _f32(1.0), 0x7F800001, 0x7FC00000)  # smallest denormal, 1.0, a signalling NaN, a quiet NaN


def test_fp_mode_hints_set_the_descriptor_and_change_no_instruction():
    plain, asm = _compile(_fp_kernel), _compile(_fp_kernel, _ASM_FP_MODE)
    fields = ("float_denorm_mode_32", "float_denorm_mode_16_64", "ieee_mode", "dx10_clamp")
    assert [_descriptor(plain)[f] for f in fields] == [3, 3, 1, 1]
    assert [_descriptor(asm)[f] for f in fields] == [0, 3, 0, 0]
    assert _descriptor(_compile(_fp_kernel, {"float_denorm_mode_16_64": 1}))["float_denorm_mode_16_64"] == 1
    assert _text(asm) == _text(plain)


@pytest.mark.parametrize(
    "hints, message",
    [
        ({"float_denorm_mode_32": 4}, "float_denorm_mode_32 is the descriptor's denorm mode"),
        ({"float_denorm_mode_16_64": True}, "float_denorm_mode_16_64 is the descriptor's denorm mode"),
        ({"ieee_mode": 0}, "ieee_mode must be True or False"),
    ],
)
def test_fp_mode_hints_are_checked(hints, message):
    with pytest.raises(ValueError, match=message):
        _compile(_fp_kernel, hints)


@_needs_device
def test_fp_mode_hints_change_what_the_instructions_compute():
    plain = _run(_fp_kernel, _FP_INPUTS, 3)
    asm = _run(_fp_kernel, _FP_INPUTS, 3, hints=_ASM_FP_MODE)
    # default: the denormal kept, max(sNaN, 1) a quiet NaN, clamp(NaN) 0
    assert [v & 0xFFFFFFFF for v in plain] == [1, 0x7FC00001, 0]
    # the assembly's mode: the denormal flushed, max returns the number, clamp keeps the NaN
    assert [v & 0xFFFFFFFF for v in asm] == [0, _f32(1.0), 0x7FC00000]


# ---------------------------------------------------------------------------------------------------------
# User SGPRs and work-item / work-group ids


@flyc.kernel
def _user_sgpr_kernel(A: fx.Pointer, C: fx.Pointer):
    tid = fx.thread_idx.x
    packet = R.dispatch_ptr()
    queue = R.queue_ptr()
    did = R.dispatch_id()
    C[tid * 4] = _load32(packet + 4) & 0xFFFF  # workgroup_size_x
    C[tid * 4 + 1] = _load32(packet + 12)  # grid_size_x
    C[tid * 4 + 2] = _load32(queue + 24)  # hsa_queue_t.size
    C[tid * 4 + 3] = fx.Int32(did)


@flyc.kernel
def _unused_user_sgpr_kernel(A: fx.Pointer, C: fx.Pointer):
    R.dispatch_ptr()  # the value is not used: the SGPR pair is still enabled
    C[fx.thread_idx.x] = fx.Int32(1)


@flyc.kernel
def _plain_kernel(A: fx.Pointer, C: fx.Pointer):
    C[fx.thread_idx.x] = fx.Int32(1)


def test_user_sgpr_getters_enable_their_sgprs():
    d = _descriptor(_compile(_user_sgpr_kernel))
    assert (d["dispatch_ptr"], d["queue_ptr"], d["kernarg_segment_ptr"], d["dispatch_id"]) == (1, 1, 1, 1)
    assert d["user_sgpr_count"] == 8
    unused = _descriptor(_compile(_unused_user_sgpr_kernel))
    assert (unused["dispatch_ptr"], unused["queue_ptr"], unused["user_sgpr_count"]) == (1, 0, 4)
    plain = _descriptor(_compile(_plain_kernel))  # control
    assert (plain["dispatch_ptr"], plain["user_sgpr_count"]) == (0, 2)


@_needs_device
def test_user_sgpr_getters_read_the_dispatch():
    first = _run(_user_sgpr_kernel, n_out=256, grid=(2, 1, 1))
    second = _run(_user_sgpr_kernel, n_out=256, grid=(2, 1, 1))
    lane0 = first[:4]
    assert lane0[:2] == [64, 128]  # 64 work-items per group, 2 groups
    assert lane0[2] > 0 and lane0[2] & (lane0[2] - 1) == 0  # the queue size is a power of two
    assert first == lane0 * 64
    assert second[3] > lane0[3]  # the next dispatch has a larger id


@flyc.kernel
def _ids_kernel(A: fx.Pointer, C: fx.Pointer):
    x, y, z = (fx.Int32(v) for v in (fx.thread_idx.x, fx.thread_idx.y, fx.thread_idx.z))
    linear = x + y * 8 + z * 32
    C[linear * 2] = R.workitem_id_packed()
    C[linear * 2 + 1] = fx.Int32(fx.block_idx.y) * 16 + fx.Int32(fx.block_idx.z)


def test_packed_workitem_id_and_group_ids_enable_their_registers():
    d = _descriptor(_compile(_ids_kernel, block=(8, 4, 2), grid=(1, 3, 2)))
    assert d["vgpr_workitem_id"] == 2 and d["workgroup_id"] == (1, 1, 1)
    assert _descriptor(_compile(_plain_kernel))["vgpr_workitem_id"] == 0  # control


@_needs_device
def test_packed_workitem_id_is_v0_as_the_hardware_packs_it():
    out = _run(_ids_kernel, n_out=128, block=(8, 4, 2), grid=(1, 1, 2))
    assert out[0::2] == [x | (y << 10) | (z << 20) for z in range(2) for y in range(4) for x in range(8)]
    assert set(out[1::2]) <= {0, 1}  # block (0, 0, z), z = 0 or 1, whichever wrote last


# ---------------------------------------------------------------------------------------------------------
# Private segment


@flyc.kernel
def _scratch_kernel(A: fx.Pointer, C: fx.Pointer):
    tid = fx.Int32(fx.thread_idx.x)
    seg = R.private_segment(256)
    seg.store(tid * 3, 16)  # scratch_store_dword off, v, off offset:16
    seg.store(tid + 7, tid % 4 * 4 + 32)  # a per-lane address: scratch_store_dword v_addr, v, off
    C[tid * 2] = seg.load(16, fx.Int32)
    C[tid * 2 + 1] = seg.load(tid % 4 * 4 + 32, fx.Int32)


@flyc.kernel
def _declared_scratch_kernel(A: fx.Pointer, C: fx.Pointer):
    R.private_segment(256)  # declared, not accessed
    C[fx.thread_idx.x] = fx.Int32(1)


def test_private_segment_declares_the_scratch_size():
    for kernel in (_scratch_kernel, _declared_scratch_kernel):
        d = _descriptor(_compile(kernel))
        assert d["enable_private_segment"] == 1 and d["private_segment_fixed_size"] >= 256
    plain = _descriptor(_compile(_plain_kernel))  # control
    assert (plain["enable_private_segment"], plain["private_segment_fixed_size"]) == (0, 0)
    with pytest.raises(ValueError, match="outside the 256 declared bytes"):

        @flyc.kernel
        def outside(A: fx.Pointer, C: fx.Pointer):
            R.private_segment(256).load(256, fx.Int32)

        _compile(outside)


@_needs_device
def test_private_segment_is_per_lane_memory():
    out = _run(_scratch_kernel, n_out=128)
    assert out == [v for t in range(64) for v in (t * 3, t + 7)]


# ---------------------------------------------------------------------------------------------------------
# Constant data in the code object

_BLOB = bytes(range(256))


def _blob_kernel(data):
    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.Int32(fx.thread_idx.x)
        base = R.global_constant(data)
        again = R.global_constant(data)  # the same bytes: the same global
        C[tid] = _load32(base + fx.Int64(tid * 4))
        C[tid + 64] = fx.Int32(again - base)

    return kernel


@_needs_device
def test_global_constant_is_data_in_the_code_object():
    out = _run(_blob_kernel(_BLOB), n_out=128)
    assert out[:64] == list(struct.unpack("<64i", _BLOB))
    assert out[64:] == [0] * 64
    other = bytes(255 - b for b in _BLOB)  # control: other bytes read back as themselves
    assert _run(_blob_kernel(other), n_out=64) == list(struct.unpack("<64i", other))


def test_global_constant_needs_bytes():
    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        R.global_constant("text")

    with pytest.raises(ValueError, match="data must be non-empty bytes"):
        _compile(kernel)


# ---------------------------------------------------------------------------------------------------------
# VGPR indexing: s_set_gpr_idx_on s, gpr_idx(SRC0) / gpr_idx(DST) is a dynamic index with a uniform index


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
