# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""The kernel entry of code that reads its arguments and LDS by offset, like a kernel lifted from assembly.

``fx.rocdl.kernarg_segment_ptr()`` is the argument segment; the ``keep_hidden_args`` compile hint keeps the
hidden arguments in it when no IR reads them; ``static_lds_size`` declares the static LDS. The names are
provisional. Neither hint may change an instruction: only the segment, the LDS size and the metadata.
"""

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler.kernel_function import CompilationContext

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]

_needs_device = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm not available")


def _section(elf: bytes, wanted: bytes) -> bytes:
    """The contents of the section named *wanted* of an ELF64 file."""
    assert elf[:4] == b"\x7fELF"
    shoff = int.from_bytes(elf[0x28:0x30], "little")
    entsize, count, names = (int.from_bytes(elf[o : o + 2], "little") for o in (0x3A, 0x3C, 0x3E))

    def header(i):
        h = elf[shoff + i * entsize : shoff + (i + 1) * entsize]
        return tuple(int.from_bytes(h[a:b], "little") for a, b in ((0, 4), (0x18, 0x20), (0x20, 0x28)))

    _, strtab, _ = header(names)
    for i in range(count):
        name, offset, size = header(i)
        if elf[strtab + name : strtab + name + len(wanted) + 1] == wanted + b"\0":
            return elf[offset : offset + size]
    raise AssertionError(f"no section {wanted!r}")


def _metadata_int(elf: bytes, key: str) -> int:
    """An integer of the kernel's metadata note (msgpack: a short string key, then the value)."""
    note = _section(elf, b".note")
    name = key.encode()
    at = note.index(bytes([0xA0 | len(name)]) + name) + 1 + len(name)
    tag = note[at]
    if tag < 0x80:
        return tag
    width = {0xCC: 1, 0xCD: 2, 0xCE: 4}[tag]
    return int.from_bytes(note[at + 1 : at + 1 + width], "big")


def _code_object(hints=None, allocate_lds=False):
    @flyc.kernel
    def copy_kernel(A: fx.Pointer, C: fx.Pointer):
        if fx.const_expr(allocate_lds):
            fx.SharedAllocator().allocate(256)
        tid = fx.thread_idx.x
        C[tid] = A[tid]

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        copy_kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(64, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    compiled = (flyc.compile[hints] if hints else flyc.compile)(launch, ptr, ptr, compile_only=True)
    (elf,) = compiled.binaries().values()
    return elf


@pytest.fixture(autouse=True)
def _gfx942_fresh_cache(monkeypatch, tmp_path):
    if not torch.cuda.is_available():
        monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))


def test_keep_hidden_args_puts_them_in_the_segment_and_changes_no_instruction():
    plain = _code_object()
    kept = _code_object({"keep_hidden_args": True})
    # two pointers, and no hidden argument: nothing reads one
    assert _metadata_int(plain, ".kernarg_segment_size") == 16
    assert b"hidden_block_count_x" not in plain
    # the code object version 5 block of hidden arguments behind them
    assert _metadata_int(kept, ".kernarg_segment_size") == 16 + 256
    assert b"hidden_block_count_x" in kept
    assert _section(kept, b".text") == _section(plain, b".text")


def test_static_lds_size_is_the_group_segment_size_and_changes_no_instruction():
    plain = _code_object()
    declared = _code_object({"static_lds_size": 16384})
    assert _metadata_int(plain, ".group_segment_fixed_size") == 0
    assert _metadata_int(declared, ".group_segment_fixed_size") == 16384
    assert _section(declared, b".text") == _section(plain, b".text")


def test_static_lds_size_is_refused_for_a_kernel_that_allocates_lds():
    with pytest.raises(ValueError, match="allocates LDS itself"):
        _code_object({"static_lds_size": 16384}, allocate_lds=True)
    with pytest.raises(ValueError, match="number of bytes"):
        _code_object({"static_lds_size": "16k"})


@flyc.kernel
def _entry_kernel(C: fx.Pointer, n: fx.Int32):
    kp = fx.rocdl.kernarg_segment_ptr()
    i32 = ir.IntegerType.get_signless(32)

    def load(offset):
        address = llvm.inttoptr(llvm.PointerType.get(4), (kp + offset).ir_value())
        return fx.Int32(llvm.load(i32, address))

    # C at 0, n at 8; the hidden arguments start at 16 with hidden_block_count_x
    tid = fx.thread_idx.x
    C[tid * 2] = load(8)
    C[tid * 2 + 1] = load(16)


@flyc.jit
def _entry_launch(C: fx.Pointer, n: fx.Int32, stream: fx.Stream = fx.Stream(None)):
    _entry_kernel(C, n).launch(grid=(3, 1, 1), block=(64, 1, 1), stream=stream)


@_needs_device
def test_kernarg_segment_ptr_reads_an_argument_and_a_kept_hidden_one():
    out = torch.zeros(128, dtype=torch.int32, device="cuda")
    with CompilationContext.compile_hints({"keep_hidden_args": True}):
        _entry_launch(flyc.from_c_void_p(fx.Int32, out.data_ptr()), 77)
    torch.cuda.synchronize()
    assert out.view(64, 2).tolist() == [[77, 3]] * 64
