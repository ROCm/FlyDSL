# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Register ranges and placement of buffer resources.

``register_class[a:b]`` is a ``RegisterRange`` that exposes its class and its
registers. ``register_value`` places a buffer resource: the pointer, or a tensor
on one, is traced as ``fly.register_value`` on the buffer-descriptor pointer and
lowered to a hint on the four words of the resource.
"""

import re

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.backends.rocm import HAS_INPROCESS_LLD
from flydsl.experimental import register_allocation as reg
from tests.language.conftest import frontend_only_jit  # noqa: F401  (autouse: L1a cases skip backend compile)
from tests.language.lang_utils import source_ir

pytestmark = pytest.mark.l1a_compile_no_target_dialect

keeps_text = pytest.mark.skipif(not HAS_INPROCESS_LLD, reason="this build does not assemble code objects in process")

_PLACED_POINTER = re.compile(
    r"fly\.register_value\(%\S+\) \{[^}]*startIdx = (\d+) : i32\} : \(!fly\.ptr<f32, #fly_rocdl\.buffer_desc>\)"
)


def lowers(test):
    """A test that lowers its kernel to a gfx942 code object."""
    for mark in (pytest.mark.rocm_lower, pytest.mark.l1b_target_dialect):
        test = mark(test)
    return test


def _compile(kernel, dtype="float32"):
    """Compile ``kernel(X, Y)`` on two 4x4 tensors; returns the launch wrapper and the result."""
    torch = pytest.importorskip("torch")

    @flyc.jit
    def launch(X: fx.Tensor, Y: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        kernel(X, Y).launch(grid=(1, 1, 1), block=(4, 1, 1), stream=stream)

    x = torch.zeros(4, 4, dtype=getattr(torch, dtype))
    y = torch.zeros(4, 4, dtype=getattr(torch, dtype))
    return launch, flyc.compile(launch, flyc.from_dlpack(x), flyc.from_dlpack(y), compile_only=True)


def _trace(kernel):
    launch, _ = _compile(kernel)
    return launch._last_compiled[1].source_ir


def _copy_rows(src, dst):
    """Each thread copies its row, one 128-bit atom, from ``src`` to ``dst``."""
    tid = fx.thread_idx.x
    copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Float32)
    frag = fx.make_fragment_like(fx.slice(src, (0, None)))
    fx.copy(copy_atom, fx.slice(src, (tid, None)), frag)
    fx.copy(copy_atom, frag, fx.slice(dst, (tid, None)))


def test_register_range_exposes_its_class_and_registers():
    """What ``register_class[a:b]`` returns is read by code that takes a range."""
    wide = reg.rocdl.VGPR32[64:68]
    assert isinstance(wide, reg.RegisterRange)
    assert (wide.register_class, wide.start, wide.count, wide.stop) == (reg.rocdl.VGPR32, 64, 4, 68)
    one = reg.rocdl.SGPR32[40]
    assert (one.register_class, one.start, one.count, one.stop) == (reg.rocdl.SGPR32, 40, 1, 41)
    assert wide == reg.RegisterRange(reg.rocdl.VGPR32, 64, 4) and wide != one
    with pytest.raises(AttributeError):
        wide.start = 0
    with pytest.raises(ValueError, match="a start and a stop, and no step"):
        reg.rocdl.VGPR32[64:]

    captured = {}

    def body():
        value = fx.Vector.filled(4, 2.0, fx.Float32)
        captured["placed"] = type(wide(value))
        with pytest.raises(ValueError, match=r"SGPR_32\[40:41\] holds 32 bits, but the value has 128"):
            one(value)

    text = source_ir(body)
    assert captured == {"placed": fx.Vector}
    assert re.search(r'fly\.register_value\(%\S+\) \{[^}]*"VGPR_32", 32>, startIdx = 64 : i32\}', text)


def test_buffer_resource_is_placed_as_a_tensor_or_as_a_pointer():
    captured = {}

    @flyc.kernel
    def kernel(X: fx.Tensor, Y: fx.Tensor):
        gx = fx.rocdl.make_buffer_tensor(X)
        gy = fx.rocdl.make_buffer_tensor(Y)
        px = reg.rocdl.SGPR32[36:40](gx)
        py = reg.register_value(fx.get_iter(gy), reg.rocdl.SGPR32, start_idx=40)
        captured["tensor"] = isinstance(px, fx.Tensor) and px.type == gx.type
        captured["pointer"] = isinstance(py, fx.Pointer) and py.type == fx.get_iter(gy).type
        _copy_rows(px, fx.make_view(py, fx.get_layout(gy)))

    text = _trace(kernel)
    assert captured == {"tensor": True, "pointer": True}
    # The pointer is what is placed; a tensor is viewed again on the placed pointer.
    assert [int(start) for start in _PLACED_POINTER.findall(text)] == [36, 40]


def test_register_value_takes_no_memory_pointer():
    @flyc.kernel
    def global_tensor(X: fx.Tensor, Y: fx.Tensor):
        reg.rocdl.SGPR32[36:40](X)

    @flyc.kernel
    def register_memory(X: fx.Tensor, Y: fx.Tensor):
        reg.register_value(fx.make_rmem_tensor(4, fx.Float32), reg.rocdl.VGPR32, start_idx=8)

    for kernel in (global_tensor, register_memory):
        with pytest.raises(ValueError, match="an SSA value or a buffer resource; place register memory"):
            _trace(kernel)


def test_register_range_holds_the_four_words_of_a_resource():
    @flyc.kernel
    def kernel(X: fx.Tensor, Y: fx.Tensor):
        reg.rocdl.SGPR32[36](fx.rocdl.make_buffer_tensor(X))

    with pytest.raises(ValueError, match=r"SGPR_32\[36:37\] holds 32 bits, but the value has 128"):
        _trace(kernel)


@lowers
@pytest.mark.parametrize("register_class, start", [(reg.rocdl.SGPR32, 37), (reg.rocdl.VGPR32, 36)])
def test_resource_takes_an_aligned_sgpr_quad(register_class, start, monkeypatch, tmp_path):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))

    @flyc.kernel
    def kernel(X: fx.Tensor, Y: fx.Tensor):
        gx = register_class[start : start + 4](fx.rocdl.make_buffer_tensor(X))
        _copy_rows(gx, fx.rocdl.make_buffer_tensor(Y))

    with pytest.raises(Exception, match="a buffer resource takes four SGPRs that start at a multiple of 4"):
        _compile(kernel)


@lowers
@keeps_text
def test_placed_resources_are_the_registers_of_the_accesses(monkeypatch, tmp_path):
    """Both resources are where they are placed: the load reads through one, the store writes through the other."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))

    @flyc.kernel
    def kernel(X: fx.Tensor, Y: fx.Tensor):
        gx = reg.rocdl.SGPR32[36:40](fx.rocdl.make_buffer_tensor(X))
        gy = reg.rocdl.SGPR32[40:44](fx.rocdl.make_buffer_tensor(Y))
        _copy_rows(gx, gy)

    _, compiled = _compile(kernel)
    (text,) = compiled.assembly().values()
    assert re.search(r"^\s*buffer_load_dwordx4 v\[\d+:\d+\], \S+ s\[36:39\],", text, re.M)
    assert re.search(r"^\s*buffer_store_dwordx4 v\[\d+:\d+\], \S+ s\[40:43\],", text, re.M)


@lowers
@keeps_text
def test_value_used_after_its_placement_is_still_read(monkeypatch, tmp_path):
    """Only the returned value is placed; the value it was made from may still be used."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))

    @flyc.kernel
    def kernel(X: fx.Tensor, Y: fx.Tensor):
        tid = fx.thread_idx.x
        row = tid ^ 1
        placed = reg.rocdl.VGPR32[75](row)
        # The load reads the placed value; row is needed again after the load.
        Y[tid, 0] = X[placed, 0] + row

    _, compiled = _compile(kernel, dtype="int32")
    (text,) = compiled.assembly().values()
    assert re.search(r"\bv75\b", text)
