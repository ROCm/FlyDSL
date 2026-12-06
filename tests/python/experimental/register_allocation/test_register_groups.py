# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Register groups (share, separate, ring) and caps of the register plan.

A group is traced as ``fly.register_tag`` (register memory) and
``fly.register_tag_value`` (SSA values) and lowered to ``rocdl.fly.reg.tag``,
which the ``fly-regplan`` LLVM patch provides; the tests that lower a group
skip on an LLVM without the patch.
"""

import re

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import rocdl
from flydsl.compiler.llvm_options import internal_llvm_options
from flydsl.experimental import register_allocation as reg
from tests.language.conftest import frontend_only_jit  # noqa: F401  (autouse: L1a cases skip backend compile)
from tests.language.lang_utils import launch_ir, source_ir

pytestmark = pytest.mark.l1a_compile_no_target_dialect

REGPLAN = {"amdgpu-fly-regplan": True, "amdgpu-fly-regplan-print": True}


def _llvm_has_option(name):
    from flydsl._mlir._mlir_libs import _mlirDialectsFly

    try:
        _mlirDialectsFly.set_llvm_option_bool(name, _mlirDialectsFly.set_llvm_option_bool(name, False))
    except RuntimeError:
        return False
    return True


def needs_regplan(test):
    """A test that lowers a group and reads what the allocator did with it."""
    for mark in (
        pytest.mark.skipif(
            not hasattr(rocdl, "fly_reg_tag") or not _llvm_has_option("amdgpu-fly-regplan"),
            reason="needs the fly-regplan LLVM patch (rocdl.fly.reg.tag, -amdgpu-fly-regplan)",
        ),
        pytest.mark.rocm_lower,
        pytest.mark.l1b_target_dialect,
    ):
        test = mark(test)
    return test


def _value_tags(text):
    return [int(tag) for tag in re.findall(r"fly\.register_tag_value\(%\S+\) \{tag = (\d+) : i32\}", text)]


def _memory_tags(text):
    return [int(tag) for tag in re.findall(r"fly\.register_tag\(%\S+\) \{tag = (\d+) : i32\}", text)]


def _reported_members(report):
    """``{(kind, group, member): {registers}}`` from the ``-amdgpu-fly-regplan-print`` output."""
    members = {}
    for kind, group, member, register in re.findall(
        r"fly-regplan: \S+: tag (share|separate|ring) group (\d+) member (\d+): (\S+)", report
    ):
        members.setdefault((kind, int(group), int(member)), set()).add(register)
    return members


def _compile(kernel, options=REGPLAN):
    torch = pytest.importorskip("torch")

    @flyc.jit
    def launch(X: fx.Tensor, Y: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        kernel(X, Y).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    x = torch.zeros(128, dtype=torch.int32)
    y = torch.zeros(128, dtype=torch.int32)
    with internal_llvm_options(options or {}):
        return flyc.compile(launch, flyc.from_dlpack(x), flyc.from_dlpack(y), compile_only=True)


def test_group_api_is_exported_with_the_package():
    for name in (
        "share",
        "separate",
        "ring",
        "cap",
        "kernel_caps",
        "register_plan",
        "RegisterPlan",
        "RegisterGroup",
        "RegisterCap",
    ):
        assert getattr(reg, name) is getattr(reg.register, name)
        assert not hasattr(fx.experimental, name)
        assert not hasattr(fx, name)


def test_tag_packs_kind_group_and_member():
    assert reg.register.pack_tag("share", 2, 1) == 0x10002001
    assert reg.register.pack_tag("separate", 1, 0) == 0x20001000
    assert reg.register.pack_tag("ring", 3, 4095) == 0x30003FFF
    for kind in ("share", "separate", "ring"):
        assert reg.register.unpack_tag(reg.register.pack_tag(kind, 65535, 7)) == (kind, 65535, 7)


def test_groups_tag_values_and_return_the_tagged_values():
    captured = {}

    def body():
        a = fx.Int32(fx.thread_idx.x)
        b = a + 1
        vec = fx.Vector.filled(4, 2.0, fx.Float32)
        sep = reg.separate([a, b])
        ring = reg.ring("kbuf", [vec, vec + vec])
        shared = reg.share([sep[0] * 3, sep[1] * 5], name="tmp")
        captured["types"] = [type(v) for v in (*sep, *ring, *shared)]
        captured["dtypes"] = [v.dtype for v in ring]
        captured["plan"] = reg.register_plan()

    text = source_ir(body)
    tags = _value_tags(text)
    assert tags == [0x20001000, 0x20001001, 0x30002000, 0x30002001, 0x10003000, 0x10003001]
    assert _memory_tags(text) == []
    assert captured["types"] == [fx.Int32, fx.Int32, fx.Vector, fx.Vector, fx.Int32, fx.Int32]
    assert captured["dtypes"] == [fx.Float32, fx.Float32]

    plan = captured["plan"]
    assert [(g.kind, g.number, g.name) for g in plan.groups] == [
        ("separate", 1, None),
        ("ring", 2, "kbuf"),
        ("share", 3, "tmp"),
    ]
    assert [tag for group in plan.groups for tag in group.tags] == tags
    assert plan.describe_tag(0x20001001) == "separate group 1 member 1"
    assert plan.describe_tag(0x30002000) == "ring 'kbuf' member 0"
    assert plan.describe_tag(0x10003001) == "share 'tmp' member 1"
    with pytest.raises(KeyError):
        plan.describe_tag(0x20007000)


def test_groups_tag_register_memory_and_return_it():
    captured = {}

    @flyc.kernel
    def kernel():
        stage0 = fx.make_rmem_tensor(4, fx.Float32)
        stage1 = fx.make_rmem_tensor(4, fx.Float32)
        ring = reg.ring("kbuf", [stage0, stage1])
        captured["same"] = ring[0] is stage0 and ring[1] is stage1
        # A group may mix register memory and values.
        vec = fx.Vector.filled(4, 2.0, fx.Float32)
        mixed = reg.separate([stage0, vec])
        captured["mixed"] = mixed[0] is stage0 and isinstance(mixed[1], fx.Vector)
        fx.memref_store_vec(mixed[1], stage0)
        fx.memref_store_vec(fx.memref_load_vec(stage0), stage1)

    text = launch_ir(kernel)
    assert captured == {"same": True, "mixed": True}
    assert _memory_tags(text) == [0x30001000, 0x30001001, 0x20002000]
    assert _value_tags(text) == [0x20002001]


def test_each_compilation_has_its_own_plan():
    plans = []

    def body():
        a = fx.Int32(fx.thread_idx.x)
        reg.separate([a, a + 1])
        plans.append(reg.register_plan())

    source_ir(body)
    source_ir(body)
    assert plans[0] is not plans[1]
    assert [len(plan.groups) for plan in plans] == [1, 1]
    assert plans[1].groups[0].number == 1


def test_plan_exists_only_while_a_kernel_is_compiled():
    with pytest.raises(RuntimeError, match="inside a kernel that is being compiled"):
        reg.register_plan()
    with pytest.raises(RuntimeError, match="inside a kernel that is being compiled"):
        reg.cap("mma", vgprs=128)


def test_group_needs_two_members_of_whole_registers():
    def one():
        reg.separate([fx.Int32(fx.thread_idx.x)])

    def narrow():
        a = fx.Int32(fx.thread_idx.x)
        reg.separate([fx.Int16(a), fx.Int16(a + 1)])

    def unnamed_ring():
        a = fx.Int32(fx.thread_idx.x)
        reg.ring("", [a, a + 1])

    @flyc.kernel
    def other_memory():
        reg.separate([fx.get_dyn_shared(fx.Float32), fx.make_rmem_tensor(4, fx.Float32)])

    with pytest.raises(ValueError, match="at least two members"):
        source_ir(one)
    with pytest.raises(ValueError, match="whole 32-bit registers, but a value has 16 bits"):
        source_ir(narrow)
    with pytest.raises(ValueError, match="name of a ring is a nonempty string"):
        source_ir(unnamed_ring)
    with pytest.raises(ValueError, match="register memory or SSA values, not other memory"):
        launch_ir(other_memory)


def test_cap_is_recorded_on_the_kernel():
    captured = {}

    @flyc.kernel
    def kernel():
        func = reg.register._enclosing_kernel()
        captured["before"] = reg.kernel_caps(func)
        # A cap is on a region of the kernel; one on a region it does not have is rejected.
        with fx.region("mma"):
            pass
        with fx.region("epi"):
            pass
        reg.cap("mma", vgprs=128)
        reg.cap("epi", vgprs=64, agprs=32)
        captured["after"] = reg.kernel_caps(func)
        captured["plan"] = list(reg.register_plan().caps)

    text = launch_ir(kernel)
    caps = [reg.RegisterCap("mma", 128, None), reg.RegisterCap("epi", 64, 32)]
    assert captured == {"before": [], "after": caps, "plan": caps}
    assert "fly.register_tag" not in text
    # The cap is an attribute of the kernel's gpu.func: it is in the traced module.
    assert (
        'fly.register_caps = "[{"agprs": null, "region": "mma", "vgprs": 128}, '
        '{"agprs": 32, "region": "epi", "vgprs": 64}]"'
    ) in text.replace("\\22", '"')


def test_cap_changes_the_traced_module():
    """The JIT cache key hashes the traced module, so this is what puts a cap in the key."""

    def trace(vgprs):
        @flyc.kernel
        def kernel():
            with fx.region("mma"):
                pass
            reg.cap("mma", vgprs=vgprs)

        return launch_ir(kernel)

    assert trace(128) == trace(128)
    assert trace(128) != trace(64)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({}, "bounds vgprs, agprs or both"),
        ({"vgprs": 0}, "vgprs is a positive number"),
        ({"agprs": -4}, "agprs is a positive number"),
        ({"vgprs": True}, "vgprs is a positive number"),
        ({"vgprs": 1.5}, "vgprs is a positive number"),
    ],
)
def test_invalid_cap(kwargs, match):
    @flyc.kernel
    def kernel():
        reg.cap("mma", **kwargs)

    with pytest.raises(ValueError, match=match):
        launch_ir(kernel)


def test_cap_names_a_region_of_a_kernel_once():
    @flyc.kernel
    def unnamed():
        reg.cap("", vgprs=8)

    @flyc.kernel
    def twice():
        reg.cap("mma", vgprs=128)
        reg.cap("mma", vgprs=64)

    def outside_a_kernel():
        reg.cap("mma", vgprs=128)

    with pytest.raises(ValueError, match="nonempty region name"):
        launch_ir(unnamed)
    with pytest.raises(ValueError, match="already has a cap"):
        launch_ir(twice)
    with pytest.raises(ValueError, match="inside a @flyc.kernel"):
        source_ir(outside_a_kernel)


@needs_regplan
def test_groups_of_values_reach_the_register_allocator(monkeypatch, tmp_path, capfd):
    """The tags of a compiled kernel are what LLVM reports as the members of the groups."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))

    @flyc.kernel
    def kernel(X: fx.Tensor, Y: fx.Tensor):
        i = fx.thread_idx.x
        a, b = reg.separate([X[i], Y[i]])
        X[i] = a * a
        Y[i] = b * b
        c, d = reg.ring("kbuf", [X[i + 64], Y[i + 64]])
        X[i + 64] = c * c
        Y[i + 64] = d * d

    compiled = _compile(kernel)
    assert all(len(blob) > 0 for blob in compiled.binaries().values())

    report = capfd.readouterr().err
    members = _reported_members(report)
    assert sorted(members) == [("ring", 2, 0), ("ring", 2, 1), ("separate", 1, 0), ("separate", 1, 1)]
    assert members[("separate", 1, 0)].isdisjoint(members[("separate", 1, 1)])
    assert members[("ring", 2, 0)].isdisjoint(members[("ring", 2, 1)])
    assert "separate-share" not in report


@needs_regplan
@pytest.mark.parametrize("with_ring", [True, False])
def test_ring_of_register_memory_reaches_the_register_allocator(with_ring, monkeypatch, tmp_path, capfd):
    """Two buffers that are never live together share a register unless they are a ring."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))

    @flyc.kernel
    def kernel(X: fx.Tensor, Y: fx.Tensor):
        i = fx.thread_idx.x
        stage0 = fx.make_rmem_tensor(1, fx.Int32)
        stage1 = fx.make_rmem_tensor(1, fx.Int32)
        if fx.const_expr(with_ring):
            reg.ring("kbuf", [stage0, stage1])
        fx.memref_store_vec(fx.Vector.from_elements([X[i]], fx.Int32), stage0)
        a = fx.memref_load_vec(stage0)[0]
        X[i] = a * a
        fx.memref_store_vec(fx.Vector.from_elements([Y[i]], fx.Int32), stage1)
        b = fx.memref_load_vec(stage1)[0]
        Y[i] = b * b

    compiled = _compile(kernel)
    assert all(len(blob) > 0 for blob in compiled.binaries().values())

    report = capfd.readouterr().err
    members = _reported_members(report)
    if with_ring:
        assert sorted(members) == [("ring", 1, 0), ("ring", 1, 1)]
        assert members[("ring", 1, 0)].isdisjoint(members[("ring", 1, 1)])
        assert "separate-share" not in report
    else:
        # The control: no group, nothing for the allocator, and LLVM says so.
        assert members == {}
        assert re.search(r"fly-regplan: \S+: .* 0 tags", report)


@needs_regplan
def test_slice_below_a_register_is_left_untagged(monkeypatch, tmp_path, capfd):
    """A group steers whole registers: a 16-bit buffer compiles and is not a member for the allocator."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))

    @flyc.kernel
    def kernel(X: fx.Tensor, Y: fx.Tensor):
        i = fx.thread_idx.x
        narrow = fx.make_rmem_tensor(1, fx.Int16)
        wide = fx.make_rmem_tensor(1, fx.Int32)
        reg.ring("kbuf", [narrow, wide])
        fx.memref_store_vec(fx.Vector.from_elements([fx.Int16(X[i])], fx.Int16), narrow)
        fx.memref_store_vec(fx.Vector.from_elements([Y[i]], fx.Int32), wide)
        X[i] = fx.Int32(fx.memref_load_vec(narrow)[0]) + fx.memref_load_vec(wide)[0]

    compiled = _compile(kernel)
    assert all(len(blob) > 0 for blob in compiled.binaries().values())
    assert sorted(_reported_members(capfd.readouterr().err)) == [("ring", 1, 1)]


@needs_regplan
def test_cap_is_part_of_the_cache_key(monkeypatch, tmp_path):
    """A kernel that differs only in its cap is compiled again; the same cap is a cache hit."""
    from flydsl.compiler import jit_function

    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    compiles = []
    original = jit_function.MlirCompiler.compile.__func__

    def counting(cls, *args, **kwargs):
        compiles.append(1)
        return original(cls, *args, **kwargs)

    monkeypatch.setattr(jit_function.MlirCompiler, "compile", classmethod(counting))

    def build(vgprs):
        @flyc.kernel
        def kernel(X: fx.Tensor, Y: fx.Tensor):
            i = fx.thread_idx.x
            with fx.region("mma"):
                X[i] = Y[i] * 3
            reg.cap("mma", vgprs=vgprs)

        return kernel

    _compile(build(128), options=None)
    assert len(compiles) == 1
    # The control: an identical kernel, traced afresh, is served from the disk cache.
    _compile(build(128), options=None)
    assert len(compiles) == 1
    _compile(build(64), options=None)
    assert len(compiles) == 2
