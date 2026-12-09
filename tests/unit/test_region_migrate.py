# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""What a migration to regions meets first: the switch back to the compiler's build, and shared helpers with hints.

``FLYDSL_REGION_MODE`` / the ``region_mode`` hint decide a region's mode in
this order: its name, ``"*=auto"``, the mode written on it, the kernel default
(``"*=manual"``). ``drop_hints_in_manual()`` lets a helper shared with auto
code be called in manual code without a copy. Traced and lowered only.
"""

import importlib
import re

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import rocdl as mlir_rocdl
from flydsl.compiler import jit_function
from flydsl.runtime.device import get_rocm_arch

region_mod = importlib.import_module("flydsl.expr.region")

pytestmark = [
    pytest.mark.l1b_target_dialect,
    pytest.mark.rocm_lower,
    pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_region_begin"), reason="LLVM without the region markers"),
]

_VARIABLE, _HINT = "FLYDSL_REGION_MODE", "the region_mode hint"
#: What a test compiles for when its subject is not specific to one architecture: wave64 CDNA and wave32 gfx1250.
_ARCHS = ["gfx942", "gfx1250"]


@pytest.fixture
def arch():
    """The architecture a test compiles for; a test of each of ``_ARCHS`` parametrizes it."""
    return "gfx942"


@pytest.fixture(autouse=True)
def _arch(monkeypatch, arch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)


def _wait():
    """An instruction to fill a region with: a wait for the loads, which gfx1250 spells without ``s_waitcnt``."""
    if str(get_rocm_arch()).startswith("gfx1250"):
        fx.rocdl.s_wait_loadcnt(0)
    else:
        fx.rocdl.s_waitcnt(vmcnt=0)


class _Stop(Exception):
    pass


def _launcher(body):
    @flyc.kernel
    def kernel(a: fx.Int64, n: fx.Int32):
        body(a, n)

    @flyc.jit
    def launch(a: fx.Int64, n: fx.Int32, stream: fx.Stream = fx.Stream(None)):
        kernel(a, n).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return launch


def _environment(monkeypatch):
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    for name in ("FLYDSL_REGION_REPORT", "FLYDSL_REGION_MODE", "FLYDSL_DUMP_IR"):
        monkeypatch.delenv(name, raising=False)


def _prepare(monkeypatch, body, hints=None, env=None):
    """Trace ``body(a, n)`` as a kernel and lower it, without generating code: ``(module text, region table)``."""
    _environment(monkeypatch)
    if env is not None:
        monkeypatch.setenv(_VARIABLE, env)
    real = jit_function.MlirCompiler.prepare.__func__
    seen = {}

    def prepare(cls, module, **kwargs):
        asm, config = real(cls, module, **kwargs)
        seen.update(asm=asm, kernels=config.region_kernels)
        raise _Stop

    with monkeypatch.context() as patch:
        patch.setattr(jit_function.MlirCompiler, "prepare", classmethod(prepare))
        with pytest.raises(_Stop):
            (flyc.compile[hints] if hints else flyc.compile)(_launcher(body), 0, 5, compile_only=True)
    (kernel,) = seen["kernels"].values()
    return seen["asm"], kernel["regions"]


def _modes(regions) -> dict:
    return {entry["name"]: entry["mode"] for entry in regions}


def _two(a, n, hot="manual"):
    """One region written manual, one not written."""
    with fx.region("hot", mode=hot):
        _wait()
    with fx.region("cold"):
        _wait()


# ──────────────────────────────────────────────────────────────
# The order of the switches: one test per line
# ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("arch", _ARCHS)
def test_1_a_name_in_a_switch_wins_over_star_auto(monkeypatch):
    for switch in ("*=auto,hot=manual", "hot=manual,*=auto"):
        _asm, regions = _prepare(monkeypatch, _two, env=switch)
        assert _modes(regions) == {"hot": "manual", "cold": "auto"}, switch
        _asm, regions = _prepare(monkeypatch, _two, hints={"region_mode": switch})
        assert _modes(regions) == {"hot": "manual", "cold": "auto"}, switch
    # A name in the hint wins over "*" in the variable: names first, then the variable over the hint.
    _asm, regions = _prepare(monkeypatch, _two, hints={"region_mode": "hot=manual"}, env="*=auto")
    assert _modes(regions) == {"hot": "manual", "cold": "auto"}


@pytest.mark.parametrize("arch", _ARCHS)
@pytest.mark.parametrize("switch", ["*=auto", "auto"])
def test_2_star_auto_also_switches_a_region_written_manual(monkeypatch, switch):
    _asm, written_auto = _prepare(monkeypatch, lambda a, n: _two(a, n, hot="auto"))
    for hints, env in (({"region_mode": switch}, None), (None, switch)):
        asm, regions = _prepare(monkeypatch, _two, hints=hints, env=env)
        assert _modes(regions) == {"hot": "auto", "cold": "auto"}
        # LLVM is given two auto regions: flags 0.
        assert re.findall(r"rocdl\.fly\.region\.begin \d+, (\d+)", asm) == ["0", "0"]
        # Compiled as if written "auto", so the binary and its cache entry are that one's.
        assert regions == written_auto


@pytest.mark.parametrize("arch", _ARCHS)
def test_3_the_written_mode_wins_over_the_kernel_default(monkeypatch):
    _asm, regions = _prepare(monkeypatch, _two)
    assert _modes(regions) == {"hot": "manual", "cold": "auto"}
    # "*=auto" in the hint and "*=manual" in the variable: the variable's "*" wins, and "*=manual" is no "*=auto".
    _asm, regions = _prepare(monkeypatch, _two, hints={"region_mode": "*=auto"}, env="*=manual")
    assert _modes(regions)["hot"] == "manual"


@pytest.mark.parametrize("arch", _ARCHS)
def test_4_star_manual_is_the_default_of_a_region_without_a_written_mode(monkeypatch):
    def written_auto(a, n):
        with fx.region("warm", mode="auto"):
            _wait()

    for switch in ("*=manual", "manual"):
        _asm, regions = _prepare(monkeypatch, _two, env=switch)
        assert _modes(regions) == {"hot": "manual", "cold": "manual"}
        # A region written "auto" in a kernel made "manual" is refused, not switched.
        with pytest.raises(ValueError, match='"warm" is "auto" inside a "manual" kernel'):
            _prepare(monkeypatch, written_auto, env=switch)


# ──────────────────────────────────────────────────────────────
# A helper shared with auto code, called in manual code
# ──────────────────────────────────────────────────────────────


def _shared_helper():
    """A helper of a shared module: it groups the next memory instructions for the auto scheduler."""
    fx.rocdl.sched_group_barrier(fx.rocdl.mask_vmem_rd, 1, 0)
    fx.rocdl.sched_mfma(1)
    fx.rocdl.sched_barrier(fx.rocdl.mask_dsrd)
    fx.rocdl.sched_barrier(0)


_HINT_OPS = re.compile(r"rocdl\.sched\.(?:group\.)?barrier")
_REFUSED = 'sched_group_barrier is a scheduling hint, and it is written in "manual"'


@pytest.mark.parametrize("arch", _ARCHS)
def test_a_shared_helper_with_hints_is_refused_in_manual_code_without_the_block(monkeypatch):
    def body(a, n):
        with fx.region("hot", mode="manual"):
            _shared_helper()

    with pytest.raises(ValueError, match=_REFUSED) as no:
        _prepare(monkeypatch, body)
    assert "drop_hints_in_manual()" in str(no.value)


@pytest.mark.parametrize("arch", _ARCHS)
def test_drop_hints_in_manual_drops_the_hints_in_manual_code_only(monkeypatch):
    def reference(a, n):
        _shared_helper()
        with fx.region("hot", mode="manual"):
            _wait()
        _shared_helper()

    def migrated(a, n):
        with region_mod.drop_hints_in_manual():
            _shared_helper()  # auto code: emitted as without the block
            with fx.region("hot", mode="manual"):
                _shared_helper()  # manual code: the three hints are dropped, sched_barrier(0) stays
                _wait()
        _shared_helper()

    ref, _regions = _prepare(monkeypatch, reference)
    asm, regions = _prepare(monkeypatch, migrated)
    assert _modes(regions) == {"hot": "manual"}
    hot = asm[asm.index("rocdl.fly.region.begin") : asm.index("rocdl.fly.region.end")]
    assert _HINT_OPS.findall(hot) == ["rocdl.sched.barrier"]
    # Outside the region the two builds emit the same hints.
    assert len(_HINT_OPS.findall(asm)) == len(_HINT_OPS.findall(ref)) + 1 == 9
    assert not region_mod.hints_dropped()

    # With "*=auto" the region is auto code: its hints are emitted, as in the helper's other callers.
    asm, regions = _prepare(monkeypatch, migrated, env="*=auto")
    hot = asm[asm.index("rocdl.fly.region.begin") : asm.index("rocdl.fly.region.end")]
    assert _modes(regions) == {"hot": "auto"} and len(_HINT_OPS.findall(hot)) == 4


@pytest.mark.parametrize("arch", _ARCHS)
def test_a_hint_outside_the_block_is_still_refused_in_the_same_region(monkeypatch):
    def body(a, n):
        with fx.region("hot", mode="manual"):
            with region_mod.drop_hints_in_manual():
                _shared_helper()
            fx.rocdl.sched_group_barrier(fx.rocdl.mask_mfma, 1, 0)  # written by mistake: still an error

    with pytest.raises(ValueError, match=_REFUSED):
        _prepare(monkeypatch, body)


def test_drop_hints_in_manual_nests_and_ends_on_an_error():
    with region_mod.drop_hints_in_manual():
        with region_mod.drop_hints_in_manual():
            assert region_mod.hints_dropped()
        assert region_mod.hints_dropped()
    assert not region_mod.hints_dropped()
    with pytest.raises(RuntimeError):
        with region_mod.drop_hints_in_manual():
            raise RuntimeError
    assert not region_mod.hints_dropped()
