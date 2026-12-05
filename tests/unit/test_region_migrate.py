# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""What a migration to regions meets first: the switch back to the compiler's build, and shared helpers with hints.

``FLYDSL_REGION_MODE`` / the ``region_mode`` hint decide a region's mode in
this order: its name, ``"*=auto"``, the mode written on it, the kernel default
(``"*=manual"``). ``drop_hints_in_manual()`` lets a helper shared with auto
code be called in manual code without a copy. Traced and lowered only, except
where a test reads a lock.
"""

import importlib
import re
import warnings

import pytest

import flydsl
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import rocdl as mlir_rocdl
from flydsl.compiler import jit_function
from flydsl.compiler.kernel_function import CompilationContext

region_mod = importlib.import_module("flydsl.expr.region")

pytestmark = [
    pytest.mark.l1b_target_dialect,
    pytest.mark.rocm_lower,
    pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_region_begin"), reason="LLVM without the region markers"),
]

CHECK = {"mode": "manual", "compiler": "check"}
NONE = {"mode": "manual", "compiler": "none"}
_VARIABLE, _HINT = "FLYDSL_REGION_MODE", "the region_mode hint"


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


def _environment(monkeypatch, tmp_path=None):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    for name in ("FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT", "FLYDSL_REGION_MODE", "FLYDSL_DUMP_IR"):
        monkeypatch.delenv(name, raising=False)
    if tmp_path is not None:  # the lock file lives beside the file that declares the region: redirect it
        monkeypatch.setattr(region_mod, "_user_file", lambda: str(tmp_path / "kernel.py"))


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
        fx.rocdl.s_waitcnt(vmcnt=0)
    with fx.region("cold"):
        fx.rocdl.s_waitcnt(vmcnt=0)


def _table(regions) -> list:
    """The region table as compiled: without what the compile request adds beside it."""
    return [{key: value for key, value in entry.items() if key != "switched"} for entry in regions]


# ──────────────────────────────────────────────────────────────
# The order of the switches: one test per line
# ──────────────────────────────────────────────────────────────


def test_1_a_name_in_a_switch_wins_over_star_auto(monkeypatch):
    for switch in ("*=auto,hot=manual", "hot=manual,*=auto"):
        _asm, regions = _prepare(monkeypatch, _two, env=switch)
        assert _modes(regions) == {"hot": "manual", "cold": "auto"}, switch
        _asm, regions = _prepare(monkeypatch, _two, hints={"region_mode": switch})
        assert _modes(regions) == {"hot": "manual", "cold": "auto"}, switch
    # A name in the hint wins over "*" in the variable: names first, then the variable over the hint.
    _asm, regions = _prepare(monkeypatch, _two, hints={"region_mode": "hot=manual"}, env="*=auto")
    assert _modes(regions) == {"hot": "manual", "cold": "auto"}


@pytest.mark.parametrize("switch", ["*=auto", "auto"])
def test_2_star_auto_also_switches_a_region_written_manual(monkeypatch, switch):
    _asm, written_auto = _prepare(monkeypatch, lambda a, n: _two(a, n, hot="auto"))
    for hints, env, source in (({"region_mode": switch}, None, _HINT), (None, switch, _VARIABLE)):
        asm, regions = _prepare(monkeypatch, _two, hints=hints, env=env)
        assert _modes(regions) == {"hot": "auto", "cold": "auto"}
        # LLVM is given two auto regions: flags 0.
        assert re.findall(r"rocdl\.fly\.region\.begin \d+, (\d+)", asm) == ["0", "0"]
        # Compiled as if written "auto", so the binary and its cache entry are that one's; the switch is
        # known beside the table.
        assert _table(regions) == _table(written_auto)
        assert [entry.get("switched") for entry in regions] == [f'{source} ("{switch}")', ""]


def test_3_the_written_mode_wins_over_the_kernel_default(monkeypatch):
    _asm, regions = _prepare(monkeypatch, _two)
    assert _modes(regions) == {"hot": "manual", "cold": "auto"}
    assert [entry.get("switched", "") for entry in regions] == ["", ""]
    # "*=auto" in the hint and "*=manual" in the variable: the variable's "*" wins, and "*=manual" is no "*=auto".
    _asm, regions = _prepare(monkeypatch, _two, hints={"region_mode": "*=auto"}, env="*=manual")
    assert _modes(regions)["hot"] == "manual"


def test_4_star_manual_is_the_default_of_a_region_without_a_written_mode(monkeypatch):
    def written_auto(a, n):
        with fx.region("warm", mode="auto"):
            fx.rocdl.s_waitcnt(vmcnt=0)

    for switch in ("*=manual", "manual"):
        _asm, regions = _prepare(monkeypatch, _two, env=switch)
        assert _modes(regions) == {"hot": "manual", "cold": "manual"}
        # A region written "auto" in a kernel made "manual" is refused, not switched.
        with pytest.raises(ValueError, match='"warm" is "auto" inside a "manual" kernel'):
            _prepare(monkeypatch, written_auto, env=switch)


# ──────────────────────────────────────────────────────────────
# The levels under "*=auto"
# ──────────────────────────────────────────────────────────────


def test_a_check_region_the_variable_makes_auto_passes_a_build_of_warnings_as_errors(monkeypatch, capsys):
    """A build that runs the checks with warnings as errors also runs the trial with the variable set."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _prepare(monkeypatch, _exact, env="*=auto")
    err = [line for line in capsys.readouterr().err.splitlines() if "compiled as" in line]
    assert len(err) == 1 and err[0].startswith(f'{_VARIABLE} ("*=auto"): region "exact" is compiled as "auto"'), err
    assert err[0].endswith(f"fix: run the checks of the region on a build without {_VARIABLE}.")
    # The hint is written in the code: the same build fails on it.
    with warnings.catch_warnings(), pytest.raises(flydsl.RegionWarning, match="without the region_mode hint"):
        warnings.simplefilter("error", flydsl.RegionWarning)
        _prepare(monkeypatch, _exact, hints={"region_mode": "*=auto"})


def _exact(a, n):
    with fx.region("exact", **CHECK):
        fx.rocdl.s_waitcnt(vmcnt=0)


def test_star_auto_makes_a_check_region_auto_with_one_line_that_names_it(monkeypatch, capsys):
    body = _exact
    for hints, env, source in (({"region_mode": "*=auto"}, None, _HINT), (None, "*=auto", _VARIABLE)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _asm, regions = _prepare(monkeypatch, body, hints=hints, env=env)
        said = [str(w.message) for w in caught if issubclass(w.category, flydsl.RegionWarning)]
        err = [line for line in capsys.readouterr().err.splitlines() if "compiled as" in line]
        # The hint is written in the code: a warning. The variable is a setting of the build: a line on stderr.
        (warning,) = said if source == _HINT else err
        assert not (err if source == _HINT else said), (said, err)
        assert warning.startswith(f'{source} ("*=auto"): region "exact" is compiled as "auto" for this compile')
        assert warning.endswith(f". fix: run the checks of the region on a build without {source}.")
        (entry,) = regions
        assert (entry["mode"], entry["compiler"], entry["switched"]) == ("auto", "assist", f'{source} ("*=auto")')


@pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir_raw_region"), reason="LLVM without the raw-region ops")
def test_star_auto_leaves_a_none_region_as_it_is(monkeypatch):
    def body(a, n):
        with fx.region("hot", mode="manual"):
            fx.rocdl.s_waitcnt(vmcnt=0)
        with fx.region("raw", **NONE):
            fx.rocdl.mir("S_MOV_B32", "s80", 5)

    for hints, env in (({"region_mode": "*=auto"}, None), (None, "*=auto")):
        asm, regions = _prepare(monkeypatch, body, hints=hints, env=env)
        assert _modes(regions) == {"hot": "auto", "raw": "manual"}
        assert [entry["compiler"] for entry in regions] == ["assist", "none"]
        assert "rocdl.fly.mir.raw.region" in asm


def test_a_switched_region_names_its_switch(monkeypatch):
    """What the lock warning names comes from here: the switch, and that it was ``*``."""
    hints = {"region_mode": "*=auto"}
    assert region_mod.switched_to_auto(hints, "hot", "manual") == f'{_HINT} ("*=auto")'
    # A region written "auto", or not written in a kernel no switch makes manual, is auto without the switch.
    assert region_mod.switched_to_auto(hints, "hot", None) == ""
    assert region_mod.switched_to_auto(hints, "hot", "auto") == ""
    assert region_mod.switched_to_auto({"region_mode": "hot=auto"}, "hot", None) == ""
    # A name wins over "*", and the variable over the hint.
    assert region_mod.switched_to_auto({"region_mode": "*=auto,hot=manual"}, "hot", "manual") == ""
    assert region_mod.switched_to_auto({"region_mode": "hot=auto"}, "hot", "manual") == _HINT
    monkeypatch.setenv(_VARIABLE, "*=auto")
    assert region_mod.switched_to_auto({"region_mode": "*=manual"}, "hot", "manual") == f'{_VARIABLE} ("*=auto")'
    # Manual without the winning switch by the kernel default the other switch sets: switched too.
    assert region_mod.switched_to_auto({"region_mode": "manual"}, "hot", None) == f'{_VARIABLE} ("*=auto")'
    monkeypatch.setenv(_VARIABLE, "hot=auto")
    assert region_mod.switched_to_auto({"region_mode": "manual"}, "hot", None) == _VARIABLE
    monkeypatch.setenv(_VARIABLE, "auto")  # named as it is written
    assert region_mod.switched_to_auto({}, "hot", "manual") == f'{_VARIABLE} ("auto")'
    monkeypatch.setenv(_VARIABLE, "*=manual")
    assert region_mod.switched_to_auto(hints, "hot", "manual") == ""

    # In a compile, the entries the lock check reads carry it; a later trace without the switch does not.
    monkeypatch.delenv(_VARIABLE)
    _asm, regions = _prepare(monkeypatch, _two, env="*=auto")
    assert [entry.get("switched") for entry in regions] == [f'{_VARIABLE} ("*=auto")', ""]
    monkeypatch.delenv(_VARIABLE)
    _asm, regions = _prepare(monkeypatch, lambda a, n: _two(a, n, hot="auto"))
    assert [entry.get("switched", "") for entry in regions] == ["", ""]


def _compile_locked(hints, **written):
    def body(a, n):
        with fx.region("sum", lock=True, **written):  # no mode written: the kernel default decides
            fx.rocdl.s_waitcnt(vmcnt=0)

    with CompilationContext.compile_hints(hints):
        return flyc.compile(_launcher(body), 0, 5, compile_only=True)


def test_a_region_manual_by_the_kernel_default_of_the_hint_is_switched_by_star_auto(monkeypatch, tmp_path, capsys):
    _environment(monkeypatch, tmp_path)
    lock = tmp_path / "kernel.py.regions.lock"
    hints = {"region_mode": "manual"}
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    _compile_locked(hints)
    monkeypatch.delenv("FLYDSL_REGION_LOCK")
    written = lock.read_bytes()

    monkeypatch.setenv(_VARIABLE, "*=auto")
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        _compile_locked(hints)
    texts = [str(w.message) for w in said if issubclass(w.category, flydsl.RegionWarning)]
    assert texts == []
    assert (
        f'region "sum": lock not compared: {_VARIABLE} ("*=auto") makes the region auto. fix: compare the lock on '
        f"a build without {_VARIABLE}."
    ) in capsys.readouterr().err.splitlines()
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    with pytest.raises(flydsl.RegionError, match="FLYDSL_REGION_LOCK=update with a switch"):
        _compile_locked(hints)
    assert lock.read_bytes() == written

    # Without the variable the region is manual again, and its lock is compared and kept.
    monkeypatch.delenv("FLYDSL_REGION_LOCK")
    monkeypatch.delenv(_VARIABLE)
    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        _compile_locked(hints)


def test_a_lock_the_variable_skips_does_not_fail_a_build_that_makes_warnings_errors(monkeypatch, tmp_path, capsys):
    """A build that compares the locks with warnings as errors also runs the trial with the variable set."""
    _environment(monkeypatch, tmp_path)
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    _compile_locked({}, mode="manual")
    monkeypatch.delenv("FLYDSL_REGION_LOCK")
    capsys.readouterr()

    monkeypatch.setenv(_VARIABLE, "*=auto")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _compile_locked({}, mode="manual")
    line = (
        f'region "sum": lock not compared: {_VARIABLE} ("*=auto") makes the region auto. fix: compare the lock on '
        f"a build without {_VARIABLE}."
    )
    assert capsys.readouterr().err.splitlines().count(line) == 1
    # The hint is written in the code: the same build fails on it.
    monkeypatch.delenv(_VARIABLE)
    with warnings.catch_warnings(), pytest.raises(flydsl.RegionWarning, match="without the region_mode hint"):
        warnings.simplefilter("error", flydsl.RegionWarning)
        _compile_locked({"region_mode": "*=auto"}, mode="manual")


# (hint, variable, the switch named): a name beats "*", then the variable beats the hint.
BOTH_AUTO = [
    ("*=auto", "*=auto", f'{_VARIABLE} ("*=auto")'),
    ("auto", "*=auto", f'{_VARIABLE} ("*=auto")'),
    ("sum=auto", "*=auto", _HINT),
    ("sum=auto", "sum=auto", _VARIABLE),
    ("*=auto", "sum=auto", _VARIABLE),
]


@pytest.mark.parametrize("hint, variable, name", BOTH_AUTO)
def test_a_region_both_switches_make_auto_is_switched(monkeypatch, tmp_path, capsys, hint, variable, name):
    """The other switch's "auto" does not make the region one written "auto"."""
    _environment(monkeypatch, tmp_path)
    monkeypatch.setenv(_VARIABLE, variable)
    assert region_mod.switched_to_auto({"region_mode": hint}, "sum", "manual") == name
    monkeypatch.delenv(_VARIABLE)
    lock = tmp_path / "kernel.py.regions.lock"
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    _compile_locked({}, mode="manual")
    monkeypatch.delenv("FLYDSL_REGION_LOCK")
    written = lock.read_bytes()

    monkeypatch.setenv(_VARIABLE, variable)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        _compile_locked({"region_mode": hint}, mode="manual")
    texts = [str(w.message) for w in said if issubclass(w.category, flydsl.RegionWarning)]
    line = (
        f'region "sum": lock not compared: {name} makes the region auto. fix: compare the lock on a build without '
        f'{name.partition(" (")[0]}.'
    )
    # The variable is a setting of the build: its line is on stderr. The hint is written in the code: a warning.
    if name == _HINT:
        assert texts == [line]
    else:
        assert texts == [] and line in capsys.readouterr().err.splitlines()
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    with pytest.raises(flydsl.RegionError, match="FLYDSL_REGION_LOCK=update with a switch"):
        _compile_locked({"region_mode": hint}, mode="manual")
    assert lock.read_bytes() == written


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


def test_a_shared_helper_with_hints_is_refused_in_manual_code_without_the_block(monkeypatch):
    def body(a, n):
        with fx.region("hot", mode="manual"):
            _shared_helper()

    with pytest.raises(ValueError, match=_REFUSED) as no:
        _prepare(monkeypatch, body)
    assert "drop_hints_in_manual()" in str(no.value)


def test_drop_hints_in_manual_drops_the_hints_in_manual_code_only(monkeypatch):
    def reference(a, n):
        _shared_helper()
        with fx.region("hot", mode="manual"):
            fx.rocdl.s_waitcnt(vmcnt=0)
        _shared_helper()

    def migrated(a, n):
        with region_mod.drop_hints_in_manual():
            _shared_helper()  # auto code: emitted as without the block
            with fx.region("hot", mode="manual"):
                _shared_helper()  # manual code: the three hints are dropped, sched_barrier(0) stays
                fx.rocdl.s_waitcnt(vmcnt=0)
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
