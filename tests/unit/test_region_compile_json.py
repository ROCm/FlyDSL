# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""``run_arm.py --json`` of the region-modes skill: one JSON result for a compile, whatever happens in it.

Plain Python: run_arm.py's own compile is replaced by a stand-in that writes what a compile-only run writes, or
fails the way a compile fails. A real compile is not run here: it takes a build and a long time.
"""

import argparse
import importlib.util
import json
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

pytestmark = pytest.mark.l0_backend_agnostic

SCRIPTS = Path(__file__).resolve().parents[2] / ".claude" / "skills" / "region-modes" / "scripts"


def _load():
    spec = importlib.util.spec_from_file_location("compile_json_under_test", SCRIPTS / "compile_json.py")
    module = importlib.util.module_from_spec(spec)
    before, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = before
    return module


cj = _load()


class RegionWarning(RuntimeWarning):
    """Stands for flydsl's: the result goes by the category's name."""


class RegionError(Exception):
    pass


def _args(out, **kw):
    a = dict(case="file:case.py", out=str(out), time=False, save_output=False, expect_arch=None, fail_on_warning=False)
    a.update(kw)
    return argparse.Namespace(**a)


def _compiled(sha="ab" * 32, warn=None, stderr_line=None, locked=False, regions=None):
    """A stand-in for run_arm.py's compile-only run: what it writes into --out."""

    def main(argv):
        out = Path(argv[argv.index("--out") + 1])
        assert "--compile-only" in argv and "--json" not in argv
        out.mkdir()
        (out / "whoami.json").write_text("{}")
        print("[whoami] a line of run_arm.py on stdout")
        if stderr_line:
            print(stderr_line, file=sys.stderr)
        if warn:
            warnings.warn(RegionWarning(warn))
        if locked or regions:
            (out / "regions").mkdir()
            (out / "regions" / "k.gfx942.regions.json").write_text(
                json.dumps({"regions": regions or [{"lock_key": "k/r@gfx942"}]})
            )
        co = {"kernels": {"file": str(out / "kernels.hsaco"), "bytes": 4, "sha256": sha}}
        hot = {"arch": "gfx942", "whole_function": False, "counts": {"waits": 1}}
        (out / "result.json").write_text(json.dumps({"code_objects": co, "hotloop": hot}))

    return main


def _failing(exc):
    def main(argv):
        out = Path(argv[argv.index("--out") + 1])
        out.mkdir()
        (out / "whoami.json").write_text("{}")
        raise exc

    return main


def _run(capsys, a, main):
    rc = cj.run(argparse.ArgumentParser(), a, ["--case", a.case, "--json"], main)
    said = capsys.readouterr()
    return rc, json.loads(said.out), said.err


def test_the_result_is_the_only_text_on_stdout_and_is_kept_in_the_folder(tmp_path, capsys):
    rc, r, err = _run(capsys, _args(tmp_path / "arm"), _compiled())
    assert rc == 0 and r["ok"] and r["failed"] is None and r["error"] is None
    assert (r["arch"], r["replaced"], r["warnings"], r["lock"]["verdict"]) == ("gfx942", None, [], "none")
    assert r["unscoped_lds_loads"] == {"integer": 0, "m0": 0}
    assert r["hotloop"]["listing"] == str(tmp_path / "arm" / "hotloop.lst")
    assert "[whoami] a line of run_arm.py on stdout" in err
    assert json.loads((tmp_path / "arm" / "compile.json").read_text()) == r


def test_a_second_run_in_the_same_folder_replaces_it_and_says_what_it_held(tmp_path, capsys):
    _run(capsys, _args(tmp_path / "arm"), _compiled(sha="11" * 32))
    rc, r, _ = _run(capsys, _args(tmp_path / "arm"), _compiled(sha="22" * 32))
    assert rc == 0 and r["replaced"] == {"code_object_sha256": {"kernels": "11" * 32}, "ok": True}
    assert r["code_objects"]["kernels"]["sha256"] == "22" * 32


def test_loads_into_lds_without_a_scope_are_summed_by_cause_over_the_regions(tmp_path, capsys):
    def item(cause, loads):
        return {"src": "k.py:7", "loads": loads, "lds_variables": 2, "cause": cause}

    regions = [
        {"name": "a", "part": "0", "unscoped_lds_loads": [item("integer", 4), item("m0", 2)]},
        {"name": "a", "part": "1"},
        {"name": "b", "part": "0", "unscoped_lds_loads": [item("m0", 3), item("integer", 1)]},
    ]
    rc, r, _ = _run(capsys, _args(tmp_path / "arm"), _compiled(regions=regions))
    assert rc == 0 and r["unscoped_lds_loads"] == {"integer": 5, "m0": 5}


def test_a_folder_run_arm_did_not_make_is_not_replaced(tmp_path):
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine" / "notes.txt").write_text("keep")
    with pytest.raises(SystemExit) as refused:
        cj.run(argparse.ArgumentParser(), _args(tmp_path / "mine"), [], _compiled())
    assert "run_arm.py did not make it (no whoami.json)" in str(refused.value) and "fix:" in str(refused.value)
    assert (tmp_path / "mine" / "notes.txt").read_text() == "keep"


def test_a_warning_is_listed_and_fails_the_result_only_with_the_flag(tmp_path, capsys):
    rc, r, _ = _run(capsys, _args(tmp_path / "a"), _compiled(warn="one fx.copy of 16 atom calls"))
    assert rc == 0 and r["ok"] and r["warnings"] == ["one fx.copy of 16 atom calls"]
    rc, r, _ = _run(capsys, _args(tmp_path / "b", fail_on_warning=True), _compiled(warn="one fx.copy of 16 atom calls"))
    assert rc == 1 and (r["ok"], r["failed"]) == (False, "warning")
    assert r["code_objects"] and r["error"].endswith("fix: cure each one (see warnings)")


def test_a_lock_difference_is_a_lock_verdict_and_not_a_traceback(tmp_path, capsys):
    error = RegionError("region lock check failed\n[k/r@gfx942] the order differs")
    rc, r, err = _run(capsys, _args(tmp_path / "arm"), _failing(error))
    assert rc == 1 and (r["ok"], r["failed"], r["lock"]["verdict"]) == (False, "lock", "differs")
    assert r["lock"]["lines"] == ["region lock check failed", "[k/r@gfx942] the order differs"]
    assert "Traceback" not in err and r["code_objects"] == {}


# The texts check_locks raises under FLYDSL_REGION_LOCK=compare, one per region, behind one first line.
_NO_FILE = (
    "[k/r@gfx942#c860a676] has no section in /src/k.py.regions.lock: the file does not exist, and "
    "FLYDSL_REGION_LOCK=compare writes none (9 lines to lock). fix: write it with a build without "
    "FLYDSL_REGION_LOCK=compare, and keep it with the source"
)
_NO_SECTION = (
    "[k/q@gfx942#1f4172c4] has no section in /src/k.py.regions.lock; write it with FLYDSL_REGION_LOCK=update "
    "(6 lines to lock)"
)
_DIFFERS = "[k/p@gfx942#c860a676] no longer matches /src/k.py.regions.lock:\n  position 3: operands changed"
_WAVES = (
    "[k/p@gfx942#c860a676] the registers of the kernel now allow 3 waves per SIMD, the lock was written at 4 "
    "(locked: vgprs=120 waves=4; now: vgprs=160 waves=3)"
)
_ADDED = "[k/p@gfx942#c860a676] what the compiler added changed (2 locked, 3 now):\n  s_nop: 2 -> 3"
_LAST = "If the change is intended, rewrite the lock with FLYDSL_REGION_LOCK=update."


@pytest.mark.parametrize(
    "regions, verdict",
    [
        ([_NO_FILE], "missing"),
        ([_NO_SECTION, _LAST], "missing"),
        ([_NO_SECTION, _DIFFERS, _LAST], "differs"),
        ([_NO_SECTION, _WAVES, _LAST], "differs"),
        ([_ADDED, _NO_SECTION, _LAST], "missing"),
    ],
)
def test_no_file_or_section_under_compare_is_missing_unless_a_region_differs(
    tmp_path, capsys, monkeypatch, regions, verdict
):
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "compare")
    error = RegionError("\n".join(["region lock check failed", *regions]))
    rc, r, _ = _run(capsys, _args(tmp_path / "arm"), _failing(error))
    assert rc == 1 and (r["failed"], r["lock"]["verdict"]) == ("lock", verdict)


def test_a_lock_written_by_the_compile_and_one_compared_with(tmp_path, capsys):
    line = "region lock: k.py.regions.lock did not exist; wrote it with 9 lines for 1 region."
    rc, r, _ = _run(capsys, _args(tmp_path / "a"), _compiled(stderr_line=line, locked=True))
    assert rc == 0 and r["lock"] == {"verdict": "written", "lines": [line]}
    rc, r, _ = _run(capsys, _args(tmp_path / "b"), _compiled(locked=True))
    assert rc == 0 and r["lock"]["verdict"] == "match" and r["report"]["files"]


def test_a_failed_compile_gives_its_message(tmp_path, capsys):
    rc, r, _ = _run(capsys, _args(tmp_path / "arm"), _failing(SystemExit("run_arm: expected exactly one compile")))
    assert rc == 1 and (r["failed"], r["error"]) == ("compile", "run_arm: expected exactly one compile")


def test_another_arch_than_expected_fails_the_result(tmp_path, capsys):
    rc, r, _ = _run(capsys, _args(tmp_path / "arm", expect_arch="gfx950"), _compiled())
    assert rc == 1 and r["failed"] == "arch" and "targets gfx942, expected gfx950" in r["error"]


@pytest.mark.parametrize(
    "args, said",
    [
        (["--json", "--time"], "--json compiles only, so no --time and no --save-output"),
        (["--fail-on-warning", "--compile-only"], "--fail-on-warning is for a --json run. fix: add --json"),
    ],
)
def test_a_wrong_option_set_is_a_usage_error_that_makes_nothing(tmp_path, args, said):
    done = subprocess.run(
        [sys.executable, "-B", str(SCRIPTS / "run_arm.py"), "--case", "file:case.py", *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 2 and said in done.stderr and list(tmp_path.iterdir()) == []
