# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""``run_arm.py --json`` given the same --out again: the earlier run's outputs are kept, and the result does not
let the earlier run's ``ok`` pass for this run's.

Plain Python with the stand-in compile of test_region_compile_json.py.
"""

import json

import pytest
from test_region_compile_json import RegionError, _args, _compiled, _failing, _run

pytestmark = pytest.mark.l0_backend_agnostic

KEYS = [
    "ok",
    "failed",
    "error",
    "case",
    "arch",
    "out",
    "code_objects",
    "hotloop",
    "report",
    "lock",
    "warnings",
    "unscoped_lds_loads",
    "replaced",
]


def _sha_in(folder):
    return json.loads((folder / "compile.json").read_text())["code_objects"]["kernels"]["sha256"]


def test_the_earlier_runs_are_kept_one_folder_each(tmp_path, capsys):
    arm = tmp_path / "arm"
    for sha in ("11", "22", "33"):
        rc, r, _ = _run(capsys, _args(arm), _compiled(sha=sha * 32))
        assert rc == 0
    assert _sha_in(arm) == "33" * 32
    assert _sha_in(tmp_path / "arm.earlier-1") == "11" * 32
    assert _sha_in(tmp_path / "arm.earlier-2") == "22" * 32
    assert r["replaced"] == {"code_object_sha256": {"kernels": "22" * 32}, "ok": True}


def test_a_name_in_use_is_skipped_and_left_alone(tmp_path, capsys):
    (tmp_path / "arm.earlier-1").mkdir()
    (tmp_path / "arm.earlier-1" / "notes.txt").write_text("keep")
    _run(capsys, _args(tmp_path / "arm"), _compiled(sha="11" * 32))
    _run(capsys, _args(tmp_path / "arm"), _compiled(sha="22" * 32))
    assert (tmp_path / "arm.earlier-1" / "notes.txt").read_text() == "keep"
    assert _sha_in(tmp_path / "arm.earlier-2") == "11" * 32


def test_an_earlier_failure_is_not_read_as_this_runs(tmp_path, capsys):
    arm = tmp_path / "arm"
    rc, first, _ = _run(capsys, _args(arm), _failing(RegionError("does not compile. fix: write it so it does")))
    assert (rc, first["ok"]) == (1, False)
    rc, r, err = _run(capsys, _args(arm), _compiled())
    assert rc == 0 and r["ok"] is True and r["replaced"]["ok"] is False
    # The earlier run's ok stands last, after everything this run gave, and stderr says whose it is.
    assert list(r) == KEYS
    said = [line for line in err.splitlines() if line.startswith("run_arm: --out ")]
    assert said == [
        f"run_arm: --out {arm} held an earlier run, which failed; it is kept as {tmp_path / 'arm.earlier-1'}. "
        '"replaced" in the result describes that run; this run\'s own result is the "ok" at the top. accept: '
        "delete the earlier folder when it is no longer needed"
    ]
    assert json.loads((tmp_path / "arm.earlier-1" / "compile.json").read_text())["ok"] is False


def test_a_first_run_says_nothing_of_an_earlier_one(tmp_path, capsys):
    rc, r, err = _run(capsys, _args(tmp_path / "arm"), _compiled())
    assert rc == 0 and r["replaced"] is None and list(r) == KEYS
    assert "earlier" not in err and not list(tmp_path.glob("arm.earlier-*"))
