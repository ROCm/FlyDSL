# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""The scripts of the region-modes skill: a wrong call or --help writes nothing and compiles nothing, and
hotloop.py says what a --slice holds.

Plain Python: the scripts that import a runtime or need a code object are run only as far as their arguments,
or with the code object's reading replaced by a made-up listing.
"""

import contextlib
import importlib.util
import io
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / ".claude" / "skills" / "region-modes" / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    # Nothing written next to the script (scripts/__pycache__).
    before, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = before
    return module


def _run(script: str, cwd: Path, *args):
    return subprocess.run(
        [sys.executable, "-B", str(SCRIPTS / script), *args], cwd=cwd, capture_output=True, text=True, timeout=120
    )


@pytest.mark.l0_backend_agnostic
def test_write_oplist_help_and_a_wrong_call_write_nothing_and_compile_nothing(tmp_path):
    helped = _run("write_oplist.py", tmp_path, "--help")
    assert helped.returncode == 0 and "usage: write_oplist.py" in helped.stdout and "out" in helped.stdout
    assert list(tmp_path.iterdir()) == []
    bare = _run("write_oplist.py", tmp_path)
    assert bare.returncode == 2 and "the following arguments are required: out" in bare.stderr, bare.stderr
    assert "Traceback" not in bare.stderr and list(tmp_path.iterdir()) == []
    twice = _run("write_oplist.py", tmp_path, "a.tsv", "b.tsv")
    assert twice.returncode == 2 and list(tmp_path.iterdir()) == []


@pytest.mark.l0_backend_agnostic
def test_hotloop_help_writes_nothing(tmp_path):
    helped = _run("hotloop.py", tmp_path, "--help")
    assert helped.returncode == 0 and "--slice A:B" in helped.stdout
    assert list(tmp_path.iterdir()) == []


# Instruction numbers 0..3 (without waits and nops), and the waits and nops between them.
LINES = [
    "v_add_u32 v1, v2, v3",
    "~ s_waitcnt vmcnt(0)",
    "v_mul_lo_u32 v4, v1, v5",
    "~ s_nop 1",
    "v_xor_b32 v6, v4, v7",
    "~ s_nop 0",
    "s_cbranch_scc1 @0",
    "~ s_waitcnt lgkmcnt(0)",
]


@pytest.mark.l0_backend_agnostic
def test_a_slice_holds_both_ends_counted_without_waits_and_nops_and_the_waits_between_them():
    hot = _load("hotloop")
    assert hot.slice_lines(LINES, 1, 2) == ["v_mul_lo_u32 v4, v1, v5", "~ s_nop 1", "v_xor_b32 v6, v4, v7"]
    assert hot.slice_lines(LINES, 0, 0) == ["v_add_u32 v1, v2, v3"]
    assert hot.slice_lines(LINES, 2, 3) == ["v_xor_b32 v6, v4, v7", "~ s_nop 0", "s_cbranch_scc1 @0"]
    assert hot.slice_lines(LINES, 0, 3) == LINES[:-1]
    assert hot.slice_lines(LINES, 4, 9) == []


@pytest.mark.l0_backend_agnostic
@pytest.mark.parametrize("first, last, held", [(1, 2, 2), (0, 0, 1), (0, 3, 4), (2, 9, 2), (5, 6, 0)])
def test_the_line_of_a_slice_counts_the_instructions_it_holds(first, last, held):
    hot = _load("hotloop")
    note = hot.slice_note(first, last, hot.slice_lines(LINES, first, last))
    assert note == f"hotloop: slice {first}:{last}: {held} instructions ({first}..{last} inclusive)"


@pytest.mark.l0_backend_agnostic
def test_a_function_without_a_loop_names_the_listing_of_the_whole_function():
    with pytest.raises(SystemExit, match=r"no backward branch, so no loop\. fix: write --whole"):
        _load("hotloop").pick_hot_loop([])


def _driven(hot, monkeypatch, tmp_path, *args):
    """(exit status, stdout, stderr, the file --out wrote) of hotloop.main() on LINES instead of a code object."""
    info = {
        "code_object": "k.co",
        "sha256": "0" * 64,
        "arch": "gfx942",
        "function": "k",
        "function_instructions": 9,
        "kernel_meta": {},
        "span": ["0x0", "0x20"],
        "whole_function": False,
        "loops_in_function": 1,
        "branches_inside": 0,
        "counts": hot.counts(LINES),
        "lines": list(LINES),
    }
    monkeypatch.setattr(hot, "extract", lambda *given: dict(info))
    out, so, se = tmp_path / "frag.lst", io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(so), contextlib.redirect_stderr(se):
        rc = hot.main(["k.co", "--out", str(out), *args])
    return rc, so.getvalue(), se.getvalue(), out.read_text()


@pytest.mark.l0_backend_agnostic
def test_a_slice_says_on_stderr_how_many_instructions_it_holds_and_the_listing_stays_as_it_was(monkeypatch, tmp_path):
    hot = _load("hotloop")
    rc, so, se, whole = _driven(hot, monkeypatch, tmp_path)
    assert rc == 0 and so == "" and se == ""
    rc, so, se, text = _driven(hot, monkeypatch, tmp_path, "--slice", "1:2")
    assert rc == 0 and so == ""
    assert se == "hotloop: slice 1:2: 2 instructions (1..2 inclusive)\n"
    assert "hotloop:" not in text
    body = [line for line in text.splitlines() if not line.startswith("#")]
    assert body == ["v_mul_lo_u32 v4, v1, v5", "~ s_nop 1", "v_xor_b32 v6, v4, v7"]
    assert "without_waits_nops=2" in text
    # A range past the end of the loop holds fewer than asked, and the line says so.
    rc, so, se, text = _driven(hot, monkeypatch, tmp_path, "--slice", "2:9")
    assert se == "hotloop: slice 2:9: 2 instructions (2..9 inclusive)\n"
