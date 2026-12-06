# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""The scripts of the region-modes skill: a wrong call or --help writes nothing and compiles nothing, run.sh
passes the environment on, and hotloop.py says what a --slice holds.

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


# Imported by case files, not run: no command line.
MODULES = {"compile_json.py", "gemm04.py", "record_launch.py"}


@pytest.mark.l0_backend_agnostic
@pytest.mark.parametrize("script", sorted(p.name for p in SCRIPTS.glob("*.py") if p.name not in MODULES))
def test_every_script_answers_help_with_its_usage_and_does_nothing_else(tmp_path, script):
    for flag in ("--help", "-h"):
        helped = _run(script, tmp_path, flag)
        assert helped.returncode == 0 and "Traceback" not in helped.stderr, helped.stderr
        assert script in helped.stdout and list(tmp_path.iterdir()) == []


@pytest.mark.l0_backend_agnostic
@pytest.mark.parametrize("module", sorted(MODULES))
def test_the_modules_left_out_of_the_help_test_have_no_command_line(module):
    text = (SCRIPTS / module).read_text()
    assert "__main__" not in text and "sys.argv" not in text


@pytest.mark.l0_backend_agnostic
def test_run_arm_needs_no_out_and_an_out_that_exists_names_the_cure(tmp_path):
    helped = _run("run_arm.py", tmp_path, "--help")
    assert helped.returncode == 0 and "[--out OUT]" in helped.stdout
    taken = tmp_path / "arm"
    taken.mkdir()
    again = _run("run_arm.py", tmp_path, "--case", "file:case.py", "--out", str(taken), "--compile-only")
    assert again.returncode == 1 and "Traceback" not in again.stderr
    assert again.stderr.strip() == (
        f"run_arm: {taken} exists; every arm gets a new directory (fresh JIT cache). fix: give --out a path that "
        "does not exist yet, or leave --out out and each run makes a new directory"
    )
    # A wrong call without --out makes no directory either.
    for args, said in (
        (
            ("--case", "file:case.py", "--compile-only", "--time"),
            "run_arm: --compile-only launches nothing, so no --time and no --save-output. fix: drop --time and "
            "--save-output, or drop --compile-only",
        ),
        (
            ("--case", "case.py", "--compile-only"),
            "run_arm: unknown case 'case.py'. fix: write --case file:<path of a case file>, or --case "
            "example04:<variant>",
        ),
        (
            ("--case", "file:case.py", "--compile-only"),
            "run_arm: no case file 'case.py'. fix: give the path of a case file after file:",
        ),
    ):
        wrong = _run("run_arm.py", tmp_path, *args)
        assert wrong.returncode == 1 and wrong.stderr.strip() == said, wrong.stderr
    assert list(tmp_path.iterdir()) == [taken] and list(taken.iterdir()) == []


@pytest.mark.l0_backend_agnostic
def test_run_arm_says_where_the_reports_go_when_the_report_folder_is_set_from_outside(tmp_path):
    # A torch that stops the run: the line comes before anything is compiled.
    (tmp_path / "stop").mkdir()
    (tmp_path / "stop" / "torch.py").write_text("raise SystemExit(7)\n")
    (tmp_path / "case.py").write_text("")
    out, elsewhere = tmp_path / "arm", tmp_path / "reports"
    args = [sys.executable, "-B", str(SCRIPTS / "run_arm.py"), "--case", "file:case.py", "--out", str(out)]
    env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": str(tmp_path / "stop"), "FLYDSL_REGION_REPORT": str(elsewhere)}
    done = subprocess.run([*args, "--compile-only"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == 7 and done.stderr.strip() == (
        f"run_arm: FLYDSL_REGION_REPORT is set, so the region reports go to {elsewhere}, not to {out / 'regions'}. "
        f"fix: unset FLYDSL_REGION_REPORT to have them in {out / 'regions'}; or accept: read them where the variable "
        "points"
    )
    del env["FLYDSL_REGION_REPORT"]
    out = tmp_path / "arm2"
    args[-1] = str(out)
    done = subprocess.run([*args, "--compile-only"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == 7 and done.stderr == ""


@pytest.mark.l0_backend_agnostic
def test_run_sh_keeps_the_callers_environment_and_a_variable_set_inside_the_quotes(tmp_path):
    # An empty package directory is build enough: the command here imports nothing.
    (tmp_path / "build" / "python_packages" / "flydsl").mkdir(parents=True)
    env = {"PATH": "/usr/bin:/bin", "REGION_BUILD": str(tmp_path / "build"), "REGION_GPU": "none", "OUTER": "kept"}
    env["REGION_SCRATCH"] = str(tmp_path / "scratch")
    done = subprocess.run(
        ["bash", str(SCRIPTS / "run.sh"), "30", 'INNER=set sh -c "echo \\$OUTER \\$INNER \\$COMPILE_ONLY"'],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0 and done.stdout == "kept set 1\n", (done.stdout, done.stderr)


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
def test_a_slice_holds_both_ends_counted_without_waits_and_nops_and_the_waits_in_front_and_between():
    hot = _load("hotloop")
    assert hot.slice_lines(LINES, 1, 2) == LINES[1:5]
    assert hot.slice_lines(LINES, 0, 0) == ["v_add_u32 v1, v2, v3"]
    assert hot.slice_lines(LINES, 2, 3) == LINES[3:7]
    assert hot.slice_lines(LINES, 0, 3) == LINES[:-1]
    # the wait behind the last instruction stands in front of nothing the slice holds
    assert hot.slice_lines(LINES, 4, 9) == []
    assert hot.slice_lines(["~ s_waitcnt vmcnt(1)"] + LINES, 0, 0) == ["~ s_waitcnt vmcnt(1)", "v_add_u32 v1, v2, v3"]


@pytest.mark.l0_backend_agnostic
@pytest.mark.parametrize(
    "first, last, said",
    [
        (
            1,
            2,
            "2 instructions (1..2 inclusive), 1 'v_mul_lo_u32 v4, v1, v5' .. 2 'v_xor_b32 v6, v4, v7'; kept in front of 1: s_waitcnt vmcnt(0)",
        ),
        (0, 0, "1 instruction (0..0 inclusive), 0 'v_add_u32 v1, v2, v3' .. 0 'v_add_u32 v1, v2, v3'"),
        (
            2,
            9,
            "2 instructions (2..9 inclusive), 2 'v_xor_b32 v6, v4, v7' .. 3 's_cbranch_scc1 @0'; kept in front of 2: s_nop 1",
        ),
        (5, 6, "0 instructions (5..6 inclusive)"),
    ],
)
def test_the_line_of_a_slice_names_both_ends_and_the_waits_kept_in_front(first, last, said):
    hot = _load("hotloop")
    assert hot.slice_note(first, last, hot.slice_lines(LINES, first, last)) == f"hotloop: slice {first}:{last}: {said}"


@pytest.mark.l0_backend_agnostic
def test_a_function_without_a_loop_names_the_listing_of_the_whole_function():
    with pytest.raises(SystemExit, match=r"no backward branch, so no loop\. fix: write --whole"):
        _load("hotloop").pick_hot_loop([])


@pytest.mark.l0_backend_agnostic
def test_the_whole_function_ends_at_its_last_instruction_and_not_in_the_padding_behind_it(monkeypatch, tmp_path):
    hot = _load("hotloop")
    body = ["s_nop 1", "buffer_load_dword v1, s[0:3], 0 offen lds", "s_waitcnt vmcnt(0)", "s_endpgm"]
    insns = [hot.Insn(4 * n, asm) for n, asm in enumerate(body + ["s_nop 0"] * 5)]
    monkeypatch.setattr(hot, "disassemble", lambda path: ("gfx950", {"k": insns}))
    monkeypatch.setattr(hot, "kernel_meta", lambda path, func: {})
    (tmp_path / "k.co").write_bytes(b"")
    info = hot.extract(str(tmp_path / "k.co"), whole=True)
    assert info["lines"] == [
        "~ s_nop 1",
        "buffer_load_dword v1, s[0:3], 0 offen lds",
        "~ s_waitcnt vmcnt(0)",
        "s_endpgm",
    ]
    assert info["counts"]["nop_lines"] == 1 and info["span"] == ["0x0", "0xc"]
    assert info["counts"]["lds_loads"] == 1 and info["counts"]["lds_loads_with_nop_in_front"] == 1
    # A function of padding only has no last instruction: it is listed whole.
    monkeypatch.setattr(hot, "disassemble", lambda path: ("gfx950", {"k": insns[4:]}))
    assert hot.extract(str(tmp_path / "k.co"), whole=True)["counts"]["nop_lines"] == 5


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
    assert se.startswith("hotloop: slice 1:2: 2 instructions (1..2 inclusive), 1 'v_mul_lo_u32")
    assert "hotloop:" not in text
    body = [line for line in text.splitlines() if not line.startswith("#")]
    assert body == LINES[1:5]
    assert "without_waits_nops=2" in text
    # A range past the end of the loop holds fewer than asked, and the line says so.
    rc, so, se, text = _driven(hot, monkeypatch, tmp_path, "--slice", "2:9")
    assert se.startswith("hotloop: slice 2:9: 2 instructions (2..9 inclusive), 2 'v_xor_b32")
