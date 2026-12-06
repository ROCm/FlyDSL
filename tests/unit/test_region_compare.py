# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""tools/region_compare.py: the manual build of a region against the compiler's build of the same region.

Compile-only, so no device is needed. The kernel is the table-driven tile of
``examples/experimental/region_modes/01-written_order.py``; it is compiled for gfx942 and gfx950, once written
``mode="manual"`` and once ``mode="auto"``, and the tool compares the two reports.
"""

import copy
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from flydsl._mlir.dialects import rocdl as mlir_rocdl

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.l1b_target_dialect,
    pytest.mark.rocm_lower,
    pytest.mark.skipif(
        not hasattr(mlir_rocdl, "fly_mir_raw"),
        reason="needs an LLVM build with the region-modes extensions",
    ),
]

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL = REPO_ROOT / "tools" / "region_compare.py"
EXAMPLE = REPO_ROOT / "examples" / "experimental" / "region_modes" / "01-written_order.py"
LOCKED_EXAMPLE = REPO_ROOT / "examples" / "experimental" / "region_modes" / "04-lock.py"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tool = _load(TOOL, "region_compare_tool")


@pytest.fixture
def example(monkeypatch, tmp_path):
    """The example's module, with a fresh JIT cache and none of the region switches of the environment."""
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for variable in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(variable, raising=False)
    return _load(EXAMPLE, "region_compare_example")


def _as_auto(report: dict) -> dict:
    """The same report with every region ``auto``: the second column of the table must be an auto build."""
    report = copy.deepcopy(report)
    for region in report["regions"]:
        region["mode"] = "auto"
    return report


def _row(out: str, title: str):
    """``(manual, auto, difference)`` of the row with this title (a regex): what the table says, not what the
    compiler happened to emit for an example, which other changes of the compiler move."""
    found = re.search(rf"^\s+{title}\s+(\d+)\s+(\d+)\s+(\S+)$", out, re.M)
    assert found, (title, out)
    return int(found.group(1)), int(found.group(2)), found.group(3)


def _write(directory: Path, report: dict) -> Path:
    directory.mkdir()
    (directory / f"{report['kernel']}.{report['arch']}.regions.json").write_text(json.dumps(report))
    return directory


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_the_table_of_a_region_compiled_both_ways(example, monkeypatch, tmp_path, arch, capsys):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    manual = _write(tmp_path / "manual", example._report(example.TABLE, "manual"))
    auto = _write(tmp_path / "auto", example._report(example.TABLE, "auto"))

    assert tool.main([str(manual), str(auto)]) == 0
    out = capsys.readouterr().out
    assert f"region tile  (kernel tile_kernel_0, {arch})" in out
    # The same MFMAs and loads in both builds, so no row says more or less: the only way to read a difference off
    # this table is for it to be there.
    for title in (r"matrix multiplies", r"other reads"):
        manual_count, auto_count, difference = _row(out, title)
        assert manual_count == auto_count > 0 and difference == "0", (title, out)


def test_a_report_against_itself_differs_in_nothing(example, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    report = example._report(example.TABLE, "manual")
    one = _write(tmp_path / "one", report)
    two = _write(tmp_path / "two", _as_auto(report))
    assert tool.main([str(one), str(two)]) == 0
    out = capsys.readouterr().out
    assert "mnemonics that differ: none" in out
    assert not re.search(r"\s[+-]\d+$", out, re.M), out


def test_an_instruction_added_to_one_build_shows_in_its_class(example, monkeypatch, tmp_path, capsys):
    """The positive control of the table: change one listing by hand, and the row of that class says so."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    report = example._report(example.TABLE, "manual")
    changed = copy.deepcopy(report)
    (region,) = [r for r in changed["regions"] if r.get("name") == "tile"]
    region["listing"].append({"pos": 99, "k": 99, "asm": "v_pk_mul_f32 v[2:3], v[4:5], v[6:7]"})
    region["listing"].append({"pos": 100, "k": 100, "asm": "s_mov_b64 s[10:11], 0x1000"})
    region["listing"].append({"pos": 101, "k": 101, "asm": "v_mov_b32_e32 v9, v8"})
    region["listing"].append({"pos": 102, "k": 102, "asm": "ds_read2_b64 v[0:3], v7 offset1:2"})
    region["added_lines"].append({"after_pos": 4, "asm": "s_nop 3", "origin": "compiler", "for_pos": 5})

    assert tool.main([str(_write(tmp_path / "many", changed)), str(_write(tmp_path / "base", _as_auto(report)))]) == 0
    out = capsys.readouterr().out
    for title in (
        r"paired math \(v_pk_\*\)",
        r"constants set up \(mov of an immediate\)",
        r"register copies \(mov, accvgpr\)",
        r"wide reads \(12\+ bytes, or a pair\)",
    ):
        manual_count, auto_count, difference = _row(out, title)
        assert (manual_count - auto_count, difference) == (1, "+1"), (title, out)
    for title, wanted in (
        (r"nops \(lines\)", 1),
        (r"nops \(cycles\)", 4),
        (r"instructions \(without waits and nops\)", 4),
    ):
        manual_count, auto_count, difference = _row(out, title)
        assert (manual_count - auto_count, difference) == (wanted, f"+{wanted}"), (title, out)


@pytest.mark.parametrize(
    "asm, row",
    [
        ("ds_read2_b64 v[0:3], v1 offset1:2", "wide reads (12+ bytes, or a pair)"),
        ("ds_read_b128 v[0:3], v1", "wide reads (12+ bytes, or a pair)"),
        ("ds_read_b64 v[0:1], v1", "other reads"),
        ("buffer_load_dwordx4 v[0:3], v1, s[4:7], 0 offen", "wide reads (12+ bytes, or a pair)"),
        ("global_load_dword v0, v[2:3], off", "other reads"),
        ("v_pk_mul_f32 v[0:1], v[2:3], v[4:5]", "paired math (v_pk_*)"),
        ("v_mul_f32_e32 v0, v1, v2", "single multiplies and fma"),
        ("v_mov_b32_e32 v0, 0", "constants set up (mov of an immediate)"),
        ("s_mov_b64 s[2:3], 0x80000", "constants set up (mov of an immediate)"),
        ("v_mov_b32_e32 v0, v1", "register copies (mov, accvgpr)"),
        ("s_mov_b32 s0, s1", "register copies (mov, accvgpr)"),
        ("v_add_u32_e32 v0, 16, v1", "address arithmetic, vector"),
        ("v_lshl_add_u64 v[0:1], v[2:3], 1, v[4:5]", "address arithmetic, vector"),
        ("s_add_u32 s0, s1, 4", "address arithmetic, scalar"),
        ("v_mfma_f32_16x16x16_f16 v[0:3], v[4:5], v[6:7], v[0:3]", "matrix multiplies"),
        ("ds_write_b16 v0, v1 offset:16", "writes"),
        ("v_exp_f32_e32 v0, v1", tool.OTHER),
        ("s_barrier", tool.OTHER),
    ],
)
def test_the_class_of_an_instruction(asm, row):
    assert tool.classify(asm) == row


def test_switch_names_of_a_helper_traced_twice():
    names = {"qk", "qk.2", "v", "v.2", "x.2"}
    assert [tool.base_name(n, names) for n in sorted(names)] == ["qk", "qk", "v", "v", "x.2"]


def test_help_and_usage_errors():
    done = subprocess.run([sys.executable, str(TOOL), "--help"], capture_output=True, text=True)
    assert done.returncode == 0 and "region_compare.py" in done.stdout and "--switch" in done.stdout
    bad = subprocess.run([sys.executable, str(TOOL), "only-one-path"], capture_output=True, text=True)
    assert bad.returncode == 2 and "manual, auto" in bad.stderr


def test_a_compile_that_fails_says_so_with_its_cure_first_and_last():
    """The command runs twice: one that cannot be repeated fails in its second run, and the tool says so."""
    cures = {
        "first": "fix: run the command by itself until it compiles the kernel and exits with 0",
        "second": "fix: the command ran a second time with the same arguments and the regions switched to auto: "
        "give a command that can be repeated (no output path that its first run made); if it repeats by itself, "
        "the kernel does not compile with these regions as auto and the lines of its output say why",
    }
    for label, cure in cures.items():
        with pytest.raises(SystemExit) as failed:
            tool._run([sys.executable, "-c", "raise SystemExit('the directory exists')"], dict(os.environ), label)
        said = str(failed.value).splitlines()
        line = f"region_compare: the {label} compile failed (exit 1). {cure}"
        assert said == [line, "the last lines of its output:", "  the directory exists", line], said
    assert "a fixed ``--out``) fails in its second run" in tool.__doc__
    assert "leaving its ``--out`` out" in tool.__doc__
    assert "run_arm.py \\\n        --case file:my_case.py" in tool.__doc__  # one command over two lines


def test_a_run_arm_out_that_exists_is_cured_by_leaving_out_out():
    """``--out $PWD/x_$RANDOM`` is expanded once by the shell, so the second run finds the first run's directory."""
    exists = "run_arm: /w/cmp_123 exists; every arm gets a new directory (fresh JIT cache). fix: ..."
    with pytest.raises(SystemExit) as failed:
        tool._run([sys.executable, "-c", f"raise SystemExit({exists!r})"], dict(os.environ), "second")
    said = str(failed.value).splitlines()
    line = (
        "region_compare: the second compile failed (exit 1). fix: leave --out out of the run_arm.py command: each "
        "run then makes a new directory, so the command can be repeated"
    )
    assert said[0] == line and said[-1] == line, said


RUN_ARM = REPO_ROOT / ".claude" / "skills" / "region-modes" / "scripts" / "run_arm.py"


def test_run_arms_line_on_the_report_folder_is_not_shown_under_the_compare(tmp_path):
    """The compare sets the report folder itself; run_arm's line about it (and its cure, unset it) is left out."""
    # A torch that stops run_arm right behind that line, with a line of its own.
    (tmp_path / "stop").mkdir()
    (tmp_path / "stop" / "torch.py").write_text("import sys\nsys.exit('stub torch: stopped')\n")
    (tmp_path / "case.py").write_text("")
    env = tool._env(tmp_path / "manual", tmp_path / "cache1", None)
    env["PYTHONPATH"] = str(tmp_path / "stop")
    arm = [sys.executable, "-B", str(RUN_ARM), "--case", f"file:{tmp_path / 'case.py'}", "--compile-only"]
    run_arm = subprocess.run([*arm, "--out", str(tmp_path / "a1")], env=env, capture_output=True, text=True)
    assert run_arm.stderr.startswith("run_arm: FLYDSL_REGION_REPORT is set, so the region reports go to ")
    with pytest.raises(SystemExit) as failed:
        tool._run([*arm, "--out", str(tmp_path / "a2")], env, "first")
    said = str(failed.value)
    assert "  stub torch: stopped" in said.splitlines() and "FLYDSL_REGION_REPORT" not in said, said


def test_a_run_arm_case_is_compared_in_one_command(tmp_path):
    """The documented command: a run_arm.py case without --out, compiled twice, gets a table."""
    root = os.environ.get("REF_LLVM") or os.environ.get("MLIR_PATH") or ""
    if not (os.path.isfile(os.path.join(root, "bin", "llvm-objdump")) or shutil.which("llvm-objdump")):
        pytest.skip("run_arm.py lists the hot loop with llvm-objdump ($REF_LLVM or PATH)")
    case = tmp_path / "case01.py"
    case.write_text(textwrap.dedent(f"""\
            import importlib.util, torch
            spec = importlib.util.spec_from_file_location("ex", {str(EXAMPLE)!r})
            ex = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ex)
            JIT = ex.build(ex.TABLE, "manual")
            def make_inputs(seed=0):
                shapes = ((ex.BLOCK_M, ex.BLOCK_K), (ex.BLOCK_N, ex.BLOCK_K), (ex.BLOCK_M, ex.BLOCK_N))
                return {{"args": tuple(torch.zeros(s) for s in shapes)}}
            def output(inputs):
                return inputs["args"][-1]
            """))
    run = tmp_path / "run"
    run.mkdir()
    done = subprocess.run(
        [sys.executable, str(TOOL), "--", sys.executable, str(RUN_ARM), "--case", f"file:{case}", "--compile-only"],
        env=_clean_env("gfx942"),
        cwd=run,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-1500:]
    assert "second compile: FLYDSL_REGION_MODE=tile=auto" in done.stdout
    assert "region tile  (kernel tile_kernel_0, gfx942)" in done.stdout
    assert len(list(run.glob("run_arm-*"))) == 2


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_the_tool_compiles_twice_and_the_second_build_is_auto(monkeypatch, tmp_path, arch):
    """With a command: the first compile keeps the region as written, the second has it switched to auto."""
    driver = tmp_path / "driver.py"
    driver.write_text(textwrap.dedent(f"""\
            import importlib.util, torch
            import flydsl.compiler as flyc
            spec = importlib.util.spec_from_file_location("ex", {str(EXAMPLE)!r})
            ex = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ex)
            host = [torch.zeros(s) for s in ((ex.BLOCK_M, ex.BLOCK_K), (ex.BLOCK_N, ex.BLOCK_K), (ex.BLOCK_M, ex.BLOCK_N))]
            flyc.compile(ex.build(ex.TABLE, "manual"), *host, compile_only=True)
            """))
    env = dict(os.environ, FLYDSL_GPU_ARCH=arch, COMPILE_ONLY="1")
    for variable in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        env.pop(variable, None)
    keep = tmp_path / "keep"
    keep.mkdir()
    done = subprocess.run(
        [sys.executable, str(TOOL), "--keep", str(keep), "--", sys.executable, str(driver)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-1500:]
    assert "second compile: FLYDSL_REGION_MODE=tile=auto" in done.stdout
    assert f"reports kept in {keep}" in done.stdout
    assert f"region tile  (kernel tile_kernel_0, {arch})" in done.stdout

    (work,) = list(keep.glob("region_compare-*"))
    modes = {}
    for which in ("manual", "auto"):
        (path,) = (work / which).glob("*.regions.json")
        (region,) = [r for r in json.loads(path.read_text())["regions"] if r.get("name") == "tile"]
        modes[which] = region["mode"]
    assert modes == {"manual": "manual", "auto": "auto"}


def _region(rid, name, mode="manual", compiler="assist", listing=(), padding=(), order=None):
    return {
        "id": rid,
        "name": name,
        "mode": mode,
        "compiler": compiler,
        "listing": [{"pos": i, "k": i, "asm": a, **extra} for i, (a, extra) in enumerate(listing)],
        "added_lines": [{"after_pos": 0, "asm": a, "origin": o} for a, o in padding],
        "order": order or {},
    }


def _report_of(*regions, kernel="k_kernel_0", arch="gfx942"):
    return {"kernel": kernel, "arch": arch, "regions": list(regions)}


def test_waits_of_the_compiler_and_waits_written_are_counted_apart():
    region = _region(
        1,
        "r",
        listing=[("v_add_u32 v0, v1, v2", {}), ("s_wait_dscnt 0x0", {"origin": "author"})],
        padding=[("s_waitcnt lgkmcnt(0)", "compiler"), ("s_waitcnt vmcnt(0)", "author"), ("s_nop 1", "compiler")],
    )
    counts = tool.region_counts([region])
    assert counts["waits"] == {"compiler": 1, "written": 2}
    assert counts["nops"] == {"lines": 1, "cycles": 2}
    assert counts["instructions"] == 1


def test_what_hoist_took_out_of_the_loop_is_counted_with_what_was_merged_there():
    order = {
        "hoisted": [{"asm": "s_mov_b32 s12, 0x4000", "by": "now in bb.3"}],
        "removed": [{"asm": "", "by": "hoisted"}, {"asm": "", "by": "hoisted"}, {"asm": "", "ir": "x"}],
        "moved_out": [{"asm": "v_mov_b32 v1, 0"}, {"asm": ""}],
    }
    counts = tool.region_counts([_region(1, "r", order=order)])
    assert {k: v for k, v in counts["order"].items() if v} == {"hoisted": 3, "moved_out": 1}


def test_two_single_reports_are_paired_whatever_their_files_are_called(tmp_path, capsys):
    manual, auto = _report_of(_region(1, "r")), _report_of(_region(1, "r", mode="auto"))
    a, b = tmp_path / "k.manual.regions.json", tmp_path / "k.auto.regions.json"
    a.write_text(json.dumps(manual))
    b.write_text(json.dumps(auto))
    assert tool.main([str(a), str(b)]) == 0
    assert "region r  (kernel k_kernel_0, gfx942)" in capsys.readouterr().out


def test_a_region_that_is_not_auto_in_the_second_build_gets_a_note_and_no_table(tmp_path, capsys):
    manual = _report_of(_region(1, "tile"), _region(2, "store"))
    auto = _report_of(_region(1, "tile", mode="auto"), _region(2, "store"))
    assert tool.main([str(_write(tmp_path / "m", manual)), str(_write(tmp_path / "a", auto))]) == 0
    out = capsys.readouterr().out
    assert "region tile  (" in out and "region store  (" not in out
    assert "region 'store' is not auto in the second build (mode manual): no table" in out

    same = _report_of(_region(1, "tile"), _region(2, "store"))
    assert tool.main([str(_write(tmp_path / "m2", manual)), str(_write(tmp_path / "a2", same))]) == 1
    assert "no region could be compared" in capsys.readouterr().err


def test_keep_takes_a_directory_that_exists(tmp_path):
    with pytest.raises(SystemExit) as stop:
        tool.main(["--keep", str(tmp_path / "missing"), "--", sys.executable, "-c", "pass"])
    assert stop.value.code == (
        f"region_compare: --keep {tmp_path / 'missing'}: no such directory. fix: create it, or give one that exists"
    )


FAKE_DRIVER = """\
import json, os, pathlib
out = pathlib.Path(os.environ["FLYDSL_REGION_REPORT"])
mode = os.environ.get("FLYDSL_REGION_MODE", "")
auto = {{n for n in mode.replace("=auto", "").split(",") if n}}
regions = [
    {{"id": i, "name": n, "mode": "auto" if n.split(".")[0] in auto else "manual", "compiler": c,
      "listing": [], "added_lines": [], "order": {{}}}}
    for i, (n, c) in enumerate([("qk", "assist"), ("qk.2", "assist"), ("v", "check"), ("raw", "none")])
]
(out / "k_kernel_0.gfx942.regions.json").write_text(
    json.dumps({{"kernel": "k_kernel_0", "arch": "gfx942", "regions": regions}}))
pathlib.Path({log!r}).open("a").write(mode + "\\n")
"""


def test_the_default_switch_names_manual_regions_once_by_base_name(tmp_path):
    log = tmp_path / "modes.log"
    driver = tmp_path / "fake.py"
    driver.write_text(FAKE_DRIVER.format(log=str(log)))
    env = dict(os.environ, FLYDSL_REGION_MODE="v=auto")  # the first compile must not see it
    done = subprocess.run(
        [sys.executable, str(TOOL), "--", sys.executable, str(driver)], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout + done.stderr
    # `qk.2` is the helper traced twice, switched as `qk`; `raw` is compiler="none" and has no auto build.
    assert log.read_text().splitlines() == ["", "qk=auto,v=auto"]
    assert "second compile: FLYDSL_REGION_MODE=qk=auto,v=auto" in done.stdout


def _clean_env(arch):
    env = dict(os.environ, FLYDSL_GPU_ARCH=arch, COMPILE_ONLY="1")
    for variable in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        env.pop(variable, None)
    return env


def _locked_copy(tmp_path, arch):
    """Example 04 copied out of the tree with a lock written for it here, so that what the lock holds is not what
    a change of the compiler moved in the lock of the example. The lock gets one stale section, which a rewrite
    (``FLYDSL_REGION_LOCK=update``) would drop. Returns ``(driver script, lock file)``."""
    source = tmp_path / "copy" / "k.py"
    source.parent.mkdir()
    source.write_text(LOCKED_EXAMPLE.read_text())
    lock = source.with_name("k.py.regions.lock")
    driver = tmp_path / "driver_locked.py"
    driver.write_text(textwrap.dedent(f"""\
            import importlib.util, torch
            import flydsl.compiler as flyc
            spec = importlib.util.spec_from_file_location("ex", {str(source)!r})
            ex = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ex)
            host = [torch.zeros(s) for s in ((ex.BLOCK_M, ex.BLOCK_K), (ex.BLOCK_N, ex.BLOCK_K), (ex.BLOCK_M, ex.BLOCK_N))]
            flyc.compile(ex.launch, *host, compile_only=True)
            """))
    env = _clean_env(arch)
    env["FLYDSL_REGION_LOCK"] = "update"
    written = subprocess.run([sys.executable, str(driver)], env=env, capture_output=True, text=True)
    assert written.returncode == 0, written.stdout[-1500:] + written.stderr[-1500:]
    text = lock.read_text()
    (key,) = re.findall(rf"^\[tile_kernel_0/tile(@{arch}#\w+)\]$", text, re.M)
    lock.write_text(text + f"\n[tile_kernel_0/ghost{key}]\n= literal\ns_endpgm\n")
    return driver, lock


@pytest.fixture
def locked_copy(tmp_path):
    return _locked_copy(tmp_path, "gfx942")


def test_the_environment_of_the_user_reaches_neither_compile(tmp_path, locked_copy):
    """``FLYDSL_REGION_MODE`` and ``FLYDSL_REGION_LOCK=update`` in the shell: the first build is the kernel as
    written, and no lock is rewritten (``update`` would drop the stale section of the copy)."""
    driver, lock = locked_copy
    before = lock.read_bytes()
    keep = tmp_path / "keep"
    keep.mkdir()
    env = _clean_env("gfx942")
    env.update(FLYDSL_REGION_MODE="tile=auto", FLYDSL_REGION_LOCK="update")
    done = subprocess.run(
        [sys.executable, str(TOOL), "--keep", str(keep), "--", sys.executable, str(driver)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-1500:]
    assert lock.read_bytes() == before
    (work,) = list(keep.glob("region_compare-*"))
    (path,) = (work / "manual").glob("*.regions.json")
    modes = {r["name"]: r["mode"] for r in json.loads(path.read_text())["regions"] if r.get("name")}
    assert modes == {"tile": "manual", "store": "manual"}


def test_a_switch_that_names_one_region_or_none_leaves_the_others_without_a_table(tmp_path, locked_copy):
    driver, _ = locked_copy
    env = _clean_env("gfx942")

    def run(switch):
        return subprocess.run(
            [sys.executable, str(TOOL), "--switch", switch, "--", sys.executable, str(driver)],
            env=env,
            capture_output=True,
            text=True,
        )

    partial = run("tile=auto")
    assert partial.returncode == 0, partial.stdout[-1500:] + partial.stderr[-1500:]
    assert "region tile  (" in partial.stdout and "region store  (" not in partial.stdout
    assert "region 'store' is not auto in the second build (mode manual): no table" in partial.stdout

    typo = run("tilee=auto")
    assert typo.returncode == 1, typo.stdout[-1500:]
    assert "region 'tile' is not auto in the second build" in typo.stdout
    assert "RegionWarning, second compile:" in typo.stdout and "tilee" in typo.stdout


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_regions_with_a_lock_are_compared_too(tmp_path, arch):
    """``lock=True`` and ``lock="literal"`` regions (example 04): switched to auto they are not held to the lock."""
    driver, lock = _locked_copy(tmp_path, arch)
    before = lock.read_bytes()
    done = subprocess.run(
        [sys.executable, str(TOOL), "--", sys.executable, str(driver)],
        env=_clean_env(arch),
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-1500:]
    assert "second compile: FLYDSL_REGION_MODE=store=auto,tile=auto" in done.stdout
    for name in ("tile", "store"):
        assert f"region {name}  (kernel tile_kernel_0, {arch})" in done.stdout
    assert lock.read_bytes() == before  # the tool never rewrites a lock
