# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""tools/region_tool.py: one entry, one subcommand per task, forwarded to the tool that does it.

The forwarding and the exit status are checked with the tools' main() replaced: nothing is compiled. One
lift of a small fragment runs end to end and gives what tools/asm2region.py gives.
"""

import importlib
import importlib.util
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS = REPO_ROOT / "tools"


def _load():
    spec = importlib.util.spec_from_file_location("region_tool", TOOLS / "region_tool.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # puts tools/ on sys.path: the tools import by their names
    return module


RT = _load()

# Subcommand -> (tool module, what goes in front of ARGS)
FORWARDED = {
    "lift-region": ("asm2region", []),
    "lift-kernel": ("asm2raw", []),
    "verify": ("asm2raw", ["--check"]),
    "compare": ("region_compare", []),
    "report": ("region_report", []),
}


def _record(monkeypatch, name, outcome=0):
    """Replace the main() of the tool ``name``: it records its argv and returns (or raises) ``outcome``."""
    module = importlib.import_module(name)
    calls = []

    def main(argv=None):
        calls.append(list(argv))
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(module, "main", main)
    return calls


def test_the_table_has_every_row_once():
    assert sorted(r.name for r in RT.ROWS) == sorted([*FORWARDED, "lift-structured", "oplist"])
    for row in RT.ROWS:
        assert (TOOLS / row.tool).is_file(), row.tool
        if row.name in FORWARDED:
            module, front = FORWARDED[row.name]
            assert (row.tool, list(row.forward)) == (module + ".py", front)


@pytest.mark.parametrize("sub", sorted(FORWARDED))
def test_every_row_calls_its_tool_with_the_arguments(monkeypatch, sub):
    module, front = FORWARDED[sub]
    calls = _record(monkeypatch, module)
    assert RT.main([sub, "A", "--x", "B"]) == 0
    assert calls == [front + ["A", "--x", "B"]]


@pytest.mark.parametrize(
    "outcome, status",
    [
        (0, 0),
        (None, 0),
        (1, 1),
        (3, 1),
        (2, 2),
        (SystemExit(0), 0),
        (SystemExit(None), 0),
        (SystemExit(1), 1),
        (SystemExit(2), 2),
        (SystemExit("asm2raw: refused. fix: this"), 1),
    ],
)
def test_the_exit_status_is_0_done_2_usage_1_anything_else(monkeypatch, capsys, outcome, status):
    _record(monkeypatch, "asm2raw", outcome)
    assert RT.main(["verify", "k.co", "--out", "o"]) == status
    if isinstance(outcome, SystemExit) and isinstance(outcome.code, str):
        assert "asm2raw: refused. fix: this" in capsys.readouterr().err


@pytest.mark.parametrize("sub", [r.name for r in RT.ROWS])
def test_the_usage_line_of_a_subcommand_names_the_entry(capsys, sub):
    assert RT.main([sub, "--help"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(f"usage: region_tool.py {sub} "), out[:200]
    if sub == "lift-structured":
        assert "experimental" in RT.BY_NAME[sub].task


def test_help_lists_the_subcommands_by_task(capsys):
    assert RT.main(["--help"]) == 0
    out = capsys.readouterr().out
    for row in RT.ROWS:
        assert re.search(rf"^  {re.escape(row.name)} +{re.escape(row.task)}", out, re.M), row.name


@pytest.mark.parametrize("argv", [[], ["lift"], ["--oplist"]])
def test_a_missing_or_unknown_subcommand_exits_2_with_the_list(capsys, argv):
    assert RT.main(argv) == 2
    err = capsys.readouterr().err
    assert "fix: give one of the subcommands below" in err
    assert all(f"  {row.name} " in err for row in RT.ROWS)


def test_a_usage_error_of_the_tool_exits_2(capsys):
    assert RT.main(["verify"]) == 2
    assert "usage: region_tool.py verify" in capsys.readouterr().err


@pytest.fixture
def structured(monkeypatch, tmp_path):
    """asm2kernel's lift replaced (it records what its parser gave) and the list writer replaced."""
    asm2kernel = importlib.import_module("asm2kernel")
    lifted, written = [], []
    monkeypatch.setattr(asm2kernel, "lift", lambda a: lifted.append(a) or 0)

    def write(arch, path, llvm):
        written.append((arch, path))
        Path(path).write_text("list\n")

    monkeypatch.setattr(RT, "_write_list", write)
    listing = tmp_path / "k.lst"
    listing.write_text("s_endpgm\n")
    return listing, lifted, written


def test_lift_structured_says_it_is_experimental_and_gets_an_oplist(structured, tmp_path, capsys):
    listing, lifted, written = structured
    out = tmp_path / "out"
    assert RT.main(["lift-structured", str(listing), "--out", str(out)]) == 0
    err = capsys.readouterr().err.splitlines()
    assert err == [RT.EXPERIMENTAL]
    assert "experimental" in err[0] and "instruction identity" in err[0] and "not guaranteed" in err[0]
    path = str(out / "machine-op-list-gfx942.tsv")  # asm2raw.py's name; a listing is gfx942 unless --arch
    assert written == [("gfx942", path)]
    assert [a.oplist for a in lifted] == [path]

    assert RT.main(["lift-structured", str(listing), "--out", str(out), "--arch", "gfx950"]) == 0
    assert written[-1] == ("gfx950", str(out / "machine-op-list-gfx950.tsv"))
    assert lifted[-1].oplist == written[-1][1]


def test_lift_structured_with_an_oplist_forwards_it_as_given(structured, tmp_path, monkeypatch):
    listing, lifted, written = structured
    asm2kernel = importlib.import_module("asm2kernel")
    real, seen = asm2kernel.main, []
    monkeypatch.setattr(asm2kernel, "main", lambda argv=None: seen.append(list(argv)) or real(argv))
    argv = [str(listing), "--out", str(tmp_path / "o"), "--oplist", "mine.tsv"]
    assert RT.main(["lift-structured", *argv]) == 0
    assert seen[-1] == ["lift", *argv]
    assert written == [] and lifted[-1].oplist == "mine.tsv"


def test_lift_structured_without_a_list_or_a_listing_exits_1(structured, tmp_path, monkeypatch, capsys):
    listing, lifted, _ = structured
    assert RT.main(["lift-structured", str(tmp_path / "none.lst"), "--out", str(tmp_path / "o")]) == 1
    assert "no such file, the code object or listing. fix: give the path" in capsys.readouterr().err
    monkeypatch.setattr(RT, "_write_list", lambda arch, path, llvm: "llc: not found")
    assert RT.main(["lift-structured", str(listing), "--out", str(tmp_path / "o2")]) == 1
    err = capsys.readouterr().err
    assert "no --oplist was given and no instruction list for gfx942 was written (llc: not found). fix:" in err
    assert lifted == []


def test_oplist_writes_the_list_with_asm2raws_make_list(monkeypatch, tmp_path, capsys):
    asm2raw = importlib.import_module("asm2raw")
    made = []
    monkeypatch.setattr(asm2raw, "make_list", lambda tools, arch, path: made.append((arch, path)))
    target = tmp_path / "sub" / "list.tsv"
    assert RT.main(["oplist", str(target), "--arch", "gfx950"]) == 0
    assert made == [("gfx950", str(target))] and target.parent.is_dir()

    def fail(tools, arch, path):
        raise RuntimeError("llc wrote no instruction list")

    monkeypatch.setattr(asm2raw, "make_list", fail)
    assert RT.main(["oplist", str(target), "--arch", "gfx950"]) == 1
    assert "no instruction list for gfx950 was written" in capsys.readouterr().err
    assert RT.main(["oplist", str(target)]) == 2  # --arch is needed


FRAGMENT = """\
ds_read_b128 v[80:83], v66 offset:16384
~ s_waitcnt lgkmcnt(0)
v_mfma_f32_16x16x16_f16 v[60:63], v[80:81], v[116:117], v[60:63]
"""


def test_lift_region_end_to_end_gives_what_asm2region_gives(tmp_path, capsys):
    names = tmp_path / "list.tsv"
    if RT.main(["oplist", str(names), "--arch", "gfx942"]) != 0:
        pytest.skip("needs an llc with the fly-machine-op extension ($MLIR_PATH or $REF_LLVM)")
    listing = tmp_path / "frag.lst"
    listing.write_text(FRAGMENT)
    asm2region = importlib.import_module("asm2region")
    runs = {}
    for how in ("direct", "entry"):
        out = tmp_path / how
        argv = [str(listing), "--out", str(out), "--name", "frag", "--oplist", str(names)]
        status = asm2region.main(argv) if how == "direct" else RT.main(["lift-region", *argv])
        files = {p.name: p.read_text().replace(str(out), "OUT") for p in sorted(out.iterdir())}
        runs[how] = (status, files)
    assert runs["direct"][0] == 0 and "frag_region.py" in runs["direct"][1]
    assert runs["entry"] == runs["direct"]


HEADING = "### One entry: `tools/region_tool.py`"


def test_the_docs_table_has_the_rows_of_the_code():
    text = (REPO_ROOT / "docs" / "experimental" / "region_modes.md").read_text()
    if HEADING not in text:
        pytest.skip(f"the docs have no heading {HEADING!r} yet")
    rows, seen = [], False
    for line in text.split(HEADING, 1)[1].splitlines():
        if line.startswith("|"):
            seen = True
            cells = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
            if not set("".join(cells)) <= set("-: "):
                rows.append(tuple(cells[:2]))
        elif seen or line.startswith("#"):
            break
    assert rows[0] == ("Subcommand", "Tool")
    assert rows[1:] == [(r.name, r.tool) for r in RT.ROWS]
