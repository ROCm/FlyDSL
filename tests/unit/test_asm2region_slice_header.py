# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""tools/asm2region.py: what ``--slice`` holds and what the head of a generated region file says.

No compile and no device: the lift writes source only.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL = REPO_ROOT / "tools" / "asm2region.py"

# Four moves, a wait in front of the second; registers chosen for the test.
LISTING = """\
s_mov_b32 s40, s41
~ s_waitcnt lgkmcnt(0)
s_mov_b32 s42, s40
s_mov_b32 s43, s42
s_mov_b32 s44, s43
"""
OPS = "S_MOV_B32\tok\tSReg_32 = (SReg_32)\t\n"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _lift(tmp_path, *options):
    tool = _load(TOOL, "asm2region_tool")
    (tmp_path / "ops.tsv").write_text(OPS)
    (tmp_path / "moves.lst").write_text(LISTING)
    out = tmp_path / "lift"
    argv = [str(tmp_path / "moves.lst"), "--out", str(out), "--name", "moves", "--oplist", str(tmp_path / "ops.tsv")]
    assert tool.main(argv + list(options)) == 0
    return (out / "moves_region.py").read_text()


def test_the_help_says_that_a_slice_holds_both_ends(tmp_path):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run([sys.executable, str(TOOL), "--help"], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert done.returncode == 0
    help_text = " ".join(done.stdout.split())
    assert "instructions A..B of the listing, both ends included" in help_text


def test_a_slice_holds_both_ends_and_the_wait_in_front_of_its_first_instruction(tmp_path):
    source = _lift(tmp_path, "--slice", "1:2")
    assert source.count("fx.rocdl.mir(") == 2  # 1:2 is two instructions, as the help says
    assert "s_mov_b32 s42, s40" in source and "s_mov_b32 s43, s42" in source
    assert "s_mov_b32 s40, s41" not in source and "s_mov_b32 s44, s43" not in source
    assert source.count("fx.rocdl.s_waitcnt(") == 1  # the wait in front of 1 guards it


def test_the_head_of_a_generated_region_says_which_file_a_lift_writes_anew(tmp_path):
    """The lifting pages tell the user to copy the generated file next to the kernel and edit the copy; the head
    of the file says the same and does not forbid the edit."""
    source = _lift(tmp_path)
    head = source.split('"""')[1]
    assert "do not edit" not in head
    assert head.startswith('The `compiler="check"` region "moves", lifted from moves.lst by asm2region.py.')
    words = " ".join(head.split())
    assert (
        "Generated: lifting again with the same --out and --name writes this file anew. "
        "To change the region, copy it next to your kernel and edit the copy." in words
    )
