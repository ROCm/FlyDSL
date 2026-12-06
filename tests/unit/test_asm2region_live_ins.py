# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""tools/asm2region.py: live_ins(), the function of a generated region file that places the live-ins.

The author names the kernel value of each live-in register; live_ins() puts its bits into the registers the
listing has it in. The compile tests build a kernel that binds every live-in through live_ins() alone.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL = REPO_ROOT / "tools" / "asm2region.py"

# Registers chosen for the test: an SGPR, a VGPR, two VGPR pairs and four VGPRs (with --group v40:4) live in,
# and s[30:31] read as a lane mask.
LISTING = """\
s_mov_b32 s20, s21
v_add_u32_e32 v20, v21, v22
v_lshl_add_u64 v[24:25], v[26:27], 2, v[28:29]
v_pk_mul_f32 v[30:31], v[40:41], v[42:43]
v_cndmask_b32_e64 v32, v20, v21, s[30:31]
"""
OPS = (
    "S_MOV_B32\tok\tSReg_32 = (SReg_32)\t\n"
    "V_ADD_U32_e32\tok\tVGPR_32 = (VS_32, VGPR_32)\t\n"
    "V_LSHL_ADD_U64_e64\tok\tVReg_64_Align2 = (VS_64_Align2, VS_32, VS_64_Align2)\t\n"
    "V_PK_MUL_F32\tok\tVReg_64_Align2 = (src0_modifiers=0, VS_64_Align2, src1_modifiers=0, VS_64_Align2, clamp=0, "
    "imm, imm, imm, imm)\t\n"
    "V_CNDMASK_B32_e64\tok\tVGPR_32 = (src0_modifiers=0, VS_32, src1_modifiers=0, VS_32, SReg_64_XEXEC)\t\n"
)


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _lift(tmp_path, listing, ops, name, *options):
    tool = _load(TOOL, "asm2region_tool")
    (tmp_path / "ops.tsv").write_text(ops)
    (tmp_path / f"{name}.lst").write_text(listing)
    out = tmp_path / "lift"
    argv = [str(tmp_path / f"{name}.lst"), "--out", str(out), "--name", name, "--oplist", str(tmp_path / "ops.tsv")]
    assert tool.main(argv + list(options)) == 0
    return out


def test_live_ins_places_each_live_in_in_the_registers_of_the_listing(tmp_path):
    out = _lift(tmp_path, LISTING, OPS, "words", "--group", "v40:4")
    source = (out / "words_region.py").read_text()
    module = _load(out / "words_region.py", "words_region_text")
    names = [param for param, _regs, _n in module.LIVE_IN]
    assert names == ["in_s21", "in_s30_31", "in_v21", "in_v22", "in_v26_27", "in_v28_29", "in_v40_43"]
    assert "    in_s21, in_s30_31, in_v21, in_v22, in_v26_27, in_v28_29, in_v40_43, *, unplaced=()," in source
    for line in (
        '"in_s21": _placed(SG[21], in_s21, 1, "in_s21", "s21", unplaced),',
        '"in_v26_27": _placed(V[26:28], in_v26_27, 2, "in_v26_27", "v[26:27]", unplaced),',
        '"in_v40_43": _placed(V[40:44], in_v40_43, 4, "in_v40_43", "v[40:43]", unplaced),',
        # a lane mask is one bit per lane, not words: it is passed on as it is
        '"in_s30_31": in_s30_31,  # s[30:31]: a lane mask (fx.Boolean), passed as it is',
    ):
        assert line in source, line
    # the result is what the region function takes: every live-in, by its parameter name
    assert "call it as words(**live_ins(...)), in front of the region" in source
    report = (out / "words_report.txt").read_text()
    assert "live_ins() of the region file places them; the author names the kernel value of each" in report


def test_unplaced_takes_only_names_of_live_ins(tmp_path):
    out = _lift(tmp_path, LISTING, OPS, "words", "--group", "v40:4")
    module = _load(out / "words_region.py", "words_region_names")
    # the names are checked before a value is looked at: no kernel is needed to see the refusal
    with pytest.raises(ValueError) as refused:
        module.live_ins(*[None] * 7, unplaced=("in_v41",))
    assert str(refused.value) == (
        "unplaced names 'in_v41', which is not a live-in of words(). fix: name a parameter of live_ins()"
    )


def test_the_name_of_the_binding_function_is_no_region_name(tmp_path, capsys):
    tool = _load(TOOL, "asm2region_tool")
    (tmp_path / "ops.tsv").write_text(OPS)
    (tmp_path / "a.lst").write_text(LISTING)
    argv = [str(tmp_path / "a.lst"), "--out", str(tmp_path / "o"), "--name", "live_ins"]
    with pytest.raises(SystemExit) as refused:
        tool.main(argv + ["--oplist", str(tmp_path / "ops.tsv")])
    assert refused.value.code == 2
    assert (
        "--name live_ins is the function of the region file that binds the live-ins. fix: give another --name"
        in capsys.readouterr().err
    )
    assert not (tmp_path / "o").exists()


# A compile with this hint writes the names and operand classes of the machine instructions of the LLVM in use.
WRITE_LIST = """\
import sys

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.llvm_options import internal_llvm_options


@flyc.kernel
def kernel(A: fx.Pointer):
    tid = fx.thread_idx.x
    A[tid] = tid


@flyc.jit
def launch(A: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
    kernel(A).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)


buf = torch.zeros(64, dtype=torch.int32)
with internal_llvm_options({"amdgpu-fly-machine-op": True, "amdgpu-fly-machine-op-list": sys.argv[1]}):
    flyc.compile(launch, flyc.from_c_void_p(fx.Int32, buf.data_ptr()), compile_only=True)
"""

# Every live-in bound through live_ins() from a kernel value of another type: an Int64 (two words), a tuple of two
# Int32 (two words, the first in the lower register), a vector of four Float32 (four words), a Float32 (one word).
# The VALU live-ins sit above v20, out of the way of the thread id in v0. WRONG swaps in a value of the wrong size.
KERNEL = """\
import os

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
import words_region as lifted

WRONG = os.environ.get("LIVE_INS_TEST_WRONG") == "1"


@flyc.kernel
def words_kernel(OUT: fx.Pointer, s: fx.Int32):
    lane = fx.thread_idx.x + s
    scale = (lane + 7).bitcast(fx.Float32)
    values = {
        "in_s21": s + 5,
        "in_v21": scale,
        "in_v22": lane + 9,
        "in_v26_27": lane + 3 if WRONG else fx.Int64(lane) * fx.Int64(3),
        "in_v28_29": (lane + 11, lane + 13),
        "in_v40_43": fx.Vector.from_elements([scale, scale + 1.0, scale + 2.0, scale + 3.0], fx.Float32),
    }
    out = lifted.words(**lifted.live_ins(**values), name="words")
    total = out["v20_1"] + out["s20_1"] + out["v24_1"][0] + out["v24_1"][1] + out["v30_1"][0] + out["v30_1"][1]
    OUT[fx.thread_idx.x] = total


@flyc.jit
def launch(OUT: fx.Pointer, s: fx.Int32, stream: fx.Stream = fx.Stream(None)):
    words_kernel(OUT, s).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)


def compile_it():
    buf = torch.zeros(64, dtype=torch.int32)
    return flyc.compile(launch, flyc.from_c_void_p(fx.Int32, buf.data_ptr()), 1, compile_only=True)
"""


def _lift_kernel(monkeypatch, tmp_path):
    """The VALU part of LISTING lifted for gfx942 with the instruction list of the LLVM in use, and KERNEL beside
    it: the module of KERNEL."""
    pytest.importorskip("torch")
    from flydsl._mlir.dialects import rocdl as mlir_rocdl

    if not hasattr(mlir_rocdl, "fly_mir"):
        pytest.skip("needs the fly-machine-op LLVM patch")
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("COMPILE_ONLY", "1")
    for variable in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(variable, raising=False)
    names = tmp_path / "mi-list-gfx942.tsv"
    (tmp_path / "write_list.py").write_text(WRITE_LIST)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    env.update(FLYDSL_GPU_ARCH="gfx942", FLYDSL_RUNTIME_CACHE_DIR=str(tmp_path / "list-cache"), COMPILE_ONLY="1")
    script = [sys.executable, str(tmp_path / "write_list.py"), str(names)]
    done = subprocess.run(script, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    valu = LISTING.replace("v_cndmask_b32_e64 v32, v20, v21, s[30:31]\n", "")  # a lane mask has no words to place
    out = _lift(tmp_path, valu, names.read_text(), "words", "--group", "v40:4", "--hazards", "error")
    (out / "words_kernel.py").write_text(KERNEL)
    monkeypatch.setattr(sys, "path", [str(out)] + list(sys.path))
    return _load(out / "words_kernel.py", "words_kernel")


def test_a_kernel_binds_every_live_in_through_live_ins_alone_and_compiles(monkeypatch, tmp_path):
    import warnings

    import flydsl

    kernel = _lift_kernel(monkeypatch, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        compiled = kernel.compile_it()
    (report,) = compiled.region_reports().values()
    assert report["status"] == "ok"
    (region,) = [r for r in report["regions"] if r.get("name") == "words"]
    assert (region["compiler"], region["status"]) == ("check", "ok")


def test_a_value_of_another_size_than_its_registers_is_refused_with_the_registers(monkeypatch, tmp_path):
    monkeypatch.setenv("LIVE_INS_TEST_WRONG", "1")
    kernel = _lift_kernel(monkeypatch, tmp_path)
    with pytest.raises(Exception) as refused:
        kernel.compile_it()
    assert (
        "live-in in_v26_27 is v[26:27], 2 x 32 bits; the value given is 1 x 32 bits. fix: pass the kernel value "
        "that the listing holds in v[26:27], or a tuple of values that fill them in order" in str(refused.value)
    )
