# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Assembly comes back instruction for instruction and stays editable.

A plain kernel is compiled to a code object; ``tools/asm2raw.py`` lifts that code object back into FlyDSL source,
one ``fx.rocdl.mir`` per instruction in one ``compiler="none"`` region; one edited line of that source changes one
instruction. ``tools/asm2region.py`` lifts a stretch of the same code object into a ``compiler="check"`` region.

Run: ``python3 examples/experimental/region_modes/07-lift_and_edit.py``

Look at:

- ``instruction identity: same``: the lifted source, compiled, is the code object's kernel instruction for
  instruction; ``other fields (reference)`` lists what else the rebuilt code object says differently;
- the lifted region: every instruction of the plain kernel as one ``mir(...)`` line on the registers it uses;
- ``removed:`` / ``added:``: with the 7 of one line edited to 9, that instruction alone differs from the original;
- ``region stretch: manual check ok``: what ``asm2region.py`` wrote compiles, as a region the compiler checks, in
  the test kernel the tool writes around it.

Lifting needs ``llvm-mc``, ``llc`` and ``llvm-objdump`` of the LLVM install with the extension (``$MLIR_PATH``, else
``$REF_LLVM``). Where they are not found the example says so in one line and lifts nothing.
"""

import importlib.util
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.runtime.device import get_rocm_arch

TOOLS = Path(__file__).resolve().parents[3] / "tools"
GROUPS, BLOCK = 4, 64
LLVM_TOOLS = ("llvm-mc", "llc", "llvm-objdump")
# The line of the lifted source that holds the 3 and the 7 (a multiply-add), with the assembly in its comment.
EDIT = re.compile(r'^( *mir\("V_MAD_U64_U32_e64", .*, 3, )7(, 0\)  # v_mad_u64_u32 .*, 3, )7$', re.M)
# The test kernel asm2region.py writes is a case file (JIT, make_inputs): this compiles it and names its regions.
COMPILE_CASE = """\
import runpy, sys
import flydsl.compiler as flyc
case = runpy.run_path(sys.argv[1])
compiled = flyc.compile(case["JIT"], *case["make_inputs"]()["args"], compile_only=True)
for report in compiled.region_reports().values():
    for r in report["regions"]:
        counts = f'{r["instructions"]} instructions, {r["waits"]} waits'
        print(f'region {r["name"]}: {r["mode"]} {r["compiler"]} {r["status"]}, {counts}')
"""
_STATE = {}  # the temporary directory and what compile_demo() left in it for run_demo()


@flyc.kernel
def affine_kernel(A: fx.Pointer, C: fx.Pointer):
    i = fx.block_idx.x * BLOCK + fx.thread_idx.x
    C[i] = A[i] * 3 + 7


@flyc.jit
def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
    affine_kernel(A, C).launch(grid=(GROUPS, 1, 1), block=(BLOCK, 1, 1), stream=stream)


def _work() -> Path:
    """The temporary directory: made at its first use, removed when the process ends."""
    if "tmp" not in _STATE:
        _STATE["tmp"] = tempfile.TemporaryDirectory()
    return Path(_STATE["tmp"].name)


def _python(*argv, arch: str, status: int = 0) -> str:
    """Run a tool or a generated file the way a user does, as a process of its own: what it printed."""
    env = dict(os.environ, FLYDSL_GPU_ARCH=arch, COMPILE_ONLY="1", FLYDSL_RUNTIME_CACHE_DIR=str(_work() / "cache"))
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)  # the FlyDSL this process imported
    done = subprocess.run([sys.executable, *map(str, argv)], env=env, capture_output=True, text=True)
    assert done.returncode == status, f"{argv[0]}: exit status {done.returncode}\n{done.stdout}{done.stderr[-2000:]}"
    return done.stdout


def _lifted_launch(path: Path):
    """A launch for the kernel of a lifted file. The file itself only compiles: its parameters lay the argument
    segment out (two addresses here), so the launch passes the addresses, with the file's compile hints."""
    spec = importlib.util.spec_from_file_location(f"lifted_{path.parent.name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    kernel = getattr(module, module.KERNEL)

    @flyc.jit
    def lifted(A: fx.Int64, C: fx.Int64, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(GROUPS, 1, 1), block=(BLOCK, 1, 1), stream=stream)

    lifted.compile_hints.update(module.COMPILE_HINTS)
    return lifted


def compile_demo() -> None:
    arch, work = get_rocm_arch(), _work()
    buf = torch.zeros(GROUPS * BLOCK, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    (code_object,) = flyc.compile(launch, ptr, ptr, compile_only=True).binaries().values()
    original = work / "plain.hsaco"
    original.write_bytes(code_object)
    print(f"== the plain kernel compiled for {arch}: a code object of {len(code_object)} bytes")

    root = os.environ.get("MLIR_PATH") or os.environ.get("REF_LLVM") or ""
    missing = [tool for tool in LLVM_TOOLS if not root or not os.path.exists(os.path.join(root, "bin", tool))]
    hint = "not found: set MLIR_PATH or REF_LLVM to the LLVM install with the extension. Lifting skipped."
    _STATE["skipped"] = f"{', '.join(missing)} {hint}" if missing else ""
    if missing:
        print(_STATE["skipped"])
        return

    # 1. The whole kernel, one to one: lifted, the lifted file compiled, the two code objects compared.
    lift, llvm = work / "lift", ("--arch", arch, "--llvm", root)
    report = _python(TOOLS / "asm2raw.py", original, "--out", lift, "--emit", "py", "--check", *llvm, arch=arch)
    print("== asm2raw.py --emit py --check: the kernel lifted, compiled again, compared with the code object")
    print(report.rstrip())
    assert "instruction identity: same" in report.splitlines(), report
    name, count, size, addr = re.match(r"(\S+): (\d+) instructions, (\d+) bytes at (0x[0-9a-f]+)", report).groups()
    source = (lift / f"{name}.py").read_text()
    region = source[source.index("    with fx.region(") : source.index("\n\n\ndef build()")]
    print(f"== {name}.py, the lifted source: its region")
    print(region)
    assert 'compiler="none"' in region and region.count('        mir("') == int(count), region

    # 2. One line edited. A lifted file run as a script writes its code object.
    edited, hits = EDIT.subn(r"\g<1>9\g<2>9", source)
    assert hits == 1, f"expected one multiply-add with the constants 3 and 7 in the lifted source, found {hits}"
    (work / "edited").mkdir(exist_ok=True)
    edited_py, edited_co = work / "edited" / f"{name}.py", work / "edited" / f"{name}.hsaco"
    edited_py.write_text(edited)
    _python(edited_py, edited_co, arch=arch)
    oplist = lift / f"machine-op-list-{arch}.tsv"  # the instruction list of this LLVM, written by the lift
    compare = (original, "--out", work / "compare", "--func", name, "--compare", edited_co, "--oplist", oplist)
    lines = _python(TOOLS / "asm2raw.py", *compare, *llvm, arch=arch, status=1).splitlines()  # 1: not the same
    print("== the 7 of one line edited to 9: asm2raw.py --compare of the edited kernel with the original")
    print("\n".join(line for line in lines if line.startswith(("instruction identity", "  removed", "  added"))))
    removed = [line for line in lines if line.startswith("  removed: ")]
    added = [line for line in lines if line.startswith("  added: ")]
    assert len(removed) == len(added) == 1 and removed[0].endswith(", 3, 7") and added[0].endswith(", 3, 9"), lines

    # 3. A stretch as a check region: every instruction in front of s_endpgm, which is control flow.
    first, out = int(addr, 16), work / "region"
    stretch = f"{first:x}:{first + int(size) - 8:x}"
    select = ("--func", name, "--addr", stretch, "--objdump", Path(root) / "bin" / "llvm-objdump")
    options = ("--out", out, "--name", "stretch", "--arch", arch, "--oplist", oplist, "--hazards", "error")
    summary = _python(TOOLS / "asm2region.py", original, *select, *options, "--test-kernel", arch=arch).splitlines()
    print(f"== asm2region.py --addr {stretch} --hazards error --test-kernel: the stretch in front of s_endpgm")
    kept = ("written in the region", "cannot be written", "live-in registers")
    print("\n".join(line for line in summary if line.startswith(kept) or "first read by" in line))
    assert "cannot be written: 0" in summary, summary
    written = (out / "stretch_region.py").read_text()
    print("\n".join(written[written.index("    with fx.region(") :].splitlines()[:3]) + "\n        ...")
    assert 'mode="manual", compiler="check", hazards="error"' in written, written
    regions = _python("-c", COMPILE_CASE, out / "stretch_test.py", arch=arch).splitlines()
    (checked,) = [line for line in regions if line.startswith("region stretch: ")]
    print("its test kernel compiled:", checked)
    instructions, waits = map(int, re.search(r"(\d+) instructions, (\d+) waits", checked).groups())
    assert "manual check ok" in checked and instructions + waits == int(count) - 1, regions

    print('asm2raw.py: the whole kernel back one to one, as a compiler="none" region the compiler adds nothing to.')
    print('asm2region.py: a stretch back as a compiler="check" region; the author binds its live-in registers.')
    _STATE.update(lifted=lift / f"{name}.py", edited=edited_py)


def run_demo() -> bool:
    if "skipped" not in _STATE:
        compile_demo()
    a = torch.arange(GROUPS * BLOCK, dtype=torch.int32, device="cuda") - 100

    def run(jit, argument) -> torch.Tensor:
        c = torch.full_like(a, -1)
        jit(argument(a), argument(c), torch.cuda.current_stream())
        torch.cuda.synchronize()
        return c

    plain = run(launch, lambda t: flyc.from_c_void_p(fx.Int32, t.data_ptr()))
    ok = torch.equal(plain, a * 3 + 7)
    if _STATE["skipped"]:
        print(_STATE["skipped"])  # nothing was lifted: the plain kernel alone is compared
        return ok
    rebuilt = run(_lifted_launch(_STATE["lifted"]), lambda t: t.data_ptr())
    edited = run(_lifted_launch(_STATE["edited"]), lambda t: t.data_ptr())
    return ok and torch.equal(rebuilt, plain) and torch.equal(edited, a * 3 + 9)


if __name__ == "__main__":
    compile_demo()
    if not torch.cuda.is_available():
        print("No device: compiled only.")
        sys.exit(0)
    ok = run_demo()
    print("Result correct:", ok)
    sys.exit(0 if ok else 1)
