# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""A ``compiler="none"`` region inside compiled code: one stretch is as written, the rest stays compiled.

Run: ``python3 examples/experimental/region_modes/05-none_inside_code.py``

Look at:

- block 1: the two written instructions between the compiler's load and store; ``plain_scale_kernel`` has neither;
- block 2, ``raw_regions`` of the report: the register each value went into (``bound``) and came out of
  (``read``), and what the compiler put at the edge of the region (``edge``); inside it added nothing;
- block 3: a region that writes EXEC gets a save in front and a restore behind, and neither under ``preserves=``;
- block 4: a value per lane bound to an ``s`` register is refused, and the message names the register.

The report of such a region counts its instructions and lists none: the listing of block 1 is the compiler's
assembly text of the kernel (``FLYDSL_DEBUG_DUMP_ASM``, one more run of code generation), not the code object.
"""

import contextlib
import io
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

import torch

import flydsl
import flydsl.compiler as flyc
import flydsl.expr as fx

GROUPS, BLOCK, N = 4, 64, 256  # N = GROUPS * BLOCK: the kernels compute i for 64 work items per group


@flyc.kernel
def scale_kernel(A: fx.Tensor, C: fx.Tensor, k: fx.Int32):
    i = fx.block_idx.x * BLOCK + fx.thread_idx.x
    x = A[i]  # ordinary code: the compiler compiles it
    with fx.region("scale", mode="manual", compiler="none") as r:
        r.bind("v100", x)  # a value per lane
        r.bind("s80", k)  # one value for the wave
        fx.rocdl.mir("V_MUL_LO_U32_e64", "v101", "v100", "s80")
        fx.rocdl.mir("V_ADD_U32_e32", "v102", 7, "v101")
        y = r.read("v102", fx.Int32)
    C[i] = y  # C[i] = A[i] * k + 7


@flyc.kernel
def plain_scale_kernel(A: fx.Tensor, C: fx.Tensor, k: fx.Int32):
    i = fx.block_idx.x * BLOCK + fx.thread_idx.x
    C[i] = A[i] * k + 7


@flyc.kernel
def half_kernel(A: fx.Tensor, C: fx.Tensor, k: fx.Int32):
    i = fx.block_idx.x * BLOCK + fx.thread_idx.x
    x = A[i]
    with fx.region("half", mode="manual", compiler="none") as r:
        r.bind("v100", x)
        fx.rocdl.mir("S_MOV_B32", "exec_lo", 0)  # lanes 0-31 off; nothing in the region turns them on
        fx.rocdl.mir("V_ADD_U32_e32", "v100", 7, "v100")
        y = r.read("v100", fx.Int32)
    C[i] = y  # stored on every lane: A[i] + 7 on lanes 32-63 of each wave, A[i] on lanes 0-31


@flyc.kernel
def half_preserved_kernel(A: fx.Tensor, C: fx.Tensor, k: fx.Int32):
    i = fx.block_idx.x * BLOCK + fx.thread_idx.x
    x = A[i]
    with fx.region("half", mode="manual", compiler="none", preserves=("exec",)) as r:
        r.bind("v100", x)
        fx.rocdl.mir("S_MOV_B64", "s[80:81]", "exec")  # the region keeps EXEC itself ...
        fx.rocdl.mir("S_MOV_B32", "exec_lo", 0)
        fx.rocdl.mir("V_ADD_U32_e32", "v100", 7, "v100")
        fx.rocdl.mir("S_MOV_B64", "exec", "s[80:81]")  # ... puts it back, and says so in preserves=
        y = r.read("v100", fx.Int32)
    C[i] = y


@flyc.kernel
def plain_half_kernel(A: fx.Tensor, C: fx.Tensor, k: fx.Int32):
    i = fx.block_idx.x * BLOCK + fx.thread_idx.x
    C[i] = A[i] + (fx.Int32(fx.thread_idx.x) >> 5) * 7


@flyc.kernel
def per_lane_kernel(A: fx.Tensor, C: fx.Tensor, k: fx.Int32):
    i = fx.block_idx.x * BLOCK + fx.thread_idx.x
    x = A[i]
    with fx.region("per_lane", mode="manual", compiler="none") as r:
        r.bind("s80", x)  # the mistake: x differs between lanes, and an s register holds one value for the wave
        fx.rocdl.mir("V_MOV_B32_e32", "v102", "s80")
        y = r.read("v102", fx.Int32)
    C[i] = y


def _launcher(kernel):
    @flyc.jit
    def launch(A: fx.Tensor, C: fx.Tensor, k: fx.Int32, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C, k).launch(grid=(GROUPS, 1, 1), block=(BLOCK, 1, 1), stream=stream)

    return launch


def _compile(kernel):
    """Compile only: the none regions of the report (``raw_regions``) and the kernel's lines of assembly text."""
    a = torch.arange(N, dtype=torch.int32)
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):  # the dump prints its path
        with mock.patch.dict(os.environ, FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=tmp):
            compiled = flyc.compile(_launcher(kernel), a, torch.zeros_like(a), 3, compile_only=True)
        (isa,) = Path(tmp).glob("*/*_final_isa.s")
        body = isa.read_text().split(":\n", 1)[1].split(".Lfunc_end", 1)[0]  # from the kernel's symbol to its end
    reports = list(compiled.region_reports().values())  # a kernel without a region has no report
    return (reports[0]["raw_regions"] if reports else []), [line.strip() for line in body.splitlines()]


def _statement(record) -> str:
    """The statement on the source line that a record of the report names in ``src``."""
    path, number = record["src"].rsplit(":", 1)
    return Path(path).read_text().splitlines()[int(number) - 1].split("  #")[0].strip()


def _edge(raw) -> str:
    return "\n".join(f"    {entry['where']:7}{entry['kind']:8}{entry['asm']}" for entry in raw["edge"])


def compile_demo() -> None:
    (raw,), asm = _compile(scale_kernel)
    _none, plain_asm = _compile(plain_scale_kernel)
    written = ["v_mul_lo_u32 v101, v100, s80", "v_add_u32_e32 v102, 7, v101"]
    front, behind = ([entry["asm"] for entry in raw["edge"] if entry["where"] == side] for side in ("front", "behind"))
    at = asm.index(written[0])
    first, last = at - len(front), at + len(written) + len(behind)  # the region with what stands at its edge
    load = max(n for n in range(first) if asm[n].startswith("global_load_dword"))
    store = min(n for n in range(last, len(asm)) if asm[n].startswith("global_store_dword"))
    print('== 1. scale_kernel from its load to its store, in the assembly text of the compiler; region "scale"')
    for n in range(load, store + 1):
        who = "written" if at <= n < at + len(written) else "added at the edge" if first <= n < last else "compiled"
        print(f"  {asm[n]:44}{who}")
    print("  only in plain_scale_kernel:\n    " + "\n    ".join(line for line in plain_asm if line not in asm))
    assert asm[first:last] == front + written + behind, "the region is not the written lines between its edge"
    assert asm[load].startswith("global_load_dword v100,") and "v102" in asm[store], asm[load : store + 1]
    assert not set(written) & set(plain_asm), "the plain kernel has an instruction of the region"

    print("== 2. raw_regions of the report: what went in, what came out, what the compiler added at the edge")
    for key, call, arrow in (("bound", "r.bind", "<-"), ("read", "r.read", "->")):
        values = [f"{record['reg']} {arrow} value {record['value']}, {_statement(record)}" for record in raw[key]]
        print(f"  {key}: " + "; ".join(values))
        assert all(f'{call}("{record["reg"]}", ' in _statement(record) for record in raw[key]), values
    print(f"  inside: {raw['instructions']} instructions, {len(raw['findings'])} findings; edge:\n{_edge(raw)}")
    assert [record["reg"] for record in raw["bound"] + raw["read"]] == ["v100", "s80", "v102"], raw
    assert [line.split()[:2] for line in _edge(raw).splitlines()] == [["front", "wait"]], raw["edge"]
    assert (raw["instructions"], raw["findings"]) == (2, []), "the region holds more than the two written instructions"

    (half,), (kept,) = (_compile(kernel)[0] for kernel in (half_kernel, half_preserved_kernel))
    print('== 3. a region that writes EXEC, region "half": without and with preserves=("exec",)')
    print(f"  without: saved {half['saved']}; edge:\n{_edge(half)}")
    print(f"  with: saved {kept['saved']}; registers written: {' '.join(kept['written'])}; edge:\n{_edge(kept)}")
    print("  preserves= names what the region leaves as it found it itself: the author's promise, which nothing checks")
    kinds = [line.split()[:2] for line in _edge(half).splitlines()]
    assert half["saved"] == ["exec"] and kinds[0] == ["front", "save"] and kinds[-1] == ["behind", "restore"], half
    assert kept["saved"] == [] and "exec" in kept["written"], kept
    assert not {"save", "restore"} & {entry["kind"] for entry in kept["edge"]}, kept["edge"]

    print("== 4. refused: a value per lane bound to an s register")
    try:
        _compile(per_lane_kernel)
    except flydsl.RegionError as error:
        message = str(error)
    else:
        raise AssertionError("per_lane_kernel compiled: a value per lane went into s80")
    print("  RegionError:", "\n    ".join(s.split("fly.mir.raw: ")[-1].strip() for s in message.splitlines()[:2]))
    assert all(text in message for text in ("scalar register s80", 'region "per_lane"', 'r.bind("s80", x)')), message


def run_demo() -> bool:
    a = torch.arange(-N // 2, N // 2, dtype=torch.int32, device="cuda")
    upper = 7 * (torch.arange(N, device="cuda") % BLOCK >= 32).to(torch.int32)  # 7 on lanes 32-63 of each wave
    cases = [(scale_kernel, plain_scale_kernel, a * 37 + 7), (half_kernel, plain_half_kernel, a + upper)]
    cases += [(half_preserved_kernel, plain_half_kernel, a + upper)]
    ok = True
    for kernel, plain, expected in cases:
        out, plain_out = torch.full_like(a, -1), torch.full_like(a, -1)
        flyc.compile(_launcher(kernel), a, out, 37, torch.cuda.current_stream())
        flyc.compile(_launcher(plain), a, plain_out, 37, torch.cuda.current_stream())
        torch.cuda.synchronize()
        ok = ok and torch.equal(out, expected) and torch.equal(out, plain_out)
    return ok


if __name__ == "__main__":
    compile_demo()
    if not torch.cuda.is_available():
        print("No device: compiled only.")
        sys.exit(0)
    ok = run_demo()
    print("Result correct:", ok)
    sys.exit(0 if ok else 1)
