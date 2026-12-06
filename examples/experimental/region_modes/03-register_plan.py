# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""A register plan inside a ``mode="manual"`` region: the registers the source names are the ones in the code.

Run: ``python3 examples/experimental/region_modes/03-register_plan.py``

Look at:

- ``register plan of the kernel``: one row per placed value, what was asked (``want``), what the code has
  (``got``) and the result, ``honoured``; under it the cap of the region;
- the listing of the region: ``v40``, ``v41`` and ``v42`` are the destinations of the instructions that
  compute the three values;
- a value pinned at or above the cap of its region is a ``flydsl.RegionError`` that names the instructions
  and the register;
- the last line: the same placements without a region compile too, but the kernel has no region report.
"""

import re
import sys
import warnings

import torch

import flydsl
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler import region_report as rr
from flydsl.experimental import register_allocation as reg

N = 64  # the lanes of the one work-group; A holds 2 * N values
CAP = 64  # no instruction of the region may use v64 or above
PLAN = {"x": "v40", "y": "v41", "z": "v42"}


def _mix(A, C, tid, z_register):
    """``C[i] = A[i] * 3 - A[i + N]``, each value in the register the source names."""
    x = reg.rocdl.VGPR32[40](A[tid])  # only the value the call returns is placed: use that one
    y = reg.rocdl.VGPR32[41](A[tid + N])
    z = reg.rocdl.VGPR32[z_register](x * 3 - y)
    C[tid] = z


def make_launch(z_register: int = 42):
    @flyc.kernel
    def mix_kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        with fx.region("mix", mode="manual"):
            _mix(A, C, tid, z_register)
        reg.cap("mix", vgprs=CAP)  # a bound on the registers of the region, checked after allocation

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        mix_kernel(A, C).launch(grid=(1, 1, 1), block=(N, 1, 1), stream=stream)

    return launch


@flyc.kernel
def plain_kernel(A: fx.Pointer, C: fx.Pointer):
    _mix(A, C, fx.thread_idx.x, 42)  # the same placements, no region


@flyc.jit
def plain_launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
    plain_kernel(A, C).launch(grid=(1, 1, 1), block=(N, 1, 1), stream=stream)


def _pointer(tensor):
    return flyc.from_c_void_p(fx.Int32, tensor.data_ptr())


def _compile(launch):
    """Compiles on a host buffer, which only stands for the arguments: nothing is launched."""
    buf = torch.zeros(2 * N, dtype=torch.int32)
    return flyc.compile(launch, _pointer(buf), _pointer(buf), compile_only=True)


def _paragraphs(report, *heads):
    """The paragraphs of the text report that begin with one of ``heads``; each head is a regular expression."""
    text = rr.format_report(report, listing=True, plan=True)
    found = [p.rstrip() for p in text.split("\n\n") if any(re.match(head, p) for head in heads)]
    # A label that changes form must not leave the demo printing nothing.
    assert len(found) == len(heads), f"{len(found)} paragraphs for the heads {heads}"
    return "\n".join(found)


def compile_demo() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        (report,) = _compile(make_launch()).region_reports().values()
        plain = _compile(plain_launch)
    assert not caught, f"no compile of the two warns, got {[str(w.message) for w in caught]}"
    (region,) = report["regions"]

    print("== the plan: " + ", ".join(f"{name} in {register}" for name, register in PLAN.items()))
    print(
        _paragraphs(report, "register plan of the kernel", r'region "mix" \(03-register_plan\.py:\d+\): register plan')
    )
    pins = sorted((p["want"], p["got"], p["result"]) for p in report["plan"] if p["kind"] == "pin")
    assert pins == [(register, register, "honoured") for register in PLAN.values()], f"pins not honoured: {pins}"
    (cap,) = region["plan"]
    assert (cap["kind"], cap["vgprs"], cap["result"]) == ("cap", CAP, "honoured"), f"cap not honoured: {cap}"
    assert report["status"] == "ok" and (region["mode"], region["compiler"]) == ("manual", "assist")

    print("\n== the listing of the report: the named registers in the instructions")
    print(_paragraphs(report, r'region "mix" \(03-register_plan\.py:\d+\): listing'))
    code = [item["asm"] for item in region["listing"]]
    for name, register in PLAN.items():
        writers = [asm for asm in code if asm.split()[1:2] == [register + ","]]  # the first operand: the destination
        assert len(writers) == 1, f"{register} is the destination of {writers}, expected one instruction"
        print(f"{name}: {writers[0]}")

    print(f"\n== z pinned to v70 in the region capped below v{CAP}: refused")
    try:
        _compile(make_launch(z_register=70))
    except flydsl.RegionError as error:
        message = str(error)
    else:
        raise AssertionError("a value pinned above the cap of its region compiled")
    print(message)
    assert f"plan: cap vgprs={CAP}" in message and "use a register at or above the cap" in message, "the reason"
    named = [line for line in message.splitlines() if line.lstrip().startswith("at ")]
    assert named and all("v70" in line.replace(",", " ").split() for line in named), "the error names v70"

    print("\n== without a region")
    assert plain.region_reports() == {}, "a kernel without a region has no region report"
    print("plain_kernel, same placements: no region report; without a region or a register group nothing checks them")


def run_demo() -> bool:
    a = torch.arange(2 * N, dtype=torch.int32, device="cuda") * 7 + 3
    reference = a[:N] * 3 - a[N:]
    equal = []
    for launch in (plain_launch, make_launch()):
        c = torch.zeros(N, dtype=torch.int32, device="cuda")
        launch(_pointer(a), _pointer(c))
        torch.cuda.synchronize()
        equal.append(torch.equal(c, reference))
    return all(equal)


if __name__ == "__main__":
    compile_demo()
    if not torch.cuda.is_available():
        print("No device: compiled only.")
        sys.exit(0)
    ok = run_demo()
    print("Result correct:", ok)
    sys.exit(0 if ok else 1)
