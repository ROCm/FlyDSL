# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""A ``compiler="check"`` region of machine instructions that lacks a wait, under the three values of ``hazards=``.

Run: ``python3 examples/experimental/region_modes/02-check_and_hazards.py``

Look at:

- block 1, ``hazards="warn"``: the compile passes; the warning names the wait, the instruction it is for and
  the call to write, and the report says ``needs, not added`` (gfx942 and gfx950: the code is the region as
  written, without the wait);
- block 2, ``hazards="error"``: the same lines as an error;
- block 3, ``hazards="fix"``: in the listing the wait has a ``~``, the compiler's; the nop the kernel wrote
  has none;
- block 4: with the call of the message written into the region the same wait is the author's, and
  ``hazards="error"`` passes.

``plain_kernel`` computes the same without a region: it has no region report, so nothing names its waits.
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

N = 64  # the lanes of the one work-group


def make_launch(hazards: str, own_wait: bool):
    """``C[i] = max(A[i], 2 * i)`` with the compare and the select as machine instructions of a check region."""

    @flyc.kernel
    def clamp_kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        x = A[tid]  # the load and its address stand in front of the region: a check region holds no arithmetic
        with fx.region("clamp", mode="manual", compiler="check", hazards=hazards):
            # out= names the register of the result: a check region places every register it defines.
            low = fx.rocdl.mir("V_ADD_U32_e64", tid, tid, type=fx.Int32, out=reg.rocdl.VGPR32[20])
            if own_wait:
                fx.rocdl.s_waitcnt(vmcnt=0)  # x is still on its way: the compare is its first reader
            below = fx.rocdl.mir("V_CMP_LT_I32_e64", x, low, type=fx.Boolean, out="vcc")  # one bit per lane
            fx.rocdl.s_nop(1)  # the compiler wants two wait states between the write of VCC and its read
            y = fx.rocdl.mir("V_CNDMASK_B32_e64", x, low, below, type=fx.Int32, out=reg.rocdl.VGPR32[21])
        C[tid] = y

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        clamp_kernel(A, C).launch(grid=(1, 1, 1), block=(N, 1, 1), stream=stream)

    return launch


@flyc.kernel
def plain_kernel(A: fx.Pointer, C: fx.Pointer):
    tid = fx.thread_idx.x
    C[tid] = fx.max(A[tid], tid + tid)


@flyc.jit
def plain_launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
    plain_kernel(A, C).launch(grid=(1, 1, 1), block=(N, 1, 1), stream=stream)


def _pointer(tensor):
    return flyc.from_c_void_p(fx.Int32, tensor.data_ptr())


def _compile(hazards: str, own_wait: bool):
    """Compiles on a host buffer, which only stands for the arguments: nothing is launched."""
    buf = torch.zeros(N, dtype=torch.int32)
    return flyc.compile(make_launch(hazards, own_wait), _pointer(buf), _pointer(buf), compile_only=True)


def _clamp(compiled):
    """The report of the kernel, and its entry for the region."""
    (report,) = compiled.region_reports().values()
    (region,) = report["regions"]
    return report, region


def _added_lines(region):
    return [(item["after_pos"], item["asm"], item["origin"]) for item in region["added_lines"]]


def _show_listing(report, region):
    (listing,) = [p for p in rr.format_report(report, listing=True).split("\n\n") if ": listing" in p]
    print(listing.rstrip())
    for after, asm, origin in _added_lines(region):
        print(f"added line behind pos {after}: {asm}, origin {origin}")


def compile_demo() -> None:
    need = "the compiler needs 's_waitcnt vmcnt(0)' for pos 1"
    call = "write fx.rocdl.wait(vmcnt=0) to own it"

    print('== 1. hazards="warn", the default on gfx942 and gfx950: the compile passes with a flydsl.RegionWarning')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_build = _compile("warn", own_wait=False)
    report, region = _clamp(warn_build)
    messages = [str(w.message) for w in caught if issubclass(w.category, flydsl.RegionWarning)]
    assert len(messages) == 1, f"expected one RegionWarning, got {messages}"
    print(messages[0])
    assert need in messages[0] and "v_cmp_lt_i32_e64" in messages[0], "the warning names the wait and its place"
    assert f"not added; {call}" in messages[0], "the warning gives the call to write"
    assert "The code was built without them" in messages[0], "the warning says what the binary lacks"
    # gfx942 and gfx950: nothing was added, the report holds the need as a finding.
    # The label names the line of the with statement beside the region's name.
    not_added = r'region "clamp" \(02-check_and_hazards\.py:\d+\): needs, not added: s_waitcnt vmcnt\(0\)'
    found = re.search(not_added, rr.format_report(report))
    assert found, "the text report has the line of the need"
    assert region["compiler_adds"] is False and _added_lines(region) == [(1, "s_nop 1", "author")], region[
        "added_lines"
    ]
    assert [(f["kind"], f["pos"], f["would_add"]) for f in region["findings"]] == [("wait", 1, "s_waitcnt vmcnt(0)")]
    print("report:", found.group(0))

    print('\n== 2. hazards="error": a flydsl.RegionError with the same lines, no binary')
    try:
        _compile("error", own_wait=False)
    except flydsl.RegionError as error:
        message = str(error)
    else:
        raise AssertionError('hazards="error" compiled a region that lacks a wait')
    print(message)
    assert need in message and f"not added; {call}" in message, "the error gives the call to write"

    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)  # blocks 3 and 4 give no warning

        print('\n== 3. hazards="fix": the compiler adds the wait, and the report lists it as the compiler\'s')
        fix_build = _compile("fix", own_wait=False)
        report, region = _clamp(fix_build)
        _show_listing(report, region)
        assert _added_lines(region) == [(0, "s_waitcnt vmcnt(0)", "compiler"), (1, "s_nop 1", "author")], region[
            "added_lines"
        ]

        print('\n== 4. the call of the message written, hazards="error": it compiles, and the wait is the author\'s')
        own_build = _compile("error", own_wait=True)
        report, region = _clamp(own_build)
        _show_listing(report, region)
        assert _added_lines(region) == [(0, "s_waitcnt vmcnt(0)", "author"), (1, "s_nop 1", "author")], region[
            "added_lines"
        ]
        assert not region["findings"], "nothing is left to write"
    code = [list(compiled.binaries().values()) for compiled in (warn_build, fix_build, own_build)]
    assert code[2] == code[1], 'the code object with the author\'s wait is not the one hazards="fix" built'
    assert code[0] != code[1], 'the code object built under hazards="warn" has the wait'
    print("code object: the bytes of block 3; the one of block 1, built without the wait, differs")

    print("\n== the same result without a region")
    buf = torch.zeros(N, dtype=torch.int32)
    plain = flyc.compile(plain_launch, _pointer(buf), _pointer(buf), compile_only=True)
    assert plain.region_reports() == {}, "a kernel without a region has no region report"
    print("plain_kernel: no region report")


def run_demo() -> bool:
    a = torch.arange(N, dtype=torch.int32, device="cuda") * 7 - 100  # below 2 * i on the first lanes, above on the rest
    reference = torch.maximum(a, 2 * torch.arange(N, dtype=torch.int32, device="cuda"))
    equal = []
    for launch in (plain_launch, make_launch("fix", own_wait=False), make_launch("error", own_wait=True)):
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
