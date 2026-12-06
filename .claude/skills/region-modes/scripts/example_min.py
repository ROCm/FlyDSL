# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""Minimal region-modes examples, compile only (host buffers are compile placeholders, nothing is launched).

    python3 example_min.py                 every kernel below; prints each region report with its listing
    python3 example_min.py check lds       only the named ones (branch, planned, check, lds, locked)
    EXAMPLE_BREAK=1 python3 example_min.py one deliberate mistake per kernel: branch ends in a trace-time
                                           ValueError, planned and check in a RegionError; lds compiles
                                           with one s_nop added by the compiler; exit status 1

The arch is FLYDSL_GPU_ARCH (gfx942 if unset; run.sh sets it for REGION_GPU=none). `lds` names a gfx950 instruction and
is skipped on any other arch. `locked` declares lock=True: its lock file is written beside THIS file's copy,
so copy the file to a directory of your own before you try it:

    FLYDSL_REGION_LOCK=update python3 example_min.py locked     writes example_min.py.regions.lock
    python3 example_min.py locked                               checks it
    EXAMPLE_BREAK=1 python3 example_min.py locked               the two loads swapped: the lock check fails

The file is a tool of the region-modes skill, not a kernel of the repository: it only shows what each
mode reports and how each check fails.
"""

import os
import sys

os.environ.setdefault("FLYDSL_GPU_ARCH", "gfx942")  # before flydsl is imported

import torch  # noqa: E402

import flydsl  # noqa: E402
import flydsl.compiler as flyc  # noqa: E402
import flydsl.expr as fx  # noqa: E402
from flydsl.compiler import region_report as rr  # noqa: E402
from flydsl.experimental import register_allocation as reg  # noqa: E402

ARCH = os.environ["FLYDSL_GPU_ARCH"]
BREAK = os.environ.get("EXAMPLE_BREAK", "0") == "1"


# 1. A manual region with a branch: the written order is kept and checked in each part of the region
#    (0: what stands before the branch, 0.then.0: the branch arm, 1: what stands behind it).
#    BREAK: an "auto" region inside manual-mode code, refused while tracing (ValueError, nothing compiled).
@flyc.kernel
def branch_kernel(A: fx.Pointer, C: fx.Pointer, n: fx.Int32):
    tid = fx.thread_idx.x
    with fx.region("body", mode="manual"):
        x = A[tid]
        y = A[tid + 64]
        if tid < n:  # a per-lane branch: gfx942 and gfx950 only (refused on gfx1250)
            C[tid + 64] = y
        if BREAK:
            with fx.region("inner", mode="auto"):
                C[tid] = x
        else:
            C[tid] = x


# 2. An auto kernel with one manual region, a placed value and a cap on the region.
#    BREAK: the placement is past the register file, a `plan:` violation.
@flyc.kernel
def planned_kernel(A: fx.Pointer, C: fx.Pointer, n: fx.Int32):
    tid = fx.thread_idx.x
    with fx.region("body", mode="manual"):
        x = A[tid]
        x = reg.register_value(x, reg.rocdl.VGPR32, start_idx=300 if BREAK else 40)  # use the returned value
        C[tid] = x
    reg.cap("body", vgprs=64)  # no instruction of the region may use v64 or above


# 3. A compiler="check" region: named instructions only, every register it defines placed, nothing added.
#    BREAK: the wait is left out, and the compiler needs it. hazards="error" makes that a RegionError (with the
#    default, hazards="warn", the compile passes with a flydsl.RegionWarning): the positive control of the skill.
#    (A wait the compiler adds in front of the FIRST instruction of a region is only a warning: it is
#    owed to the code before the region. Hence the instruction in front of the wait here.)
@flyc.kernel
def check_kernel(A: fx.Pointer, C: fx.Pointer, n: fx.Int32):
    tid = fx.thread_idx.x
    x = A[tid]  # arithmetic and address computations are written before a check region
    with fx.region("sum", mode="manual", compiler="check", hazards="error"):
        t = fx.rocdl.mir("V_ADD_U32_e64", tid, tid, type=fx.Int32, out=reg.rocdl.VGPR32[20])  # needs no load
        if not BREAK:
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)  # the wait for x, written by the author
        y = fx.rocdl.mir("V_ADD_U32_e64", x, t, type=fx.Int32, out=reg.rocdl.VGPR32[21])
    C[tid] = y


# 4. gfx950: a load into LDS reads its LDS address from M0. The instruction that writes M0 is the
#    author's, and its value goes to the load by keyword.
#    BREAK: nothing between the write of M0 and the load; the compiler adds one s_nop (reported, no error).
@flyc.kernel
def lds_kernel(A: fx.Pointer, C: fx.Pointer, n: fx.Int32):
    tid = fx.thread_idx.x
    # The bound is the size of the buffer compile_only passes (256 int32): without one nothing past it is dropped.
    rsrc = fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(A, num_records_bytes=256 * 4))
    voffset = tid * 16  # arithmetic: written before the region
    with fx.region("g2s", mode="manual"):
        m0 = fx.rocdl.mir("S_MOV_B32", n, type=fx.Int32, side_effects=True)  # s_mov_b32 m0, s
        soffset = n
        if not BREAK:
            soffset = fx.rocdl.mir("S_ADD_I32", n, 64, type=fx.Int32, side_effects=True)  # the wait state
        fx.rocdl.mir("BUFFER_LOAD_DWORDX4_LDS_OFFEN", voffset, rsrc, soffset, 0, 0, False, False, m0=m0)
    C[tid] = tid


# 5. A locked manual region. The lock file is <this file>.regions.lock; write it with
#    FLYDSL_REGION_LOCK=update, never by hand. BREAK: the two loads (and stores) swapped: the lock check fails.
#    (The order is chosen by module constants, not by a Python if / else in the kernel: a name first
#    assigned inside a branch of a traced function is undefined behind it.)
_FIRST, _SECOND = (64, 0) if BREAK else (0, 64)


@flyc.kernel
def locked_kernel(A: fx.Pointer, C: fx.Pointer, n: fx.Int32):
    tid = fx.thread_idx.x
    with fx.region("pair", mode="manual", lock=True):
        p = A[tid + _FIRST]
        q = A[tid + _SECOND]
        C[tid + _FIRST] = p
        C[tid + _SECOND] = q


KERNELS = {
    "branch": branch_kernel,
    "planned": planned_kernel,
    "check": check_kernel,
    "lds": lds_kernel,
    "locked": locked_kernel,
}


def compile_only(kernel):
    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, n: fx.Int32, stream: fx.Stream = fx.Stream(None)):
        # block= sets the work-group size, and with it the VGPR budget the placements are checked against.
        kernel(A, C, n).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(256, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    return flyc.compile(launch, ptr, ptr, 32, compile_only=True)


def main(names):
    errors = 0
    for name in names or [n for n in KERNELS if n != "locked"]:
        if name == "lds" and ARCH != "gfx950":
            print(f"== {name}: skipped (a gfx950 instruction; FLYDSL_GPU_ARCH is {ARCH})\n")
            continue
        try:
            compiled = compile_only(KERNELS[name])
        except flydsl.RegionError as error:
            errors += 1
            print(f"== {name}: RegionError\n{error}\n")
            continue
        except ValueError as error:  # the trace-time rules of fx.region
            errors += 1
            print(f"== {name}: ValueError while tracing\n{error}\n")
            continue
        for symbol, report in compiled.region_reports().items():
            print(f"== {symbol}: status {report['status']}, VGPR budget {report['vgpr_budget']}")
            print(rr.format_report(report, listing=True))
            print()
    return errors


if __name__ == "__main__":
    if {"-h", "--help"} & set(sys.argv[1:]):  # no argument parser: --help would be read as a kernel name
        print("usage: example_min.py [branch|planned|check|lds|locked ...]")
        print("Compiles minimal region-modes examples, prints each region report (EXAMPLE_BREAK=1: one mistake each).")
        sys.exit(0)
    sys.exit(1 if main(sys.argv[1:]) else 0)
