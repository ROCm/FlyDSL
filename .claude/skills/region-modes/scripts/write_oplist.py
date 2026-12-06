# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""Write the instruction list that tools/asm2region.py needs (--oplist), for the arch in FLYDSL_GPU_ARCH.

    FLYDSL_GPU_ARCH=gfx942 python3 write_oplist.py <out>/mi-list-gfx942.tsv

One line per machine-instruction name of the LLVM in use: name, ok / no, the result and operand classes,
`side-effects`, and which of SCC / VCC / M0 the instruction reads or writes implicitly. The same list
answers "what is this instruction called in fx.rocdl.mir, and which operands does it take":

    grep -P '^BUFFER_LOAD_DWORDX4' <out>/mi-list-gfx942.tsv

LLVM writes the list once per process, so make one list per arch, each in a process of its own.
Compile only: nothing is launched. The compile is the one of tests/unit/test_asm2region.py.
"""

import argparse
import os
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", help="the file to write (its directory is made)")
    args = ap.parse_args(argv)
    out = os.path.abspath(args.out)

    # Imported here: a wrong call or --help must not load a runtime or compile.
    import torch

    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.compiler.llvm_options import internal_llvm_options

    os.makedirs(os.path.dirname(out), exist_ok=True)

    @flyc.kernel
    def kernel(A: fx.Pointer):
        tid = fx.thread_idx.x
        A[tid] = tid

    @flyc.jit
    def launch(A: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(64, dtype=torch.int32)
    # The compile hint llvm_options refuses the switches of FlyDSL's LLVM extensions.
    with internal_llvm_options({"amdgpu-fly-machine-op": True, "amdgpu-fly-machine-op-list": out}):
        flyc.compile(launch, flyc.from_c_void_p(fx.Int32, buf.data_ptr()), compile_only=True)
    if not os.path.isfile(out) or os.path.getsize(out) == 0:
        sys.exit(f"write_oplist: the compile did not write {out} (was a warm JIT cache used?)")
    with open(out) as fh:
        lines = fh.read().splitlines()
    print(
        f"write_oplist: {out}: {len(lines)} names for {os.environ.get('FLYDSL_GPU_ARCH', '?')}, "
        f"{sum(1 for line in lines if line.split(chr(9))[1:2] == ['ok'])} usable"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
