# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Loads from global memory into LDS in a ``mode="manual"`` region, with M0 written by the compiler and by the
kernel.

``buffer_load_dword ... lds`` takes its LDS address from M0, not from a vector register, and on gfx942 and gfx950
the hardware needs one wait state between a write of M0 and the load that reads it. Each of the two waves loads four
rows of 64 dwords with ``fx.rocdl.BufferCopyLDS32b()``, each row to its own place in LDS; after the wait for the
loads and the barrier each wave stores the rows the other wave loaded, so the kernel copies its input of 512 dwords
to an output of exactly 512 dwords through LDS. The region gives no compiler level, which means
``compiler="assist"``. ``FORMS`` holds two forms of the same loads, in the same source order:

- ``control``: ``fx.copy`` writes M0 itself, right in front of the load, and an ``s_nop`` fills the wait state.
- ``m0``: ``fx.rocdl.write_m0(dst)`` writes M0 for the first load before it and for each next load right after the
  load before, and ``fx.copy(..., m0=)`` reads it. The next row's LDS address is computed before the load, so that
  moving it into M0 has no wait of its own, and the global address of the next row, written between the M0 write
  and its load, fills the wait state of M0.

Run: ``python3 examples/experimental/region_modes/10-lds_dma_m0.py``

Look at ``the loads into LDS``: for each load, the instruction that writes M0 in front of it and what stands
between the two, exactly as in the assembly text of the compiler, then the ``s_nop`` and instruction counts of the
whole kernel; the run stops if the ``m0`` form has no fewer ``s_nop`` than the control. On a device the output of
each form is compared with the input.
"""

import contextlib
import io
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx

STEPS, WAVES, LANES = 4, 2, 64
N = STEPS * WAVES * LANES  # dwords in the input, in LDS and in the output: every thread stores once per step

#: form -> who writes M0 for a load
FORMS = {
    "control": "the copy writes M0 itself",
    "m0": "fx.rocdl.write_m0 writes M0 for each next load right after the load before",
}


def build(form):
    """The launcher of one form of ``FORMS``."""

    @flyc.kernel
    def lds_dma_kernel(A: fx.Tensor, C: fx.Tensor):
        lane = fx.thread_idx.x % LANES
        wave = fx.thread_idx.x // LANES
        src = fx.logical_divide(fx.rocdl.make_buffer_tensor(A, max_size=False), fx.make_layout(1, 1))
        out = fx.logical_divide(fx.rocdl.make_buffer_tensor(C, max_size=False), fx.make_layout(1, 1))
        lds = fx.SharedAllocator().allocate(fx.Array[fx.Int32, N, 16]).peek()
        lds_rows = fx.logical_divide(fx.make_view(lds.ptr, fx.make_layout(N, 1)), fx.make_layout(1, 1))
        atom = fx.make_copy_atom(fx.rocdl.BufferCopyLDS32b(), 32)

        def row(step):
            return (step * WAVES + wave) * LANES

        with fx.region("lds", mode="manual"):
            # The lanes of a wave write consecutive dwords from the row's LDS address: one dst for the whole wave.
            dst = fx.slice(lds_rows, (None, row(0)))
            load = fx.slice(src, (None, row(0) + lane))
            m0 = None
            if fx.const_expr(form == "m0"):
                m0 = fx.rocdl.write_m0(dst)
            for step in fx.range_constexpr(STEPS):
                if fx.const_expr(step + 1 < STEPS):
                    # The next row's LDS address is computed before this load: moving a VGPR just written by a
                    # VALU into M0 costs a wait state of its own, and the load fills it here.
                    next_dst = fx.slice(lds_rows, (None, row(step + 1)))
                if fx.const_expr(form == "m0"):
                    fx.copy(atom, load, dst, m0=m0)
                else:
                    fx.copy(atom, load, dst)
                if fx.const_expr(step + 1 < STEPS):
                    dst = next_dst
                    if fx.const_expr(form == "m0"):
                        # M0 is read when the load issues, so the next load's M0 can be written right after it.
                        m0 = fx.rocdl.write_m0(dst)
                    # Written between the M0 write and the next load, the global address fills the wait M0 needs.
                    load = fx.slice(src, (None, row(step + 1) + lane))
        fx.rocdl.s_waitcnt(vmcnt=0)
        fx.barrier()

        for step in fx.range_constexpr(STEPS):  # the row the other wave loaded: the barrier is what makes it complete
            index = (step * WAVES + (WAVES - 1 - wave)) * LANES + lane
            fx.slice(out, (None, index)).store(fx.slice(lds_rows, (None, index)).load())

    @flyc.jit
    def launch(A: fx.Tensor, C: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        A = fx.Tensor(fx.make_view(fx.get_iter(A), fx.make_layout(N, 1)))
        C = fx.Tensor(fx.make_view(fx.get_iter(C), fx.make_layout(N, 1)))
        lds_dma_kernel(A, C).launch(grid=(1, 1, 1), block=(WAVES * LANES, 1, 1), stream=stream)

    return launch


def _assembly(form):
    """The lines of the kernel in the compiler's assembly text, compiled on host tensors: they stand for the arguments."""
    a = torch.arange(N, dtype=torch.int32)
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):  # the dump prints its path
        with mock.patch.dict(os.environ, FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=tmp):
            flyc.compile(build(form), a, torch.zeros_like(a), compile_only=True)
        (isa,) = Path(tmp).glob("*/*_final_isa.s")
        body = isa.read_text().split(":\n", 1)[1].split(".Lfunc_end", 1)[0]  # from the kernel's symbol to its end
    return [line.strip() for line in body.splitlines() if line.strip() and not line.strip().startswith((";", "."))]


def _is_m0_write(line):
    return line.split()[0] in ("s_mov_b32", "s_movk_i32", "v_readfirstlane_b32") and line.split()[1] == "m0,"


def compile_demo() -> None:
    whole = {}
    for form in FORMS:
        asm = _assembly(form)
        loads = [n for n, line in enumerate(asm) if line.startswith("buffer_load_dword") and line.endswith("lds")]
        assert len(loads) == STEPS, f"{form}: {len(loads)} loads into LDS, {STEPS} written: {asm}"
        print(f'== the loads into LDS, form "{form}" ({FORMS[form]})')
        writes = nops = 0
        for number, load in enumerate(loads):
            first = loads[number - 1] + 1 if number else 0
            m0 = max((n for n in range(first, load) if _is_m0_write(asm[n])), default=None)
            assert m0 is not None, f"{form}: no M0 write between load {number - 1} and load {number}"
            between = asm[m0 + 1 : load]
            nop = any(line.startswith("s_nop") for line in between)
            writes, nops = writes + 1, nops + nop
            # The wave's row comes from a VGPR: the instruction that moves it to an SGPR belongs to the M0 write.
            lead = [line for line in asm[max(m0 - 2, first) : m0] if line.startswith("v_readfirstlane")]
            print(f"  load {number}: " + "\n          ".join(lead + [asm[m0]]))
            print("".join(f"          {line}\n" for line in between) + f"          {asm[load]}")
            print(f"          s_nop between the M0 write and the load: {'yes' if nop else 'no'}")
        # A wait the M0 write needs can also stand in front of the instruction that feeds it, outside the window
        # above: the kernel-wide count is the one that says whether a form saves it.
        total = sum(line.startswith("s_nop") for line in asm)
        print(f"  M0 writes: {writes}, s_nop between the write and its load: {nops}")
        print(f"  whole kernel: s_nop {total}, instructions {len(asm)}")
        whole[form] = (total, len(asm))
    print("whole kernel, s_nop / instructions: " + ", ".join(f"{f} {n} / {i}" for f, (n, i) in whole.items()))
    assert whole["m0"][0] < whole["control"][0], f"the m0= form saves no s_nop over the control: {whole}"


def run_demo() -> bool:
    a = torch.randint(-(2**31), 2**31 - 1, (N,), dtype=torch.int32).cuda()
    outs = {}
    for form in FORMS:
        out = torch.zeros(N, dtype=torch.int32).cuda()
        build(form)(a, out, stream=torch.cuda.Stream())
        torch.cuda.synchronize()
        outs[form] = out
        print(f"{form}: output equals input: {torch.equal(out, a)}")
    return all(torch.equal(out, a) for out in outs.values())


if __name__ == "__main__":
    compile_demo()
    if not torch.cuda.is_available():
        print("No device: compiled only.")
        sys.exit(0)
    ok = run_demo()
    print("Result correct:", ok)
    sys.exit(0 if ok else 1)
