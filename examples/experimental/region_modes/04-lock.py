# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""A changed order or register is caught: ``lock=True`` keeps what a region emitted in the lock file beside the
source, ``04-lock.py.regions.lock``, and a compile whose region differs from it is refused. A change of only the
waits, nops and copies the compiler added is told by a ``flydsl.RegionWarning``, and the compile goes on.

Run: ``python3 examples/experimental/region_modes/04-lock.py``

Look at:

- ``the lock``: the section of region "tile". ``v[16:19]`` is a planned register and is kept as it is; ``v%2``
  and ``s%[0:3]`` are registers nobody planned and stand for values; a ``~`` line is a wait the compiler added;
- ``two rows of the table swapped``: the ``flydsl.RegionError`` names the two instructions that changed places,
  and the wait and the nop that the compiler adds differently for the swapped order;
- ``the buffers made in another order``: an edit outside the regions that only moves the buffers to other
  scalar registers. Region "tile" (``lock=True``) still matches its lock, region "store" (``lock="literal"``,
  every register kept as it is) is refused;
- ``a nop written between the two regions``: an edit outside the regions that changes only what the compiler
  adds inside region "store" (its nop is no longer needed). The instructions are the locked ones: the
  ``flydsl.RegionWarning`` names the change, and the kernel is compiled;
- the last two lines: the commands that write the lock again, after a change that is meant.
"""

import os
import re
import sys
import warnings

import torch

import flydsl
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler import region_report as rr
from flydsl.experimental import register_allocation as reg

BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 4

#   LA(m)    buffer_load: row atom m of A -> the A fragment
#   LB(n)    buffer_load: row atom n of B -> the B fragment
#   M(m,n)   MFMA:        C[m,n] += A[m] * B[n]
TABLE = "LA(0) LB(0) M(0,0) LA(1) M(1,0) LB(1) M(0,1) M(1,1)"
SWAPPED = "LA(0) LB(0) LA(1) M(0,0) M(1,0) LB(1) M(0,1) M(1,1)"  # M(0,0) and LA(1): the result is the same
C_AT = 16  # the accumulators are placed in v16 to v31: the planned registers of the lock

# What the kernel is traced with. A lock section is named by the kernel, the region, the target, the types of the
# arguments and the constants the kernel function closes over. This table is none of them: it is read from the
# module while the kernel is traced, so a variant is, to the lock, the region of the kernel as it stands.
_traced = {"table": TABLE, "buffers": "ABC", "between": None}


def buffer_tensors(order, **tensors):
    """The buffer tensors of A, B and C, made in ``order``: with another order they get other scalar registers."""
    made = {name: fx.rocdl.make_buffer_tensor(tensors[name]) for name in order}
    return made["A"], made["B"], made["C"]


def one_atom_views(src_A, dst_A, src_B, dst_B, frag_A, frag_B, frag_C):
    """The operands of every step, sliced once: a copy of one atom is one load, a gemm of three is one MFMA."""
    view = {}
    for i in range(2):
        view[f"LA({i})"] = (src_A[None, i, 0], dst_A[None, i, 0])
        view[f"LB({i})"] = (src_B[None, i, 0], dst_B[None, i, 0])
        for j in range(2):
            view[f"M({i},{j})"] = (frag_C[(None, 0), i, j], frag_A[None, i, 0], frag_B[None, j, 0])
    return view


def one_atom_stores(src_C, dst_C):
    """The store of C as one copy per atom (a value), in the order the expansion of a single copy of C takes: a
    copy of several atoms in a manual region is a ``flydsl.RegionWarning``, as the region places none of them."""
    return ((src_C[(None, k), i, j], dst_C[(None, k), i, j]) for j in range(2) for i in range(2) for k in range(4))


def emit(table, view, mma_atom, copy_atom):
    """One call per step, in the order of the table."""
    for step in table.split():
        if step.startswith("M"):
            c, a, b = view[step]
            fx.gemm(mma_atom, c, a, b, c)
        else:
            fx.copy(copy_atom, *view[step])


@flyc.kernel
def tile_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
    tid = fx.thread_idx.x
    A, B, C = buffer_tensors(_traced["buffers"], A=A, B=B, C=C)
    mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 4, fx.Float32))
    tiled_mma = fx.make_tiled_mma(mma_atom, fx.make_layout((2, 2, 1), (1, 2, 0)))
    thr_mma = tiled_mma.thr_slice(tid)
    copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
    thr_copy_A = fx.make_tiled_copy_A(copy_atom, tiled_mma).get_slice(tid)
    thr_copy_B = fx.make_tiled_copy_B(copy_atom, tiled_mma).get_slice(tid)
    thr_copy_C = fx.make_tiled_copy_C(copy_atom, tiled_mma).get_slice(tid)

    frag_A = thr_mma.make_fragment_A(A)
    frag_B = thr_mma.make_fragment_B(B)
    frag_C = thr_mma.make_fragment_C(C)
    reg.register_place(frag_C, reg.rocdl.VGPR32, start_idx=C_AT)
    src_A, dst_A = thr_copy_A.partition_S(A), thr_copy_A.retile(frag_A)
    src_B, dst_B = thr_copy_B.partition_S(B), thr_copy_B.retile(frag_B)
    view = one_atom_views(src_A, dst_A, src_B, dst_B, frag_A, frag_B, frag_C)  # sliced before the regions
    src_C, dst_C = thr_copy_C.retile(frag_C), thr_copy_C.partition_S(C)
    frag_C.fill(0)

    with fx.region("tile", mode="manual", lock=True):  # unplanned registers are compared as values
        emit(_traced["table"], view, mma_atom, copy_atom)
    if _traced["between"] is not None:
        fx.rocdl.s_nop(_traced["between"])  # outside both regions
    with fx.region("store", mode="manual", lock="literal"):  # every register is compared as emitted
        for src, dst in one_atom_stores(src_C, dst_C):  # each sliced just before its copy, as the expansion does
            fx.copy(copy_atom, src, dst, pred=None)


@flyc.jit
def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
    # Static layouts: the address of a load is a constant offset, and the regions hold little but their steps.
    A = fx.Tensor(fx.make_view(fx.get_iter(A), fx.make_layout((BLOCK_M, BLOCK_K), (BLOCK_K, 1))))
    B = fx.Tensor(fx.make_view(fx.get_iter(B), fx.make_layout((BLOCK_N, BLOCK_K), (BLOCK_K, 1))))
    C = fx.Tensor(fx.make_view(fx.get_iter(C), fx.make_layout((BLOCK_M, BLOCK_N), (BLOCK_N, 1))))
    tile_kernel(A, B, C).launch(grid=(1, 1, 1), block=(256, 1, 1), stream=stream)


def _report(**variant):
    """The region report of the kernel traced with ``variant``, compiled on host tensors (they stand for the
    arguments); the ``flydsl.RegionError`` if the compile is refused."""
    kept = dict(_traced)
    _traced.update(variant)
    try:
        host = [torch.zeros(shape) for shape in ((BLOCK_M, BLOCK_K), (BLOCK_N, BLOCK_K), (BLOCK_M, BLOCK_N))]
        (report,) = flyc.compile(launch, *host, compile_only=True).region_reports().values()
        return report
    except flydsl.RegionError as error:
        return error
    finally:
        _traced.update(kept)


def _code(report, name):
    return [entry["asm"] for region in report["regions"] if region.get("name") == name for entry in region["listing"]]


def compile_demo() -> None:
    lock = rr.lock_file(__file__)
    if os.environ.get("FLYDSL_REGION_LOCK") == "update":
        # Under update a compile records its regions and compares nothing. Only the kernel as it stands is
        # compiled then: each variant below would be recorded over it.
        assert isinstance(_report(), dict), "the kernel as it stands does not compile"
        print(f"FLYDSL_REGION_LOCK=update is set: {lock.name} was recorded, nothing was compared.")
        print("Run again without it for the comparisons.")
        return

    report = _report()
    assert isinstance(report, dict), f"the kernel as it stands is refused:\n{report}"
    key = {region["name"]: region["lock_key"] for region in report["regions"]}
    section = rr.read_lock(lock)[key["tile"]]
    print(f"== the lock: {lock.name}, section [{key['tile']}], {len(section)} lines; the kernel matches it")
    print("\n".join(section[:9] + ["..."]))
    named = [text in "\n".join(section) for text in ("v[16:19]", "v%2", "s%[0:3]", "\n~ s_waitcnt")]
    assert all(named), f"the section lacks a planned register, a value register or an added wait:\n{section}"

    print("\n== two rows of the table swapped: M(0,0) and LA(1)")
    error = _report(table=SWAPPED)
    assert isinstance(error, flydsl.RegionError), "the swapped table compiled against the lock"
    message = str(error).split("\n\n")[0]
    print(message)
    assert message.startswith("region lock check failed") and f"[{key['tile']}]" in message, "not the lock of tile"
    (swapped,) = [line for line in message.splitlines() if "swapped: positions" in line]
    assert "v_mfma" in swapped and "buffer_load" in swapped, f"the error does not name the two instructions: {swapped}"
    added = dict(re.findall(r"\[(\S+)\] what the compiler added changed.*\n((?:  .*(?:\n|$))+)", message))
    assert "s_waitcnt" in added.get(key["tile"], "") and "s_nop" in added.get(key["store"], ""), added

    print("\n== the buffers made in another order (C, B, A): other scalar registers")
    error = _report(buffers="CBA")
    assert isinstance(error, flydsl.RegionError), 'the register change compiled against the lock="literal" section'
    message = str(error).split("\n\n")[0]
    locked, traced = _code(report, "tile"), _code(error.report, "tile")
    moved = [f"{a}  ->  {b}" for a, b in zip(locked, traced) if a != b]
    assert moved and len(locked) == len(traced), 'the edit changed no register of region "tile": nothing to show'
    scalar = re.compile(r"\bs\[\d+:\d+\]")
    assert all(scalar.sub("s[]", a) == scalar.sub("s[]", b) for a, b in zip(locked, traced)), "not only s registers"
    assert key["tile"] not in message, f'region "tile" (lock=True) is refused for a change of registers:\n{message}'
    print(f'region "tile", lock=True: matches its lock, with other registers in {len(moved)} instructions, as')
    print("  " + moved[0])
    assert f"[{key['store']}]" in message and "operands changed" in message, message
    print('region "store", lock="literal": refused')
    print("\n".join(message.splitlines()[:3] + ["..."]))

    print("\n== a nop written between the two regions: fx.rocdl.s_nop(1), outside both")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", flydsl.RegionWarning)
        edited = _report(between=1)
    assert isinstance(edited, dict), f"an edit that changes only what the compiler adds is refused:\n{edited}"
    (told,) = [str(w.message) for w in caught if issubclass(w.category, flydsl.RegionWarning)]
    print("flydsl.RegionWarning, and the kernel is compiled:")
    lines = told.splitlines()
    print("\n".join(lines[:4] + ["..."] * (len(lines) > 4)))
    assert told.startswith("region lock: what the compiler added changed") and f"[{key['store']}]" in told, told
    assert f"[{key['tile']}]" not in told and "- s_nop" in told, told

    print("\n== to write the lock again after a change that is meant: once per target it has a section for, no device")
    for arch in ("gfx942", "gfx950"):
        command = f"HIP_VISIBLE_DEVICES= FLYDSL_GPU_ARCH={arch} FLYDSL_REGION_LOCK=update python3"
        print(command, "examples/experimental/region_modes/04-lock.py")


def run_demo() -> bool:
    a = torch.randn(BLOCK_M, BLOCK_K, dtype=torch.float32).cuda()
    b = torch.randn(BLOCK_N, BLOCK_K, dtype=torch.float32).cuda()
    c = torch.zeros(BLOCK_M, BLOCK_N, dtype=torch.float32).cuda()
    launch(a, b, c, stream=torch.cuda.Stream())
    torch.cuda.synchronize()
    return torch.allclose(c, a @ b.T, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    compile_demo()
    if not torch.cuda.is_available():
        print("No device: compiled only.")
        sys.exit(0)
    ok = run_demo()
    print("Result correct:", ok)
    sys.exit(0 if ok else 1)
