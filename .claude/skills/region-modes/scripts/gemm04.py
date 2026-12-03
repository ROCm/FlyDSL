# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""The community preshuffle GEMM example as a harness case.

The case file is generated from examples/04-preshuffle_gemm.py of this
repository: the kernel and launcher are taken verbatim, the module-level driver
is replaced by functions, and a variant is a list of exact text substitutions
(all but `slow` keep the kernel's line numbers). The `hints` variant compiles to
the same code object as the unmodified example.

Case protocol (any file given to run_arm.py with --case file:<path> follows it):
    JIT                       the @flyc.jit launcher
    make_inputs(seed) -> dict tensors on the GPU; dict["args"] are the launcher's positional arguments
    output(inputs) -> tensor  the result compared bit for bit
    reference_ok(inputs) -> (bool, float)   optional: tolerance check against a host reference
"""

from pathlib import Path

DRIVER_START = "A = torch.randn(M, K, dtype=torch.float16).cuda()\n"

# name -> [(exact text in the example, replacement)], each must match exactly once.
VARIANTS = {
    # the example as it is: IGLP group-barrier hints plus the closing sched_barrier(0)
    "hints": [],
    # hot_loop_scheduler() not called: no group-barrier hint, no sched_barrier
    "nohints": [("        hot_loop_scheduler()\n", "        pass\n")],
    # positive control, wrong kernel: the last K block is never accumulated
    "wrong": [("    run_pipeline_stage(read_stage=1, next_k=None, read_next=False)\n", "    pass\n")],
    # positive control for bit-identity: the two K blocks of a stage are accumulated in the other
    # order. Still a correct GEMM within the example's tolerance, but not the same rounding.
    "reorder": [
        (
            "        for block_k_iter in fx.range_constexpr(BLOCK_K // 32):\n",
            "        for block_k_iter in fx.range_constexpr(BLOCK_K // 32 - 1, -1, -1):\n",
        )
    ],
    # positive control for the timing protocol: same result, but every pipeline stage waits for its
    # prefetch loads before the first MFMA. (A doubled fx.gpu.barrier() does not work as a control:
    # MLIR canonicalize removes the second one and the code object is byte-identical.)
    "slow": [
        (
            "                soffset=next_k * gB_k_stride,\n            )\n",
            "                soffset=next_k * gB_k_stride,\n            )\n"
            "            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)\n",
        )
    ],
}

FOOTER = """

# --- harness footer: the example's driver, as functions (same shapes, same calls) ---
def make_inputs(seed=0):
    torch.manual_seed(seed)
    A = torch.randn(M, K, dtype=torch.float16).cuda()
    B = torch.randn(N, K, dtype=torch.float16).cuda()
    C = torch.zeros(M, N, dtype=torch.float16).cuda()
    preshuffle_B = shuffle_weight(B, layout=(16, 16))
    tA = flyc.from_dlpack(A).mark_layout_dynamic(leading_dim=1, divisibility=16)
    tC = flyc.from_dlpack(C).mark_layout_dynamic(leading_dim=1, divisibility=16)
    return {"A": A, "B": B, "C": C, "args": (tA, preshuffle_B, tC, torch.cuda.current_stream())}


JIT = preshuffle_gemm


def output(inputs):
    return inputs["C"]


def reference_ok(inputs):
    expected = (inputs["A"] @ inputs["B"].T).to(torch.float32)
    diff = (inputs["C"].to(torch.float32) - expected).abs()
    violation = (diff - (1e-3 + 1e-3 * expected.abs())).max().item()
    return violation <= 0, violation
"""


def example_path() -> Path:
    # <repo>/.claude/skills/region-modes/scripts/gemm04.py -> <repo>/examples/04-preshuffle_gemm.py
    return Path(__file__).resolve().parents[4] / "examples" / "04-preshuffle_gemm.py"


def generate(variant: str, out_dir: Path) -> Path:
    """Write the case file for a variant and return its path."""
    src = example_path().read_text()
    if src.count(DRIVER_START) != 1:
        raise SystemExit("gemm04: the example's driver start line was not found exactly once")
    body = src[: src.index(DRIVER_START)]
    for old, new in VARIANTS[variant]:
        if body.count(old) != 1:
            raise SystemExit(f"gemm04: variant {variant!r}: line {old!r} matches {body.count(old)} times, expected 1")
        body = body.replace(old, new)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"gemm04_{variant}.py"
    path.write_text(body + FOOTER)
    return path
