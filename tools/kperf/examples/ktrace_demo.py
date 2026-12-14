"""FlyDSL KTRACE example for `./kperf.sh run --quick -- python examples/ktrace_demo.py`."""

import argparse

import torch
from kperf import ktrace

import flydsl.compiler as flyc
import flydsl.expr as fx

ROWS = 512
COLUMNS = 256
TILE = 64


@flyc.kernel
def scale_sum_kernel(src: fx.Tensor, dst: fx.Tensor, scale: fx.Float32):
    lane = fx.thread_idx.x
    row = fx.block_idx.x

    with ktrace.range("prologue"):
        acc = fx.Float32(0.0)

    with ktrace.range("mainloop"):
        for tile in fx.range(0, COLUMNS // TILE, 1):
            col = tile * TILE + lane
            acc = acc + src[row, col] * scale

    ktrace.mark("store", row)  # `row` appears as the event payload in the report.
    dst[row, lane] = acc


@flyc.jit
def launch(src: fx.Tensor, dst: fx.Tensor, scale: fx.Float32):
    scale_sum_kernel(src, dst, scale).launch(grid=(ROWS, 1, 1), block=(TILE, 1, 1))


parser = argparse.ArgumentParser(description="Trace named phases of a FlyDSL kernel")
parser.add_argument(
    "--all-blocks",
    action="store_true",
    help="record KTRACE events for every workgroup (useful for an ATT report)",
)
args = parser.parse_args()

src = torch.ones(ROWS, COLUMNS, dtype=torch.float32, device="cuda")
dst = torch.zeros(ROWS, TILE, dtype=torch.float32, device="cuda")

# The capture must surround the traced specialization's first compilation and launch.
# The default limits standalone output to one workgroup. For a report, tracing
# every workgroup makes it more likely that a mark matches the selected ATT CU.
blocks = None if args.all_blocks else (0, 0, 0)
with ktrace.capture("scale_sum", blocks=blocks) as trace:
    launch(src, dst, fx.Float32(2.0))

print(trace.summary())
