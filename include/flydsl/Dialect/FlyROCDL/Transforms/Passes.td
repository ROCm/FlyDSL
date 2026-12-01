// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors

#ifndef FLYROCDL_PASSES
#define FLYROCDL_PASSES

include "mlir/Pass/PassBase.td"

def FlyROCDLExpandOpsPass : Pass<"fly-rocdl-expand-ops"> {
  let summary = "Expand fly_rocdl target specific ops into the ops";
  let dependentDialects = [
    "arith::ArithDialect",
    "scf::SCFDialect",
    "mlir::fly::FlyDialect"
  ];
}

def FlyROCDLClusterAttrPass : Pass<"fly-rocdl-cluster-attr"> {
  let summary = "Inject amdgpu-cluster-dims into llvm.func passthrough";
  let description = [{
    Converts the `rocdl.cluster_dims` discardable attribute on `llvm.func`
    into an LLVM IR `passthrough` entry containing `amdgpu-cluster-dims`.

    This is a hack to work around the upstream ROCDL dialect not supporting
    cluster_dims translation.  Run this pass inside `gpu.module(...)` after
    `convert-gpu-to-rocdl` so that `llvm.func` ops already exist -- it rewrites
    an attribute on those, and so is not part of the Fly -> ROCDL conversion.
  }];
  let dependentDialects = [
    "LLVM::LLVMDialect"
  ];
}

def FlyROCDLInferWmmaReusePass : Pass<"fly-rocdl-infer-wmma-reuse"> {
  let summary = "Set the operand-reuse hints an MMA atom call leaves to inference";
  let description = [{
    An MMA atom call whose `reuseA` / `reuseB` is absent asks for the hint to be
    inferred; one that carries the attribute is left as written. The hint says
    "the WMMA issued before me reads this same operand, so it need not be read
    again", so this sets it when the preceding MMA call of the same block uses
    the same atom value and the same operand. The first call of a block never
    carries it: what runs before the block is not known here.

    Only a hint that is on is written. Absent already lowers to off, so a call
    that gains nothing keeps the IR it has today.

    An SSA operand is the same data in the same registers wherever it is used, so
    comparing values is enough. A memref operand names an address whose contents
    can change between the two calls, so those calls are left alone.

    The hint is named for the matrix, but what it lets the hardware skip beyond
    that is not documented, so anything that comes with the matrix has to match
    too: the whole operand group where a scale is passed beside the matrix, and
    the atom value itself where the scale rides in the atom's state instead.

    **This assumes the WMMA instructions keep their order, and by default they do
    not.** The hint describes the final instruction stream, while this runs long
    before it exists; the backend schedules two independent WMMAs in whatever order
    it likes. Compiling this repo's gfx1250 kernel tests with the pass on shows what
    that costs: of 9068 hints it wrote, 1123 ended up on an instruction whose
    predecessor reads another operand -- a pair swapped, or another run's WMMA
    scheduled in between.

    That is why the pass is off by default. The reordering is the two machine
    schedulers together: with only the pre-RA one the same kernels contradict 8 of
    888 hints, with only the post-RA one none at all, and with both 219 -- the
    pre-RA schedule is what gives the post-RA one room to move WMMAs. A kernel that
    turns both off pins the order and can switch the pass on with the
    `infer_wmma_operand_reuse` compile hint; anything else should write the hints it
    wants on the calls themselves. Placing them after scheduling, in the backend, is
    the only way to get them right in general.

    Run after `fly-promote-regmem-to-vectorssa`, which turns the register operands
    into SSA values, and before `convert-fly-to-rocdl`, which reads the attributes.
  }];
  let dependentDialects = ["mlir::fly::FlyDialect"];
}

#endif // FLYROCDL_PASSES
