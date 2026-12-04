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

def FlyROCDLSplitF4WmmaPass : Pass<"fly-rocdl-split-f4-wmma", "gpu::GPUModuleOp"> {
  let summary = "Split 32x16x128 f4 WMMA into two 16x16x128 f8f6f4 WMMA where unsupported";
  let description = [{
    On a gfx125x chip whose #rocdl.target lacks `wmma-f4-insts` (gfx1250-strict),
    rewrites `rocdl.wmma.scale{,16}.f32.32x16x128.f4` into two
    `rocdl.wmma.scale{,16}.f32.16x16x128.f8f6f4` with FP4 A and B, one per
    16-row half of A and C/D. Without it LLVM only prints "requires target
    feature" and drops the matmul.

    Half h takes A dwords and C floats [h*n/2, (h+1)*n/2). B, both scale
    operands, both scale formats and the C modifier are shared. The 32-row A
    scale VGPR holds one row per lane, so half h selects its row h (ROW0 /
    ROW1). The B scale select is kept from the original op. Reuse flags are
    dropped, as the halves read different A.

    Run inside `gpu.module(...)` after `convert-gpu-to-rocdl`.
  }];
  let dependentDialects = [
    "LLVM::LLVMDialect",
    "ROCDL::ROCDLDialect"
  ];
}

#endif // FLYROCDL_PASSES
