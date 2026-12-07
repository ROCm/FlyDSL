// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors
//
// Split each rocdl.wmma.scale{,16}.f32.32x16x128.f4 into two
// rocdl.wmma.scale{,16}.f32.16x16x128.f8f6f4 with FP4 operands on a gfx125x chip without
// wmma-f4-insts (gfx1250-strict). Run inside gpu.module() AFTER convert-gpu-to-rocdl.
//
// LLVM has no lowering for the 32x16x128 f4 intrinsics on such a chip: it only prints
// "requires target feature 'wmma-f4-insts'" and emits the kernel without the matmul. The
// split is the one llvm/llvm-project#246606 proposes, except that the B scale select is
// kept from the original op instead of being forced to ROW0: B is 16 wide in both forms, so
// its scale VGPR can hold the scales of two B tiles and the select picks one; forcing ROW0
// reads the other tile's scales.

#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/TypeSwitch.h"

#include "flydsl/Dialect/FlyROCDL/IR/Dialect.h"
#include "flydsl/Dialect/FlyROCDL/Transforms/Passes.h"

using namespace mlir;

namespace mlir {
namespace fly_rocdl {
#define GEN_PASS_DEF_FLYROCDLSPLITF4WMMAPASS
#include "flydsl/Dialect/FlyROCDL/Transforms/Passes.h.inc"
} // namespace fly_rocdl
} // namespace mlir

namespace {

/// Whether the gpu.module's single #rocdl.target is a gfx1250 sub-stepping LLVM knows to
/// lack wmma-f4-insts. The 16x16x128 f8f6f4 replacement exists on every gfx1250 variant.
bool needsSplit(gpu::GPUModuleOp module) {
  ArrayAttr targets = module.getTargetsAttr();
  if (!targets || targets.size() != 1)
    return false;
  auto target = dyn_cast<ROCDL::ROCDLTargetAttr>(targets[0]);
  if (!target || !target.getChip().starts_with("gfx1250-"))
    return false;
  std::optional<bool> hasF4 = fly_rocdl::targetHasFeature(target, "wmma-f4-insts");
  return hasF4 && !*hasF4;
}

/// Elements [half * n/2, (half + 1) * n/2) of the n-element vector `v`.
Value takeHalf(OpBuilder &builder, Location loc, Value v, int half) {
  int64_t n = cast<VectorType>(v.getType()).getNumElements() / 2;
  SmallVector<int32_t> mask;
  for (int64_t i = 0; i < n; ++i)
    mask.push_back(static_cast<int32_t>(half * n + i));
  return LLVM::ShuffleVectorOp::create(builder, loc, v, v, mask);
}

template <typename HalfOp, typename F4Op> LogicalResult split(F4Op op) {
  auto aTy = dyn_cast<VectorType>(op.getA().getType());
  auto cTy = dyn_cast<VectorType>(op.getC().getType());
  if (!aTy || !cTy || aTy.getNumElements() % 2 || cTy.getNumElements() % 2)
    return op.emitOpError("needs even-length vector A and C to split into 16x16x128 halves");
  // The 32-row A scale VGPR holds one row per lane; the halves select its rows 0:15 and
  // 16:31. ROW1 on the 32-row op has no such mapping.
  if (op.getScaleAType() != ROCDL::WMMAMatrixScale::row0)
    return op.emitOpError("cannot split into 16x16x128 halves with scaleAType = row1");

  OpBuilder builder(op);
  Location loc = op.getLoc();
  auto halfCTy = VectorType::get({cTy.getNumElements() / 2}, cTy.getElementType());
  SmallVector<Value, 2> halves;
  for (int half = 0; half < 2; ++half) {
    Value a = takeHalf(builder, loc, op.getA(), half);
    Value c = takeHalf(builder, loc, op.getC(), half);
    halves.push_back(HalfOp::create(builder, loc, halfCTy, ROCDL::MatrixFormat::fp4_e2m1, a,
                                    ROCDL::MatrixFormat::fp4_e2m1, op.getB(), op.getModC(), c,
                                    static_cast<ROCDL::WMMAMatrixScale>(half), op.getFmtScaleA(),
                                    op.getScaleA(), op.getScaleBType(), op.getFmtScaleB(),
                                    op.getScaleB(),
                                    /*reuseA=*/false, /*reuseB=*/false)
                         .getResult());
  }
  SmallVector<int32_t> concat;
  for (int64_t i = 0; i < cTy.getNumElements(); ++i)
    concat.push_back(static_cast<int32_t>(i));
  Value result = LLVM::ShuffleVectorOp::create(builder, loc, halves[0], halves[1], concat);
  op.getResult().replaceAllUsesWith(result);
  op.erase();
  return success();
}

class FlyROCDLSplitF4WmmaPass
    : public mlir::fly_rocdl::impl::FlyROCDLSplitF4WmmaPassBase<FlyROCDLSplitF4WmmaPass> {
public:
  using mlir::fly_rocdl::impl::FlyROCDLSplitF4WmmaPassBase<
      FlyROCDLSplitF4WmmaPass>::FlyROCDLSplitF4WmmaPassBase;

  void runOnOperation() override {
    if (!needsSplit(getOperation()))
      return;
    SmallVector<Operation *> ops;
    getOperation()->walk([&](Operation *op) {
      if (isa<ROCDL::wmma_scale_f32_32x16x128_f4, ROCDL::wmma_scale16_f32_32x16x128_f4>(op))
        ops.push_back(op);
    });
    for (Operation *op : ops) {
      LogicalResult result = TypeSwitch<Operation *, LogicalResult>(op)
                                 .Case([](ROCDL::wmma_scale_f32_32x16x128_f4 f4) {
                                   return split<ROCDL::wmma_scale_f32_16x16x128_f8f6f4>(f4);
                                 })
                                 .Case([](ROCDL::wmma_scale16_f32_32x16x128_f4 f4) {
                                   return split<ROCDL::wmma_scale16_f32_16x16x128_f8f6f4>(f4);
                                 });
      if (failed(result))
        return signalPassFailure();
    }
  }
};

} // namespace
