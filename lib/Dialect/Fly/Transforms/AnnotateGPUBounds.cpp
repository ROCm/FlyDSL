// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors
//
// Annotate gpu.thread_id and gpu.block_dim ops, and with `annotate-grid` also
// gpu.block_id and gpu.grid_dim, with the `upper_bound` implied by the launch limits of
// the gpu.module targets (GPUTargetInfoAttrInterface).

#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/TypeSwitch.h"

#include "flydsl/Dialect/Fly/IR/FlyDialect.h"
#include "flydsl/Dialect/Fly/Transforms/Passes.h"

#include <algorithm>
#include <limits>
#include <optional>

using namespace mlir;
using namespace mlir::fly;

namespace mlir {
namespace fly {
#define GEN_PASS_DEF_FLYANNOTATEGPUBOUNDSPASS
#include "flydsl/Dialect/Fly/Transforms/Passes.h.inc"
} // namespace fly
} // namespace mlir

namespace {

template <typename OpTy>
void annotateDimension(OpTy op, gpu::DimensionKind kind, ArrayAttr targets, Builder &builder) {
  gpu::Dimension dim = op.getDimension();
  if (gpu::getKnownDimensionSizeAround(op, kind, dim))
    return;

  if (kind == gpu::DimensionKind::Grid &&
      !gpu::getKnownDimensionSizeAround(op, gpu::DimensionKind::Block, dim))
    return;

  auto func = dyn_cast_or_null<gpu::GPUFuncOp>(
      op->template getParentOfType<gpu::GPUFuncOp, gpu::LaunchOp>());
  uint32_t limit = 0;
  for (Attribute target : targets) {
    auto info = dyn_cast<GPUTargetInfoAttrInterface>(target);
    if (!info)
      return;
    auto bound = info.getMaxDimensionSize(dim, kind, func);
    if (!bound)
      return;
    limit = std::max(limit, *bound);
  }

  // Upstream gpu index ops already assume uint32_t max (kMaxDim) when unannotated.
  uint64_t current = std::numeric_limits<uint32_t>::max();
  if (std::optional<APInt> existing = op.getUpperBound())
    current = std::min(current, existing->getZExtValue());
  if (limit < current)
    op.setUpperBoundAttr(builder.getIndexAttr(limit));
}

class FlyAnnotateGPUBoundsPass
    : public mlir::fly::impl::FlyAnnotateGPUBoundsPassBase<FlyAnnotateGPUBoundsPass> {
public:
  using mlir::fly::impl::FlyAnnotateGPUBoundsPassBase<
      FlyAnnotateGPUBoundsPass>::FlyAnnotateGPUBoundsPassBase;

  void runOnOperation() override {
    gpu::GPUModuleOp module = getOperation();
    ArrayAttr targets = module.getTargetsAttr();
    if (!targets)
      return;
    Builder builder(&getContext());

    module.getBodyRegion().walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (isa<gpu::GPUModuleOp>(op))
        return WalkResult::skip();
      llvm::TypeSwitch<Operation *>(op)
          .Case<gpu::ThreadIdOp, gpu::BlockDimOp>([&](auto indexOp) {
            annotateDimension(indexOp, gpu::DimensionKind::Block, targets, builder);
          })
          .Case<gpu::BlockIdOp, gpu::GridDimOp>([&](auto indexOp) {
            if (annotateGrid)
              annotateDimension(indexOp, gpu::DimensionKind::Grid, targets, builder);
          });
      return WalkResult::advance();
    });
  }
};

} // namespace
