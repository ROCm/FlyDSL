// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors
//
// Set the operand-reuse hints of every MMA atom call that leaves them to inference.

#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Pass/Pass.h"

#include "flydsl/Dialect/Fly/IR/FlyDialect.h"
#include "flydsl/Dialect/FlyROCDL/Transforms/Passes.h"
#include "flydsl/Dialect/FlyROCDL/Utils/MmaOperandReuse.h"

using namespace mlir;
using namespace mlir::fly;

namespace mlir {
namespace fly_rocdl {
#define GEN_PASS_DEF_FLYROCDLINFERWMMAREUSEPASS
#include "flydsl/Dialect/FlyROCDL/Transforms/Passes.h.inc"
} // namespace fly_rocdl
} // namespace mlir

namespace {

/// The A and B operands of an MMA atom call, in either of its two forms. A group is more
/// than one value when the form takes a scale beside the matrix; the whole group has to
/// match, because only the matrix half of the hint's effect is documented.
struct Operands {
  Value atom;
  ValueRange a, b;
};

std::optional<Operands> mmaOperands(Operation *op) {
  if (auto call = dyn_cast<MmaAtomCall>(op))
    return Operands{call.getMmaAtom(), call.getA(), call.getB()};
  if (auto call = dyn_cast<MmaAtomCallSSA>(op))
    return Operands{call.getMmaAtom(), call.getA(), call.getB()};
  return std::nullopt;
}

/// Whether `op` can run MMA instructions the walk does not see, which would sit between
/// the calls around it. A region holds its own blocks, and a call runs another function.
bool hidesInstructions(Operation *op) {
  return op->getNumRegions() != 0 || isa<CallOpInterface>(op);
}

/// An SSA operand is the same data in the same registers wherever it is used, so two calls
/// reading one value read one set of registers. A memref operand is only the same *address*:
/// the data behind it can be written between the two calls, so those are left alone.
bool readsRegisters(ValueRange group) {
  return llvm::none_of(group, [](Value v) { return isa<fly::MemRefType>(v.getType()); });
}

class FlyROCDLInferWmmaReusePass
    : public fly_rocdl::impl::FlyROCDLInferWmmaReusePassBase<FlyROCDLInferWmmaReusePass> {
public:
  using fly_rocdl::impl::FlyROCDLInferWmmaReusePassBase<
      FlyROCDLInferWmmaReusePass>::FlyROCDLInferWmmaReusePassBase;

  void runOnOperation() override {
    getOperation()->walk([&](Block *block) {
      std::optional<Operands> before;
      for (Operation &op : *block) {
        auto operands = mmaOperands(&op);
        if (!operands) {
          if (hidesInstructions(&op))
            before = std::nullopt;
          continue;
        }
        // The hint says "the WMMA before me reads this same operand". The two calls have
        // to be the same instruction, which the atom's type decides -- and the scale of a
        // scaled form rides in the atom's state when it is not passed beside the matrix,
        // so the same atom *value* is what makes both the instruction and the scale match.
        bool sameInstruction = before && before->atom == operands->atom;
        if (fly_rocdl::mmaOpTakesOperandReuse(operands->atom.getType())) {
          // Only a hint that is on gets written: absent already lowers to off, so a call
          // that gains nothing keeps the IR it has today.
          auto infer = [&](StringRef name, ValueRange mine, ValueRange its) {
            if (llvm::equal(mine, its) && readsRegisters(mine) && !op.hasAttr(name))
              op.setAttr(name, BoolAttr::get(&getContext(), true));
          };
          if (sameInstruction) {
            infer("reuseA", operands->a, before->a);
            infer("reuseB", operands->b, before->b);
          }
        }
        before = operands;
      }
    });
  }
};

} // namespace
