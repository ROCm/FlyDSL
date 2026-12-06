// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025 FlyDSL Project Contributors

#include "mlir/Analysis/DataFlow/ConstantPropagationAnalysis.h"
#include "mlir/Analysis/DataFlow/DeadCodeAnalysis.h"
#include "mlir/Analysis/DataFlow/SparseAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/RegionGraphTraits.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Transforms/CSE.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"

#include "flydsl/Dialect/Fly/IR/FlyDialect.h"
#include "flydsl/Dialect/Fly/Transforms/Passes.h"
#include "flydsl/Dialect/Fly/Utils/PointerUtils.h"

#include <limits>
#include <numeric>
#include <optional>
#include <utility>

using namespace mlir;
using namespace mlir::fly;

namespace llvm {

template <> struct DenseMapInfo<mlir::fly::MakePtrOp> {
  static unsigned getHashValue(mlir::fly::MakePtrOp op) {
    return DenseMapInfo<void *>::getHashValue(op.getAsOpaquePointer());
  }

  static bool isEqual(mlir::fly::MakePtrOp lhs, mlir::fly::MakePtrOp rhs) { return lhs == rhs; }
};

} // namespace llvm

namespace mlir {
namespace fly {
#define GEN_PASS_DEF_FLYPROMOTEREGMEMTOVECTORSSAPASS
#include "flydsl/Dialect/Fly/Transforms/Passes.h.inc"
} // namespace fly
} // namespace mlir

namespace {

using VectorValue = TypedValue<VectorType>;
/// The vector SSA value of each allocation at one point of the function. A
/// null value stands for an allocation that has no single value there: the
/// blocks that lead to the point left different values in it.
using RegMem2VectorSSAMap = DenseMap<MakePtrOp, VectorValue>;

/// The error for an access that needs the value of such an allocation.
const char *const kMergedRegMem =
    "register memory is read, or written in part, where paths that left different values in it "
    "meet (a none region with an exit and a place make such paths). fix: write the whole register "
    "memory after the place and before this access, or write it only before the none region";

/// The lanes an access covers in its allocation's vector SSA value.
struct RegAccessInfo {
  MakePtrOp makePtrOp;
  int32_t offset;
  int32_t width;
};

struct RegAllocaInfo {
  MakePtrOp makePtrOp;
  int32_t allocSize;
  Type elemTy;
  /// The width of one vector SSA lane: the element width, narrowed to cover
  /// every access in whole lanes.
  int64_t laneBits;
  VectorType vectorSSATy;
};

bool isRegValue(Value value) {
  if (auto ptrTy = dyn_cast<PointerType>(value.getType()))
    return isGenericAddressSpace<AddressSpace::Register>(ptrTy.getAddressSpace());
  if (auto memRefTy = dyn_cast<fly::MemRefType>(value.getType()))
    return isGenericAddressSpace<AddressSpace::Register>(memRefTy.getAddressSpace());
  return false;
}

bool isRegOperandOrResult(Operation *op) {
  for (Value result : op->getOpResults()) {
    if (isRegValue(result))
      return true;
  }
  for (Value operand : op->getOperands()) {
    if (isRegValue(operand))
      return true;
  }
  return false;
}

/// The bit width of the elements of a pointer, scalar or vector type.
int64_t getElemBits(Type type) {
  if (auto ptrTy = dyn_cast<PointerType>(type))
    type = ptrTy.getElemTy();
  return getElementTypeOrSelf(type).getIntOrFloatBitWidth();
}

/// Whether promotion can hold `valueType` in vector lanes: an integer or float
/// scalar, or a 1-D vector of them.
bool isLaneAccessType(Type valueType) {
  if (auto vecTy = dyn_cast<VectorType>(valueType)) {
    if (vecTy.getRank() != 1 || vecTy.isScalable())
      return false;
    valueType = vecTy.getElementType();
  }
  return isa<IntegerType, FloatType>(valueType);
}

int64_t getTotalBits(Type valueType) {
  auto vecTy = dyn_cast<VectorType>(valueType);
  return getElemBits(valueType) * (vecTy ? vecTy.getNumElements() : 1);
}

/// A register make_ptr with a static allocation size, which promotion may turn
/// into a vector SSA value.
bool isAllocaCandidate(MakePtrOp makePtrOp) {
  if (!isRegValue(makePtrOp))
    return false;
  auto allocSizeAttr = makePtrOp.getDictAttrs()->getAs<IntegerAttr>("allocSize");
  return allocSizeAttr && allocSizeAttr.getInt() > 0;
}

/// What a register pointer or view addresses: the candidate allocations it may
/// point into, and its offset there in bits, so that typed views of the same
/// storage (recast_iter) share one address space. It is resolved when it names
/// one allocation at one static offset on every path that reaches it.
class RegAddress {
public:
  /// The state of a value the analysis has not reached.
  RegAddress() = default;

  static RegAddress of(MakePtrOp root) {
    RegAddress address;
    address.initialized = true;
    address.roots.push_back(root);
    address.offset = 0;
    return address;
  }

  /// An address that is not derived from a candidate allocation.
  static RegAddress untracked() {
    RegAddress address;
    address.initialized = true;
    address.hasUntracked = true;
    return address;
  }

  bool isUninitialized() const { return !initialized; }
  ArrayRef<Operation *> getRoots() const { return roots; }

  std::optional<std::pair<MakePtrOp, int64_t>> getResolved() const {
    if (!initialized || hasUntracked || roots.size() != 1 || !offset)
      return std::nullopt;
    return std::pair<MakePtrOp, int64_t>{cast<MakePtrOp>(roots.front()), *offset};
  }

  /// This address advanced by `delta` bits; a dynamic delta loses the offset.
  RegAddress advanced(std::optional<int64_t> delta) const {
    RegAddress address = *this;
    if (address.offset && delta)
      *address.offset += *delta;
    else
      address.offset.reset();
    return address;
  }

  bool operator==(const RegAddress &rhs) const {
    return initialized == rhs.initialized && hasUntracked == rhs.hasUntracked &&
           roots == rhs.roots && offset == rhs.offset;
  }

  static RegAddress join(const RegAddress &lhs, const RegAddress &rhs) {
    if (lhs.isUninitialized())
      return rhs;
    if (rhs.isUninitialized())
      return lhs;
    RegAddress address;
    address.initialized = true;
    address.hasUntracked = lhs.hasUntracked || rhs.hasUntracked;
    std::set_union(lhs.roots.begin(), lhs.roots.end(), rhs.roots.begin(), rhs.roots.end(),
                   std::back_inserter(address.roots));
    if (lhs.offset == rhs.offset)
      address.offset = lhs.offset;
    return address;
  }

  void print(raw_ostream &os) const {
    if (!initialized) {
      os << "<uninitialized>";
      return;
    }
    os << "roots=" << roots.size() << (hasUntracked ? " untracked" : "") << " offset=";
    if (offset)
      os << *offset;
    else
      os << "?";
  }

private:
  bool initialized = false;
  bool hasUntracked = false;
  /// Sorted, so that equal sets compare equal.
  SmallVector<Operation *, 1> roots;
  std::optional<int64_t> offset;
};

/// Leaves every value an unknown constant, so that dead-code analysis takes
/// every branch and region as reachable and every op is analyzed.
class UnknownConstants
    : public dataflow::SparseForwardDataFlowAnalysis<dataflow::Lattice<dataflow::ConstantValue>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(UnknownConstants)
  using SparseForwardDataFlowAnalysis::SparseForwardDataFlowAnalysis;

  LogicalResult
  visitOperation(Operation *, ArrayRef<const dataflow::Lattice<dataflow::ConstantValue> *>,
                 ArrayRef<dataflow::Lattice<dataflow::ConstantValue> *> results) override {
    setAllToEntryStates(results);
    return success();
  }

  void setToEntryState(dataflow::Lattice<dataflow::ConstantValue> *lattice) override {
    propagateIfChanged(lattice, lattice->join(dataflow::ConstantValue::getUnknownConstant()));
  }
};

class RegAddressLattice : public dataflow::Lattice<RegAddress> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RegAddressLattice)
  using Lattice::Lattice;
};

/// Tracks register addresses through make_view, get_iter, recast_iter,
/// add_offset, select and the results and arguments of SCF regions, so that an
/// access resolves to its allocation however its address was formed.
class RegAddressAnalysis : public dataflow::SparseForwardDataFlowAnalysis<RegAddressLattice> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RegAddressAnalysis)
  using dataflow::SparseForwardDataFlowAnalysis<RegAddressLattice>::SparseForwardDataFlowAnalysis;

  LogicalResult visitOperation(Operation *op, ArrayRef<const RegAddressLattice *> operands,
                               ArrayRef<RegAddressLattice *> results) override {
    for (auto [result, lattice] : llvm::zip(op->getResults(), results)) {
      if (isRegValue(result))
        propagateIfChanged(lattice, lattice->join(transfer(op, operands)));
    }
    return success();
  }

  void setToEntryState(RegAddressLattice *lattice) override {
    propagateIfChanged(lattice, lattice->join(RegAddress::untracked()));
  }

private:
  /// The address a view, offset or recast derives from its first operand; an
  /// operand outside register memory derives no tracked address.
  static RegAddress sourceAddress(Operation *op, ArrayRef<const RegAddressLattice *> operands) {
    return isRegValue(op->getOperand(0)) ? operands[0]->getValue() : RegAddress::untracked();
  }

  static RegAddress transfer(Operation *op, ArrayRef<const RegAddressLattice *> operands) {
    return llvm::TypeSwitch<Operation *, RegAddress>(op)
        .Case([](MakePtrOp makePtrOp) {
          return isAllocaCandidate(makePtrOp) ? RegAddress::of(makePtrOp) : RegAddress::untracked();
        })
        .Case([&](AddOffsetOp addOffsetOp) {
          LeafAttr leaf = addOffsetOp.getOffset().getType().getAttr().getLeaf();
          std::optional<int64_t> delta;
          if (leaf.isStatic())
            delta = int64_t(leaf.getValue()) * getElemBits(addOffsetOp.getPtr().getType());
          return sourceAddress(op, operands).advanced(delta);
        })
        .Case<MakeViewOp, GetIterOp, RecastIterOp>(
            [&](Operation *) { return sourceAddress(op, operands); })
        .Case([&](arith::SelectOp) {
          return RegAddress::join(operands[1]->getValue(), operands[2]->getValue());
        })
        .Default([](Operation *) { return RegAddress::untracked(); });
  }
};

/// Whether `use` passes a register address on to another address (a view, a
/// recast, an offset, a select, or an SCF region value) without reading
/// through it.
bool isForwardingUse(OpOperand &use) {
  return llvm::TypeSwitch<Operation *, bool>(use.getOwner())
      .Case<MakeViewOp, GetIterOp, AddOffsetOp, arith::SelectOp, scf::ForOp, scf::WhileOp,
            scf::ConditionOp>([](Operation *) { return true; })
      .Case([](RecastIterOp recastOp) { return isRegValue(recastOp.getResult()); })
      .Case([](scf::YieldOp yieldOp) {
        return isa<scf::IfOp, scf::ForOp, scf::WhileOp>(yieldOp->getParentOp());
      })
      .Default([](Operation *) { return false; });
}

/// The value type `op` loads or stores, if it is a scalar or vector access that
/// promotion rewrites into vector SSA.
Type getAccessType(Operation *op) {
  Type valueType;
  if (auto loadOp = dyn_cast<PtrLoadOp>(op))
    valueType = loadOp.getResult().getType();
  else if (auto storeOp = dyn_cast<PtrStoreOp>(op))
    valueType = storeOp.getValue().getType();
  return valueType && isLaneAccessType(valueType) ? valueType : Type();
}

/// The pointer an access from `getAccessType` goes through.
Value getAccessPtr(Operation *op) {
  if (auto loadOp = dyn_cast<PtrLoadOp>(op))
    return loadOp.getPtr();
  return cast<PtrStoreOp>(op).getPtr();
}

int64_t getAllocBits(Operation *root) {
  auto makePtrOp = cast<MakePtrOp>(root);
  return makePtrOp.getDictAttrs()->getAs<IntegerAttr>("allocSize").getInt() *
         getElemBits(makePtrOp.getType());
}

/// Storage of bytes, such as RegisterAllocator's. When placed, it is read
/// through the registers that cover each access, so that its sub-register
/// fields can be accessed individually.
bool isByteStorage(MakePtrOp root) {
  return cast<PointerType>(root.getType()).getElemTy().isInteger(8);
}

class FlyPromoteRegMemToVectorSSAPass
    : public mlir::fly::impl::FlyPromoteRegMemToVectorSSAPassBase<FlyPromoteRegMemToVectorSSAPass> {
public:
  using mlir::fly::impl::FlyPromoteRegMemToVectorSSAPassBase<
      FlyPromoteRegMemToVectorSSAPass>::FlyPromoteRegMemToVectorSSAPassBase;

  void runOnOperation() override {
    auto moduleOp = getOperation();
    moduleOp->walk([&](gpu::GPUFuncOp funcOp) {
      if (failed(processFunction(funcOp)))
        signalPassFailure();
    });

    auto context = moduleOp->getContext();
    IRRewriter rewriter(context);
    DominanceInfo domInfo(getOperation());
    eliminateCommonSubExpressions(rewriter, domInfo, getOperation());
  }

private:
  struct Placement {
    RegisterClassAttr registerClass;
    IntegerAttr startIdx;
  };
  DenseMap<MakePtrOp, Placement> placements;
  // The register groups an allocation is a member of, one tag each.
  DenseMap<MakePtrOp, SmallVector<IntegerAttr, 1>> groupTags;
  DenseMap<MakePtrOp, RegAllocaInfo> regAllocaInfos;
  SmallVector<MakePtrOp> allocaOrder;
  const DataFlowSolver *solver = nullptr;

  LogicalResult processFunction(gpu::GPUFuncOp funcOp) {
    OpBuilder opBuilder(funcOp.getContext());

    regAllocaInfos.clear();
    allocaOrder.clear();
    placements.clear();
    groupTags.clear();

    funcOp.walk([&](MakePtrOp makePtrOp) {
      if (!isAllocaCandidate(makePtrOp))
        return;
      auto allocSizeAttr = makePtrOp.getDictAttrs()->getAs<IntegerAttr>("allocSize");
      PointerType ptrTy = cast<PointerType>(makePtrOp.getType());
      Type originElemTy = ptrTy.getElemTy();
      Type ssaElemTy = projectToLLVMCompatibleElemTy(ptrTy.getElemTy());
      regAllocaInfos.try_emplace(
          makePtrOp, RegAllocaInfo{makePtrOp, static_cast<int32_t>(allocSizeAttr.getInt()),
                                   originElemTy, getElemBits(originElemTy),
                                   VectorType::get({allocSizeAttr.getInt()}, ssaElemTy)});
      allocaOrder.push_back(makePtrOp);
    });

    SmallVector<RegisterPlaceOp> declarations;
    funcOp.walk([&](RegisterPlaceOp op) { declarations.push_back(op); });
    SmallVector<RegisterTagOp> tagDeclarations;
    funcOp.walk([&](RegisterTagOp op) { tagDeclarations.push_back(op); });

    if (allocaOrder.empty() && declarations.empty() && tagDeclarations.empty())
      return success();

    DataFlowSolver functionSolver;
    functionSolver.load<dataflow::DeadCodeAnalysis>();
    functionSolver.load<UnknownConstants>();
    functionSolver.load<RegAddressAnalysis>();
    if (failed(functionSolver.initializeAndRun(funcOp)))
      return failure();
    solver = &functionSolver;

    // A placement covers a whole allocation, which therefore has to be
    // promoted. The declarations are consumed here.
    if (failed(collectPlacements(declarations)))
      return failure();
    for (RegisterPlaceOp op : declarations)
      op.erase();

    // A register group, like a placement, covers a whole allocation.
    if (failed(collectGroupTags(tagDeclarations)))
      return failure();
    for (RegisterTagOp op : tagDeclarations)
      op.erase();

    // Register memory is lexically scoped: it is accessed only inside the
    // region that allocates it.
    bool outOfScope = false;
    funcOp.walk([&](Operation *op) {
      if (isOpTriviallyDead(op))
        return;
      for (OpOperand &use : op->getOpOperands()) {
        const RegAddress *address = getAddress(use.get());
        if (!address || isForwardingUse(use))
          continue;
        for (Operation *root : address->getRoots()) {
          if (!root->getParentRegion()->isAncestor(op->getParentRegion())) {
            op->emitOpError("register memory accessed outside the region that allocates it");
            outOfScope = true;
            break;
          }
        }
      }
    });
    if (outOfScope)
      return failure();

    // An allocation stays in memory, which LLVM still compiles, when one of its
    // addresses is not resolved to it at a static offset (a dynamic offset, or
    // different allocations or offsets on different paths), or reaches an op
    // that neither accesses nor forwards it.
    auto exclude = [&](Value value) {
      for (Operation *root : getAddress(value)->getRoots())
        regAllocaInfos.erase(cast<MakePtrOp>(root));
    };
    auto checkValue = [&](Value value) {
      if (getAddress(value) && !getAddress(value)->getResolved())
        exclude(value);
    };
    funcOp.walk([&](Operation *op) {
      for (Value result : op->getResults())
        checkValue(result);
      for (Region &region : op->getRegions()) {
        for (Block &block : region) {
          for (BlockArgument arg : block.getArguments())
            checkValue(arg);
        }
      }
      if (isOpTriviallyDead(op))
        return;
      for (OpOperand &use : op->getOpOperands()) {
        if (getAddress(use.get()) && !isForwardingUse(use) && !getAccessType(op))
          exclude(use.get());
      }
    });

    for (MakePtrOp root : allocaOrder) {
      if (placements.count(root) && !regAllocaInfos.count(root))
        return root.emitOpError("explicit register storage must be accessed only by loads and "
                                "stores at static offsets");
      if (groupTags.count(root) && !regAllocaInfos.count(root))
        return root.emitOpError("register storage in a register group must be accessed only by "
                                "loads and stores at static offsets");
    }
    llvm::erase_if(allocaOrder, [&](MakePtrOp r) { return !regAllocaInfos.count(r); });

    if (allocaOrder.empty())
      return success();

    // Promoted storage is packed: bit i of an allocation is bit i of its vector
    // SSA value, whatever the views it is accessed through. Each access covers
    // whole lanes, so the lanes narrow to the gcd of the element width and the
    // bit offset and width of every access.
    funcOp.walk([&](Operation *op) {
      Type accessType = getAccessType(op);
      auto slot = accessType ? getPromotedSlot(getAccessPtr(op)) : std::nullopt;
      if (!slot)
        return;
      RegAllocaInfo *info = getAllocaInfo(slot->first);
      info->laneBits = std::gcd(info->laneBits, std::gcd(slot->second, getTotalBits(accessType)));
    });

    // A static access outside a promoted allocation cannot index its vector.
    bool outOfBounds = false;
    funcOp.walk([&](Operation *op) {
      Type accessType = getAccessType(op);
      auto slot = accessType ? getPromotedSlot(getAccessPtr(op)) : std::nullopt;
      if (!slot)
        return;
      int64_t end = slot->second + getTotalBits(accessType);
      int64_t size = getAllocBits(slot->first);
      if (slot->second < 0 || end > size) {
        op->emitOpError("out-of-bounds register access: bits [")
            << slot->second << ", " << end << ") of a " << size << "-bit allocation";
        outOfBounds = true;
      }
    });
    if (outOfBounds)
      return failure();

    for (MakePtrOp root : allocaOrder) {
      RegAllocaInfo &info = regAllocaInfos.find(root)->second;
      int64_t elemBits = getElemBits(info.elemTy);
      if (info.laneBits != elemBits)
        info.vectorSSATy = VectorType::get({info.allocSize * elemBits / info.laneBits},
                                           IntegerType::get(root.getContext(), info.laneBits));
    }

    // Each block is rewritten into a new one. Reverse post-order puts a block
    // after every block that dominates it, so a value is cloned before its
    // uses, and after at least one of its predecessors. A block that no path
    // reaches is not in the order and goes with the old blocks.
    Block *oldEntry = &funcOp.getBody().front();
    SmallVector<Block *> oldBlocks;
    llvm::ReversePostOrderTraversal<Region *> order(&funcOp.getBody());
    oldBlocks.assign(order.begin(), order.end());

    // One mapping for the function: a later block uses values of an earlier
    // one, and a cloned terminator takes the new blocks as its successors.
    IRMapping mapping;
    SmallVector<Block *> newBlocks;
    for (Block *oldBlock : oldBlocks) {
      Block *newBlock = opBuilder.createBlock(&funcOp.getBody());
      for (BlockArgument arg : oldBlock->getArguments())
        mapping.map(arg, newBlock->addArgument(arg.getType(), arg.getLoc()));
      mapping.map(oldBlock, newBlock);
      newBlocks.push_back(newBlock);
    }

    auto eraseBlocks = [](ArrayRef<Block *> blocks) {
      for (Block *block : blocks)
        block->dropAllReferences();
      for (Block *block : blocks)
        block->erase();
    };

    BlockStates exitStates;
    SmallVector<LoopEntry> loopEntries;
    bool failedRewrite = false;
    for (auto [oldBlock, newBlock] : llvm::zip(oldBlocks, newBlocks)) {
      RegMem2VectorSSAMap state;
      if (oldBlock != oldEntry)
        enterBlock(oldBlock, exitStates, state, loopEntries);
      if (failed(rewriteBlock(oldBlock, newBlock, mapping, state))) {
        failedRewrite = true;
        break;
      }
      exitStates[oldBlock] = std::move(state);
    }
    if (failedRewrite || failed(checkLoopEntries(loopEntries, exitStates))) {
      eraseBlocks(newBlocks);
      return failure();
    }

    SmallVector<Block *> allOldBlocks;
    for (Block &block : funcOp.getBody()) {
      if (!llvm::is_contained(newBlocks, &block))
        allOldBlocks.push_back(&block);
    }
    eraseBlocks(allOldBlocks);
    cleanupDeadOps(funcOp);

    // Addresses of promoted allocations are rewritten from a poison
    // placeholder; one still in use was not rewritten away.
    WalkResult remaining = funcOp.walk([&](ub::PoisonOp poisonOp) {
      if (!isRegValue(poisonOp))
        return WalkResult::advance();
      Operation *user = *poisonOp->getUsers().begin();
      user->emitOpError("register operand/result remain after rmem SSA promotion");
      return WalkResult::interrupt();
    });
    return failure(remaining.wasInterrupted());
  }

  RegAllocaInfo *getAllocaInfo(MakePtrOp makePtrOp) {
    auto it = regAllocaInfos.find(makePtrOp);
    if (it == regAllocaInfos.end())
      return nullptr;
    return &it->second;
  }

  /// The address the analysis computed for `value`; null if `value` is not a
  /// register address.
  const RegAddress *getAddress(Value value) const {
    if (!isRegValue(value))
      return nullptr;
    const auto *lattice = solver->lookupState<RegAddressLattice>(value);
    if (!lattice || lattice->getValue().isUninitialized())
      return nullptr;
    return &lattice->getValue();
  }

  /// The promoted allocation and static bit offset `value` addresses.
  std::optional<std::pair<MakePtrOp, int64_t>> getPromotedSlot(Value value) const {
    if (!isRegValue(value) || !getAddress(value))
      return std::nullopt;
    auto resolved = getAddress(value)->getResolved();
    if (!resolved || !regAllocaInfos.count(resolved->first))
      return std::nullopt;
    return resolved;
  }

  bool isPromoted(Value value) const { return getPromotedSlot(value).has_value(); }

  /// Records the placement of the allocation of each declaration: its base, in
  /// the block that creates it. The declarations of one allocation agree.
  LogicalResult collectPlacements(ArrayRef<RegisterPlaceOp> declarations) {
    bool invalidPlacement = false;
    for (RegisterPlaceOp op : declarations) {
      const RegAddress *address = getAddress(op.getStorage());
      auto resolved = address ? address->getResolved() : std::nullopt;
      if (!resolved || resolved->second != 0) {
        op.emitOpError("requires the base of a static register allocation with positive allocSize");
        invalidPlacement = true;
        continue;
      }
      if (op->getBlock() != resolved->first->getBlock()) {
        op.emitOpError("must be declared in the same block as its allocation");
        invalidPlacement = true;
        continue;
      }
      auto [it, inserted] = placements.try_emplace(
          resolved->first, Placement{op.getRegisterClassAttr(), op.getStartIdxAttr()});
      if (!inserted && (it->second.registerClass != op.getRegisterClassAttr() ||
                        it->second.startIdx != op.getStartIdxAttr())) {
        op.emitOpError("conflicting declarations for the same register allocation");
        invalidPlacement = true;
      }
    }
    if (invalidPlacement)
      return failure();

    for (MakePtrOp root : allocaOrder) {
      auto it = placements.find(root);
      if (it == placements.end())
        continue;
      // register_value carries the bit offset of a slice as an i32.
      int64_t allocBits = getAllocBits(root);
      if (allocBits > std::numeric_limits<int32_t>::max())
        return root.emitOpError("explicit register storage must be smaller than 2^31 bits");
      unsigned bits = it->second.registerClass.getBits();
      if (isByteStorage(root) && (bits % 8 || allocBits % bits))
        return root.emitOpError("explicit byte storage must be padded to whole ")
               << bits << "-bit registers";
    }
    return success();
  }

  /// Records the tags of the allocation of each group declaration: its base,
  /// in the block that creates it, as for a placement.
  LogicalResult collectGroupTags(ArrayRef<RegisterTagOp> declarations) {
    bool invalid = false;
    for (RegisterTagOp op : declarations) {
      const RegAddress *address = getAddress(op.getStorage());
      auto resolved = address ? address->getResolved() : std::nullopt;
      if (!resolved || resolved->second != 0) {
        op.emitOpError("requires the base of a static register allocation with positive allocSize");
        invalid = true;
        continue;
      }
      if (op->getBlock() != resolved->first->getBlock()) {
        op.emitOpError("must be declared in the same block as its allocation");
        invalid = true;
        continue;
      }
      auto &tags = groupTags[resolved->first];
      if (!llvm::is_contained(tags, op.getTagAttr()))
        tags.push_back(op.getTagAttr());
    }
    return invalid ? failure() : success();
  }

  bool isPlacedByteStorage(MakePtrOp root) const {
    return placements.count(root) && isByteStorage(root);
  }

  /// The lanes of its promoted allocation that an access of `valueType`
  /// through `ptr` covers.
  std::optional<RegAccessInfo> getRegAccessInfo(Value ptr, Type valueType) {
    auto slot = getPromotedSlot(ptr);
    if (!slot || !isLaneAccessType(valueType))
      return std::nullopt;
    const RegAllocaInfo *info = getAllocaInfo(slot->first);
    return RegAccessInfo{slot->first, static_cast<int32_t>(slot->second / info->laneBits),
                         static_cast<int32_t>(getTotalBits(valueType) / info->laneBits)};
  }

  LogicalResult collectTouchedRegAllocaInRegion(Region &region, Operation *boundaryOp,
                                                DenseSet<MakePtrOp> &touchedRoots) {
    auto tryRecord = [&](Value ptr) {
      auto slot = getPromotedSlot(ptr);
      if (slot && !boundaryOp->isProperAncestor(slot->first))
        touchedRoots.insert(slot->first);
    };
    for (Block &block : region) {
      for (Operation &op : block) {
        if (auto loadOp = dyn_cast<PtrLoadOp>(&op))
          tryRecord(loadOp.getPtr());
        else if (auto storeOp = dyn_cast<PtrStoreOp>(&op))
          tryRecord(storeOp.getPtr());

        for (Region &nested : op.getRegions()) {
          if (failed(collectTouchedRegAllocaInRegion(nested, boundaryOp, touchedRoots)))
            return failure();
        }
      }
    }
    return success();
  }

  LogicalResult collectTouchedRegAlloca(Operation *boundaryOp, SmallVectorImpl<MakePtrOp> &roots) {
    DenseSet<MakePtrOp> touchedRoots;
    for (Region &region : boundaryOp->getRegions()) {
      if (failed(collectTouchedRegAllocaInRegion(region, boundaryOp, touchedRoots)))
        return failure();
    }
    for (MakePtrOp makePtrOp : allocaOrder) {
      if (touchedRoots.contains(makePtrOp))
        roots.push_back(makePtrOp);
    }
    return success();
  }

  void appendVectorSSATypes(ArrayRef<MakePtrOp> roots, SmallVectorImpl<Type> &types) {
    for (MakePtrOp makePtrOp : roots) {
      const RegAllocaInfo *info = getAllocaInfo(makePtrOp);
      assert(info && "missing register makePtrOp info");
      types.push_back(info->vectorSSATy);
    }
  }

  void appendVectorSSAValues(RegMem2VectorSSAMap &state, ArrayRef<MakePtrOp> roots,
                             SmallVectorImpl<Value> &values) {
    for (MakePtrOp makePtrOp : roots) {
      auto it = state.find(makePtrOp);
      assert(it != state.end() && "missing state for register makePtrOp");
      values.push_back(it->second);
    }
  }

  Value bitcastScalarViaVector(OpBuilder &builder, Location loc, Value value, Type targetTy) {
    auto srcVecTy = VectorType::get({1}, value.getType());
    auto dstVecTy = VectorType::get({1}, targetTy);
    Value srcVec = vector::FromElementsOp::create(builder, loc, srcVecTy, value);
    Value dstVec = vector::BitCastOp::create(builder, loc, dstVecTy, srcVec);
    return vector::ExtractOp::create(builder, loc, dstVec, ArrayRef<int64_t>{0});
  }

  /// `value` as `width` lanes of `laneTy`: a scalar when a scalar fills one
  /// lane, a vector otherwise.
  Value bitcastToLanes(OpBuilder &builder, Location loc, Value value, Type laneTy, int64_t width) {
    Type valueTy = value.getType();
    if (!isa<VectorType>(valueTy)) {
      if (width == 1)
        return valueTy == laneTy ? value : bitcastScalarViaVector(builder, loc, value, laneTy);
      value = vector::FromElementsOp::create(builder, loc, VectorType::get({1}, valueTy), value);
    }
    auto lanesTy = VectorType::get({width}, laneTy);
    if (value.getType() == lanesTy)
      return value;
    return vector::BitCastOp::create(builder, loc, lanesTy, value);
  }

  /// The lanes `bitcastToLanes` produced, as a value of `resultTy`.
  Value bitcastFromLanes(OpBuilder &builder, Location loc, Value lanes, Type resultTy) {
    if (!isa<VectorType>(lanes.getType()))
      return lanes.getType() == resultTy ? lanes
                                         : bitcastScalarViaVector(builder, loc, lanes, resultTy);
    if (auto resultVecTy = dyn_cast<VectorType>(resultTy)) {
      if (lanes.getType() == resultVecTy)
        return lanes;
      return vector::BitCastOp::create(builder, loc, resultVecTy, lanes);
    }
    Value vec = vector::BitCastOp::create(builder, loc, VectorType::get({1}, resultTy), lanes);
    return vector::ExtractOp::create(builder, loc, vec, ArrayRef<int64_t>{0});
  }

  /// `value`, the lanes `access` covers, hinted to the registers of its placed
  /// allocation that hold them, and tagged with the register groups of the
  /// allocation.
  Value bindRegister(OpBuilder &builder, Location loc, Value value, RegAccessInfo access) {
    if (auto it = placements.find(access.makePtrOp); it != placements.end()) {
      // Placed storage was checked to stay below 2^31 bits.
      int32_t bitOffset = access.offset * int32_t(getAllocaInfo(access.makePtrOp)->laneBits);
      value =
          RegisterValueOp::create(builder, loc, value.getType(), value, it->second.registerClass,
                                  it->second.startIdx, builder.getI32IntegerAttr(bitOffset));
    }
    if (auto it = groupTags.find(access.makePtrOp); it != groupTags.end()) {
      for (IntegerAttr tag : it->second)
        value = RegisterTagValueOp::create(builder, loc, value.getType(), value, tag);
    }
    return value;
  }

  // Merge explicitly by lane, including partially overlapping slices. This
  // avoids relying on extract_strided_slice folding through an insert chain
  // when a later store updates only the tail of an earlier slice.
  VectorValue insertLaneSlice(OpBuilder &builder, Location loc, Value slice, VectorValue storage,
                              int64_t offset) {
    int64_t size = storage.getType().getNumElements();
    int64_t width = cast<VectorType>(slice.getType()).getNumElements();
    SmallVector<int64_t> mask;
    for (int64_t i = 0; i < size; ++i)
      mask.push_back(i >= offset && i < offset + width ? size + i - offset : i);
    return vector::ShuffleOp::create(builder, loc, storage, slice, mask);
  }

  // Read the covering registers of placed byte storage before extracting a
  // sub-register field. Keep the slice separate: a load does not update the
  // remaining storage lanes.
  Value readCoveringRegisters(OpBuilder &builder, Location loc, VectorValue value,
                              RegAccessInfo access) {
    const RegAllocaInfo *info = getAllocaInfo(access.makePtrOp);
    // Placed byte storage was checked to be padded to whole class members,
    // whose width is a multiple of the lane width, which divides 8.
    int64_t registerBits = placements.find(access.makePtrOp)->second.registerClass.getBits();
    int64_t unit = registerBits / info->laneBits;
    int64_t begin = access.offset / unit * unit;
    int64_t end = (int64_t(access.offset) + access.width + unit - 1) / unit * unit;
    Value slice =
        vector::ExtractStridedSliceOp::create(builder, loc, value, ArrayRef<int64_t>{begin},
                                              ArrayRef<int64_t>{end - begin}, ArrayRef<int64_t>{1});
    Type lanesTy = slice.getType();
    slice = vector::BitCastOp::create(
        builder, loc, VectorType::get({(end - begin) / unit}, builder.getIntegerType(registerBits)),
        slice);
    int64_t relativeOffset = access.offset - begin;
    access.offset = begin;
    slice = bindRegister(builder, loc, slice, access);
    slice = vector::BitCastOp::create(builder, loc, lanesTy, slice);
    if (!relativeOffset && access.width == end - begin)
      return slice;
    return vector::ExtractStridedSliceOp::create(
        builder, loc, slice, ArrayRef<int64_t>{relativeOffset}, ArrayRef<int64_t>{access.width},
        ArrayRef<int64_t>{1});
  }

  using BlockStates = DenseMap<Block *, RegMem2VectorSSAMap>;

  /// A block that a later block of the order branches back to, with the
  /// state the rewrite gave it at its top.
  struct LoopEntry {
    Block *from;
    Block *header;
    RegMem2VectorSSAMap state;
  };

  /// The allocations that `scope` (a block or an op) stores to, also inside
  /// its nested regions.
  template <typename ScopeT> void collectStoredRoots(ScopeT *scope, DenseSet<MakePtrOp> &roots) {
    scope->walk([&](Operation *op) {
      if (auto storeOp = dyn_cast<PtrStoreOp>(op)) {
        if (auto slot = getPromotedSlot(storeOp.getPtr()))
          roots.insert(slot->first);
      }
    });
  }

  /// Sets `state` after a region op to the values it carries out, which start
  /// at `results[base]` in the order of `touchedRoots`. An allocation the op
  /// only reads keeps the value it had before the op: a new one would differ
  /// from the value of a path that goes around the op.
  void takeCarriedResults(Operation *oldOp, ArrayRef<MakePtrOp> touchedRoots, ValueRange results,
                          unsigned base, RegMem2VectorSSAMap &state) {
    DenseSet<MakePtrOp> stored;
    collectStoredRoots(oldOp, stored);
    for (auto it : llvm::enumerate(touchedRoots)) {
      if (stored.contains(it.value()))
        state[it.value()] = cast<VectorValue>(results[base + it.index()]);
    }
  }

  /// The blocks on a path from `header` to `from` that passes `header` only
  /// at its start, both included.
  void collectLoopBlocks(Block *header, Block *from, DenseSet<Block *> &blocks) {
    DenseSet<Block *> reached;
    SmallVector<Block *> worklist = {header};
    while (!worklist.empty()) {
      Block *block = worklist.pop_back_val();
      if (reached.insert(block).second)
        worklist.append(block->succ_begin(), block->succ_end());
    }
    // The walk back from `from` ends at `header`: what lies in front of it is
    // a loop around this one, whose stores reach `header` from outside.
    blocks.insert(header);
    worklist.push_back(from);
    while (!worklist.empty()) {
      Block *block = worklist.pop_back_val();
      if (reached.contains(block) && blocks.insert(block).second)
        worklist.append(block->pred_begin(), block->pred_end());
    }
  }

  /// Sets `state` to the state at the top of `block`, which is not the entry
  /// block. `exitStates` holds the state at the end of each block before
  /// `block` in the order.
  ///
  /// The successors of a raw region take no block arguments, so a block has
  /// the value of an allocation only where every predecessor leaves the same
  /// one. Where they differ the allocation has no value (null) until a store
  /// writes all of it.
  void enterBlock(Block *block, const BlockStates &exitStates, RegMem2VectorSSAMap &state,
                  SmallVectorImpl<LoopEntry> &loopEntries) {
    SmallVector<Block *> laterPreds;
    bool first = true;
    for (Block *pred : block->getPredecessors()) {
      auto exitIt = exitStates.find(pred);
      if (exitIt == exitStates.end()) {
        laterPreds.push_back(pred);
        continue;
      }
      if (first) {
        state = exitIt->second;
        first = false;
        continue;
      }
      for (auto &entry : state) {
        auto other = exitIt->second.find(entry.first);
        if (other == exitIt->second.end() || other->second != entry.second)
          entry.second = VectorValue();
      }
    }
    assert(!first && "a block of the order follows one of its predecessors");

    // A predecessor that comes later in the order closes a loop: its state is
    // not known yet. What a block of the loop stores to has two values at the
    // top of the loop, the one from before it and the one from the store.
    for (Block *pred : laterPreds) {
      DenseSet<Block *> loopBlocks;
      collectLoopBlocks(block, pred, loopBlocks);
      DenseSet<MakePtrOp> stored;
      for (Block *loopBlock : loopBlocks)
        collectStoredRoots(loopBlock, stored);
      for (auto &entry : state) {
        if (stored.contains(entry.first))
          entry.second = VectorValue();
      }
    }
    for (Block *pred : laterPreds)
      loopEntries.push_back({pred, block, state});
  }

  /// The state taken at the top of a loop holds if the block that closes the
  /// loop leaves it. It does not where the loop has a second way in that
  /// brings another value.
  LogicalResult checkLoopEntries(ArrayRef<LoopEntry> loopEntries, const BlockStates &exitStates) {
    for (const LoopEntry &loopEntry : loopEntries) {
      auto exitIt = exitStates.find(loopEntry.from);
      // A block that no path reaches has no state and passes none.
      if (exitIt == exitStates.end())
        continue;
      for (const auto &entry : loopEntry.state) {
        if (!entry.second)
          continue;
        auto other = exitIt->second.find(entry.first);
        if (other == exitIt->second.end() || other->second != entry.second)
          return loopEntry.from->getTerminator()->emitOpError(
              "register memory cannot be followed through this branch back into a loop that "
              "has more than one way in. fix: enter the loop at one place only");
      }
    }
    return success();
  }

  /// The value of an allocation that nothing has been written to.
  VectorValue createUnwritten(OpBuilder &builder, Location loc, MakePtrOp makePtrOp) {
    const RegAllocaInfo *info = getAllocaInfo(makePtrOp);
    // A packed field is bitcast to its covering registers for register
    // placement. LLVM tracks poison per integer value but undef per bit,
    // so undef keeps the written bits without materializing padding.
    if (isPlacedByteStorage(makePtrOp))
      return cast<VectorValue>(LLVM::UndefOp::create(builder, loc, info->vectorSSATy).getResult());
    return cast<VectorValue>(ub::PoisonOp::create(builder, loc, info->vectorSSATy).getResult());
  }

  /// A region op carries the allocations it touches in and out as values, so
  /// each of them needs one at the op.
  LogicalResult checkCarriedState(Operation *op, const RegMem2VectorSSAMap &state) {
    if (llvm::none_of(state, [](const auto &entry) { return !entry.second; }))
      return success();
    SmallVector<MakePtrOp> touchedRoots;
    if (failed(collectTouchedRegAlloca(op, touchedRoots)))
      return failure();
    for (MakePtrOp makePtrOp : touchedRoots) {
      auto stateIt = state.find(makePtrOp);
      if (stateIt != state.end() && !stateIt->second)
        return op->emitOpError(kMergedRegMem);
    }
    return success();
  }

  LogicalResult rewritePtrStore(PtrStoreOp storeOp, OpBuilder &builder, IRMapping &mapping,
                                RegMem2VectorSSAMap &state) {
    auto access = getRegAccessInfo(storeOp.getPtr(), storeOp.getValue().getType());
    if (!access)
      return failure();

    const RegAllocaInfo *info = getAllocaInfo(access->makePtrOp);
    assert(info && "missing alloca info for register ptr.store");

    auto loc = storeOp.getLoc();
    auto stateIt = state.find(access->makePtrOp);
    assert(stateIt != state.end() && "missing state for register ptr.store");
    VectorValue currentVec = stateIt->second;
    if (!currentVec) {
      // A store of the whole allocation needs no earlier value.
      if (access->offset != 0 || access->width != info->vectorSSATy.getNumElements())
        return storeOp.emitOpError(kMergedRegMem);
      currentVec = createUnwritten(builder, loc, access->makePtrOp);
    }
    VectorValue updatedVec;

    Value storedValue = mapping.lookupOrDefault(storeOp.getValue());

    if (isPlacedByteStorage(access->makePtrOp)) {
      if (!isa<VectorType>(storedValue.getType()))
        storedValue = vector::FromElementsOp::create(
            builder, loc, VectorType::get({1}, storedValue.getType()), storedValue);
      storedValue = bitcastToLanes(builder, loc, storedValue, info->vectorSSATy.getElementType(),
                                   access->width);
      // Bind the packed representation when it is read. Binding every partial
      // write would constrain historical full-register values whose unchanged
      // lanes LLVM may reuse after a later write to the same register.
      state[access->makePtrOp] =
          insertLaneSlice(builder, loc, storedValue, currentVec, access->offset);
      return success();
    }
    storedValue = bitcastToLanes(builder, loc, storedValue, info->vectorSSATy.getElementType(),
                                 access->width);
    storedValue = bindRegister(builder, loc, storedValue, *access);

    if (isa<IntegerType, FloatType>(storedValue.getType())) {
      assert(access->width == 1 && "expected scalar type with width 1");
      updatedVec = vector::InsertOp::create(builder, loc, storedValue, currentVec, access->offset);
    } else {
      assert(isa<VectorType>(storedValue.getType()) && "expected vector type");
      assert(cast<VectorType>(storedValue.getType()).getNumElements() == access->width &&
             "expected vector type with same width as access");

      updatedVec = vector::InsertStridedSliceOp::create(builder, loc, storedValue, currentVec,
                                                        ArrayRef<int64_t>{access->offset},
                                                        ArrayRef<int64_t>{1});
    }
    state[access->makePtrOp] = updatedVec;
    return success();
  }

  LogicalResult rewritePtrLoad(PtrLoadOp loadOp, OpBuilder &builder, IRMapping &mapping,
                               RegMem2VectorSSAMap &state) {
    auto access = getRegAccessInfo(loadOp.getPtr(), loadOp.getResult().getType());
    if (!access)
      return failure();

    auto stateIt = state.find(access->makePtrOp);
    assert(stateIt != state.end() && "missing state for register ptr.load");
    VectorValue currentVec = stateIt->second;
    if (!currentVec)
      return loadOp.emitOpError(kMergedRegMem);

    auto loc = loadOp.getLoc();
    Type resultType = loadOp.getResult().getType();
    Value extracted;

    if (isPlacedByteStorage(access->makePtrOp)) {
      extracted = readCoveringRegisters(builder, loc, currentVec, *access);
      mapping.map(loadOp, bitcastFromLanes(builder, loc, extracted, resultType));
      return success();
    }

    if (!isa<VectorType>(resultType) && access->width == 1) {
      extracted = vector::ExtractOp::create(builder, loc, currentVec, access->offset);
    } else {
      extracted = vector::ExtractStridedSliceOp::create(
          builder, loc, currentVec, ArrayRef<int64_t>{access->offset},
          ArrayRef<int64_t>{access->width}, ArrayRef<int64_t>{1});
    }
    extracted = bitcastFromLanes(builder, loc, extracted, resultType);
    extracted = bindRegister(builder, loc, extracted, *access);
    mapping.map(loadOp, extracted);
    return success();
  }

  /// The positions of values a region op carries (results, region arguments
  /// and the terminator operands that feed them) that address a promoted
  /// allocation. They are dropped: accesses through them resolve via the
  /// analysis, so nothing reads the carried address.
  SmallVector<bool> promotedPositions(std::initializer_list<ValueRange> groups) const {
    SmallVector<bool> dropped(groups.begin()->size(), false);
    for (ValueRange group : groups) {
      for (auto [index, value] : llvm::enumerate(group))
        dropped[index] = dropped[index] || isPromoted(value);
    }
    return dropped;
  }

  static SmallVector<Value> keptValues(ValueRange values, ArrayRef<bool> dropped,
                                       const IRMapping &mapping) {
    SmallVector<Value> kept;
    for (auto [value, drop] : llvm::zip(values, dropped)) {
      if (!drop)
        kept.push_back(mapping.lookupOrDefault(value));
    }
    return kept;
  }

  /// Maps `oldValues` to `newValues` at the kept positions, and the dropped
  /// ones to poison placeholders created before `newOp`, which promotion
  /// leaves unused.
  static void mapCarried(ValueRange oldValues, ValueRange newValues, ArrayRef<bool> dropped,
                         Operation *newOp, IRMapping &mapping) {
    OpBuilder placeholderBuilder(newOp);
    unsigned next = 0;
    for (auto [oldValue, drop] : llvm::zip(oldValues, dropped)) {
      if (drop)
        mapping.map(oldValue,
                    ub::PoisonOp::create(placeholderBuilder, oldValue.getLoc(), oldValue.getType())
                        .getResult());
      else
        mapping.map(oldValue, newValues[next++]);
    }
  }

  LogicalResult rewriteIfOp(scf::IfOp oldIf, OpBuilder &builder, IRMapping &mapping,
                            RegMem2VectorSSAMap &state) {
    SmallVector<MakePtrOp> touchedRoots;
    if (failed(collectTouchedRegAlloca(oldIf, touchedRoots)))
      return failure();

    bool hasElse = !oldIf.getElseRegion().empty();
    SmallVector<bool> dropped =
        promotedPositions({oldIf.getResults(), oldIf.thenYield().getOperands(),
                           hasElse ? oldIf.elseYield().getOperands() : ValueRange()});
    SmallVector<Type> newResultTypes;
    for (auto [type, drop] : llvm::zip(oldIf.getResultTypes(), dropped)) {
      if (!drop)
        newResultTypes.push_back(type);
    }
    unsigned numKept = newResultTypes.size();
    appendVectorSSATypes(touchedRoots, newResultTypes);

    bool withElse = hasElse || !touchedRoots.empty();
    auto newIf = scf::IfOp::create(builder, oldIf.getLoc(), TypeRange(newResultTypes),
                                   mapping.lookupOrDefault(oldIf.getCondition()), withElse);
    newIf->setDiscardableAttrs(oldIf->getDiscardableAttrDictionary());

    {
      // process then block
      IRMapping thenMapping = mapping;
      RegMem2VectorSSAMap thenState = state;
      Block *oldThen = &oldIf.getThenRegion().front();
      Block *newThen = &newIf.getThenRegion().front();
      if (!newThen->empty())
        newThen->back().erase();
      if (failed(rewriteBlock(oldThen, newThen, thenMapping, thenState)))
        return failure();

      auto oldYield = cast<scf::YieldOp>(oldThen->getTerminator());
      SmallVector<Value> newYieldOperands =
          keptValues(oldYield.getOperands(), dropped, thenMapping);
      appendVectorSSAValues(thenState, touchedRoots, newYieldOperands);

      OpBuilder thenYieldBuilder = OpBuilder::atBlockEnd(newThen);
      scf::YieldOp::create(thenYieldBuilder, oldYield.getLoc(), newYieldOperands);
    }

    if (hasElse) {
      IRMapping elseMapping = mapping;
      RegMem2VectorSSAMap elseState = state;
      Block *oldElse = &oldIf.getElseRegion().front();
      Block *newElse = &newIf.getElseRegion().front();
      if (!newElse->empty())
        newElse->back().erase();
      if (failed(rewriteBlock(oldElse, newElse, elseMapping, elseState)))
        return failure();

      auto oldYield = cast<scf::YieldOp>(oldElse->getTerminator());
      SmallVector<Value> newYieldOperands =
          keptValues(oldYield.getOperands(), dropped, elseMapping);
      appendVectorSSAValues(elseState, touchedRoots, newYieldOperands);

      OpBuilder elseYieldBuilder = OpBuilder::atBlockEnd(newElse);
      scf::YieldOp::create(elseYieldBuilder, oldYield.getLoc(), newYieldOperands);
    } else if (withElse) {
      Block *newElse = &newIf.getElseRegion().front();
      if (!newElse->empty())
        newElse->back().erase();
      SmallVector<Value> elseYieldOperands;
      appendVectorSSAValues(state, touchedRoots, elseYieldOperands);
      OpBuilder elseYieldBuilder = OpBuilder::atBlockEnd(newElse);
      scf::YieldOp::create(elseYieldBuilder, oldIf.getLoc(), elseYieldOperands);
    }

    mapCarried(oldIf.getResults(), newIf.getResults(), dropped, newIf, mapping);
    takeCarriedResults(oldIf, touchedRoots, newIf.getResults(), numKept, state);

    return success();
  }

  LogicalResult rewriteForOp(scf::ForOp oldFor, OpBuilder &builder, IRMapping &mapping,
                             RegMem2VectorSSAMap &state) {
    SmallVector<MakePtrOp> touchedRoots;
    if (failed(collectTouchedRegAlloca(oldFor, touchedRoots)))
      return failure();

    auto oldYield = cast<scf::YieldOp>(oldFor.getBody()->getTerminator());
    SmallVector<bool> dropped = promotedPositions({oldFor.getInitArgs(), oldFor.getRegionIterArgs(),
                                                   oldYield.getOperands(), oldFor.getResults()});

    SmallVector<Value> newInitArgs = keptValues(oldFor.getInitArgs(), dropped, mapping);
    unsigned numKept = newInitArgs.size();
    appendVectorSSAValues(state, touchedRoots, newInitArgs);

    auto newFor = scf::ForOp::create(
        builder, oldFor.getLoc(), mapping.lookupOrDefault(oldFor.getLowerBound()),
        mapping.lookupOrDefault(oldFor.getUpperBound()), mapping.lookupOrDefault(oldFor.getStep()),
        newInitArgs, [](OpBuilder &, Location, Value, ValueRange) {}, oldFor.getUnsignedCmp());
    newFor->setDiscardableAttrs(oldFor->getDiscardableAttrDictionary());

    IRMapping bodyMapping = mapping;
    Block *oldBody = oldFor.getBody();
    Block *newBody = newFor.getBody();
    newBody->getArgument(0).setLoc(oldFor.getInductionVar().getLoc());
    bodyMapping.map(oldFor.getInductionVar(), newFor.getInductionVar());
    mapCarried(oldFor.getRegionIterArgs(), newFor.getRegionIterArgs(), dropped, newFor,
               bodyMapping);
    for (auto [oldArg, drop] : llvm::zip(oldFor.getRegionIterArgs(), dropped)) {
      if (!drop)
        cast<BlockArgument>(bodyMapping.lookup(oldArg)).setLoc(oldArg.getLoc());
    }
    for (unsigned i = 1 + numKept; i < newBody->getNumArguments(); ++i)
      newBody->getArgument(i).setLoc(oldFor.getLoc());

    RegMem2VectorSSAMap bodyState = state;
    unsigned carriedArgBase = 1 + numKept;
    for (auto it : llvm::enumerate(touchedRoots))
      bodyState[it.value()] = cast<VectorValue>(newBody->getArgument(carriedArgBase + it.index()));

    if (failed(rewriteBlock(oldBody, newBody, bodyMapping, bodyState)))
      return failure();

    SmallVector<Value> newYieldOperands = keptValues(oldYield.getOperands(), dropped, bodyMapping);
    for (MakePtrOp makePtrOp : touchedRoots)
      newYieldOperands.push_back(bodyState[makePtrOp]);

    OpBuilder yieldBuilder = OpBuilder::atBlockEnd(newBody);
    scf::YieldOp::create(yieldBuilder, oldYield.getLoc(), newYieldOperands);

    mapCarried(oldFor.getResults(), newFor.getResults(), dropped, newFor, mapping);
    takeCarriedResults(oldFor, touchedRoots, newFor.getResults(), numKept, state);

    return success();
  }

  LogicalResult rewriteWhileOp(scf::WhileOp oldWhile, OpBuilder &builder, IRMapping &mapping,
                               RegMem2VectorSSAMap &state) {
    SmallVector<MakePtrOp> touchedRoots;
    if (failed(collectTouchedRegAlloca(oldWhile, touchedRoots)))
      return failure();

    Block *oldBefore = oldWhile.getBeforeBody();
    Block *oldAfter = oldWhile.getAfterBody();
    auto oldCondition = cast<scf::ConditionOp>(oldBefore->getTerminator());
    auto oldYield = cast<scf::YieldOp>(oldAfter->getTerminator());
    // The inits feed the before block and the after block's yield loops back
    // to it; the condition forwards to the after block and the results.
    SmallVector<bool> droppedBefore = promotedPositions(
        {oldWhile.getInits(), oldWhile.getBeforeArguments(), oldYield.getOperands()});
    SmallVector<bool> droppedAfter = promotedPositions(
        {oldCondition.getArgs(), oldWhile.getAfterArguments(), oldWhile.getResults()});

    SmallVector<Value> newInitArgs = keptValues(oldWhile.getInits(), droppedBefore, mapping);
    unsigned numKeptBefore = newInitArgs.size();
    appendVectorSSAValues(state, touchedRoots, newInitArgs);

    SmallVector<Type> newResultTypes;
    SmallVector<Location> afterArgLocs;
    for (auto [arg, drop] : llvm::zip(oldWhile.getAfterArguments(), droppedAfter)) {
      if (!drop) {
        newResultTypes.push_back(arg.getType());
        afterArgLocs.push_back(arg.getLoc());
      }
    }
    unsigned numKeptAfter = newResultTypes.size();
    appendVectorSSATypes(touchedRoots, newResultTypes);

    auto newWhile =
        scf::WhileOp::create(builder, oldWhile.getLoc(), TypeRange(newResultTypes), newInitArgs);
    newWhile->setDiscardableAttrs(oldWhile->getDiscardableAttrDictionary());

    SmallVector<Type> beforeArgTypes;
    beforeArgTypes.reserve(newInitArgs.size());
    for (Value initArg : newInitArgs)
      beforeArgTypes.push_back(initArg.getType());
    SmallVector<Location> beforeArgLocs;
    for (auto [arg, drop] : llvm::zip(oldWhile.getBeforeArguments(), droppedBefore)) {
      if (!drop)
        beforeArgLocs.push_back(arg.getLoc());
    }
    beforeArgLocs.resize(beforeArgTypes.size(), oldWhile.getLoc());
    Block *newBefore =
        builder.createBlock(&newWhile.getBefore(), {}, beforeArgTypes, beforeArgLocs);

    afterArgLocs.resize(newResultTypes.size(), oldWhile.getLoc());
    Block *newAfter = builder.createBlock(&newWhile.getAfter(), {}, newResultTypes, afterArgLocs);

    {
      // process before block
      IRMapping beforeMapping = mapping;
      mapCarried(oldWhile.getBeforeArguments(), newBefore->getArguments(), droppedBefore, newWhile,
                 beforeMapping);

      RegMem2VectorSSAMap beforeState = state;
      for (auto it : llvm::enumerate(touchedRoots))
        beforeState[it.value()] =
            cast<VectorValue>(newBefore->getArgument(numKeptBefore + it.index()));

      if (failed(rewriteBlock(oldBefore, newBefore, beforeMapping, beforeState)))
        return failure();

      SmallVector<Value> newConditionArgs =
          keptValues(oldCondition.getArgs(), droppedAfter, beforeMapping);
      for (MakePtrOp makePtrOp : touchedRoots)
        newConditionArgs.push_back(beforeState[makePtrOp]);

      OpBuilder condBuilder = OpBuilder::atBlockEnd(newBefore);
      scf::ConditionOp::create(condBuilder, oldCondition.getLoc(),
                               beforeMapping.lookupOrDefault(oldCondition.getCondition()),
                               newConditionArgs);
    }

    {
      // process after block
      IRMapping afterMapping = mapping;
      mapCarried(oldWhile.getAfterArguments(), newAfter->getArguments(), droppedAfter, newWhile,
                 afterMapping);

      RegMem2VectorSSAMap afterState = state;
      for (auto it : llvm::enumerate(touchedRoots))
        afterState[it.value()] =
            cast<VectorValue>(newAfter->getArgument(numKeptAfter + it.index()));

      if (failed(rewriteBlock(oldAfter, newAfter, afterMapping, afterState)))
        return failure();

      SmallVector<Value> newYieldOperands =
          keptValues(oldYield.getOperands(), droppedBefore, afterMapping);
      for (MakePtrOp makePtrOp : touchedRoots)
        newYieldOperands.push_back(afterState[makePtrOp]);

      OpBuilder yieldBuilder = OpBuilder::atBlockEnd(newAfter);
      scf::YieldOp::create(yieldBuilder, oldYield.getLoc(), newYieldOperands);
    }

    mapCarried(oldWhile.getResults(), newWhile.getResults(), droppedAfter, newWhile, mapping);
    takeCarriedResults(oldWhile, touchedRoots, newWhile.getResults(), numKeptAfter, state);

    return success();
  }

  LogicalResult rewriteBlock(Block *oldBlock, Block *newBlock, IRMapping &mapping,
                             RegMem2VectorSSAMap &state) {
    OpBuilder builder(oldBlock->getParentOp()->getContext());

    for (Operation &op : *oldBlock) {
      builder.setInsertionPointToEnd(newBlock);

      if (isa<scf::YieldOp, scf::ConditionOp>(op))
        continue;

      if (auto makePtrOp = dyn_cast<MakePtrOp>(&op); makePtrOp && isRegValue(makePtrOp)) {
        if (getAllocaInfo(makePtrOp)) {
          mapping.map(
              makePtrOp.getResult(),
              ub::PoisonOp::create(builder, makePtrOp.getLoc(), makePtrOp.getType()).getResult());
          state[makePtrOp] = createUnwritten(builder, makePtrOp.getLoc(), makePtrOp);
        } else {
          builder.clone(op, mapping);
        }
        continue;
      }

      if (auto storeOp = dyn_cast<PtrStoreOp>(&op); storeOp && isRegValue(storeOp.getPtr())) {
        if (getRegAccessInfo(storeOp.getPtr(), storeOp.getValue().getType())) {
          if (failed(rewritePtrStore(storeOp, builder, mapping, state)))
            return failure();
        } else {
          builder.clone(op, mapping);
        }
        continue;
      }

      if (auto loadOp = dyn_cast<PtrLoadOp>(&op); loadOp && isRegValue(loadOp.getPtr())) {
        if (getRegAccessInfo(loadOp.getPtr(), loadOp.getResult().getType())) {
          if (failed(rewritePtrLoad(loadOp, builder, mapping, state)))
            return failure();
        } else {
          builder.clone(op, mapping);
        }
        continue;
      }

      if (isa<scf::ForOp, scf::IfOp, scf::WhileOp>(op) && failed(checkCarriedState(&op, state)))
        return failure();
      if (auto forOp = dyn_cast<scf::ForOp>(&op)) {
        if (failed(rewriteForOp(forOp, builder, mapping, state)))
          return failure();
        continue;
      }
      if (auto ifOp = dyn_cast<scf::IfOp>(&op)) {
        if (failed(rewriteIfOp(ifOp, builder, mapping, state)))
          return failure();
        continue;
      }
      if (auto whileOp = dyn_cast<scf::WhileOp>(&op)) {
        if (failed(rewriteWhileOp(whileOp, builder, mapping, state)))
          return failure();
        continue;
      }

      if (op.getNumRegions() != 0) {
        bool hasNestedRegOperandOrResult = false;
        op.walk([&](Operation *nestedOp) {
          if (nestedOp == &op)
            return;
          if (isRegOperandOrResult(nestedOp))
            hasNestedRegOperandOrResult = true;
        });
        if (hasNestedRegOperandOrResult)
          return op.emitOpError("unsupported region op with register values during rmem SSA");
      }

      builder.clone(op, mapping);
    }

    return success();
  }

  void cleanupDeadOps(gpu::GPUFuncOp funcOp) {
    bool changed = true;
    while (changed) {
      changed = false;
      funcOp.walk([&](Block *block) {
        for (Operation &op : llvm::make_early_inc_range(llvm::reverse(*block))) {
          if (isOpTriviallyDead(&op)) {
            op.erase();
            changed = true;
          }
        }
      });
    }
  }
};

} // namespace
