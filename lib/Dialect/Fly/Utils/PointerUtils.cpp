// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025 FlyDSL Project Contributors

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

#include "flydsl/Dialect/Fly/IR/FlyDialect.h"
#include "flydsl/Dialect/Fly/Utils/PointerUtils.h"

namespace mlir::fly {

TypedValue<LLVM::LLVMPointerType> applySwizzleOnPtr(OpBuilder &b, Location loc,
                                                    TypedValue<LLVM::LLVMPointerType> ptr,
                                                    SwizzleAttr swizzle) {
  if (swizzle.isTrivialSwizzle())
    return ptr;
  auto ptrTy = ptr.getType();
  auto i64Ty = b.getI64Type();
  Value ptrInt = LLVM::PtrToIntOp::create(b, loc, i64Ty, ptr);
  int32_t shift = swizzle.getShift();
  int64_t bitMaskValue = ((int64_t{1} << swizzle.getMask()) - 1)
                         << (swizzle.getBase() + std::max(shift, 0));
  Value bitMask = arith::ConstantIntOp::create(b, loc, i64Ty, bitMaskValue);
  Value shiftAmt = arith::ConstantIntOp::create(b, loc, i64Ty, std::abs(shift));
  Value masked = arith::AndIOp::create(b, loc, ptrInt, bitMask);
  Value shifted = shift >= 0 ? Value(arith::ShRUIOp::create(b, loc, masked, shiftAmt))
                             : Value(arith::ShLIOp::create(b, loc, masked, shiftAmt));
  Value swizzled = arith::XOrIOp::create(b, loc, ptrInt, shifted);
  return cast<TypedValue<LLVM::LLVMPointerType>>(
      LLVM::IntToPtrOp::create(b, loc, ptrTy, swizzled).getResult());
}

Type projectToLLVMCompatibleElemTy(Type elemTy) {
  elemTy = getRawElemType(elemTy);
  if (auto floatTy = dyn_cast<FloatType>(elemTy)) {
    unsigned width = floatTy.getWidth();
    if (width < 16)
      return IntegerType::get(elemTy.getContext(), width);
  }
  return elemTy;
}

Type RegMem2SSAType(fly::MemRefType memRefTy, bool llvmCompatibleType) {
  if (!isGenericAddressSpace<AddressSpace::Register>(memRefTy.getAddressSpace()))
    return Type();
  if (!memRefTy.getSwizzle().isTrivialSwizzle())
    return Type();
  auto layoutAttr = dyn_cast<LayoutAttr>(memRefTy.getLayout());
  if (!layoutAttr)
    return Type();
  auto coalesced = core::coalesce(layoutAttr.getRef());
  if (coalesced.isError() || !coalesced.shape().isLeaf() ||
      !(coalesced.stride().isOne() || coalesced.shape().isOne()))
    return Type();
  auto cosizeLeaf = core::cosize(layoutAttr.getRef());
  if (!cosizeLeaf.isStatic())
    return Type();
  auto cosize = cosizeLeaf.staticValue();
  Type elemTy = memRefTy.getElemTy();
  int32_t sparsity = getSparsity(elemTy);
  if (cosize <= 0 || cosize % sparsity != 0)
    return Type();
  int64_t physCount = cosize / sparsity;
  Type rawElemTy = getRawElemType(elemTy);
  if (llvmCompatibleType)
    rawElemTy = projectToLLVMCompatibleElemTy(rawElemTy);
  if (physCount == 1)
    return rawElemTy;
  return VectorType::get({physCount}, rawElemTy);
}

} // namespace mlir::fly
