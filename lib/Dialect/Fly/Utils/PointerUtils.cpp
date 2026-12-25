// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025 FlyDSL Project Contributors

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "llvm/ADT/bit.h"

#include <algorithm>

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

unsigned getLLVMAlignment(fly::PointerType ptrTy) {
  int32_t align = ptrTy.getAlignment().getAlignment();
  if (align <= 0)
    return 0;
  // AlignAttr may have odd factors. Only low zero bits below the swizzle base
  // are guaranteed to survive the address XOR.
  int lowZeros = llvm::countr_zero(static_cast<unsigned>(align));
  auto swizzle = ptrTy.getSwizzle();
  if (!swizzle.isTrivialSwizzle())
    lowZeros = std::min(lowZeros, swizzle.getBase());
  return 1u << lowZeros;
}

Type projectToLLVMCompatibleElemTy(Type elemTy) {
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
  auto layoutAttr = cast<LayoutAttr>(memRefTy.getLayout());
  auto cosize = core::cosize(layoutAttr.getRef()).staticValue();
  Type elemTy = memRefTy.getElemTy();
  if (llvmCompatibleType)
    elemTy = projectToLLVMCompatibleElemTy(elemTy);
  if (cosize == 1)
    return elemTy;
  return VectorType::get({cosize}, elemTy);
}

} // namespace mlir::fly
