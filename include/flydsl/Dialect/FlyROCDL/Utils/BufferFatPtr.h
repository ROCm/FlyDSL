// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025 FlyDSL Project Contributors

#ifndef FLYDSL_DIALECT_FLYROCDL_UTILS_BUFFERFATPTR_H
#define FLYDSL_DIALECT_FLYROCDL_UTILS_BUFFERFATPTR_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"

#include "flydsl/Dialect/Fly/IR/FlyDialect.h"
#include "flydsl/Dialect/FlyROCDL/IR/Dialect.h"

#include <numeric>

namespace mlir::fly_rocdl {

class BufferFatPtr {
  static constexpr unsigned kRsrcAddrSpace = 8;   // BufferDesc
  static constexpr unsigned kOffsetBitWidth = 32; // constrained by BufferCopy instruction

  fly::PointerType ptrTy;
  Value fatPtr;

public:
  BufferFatPtr(fly::PointerType ptrTy, Value v) : ptrTy(ptrTy), fatPtr(v) {
    assert(fly::isTargetAddressSpace<BufferDescAddressAttr>(ptrTy.getAddressSpace()));
  }

  // The bare ROCDL buffer resource pointer type (address space 8).
  static LLVM::LLVMPointerType getRsrcPtrType(MLIRContext *ctx) {
    return LLVM::LLVMPointerType::get(ctx, kRsrcAddrSpace);
  }

  static LLVM::LLVMStructType getType(MLIRContext *ctx) {
    return LLVM::LLVMStructType::getLiteral(
        ctx, {getRsrcPtrType(ctx), IntegerType::get(ctx, kOffsetBitWidth)});
  }
  static Value pack(OpBuilder &b, Location loc, Value bufferRsrc, Value valOffset = nullptr) {
    auto structTy = getType(b.getContext());
    Value undef = LLVM::UndefOp::create(b, loc, structTy);
    if (!valOffset) {
      valOffset = arith::ConstantIntOp::create(b, loc, 0, kOffsetBitWidth);
    }
    Value withRsrc = LLVM::InsertValueOp::create(b, loc, undef, bufferRsrc, ArrayRef<int64_t>{0});
    return LLVM::InsertValueOp::create(b, loc, withRsrc, valOffset, ArrayRef<int64_t>{1});
  }

  Value bufferRsrc(OpBuilder &b, Location loc) const {
    return LLVM::ExtractValueOp::create(b, loc, fatPtr, ArrayRef<int64_t>{0});
  }

  Value valOffset(OpBuilder &b, Location loc) const {
    return LLVM::ExtractValueOp::create(b, loc, fatPtr, ArrayRef<int64_t>{1});
  }

  Value offsetInUnits(OpBuilder &b, Location loc, int64_t unitBits) const {
    int64_t elemBits = ptrTy.getRef().storageElementBitWidth();
    int64_t common = std::gcd(elemBits, unitBits);
    int64_t mul = elemBits / common, div = unitBits / common;
    Value off = valOffset(b, loc);
    Type offsetType = off.getType();
    // A fractional scale such as 6/8 can overflow i32 before the division.
    bool widen = mul != 1 && div != 1;
    if (widen)
      off = arith::ExtUIOp::create(b, loc, b.getI64Type(), off);
    auto constant = [&](int64_t value) {
      return arith::ConstantIntOp::create(b, loc, off.getType(), value);
    };
    if (mul != 1)
      off = arith::MulIOp::create(b, loc, off, constant(mul));
    if (div != 1)
      off = arith::DivUIOp::create(b, loc, off, constant(div));
    if (widen)
      off = arith::TruncIOp::create(b, loc, offsetType, off);
    return off;
  }

  Value swizzleByteOffset(OpBuilder &b, Location loc) const {
    Value off = offsetInUnits(b, loc, 8);
    fly::SwizzleAttr swizzle = ptrTy.getSwizzle();
    if (swizzle.isTrivialSwizzle())
      return off;
    auto offsetTy = IntegerType::get(b.getContext(), kOffsetBitWidth);
    int32_t shift = swizzle.getShift();
    int64_t bitMaskValue = ((int64_t{1} << swizzle.getMask()) - 1)
                           << (swizzle.getBase() + std::max(shift, 0));
    Value bitMask = arith::ConstantIntOp::create(b, loc, offsetTy, bitMaskValue);
    Value shiftAmt = arith::ConstantIntOp::create(b, loc, offsetTy, std::abs(shift));
    Value masked = arith::AndIOp::create(b, loc, off, bitMask);
    Value shifted = shift >= 0 ? Value(arith::ShRUIOp::create(b, loc, masked, shiftAmt))
                               : Value(arith::ShLIOp::create(b, loc, masked, shiftAmt));
    return arith::XOrIOp::create(b, loc, off, shifted);
  }

  Value addOffset(OpBuilder &b, Location loc, Value delta) const {
    Type offTy = IntegerType::get(b.getContext(), kOffsetBitWidth);
    if (delta.getType() != offTy) {
      if (delta.getType().isIndex())
        delta = arith::IndexCastOp::create(b, loc, offTy, delta);
      else if (delta.getType().getIntOrFloatBitWidth() < kOffsetBitWidth)
        delta = arith::ExtSIOp::create(b, loc, offTy, delta);
      else
        delta = arith::TruncIOp::create(b, loc, offTy, delta);
    }
    Value newOff = arith::AddIOp::create(b, loc, valOffset(b, loc), delta);
    return pack(b, loc, bufferRsrc(b, loc), newOff);
  }
};

} // namespace mlir::fly_rocdl

#endif // FLYDSL_DIALECT_FLYROCDL_UTILS_BUFFERFATPTR_H
