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

/// Scales an integer offset `off` by the rational factor `num / den` (reduced by gcd),
/// widening to i64 when both multiplier and divisor remain > 1 to avoid intermediate overflow.
inline Value scaleRationalOffset(OpBuilder &b, Location loc, Value off, int64_t num, int64_t den,
                                 bool isSigned = false, bool preserveWidth = true) {
  assert(num > 0 && den > 0 && "scaleRationalOffset expects positive rational factor");
  int64_t common = std::gcd(num, den);
  int64_t mul = num / common;
  int64_t div = den / common;
  Type offsetType = off.getType();
  // A fractional scale such as 6/8 can overflow i32 before the division.
  bool widen = mul != 1 && div != 1 && offsetType.getIntOrFloatBitWidth() < 64;
  if (widen)
    off = isSigned ? Value(arith::ExtSIOp::create(b, loc, b.getI64Type(), off))
                   : Value(arith::ExtUIOp::create(b, loc, b.getI64Type(), off));
  auto constant = [&](int64_t value) {
    return arith::ConstantIntOp::create(b, loc, off.getType(), value);
  };
  if (mul != 1)
    off = arith::MulIOp::create(b, loc, off, constant(mul));
  if (div != 1)
    off = isSigned ? Value(arith::DivSIOp::create(b, loc, off, constant(div)))
                   : Value(arith::DivUIOp::create(b, loc, off, constant(div)));
  if (widen && preserveWidth)
    off = arith::TruncIOp::create(b, loc, offsetType, off);
  return off;
}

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

  Value offsetInUnits(OpBuilder &b, Location loc, int64_t unitBits,
                      int64_t unitSparsity = 1) const {
    auto ref = ptrTy.getRef();
    int64_t elemBits = ref.storageElementBitWidth();
    int64_t elemSparsity = ref.sparsity();
    return scaleRationalOffset(b, loc, valOffset(b, loc), elemBits * unitSparsity,
                               unitBits * elemSparsity);
  }

  /// Scales a logical-element offset `elemOff` (e.g., buffer soffset) to bytes.
  Value elemOffsetToBytes(OpBuilder &b, Location loc, Value elemOff) const {
    auto ref = ptrTy.getRef();
    return scaleRationalOffset(b, loc, elemOff, ref.storageElementBitWidth(),
                               int64_t{8} * ref.sparsity());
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
