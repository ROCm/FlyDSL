// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors

#include "flydsl/Dialect/Fly/IR/FlyDialect.h"
#include "flydsl/Dialect/Fly/Utils/PointerUtils.h"
#include "flydsl/Dialect/FlyROCDL/IR/Dialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/IR/BuiltinTypes.h"

#include "flydsl/Dialect/Fly/Utils/ThrValLayoutMacro.h.inc"

#include "../GFX1250/WmmaLayout.h"

using namespace mlir;
using namespace mlir::fly;

namespace mlir::fly_rocdl {

//===----------------------------------------------------------------------===//
// GFX120X (RDNA4: gfx1200, gfx1201) WMMA wave32.
//
// RDNA4 sits between the two existing WMMA atoms:
//   * Floating-point instruction shapes are the gfx11 ones (16x16x16
//     fp16/bf16/fp8/bf8), and the
//     ROCDL intrinsics take the plain 3-operand {a, b, c} form — unlike
//     gfx1250, whose 16x16x32 ops carry mods/reuse operands.
//   * The register ABI is the gfx1250 "v8" one — each lane holds K/2 = 8 A/B
//     elements instead of the gfx11 16 (which broadcast across lane halves).
//     K=16 A/B and all C fragments reuse the gfx1250 helpers (same numbers as
//     numBlocks==1 / 32-bit C). IU4 K=32 uses a local A/B layout.
//===----------------------------------------------------------------------===//

namespace {

// GFX120X-local. Do NOT call gfx1250::getThrValLayoutAB(ctx, 32, i4):
// gfx1250 has no V_WMMA_I32_16X16X32_IU4 (LLVM gates the pattern on
// HasWMMA128bInsts + isGFX11PlusNot12_50), so that helper's numBlocks==2
// output for this shape is an untested extrapolation, not a second ABI.
// Paper check vs gfx1250 numBlocks==2:
//   (g,v)=(0,8): RDNA4 K=16g+v = 8;  gfx1250 = 16
//   (g,v)=(1,0): RDNA4 K=16g+v = 16; gfx1250 = 8
static LayoutAttr getThrValLayoutAB_IU4_K32(MLIRContext *ctx) {
  auto getContext = [&]() { return ctx; };
  // RDNA4 ISA §7.12.2 A-matrix 16×32 data size 4, wave32:
  //   lane = {K[4], M[3:0]}, vgpr = K[3], startPosn = K[2:0]
  //   => M = l%16,  K = (l/16)*16 + v     v ∈ [0, 16)
  // column-major (M,K) stride (1, 16):
  //   pos = M + K*16 = (l%16)*1 + (l/16)*256 + v*16
  return FxLayout(FxShape(FxThr(16, 2), FxVal(16)), FxStride(FxThr(1, 256), FxVal(16)));
}

} // namespace

bool MmaOpGFX120X_WMMAType::isStatic() const { return true; }

Type MmaOpGFX120X_WMMAType::getValTypeA() const { return getElemTyA(); }
Type MmaOpGFX120X_WMMAType::getValTypeB() const { return getElemTyB(); }
Type MmaOpGFX120X_WMMAType::getValTypeC() const { return getElemTyAcc(); }
Type MmaOpGFX120X_WMMAType::getValTypeD() const { return getElemTyAcc(); }

Attribute MmaOpGFX120X_WMMAType::getThrLayout() const { return FxLayout(FxC(32), FxC(1)); }

Attribute MmaOpGFX120X_WMMAType::getShapeMNK() const {
  return IntTupleAttr::get(ArrayAttr::get(getContext(), {FxC(getM()), FxC(getN()), FxC(getK())}));
}

// K=16 integer A/B: same numbers as gfx1250 numBlocks==1.
// Authority: RDNA4 ISA §7.12.2 A-matrix 16×16, data size 4 (IU4) and data
// size 8 (IU8) — different rows, same map M = l%16, K = (l/16)*8 + v.
Attribute MmaOpGFX120X_WMMAType::getThrValLayoutA() const {
  if (getElemTyA().isInteger(4) && getK() == 32)
    return getThrValLayoutAB_IU4_K32(getContext());
  return gfx1250::getThrValLayoutAB(getContext(), getK(), getElemTyA());
}

Attribute MmaOpGFX120X_WMMAType::getThrValLayoutB() const {
  if (getElemTyB().isInteger(4) && getK() == 32)
    return getThrValLayoutAB_IU4_K32(getContext());
  return gfx1250::getThrValLayoutAB(getContext(), getK(), getElemTyB());
}

Attribute MmaOpGFX120X_WMMAType::getThrValLayoutC() const {
  return gfx1250::getThrValLayoutCD(getContext(), getElemTyAcc());
}

static bool isFp8OrBf8(Type elemTy) { return isa<Float8E4M3FNType, Float8E5M2Type>(elemTy); }

LogicalResult MmaOpGFX120X_WMMAType::verify(function_ref<InFlightDiagnostic()> emitError, int32_t m,
                                            int32_t n, int32_t k, Type elemTyA, Type elemTyB,
                                            Type elemTyAcc, bool signA, bool signB, bool clamp) {
  if (m != 16 || n != 16) {
    return emitError() << "GFX120X WMMA requires M=N=16, got " << m << "x" << n;
  }

  const bool isFp8 = isFp8OrBf8(elemTyA) && isFp8OrBf8(elemTyB) && elemTyAcc.isF32();
  const bool isFp = (elemTyA.isF16() && elemTyB.isF16() && elemTyAcc.isF32()) ||
                    (elemTyA.isBF16() && elemTyB.isBF16() && elemTyAcc.isF32()) || isFp8;

  auto isInt = [](Type t, unsigned width) {
    auto it = dyn_cast<IntegerType>(t);
    return it && it.getWidth() == width;
  };
  const bool isI8 = isInt(elemTyA, 8) && isInt(elemTyB, 8) && elemTyAcc.isSignlessInteger(32);
  const bool isI4 = isInt(elemTyA, 4) && isInt(elemTyB, 4) && elemTyAcc.isSignlessInteger(32);

  if (!isFp && !isI8 && !isI4) {
    return emitError() << "unsupported GFX120X WMMA configuration: " << m << "x" << n << "x" << k
                       << " with A=" << elemTyA << ", B=" << elemTyB << ", Acc=" << elemTyAcc;
  }

  if (isFp) {
    if (k != 16) {
      return emitError() << "GFX120X WMMA floating-point forms require M=N=K=16, got " << m << "x"
                         << n << "x" << k;
    }
    if (signA || signB || clamp) {
      return emitError() << "GFX120X WMMA floating-point path does not accept signA/signB/clamp "
                            "(the ROCDL fp WMMA intrinsics have no such operands); got signA="
                         << signA << ", signB=" << signB << ", clamp=" << clamp;
    }
  }

  if (isI8 && k != 16) {
    return emitError() << "GFX120X WMMA IU8 requires K=16, got " << m << "x" << n << "x" << k;
  }
  if (isI4 && k != 16 && k != 32) {
    return emitError() << "GFX120X WMMA IU4 requires K=16 or K=32, got " << m << "x" << n << "x"
                       << k;
  }

  return success();
}

//===----------------------------------------------------------------------===//
// Codegen: lower the atom call to a rocdl.wmma.* intrinsic op.
//===----------------------------------------------------------------------===//

// A/B operand vector type on RDNA4 wave32 for 16x16x16: M*K/32 = 8 elements
// per lane.
//   fp16 -> vector<8xf16>
//   bf16 -> vector<8xi16>   (the bf16 WMMA intrinsic takes integer operands)
//   fp8/bf8 -> vector<2xi32>   (8 packed 8-bit values)
//   iu8 K=16 -> vector<2xi32>  (8 packed 8-bit values)
//   iu4 K=16 -> i32            (8 packed 4-bit values)
//   iu4 K=32 -> vector<2xi32>  (16 packed 4-bit values)
static Type getWmmaABType(MLIRContext *ctx, Type elemTy, int32_t k) {
  Type i32Ty = IntegerType::get(ctx, 32);
  if (elemTy.isInteger(4) && k == 16)
    return i32Ty;
  if (elemTy.isInteger(4) && k == 32)
    return VectorType::get({2}, i32Ty);
  if (elemTy.isInteger(8) && k == 16)
    return VectorType::get({2}, i32Ty);
  if (isFp8OrBf8(elemTy))
    return VectorType::get({2}, i32Ty);
  if (elemTy.isBF16())
    return VectorType::get({8}, IntegerType::get(ctx, 16));
  if (elemTy.isF16())
    return VectorType::get({8}, elemTy);
  return nullptr;
}

// Accumulator/result vector type on RDNA4 wave32: 8 f32/i32 slots per lane.
static Type getWmmaAccRawType(Type elemTyAcc) {
  if (elemTyAcc.isF32() || elemTyAcc.isInteger(32))
    return VectorType::get({8}, elemTyAcc);
  return nullptr;
}

FailureOr<Value> MmaOpGFX120X_WMMAType::emitAtomCallSSA(
    OpBuilder &builder, Location loc, Type /*resultTy*/, Type /*mmaAtomTyArg*/, Type /*dTyArg*/,
    TypeRange /*aTyArg*/, TypeRange /*bTyArg*/, Type /*cTyArg*/, Value /*atomVal*/, Value /*d*/,
    ValueRange aValues, ValueRange bValues, Value c) const {
  if (aValues.size() != 1 || bValues.size() != 1) {
    emitError(loc, "this MMA atom does not support auxiliary operands");
    return failure();
  }
  Value a = aValues.front();
  Value b = bValues.front();

  int32_t m = getM();
  int32_t n = getN();
  int32_t k = getK();
  Type elemTyA = getElemTyA();
  Type elemTyB = getElemTyB();
  Type elemTyAcc = getElemTyAcc();
  MLIRContext *ctx = builder.getContext();

  if (m != 16 || n != 16)
    return failure();

  Type abTyA = getWmmaABType(ctx, elemTyA, k);
  Type abTyB = getWmmaABType(ctx, elemTyB, k);
  Type rawAccTy = getWmmaAccRawType(elemTyAcc);
  if (!abTyA || !abTyB || !rawAccTy)
    return failure();

  if (a.getType() != abTyA)
    a = LLVM::BitcastOp::create(builder, loc, abTyA, a);
  if (b.getType() != abTyB)
    b = LLVM::BitcastOp::create(builder, loc, abTyB, b);
  if (c.getType() != rawAccTy)
    c = LLVM::BitcastOp::create(builder, loc, rawAccTy, c);

  if (elemTyA.isF16() && elemTyB.isF16())
    return ROCDL::wmma_f32_16x16x16_f16::create(builder, loc, rawAccTy, a, b, c).getResult();
  if (elemTyA.isBF16() && elemTyB.isBF16())
    return ROCDL::wmma_f32_16x16x16_bf16::create(builder, loc, rawAccTy, a, b, c).getResult();
  if (isa<Float8E4M3FNType>(elemTyA) && isa<Float8E4M3FNType>(elemTyB))
    return ROCDL::wmma_f32_16x16x16_fp8_fp8::create(builder, loc, rawAccTy, a, b, c).getResult();
  if (isa<Float8E4M3FNType>(elemTyA) && isa<Float8E5M2Type>(elemTyB))
    return ROCDL::wmma_f32_16x16x16_fp8_bf8::create(builder, loc, rawAccTy, a, b, c).getResult();
  if (isa<Float8E5M2Type>(elemTyA) && isa<Float8E4M3FNType>(elemTyB))
    return ROCDL::wmma_f32_16x16x16_bf8_fp8::create(builder, loc, rawAccTy, a, b, c).getResult();
  if (isa<Float8E5M2Type>(elemTyA) && isa<Float8E5M2Type>(elemTyB))
    return ROCDL::wmma_f32_16x16x16_bf8_bf8::create(builder, loc, rawAccTy, a, b, c).getResult();

  // Integer forms share the sign and clamp attributes.
  StringRef opName;
  if (elemTyA.isInteger(8) && elemTyB.isInteger(8) && elemTyAcc.isInteger(32) && k == 16)
    opName = ROCDL::wmma_i32_16x16x16_iu8::getOperationName();
  else if (elemTyA.isInteger(4) && elemTyB.isInteger(4) && elemTyAcc.isInteger(32) && k == 16)
    opName = ROCDL::wmma_i32_16x16x16_iu4::getOperationName();
  else if (elemTyA.isInteger(4) && elemTyB.isInteger(4) && elemTyAcc.isInteger(32) && k == 32)
    opName = ROCDL::wmma_i32_16x16x32_iu4::getOperationName();

  if (!opName.empty()) {
    OperationState state(loc, opName);
    state.addTypes(rawAccTy);
    state.addOperands({a, b, c});
    state.addAttribute("signA", builder.getBoolAttr(getSignA()));
    state.addAttribute("signB", builder.getBoolAttr(getSignB()));
    state.addAttribute("clamp", builder.getBoolAttr(getClamp()));
    return builder.create(state)->getResult(0);
  }

  return failure();
}

LogicalResult MmaOpGFX120X_WMMAType::emitAtomCall(OpBuilder &builder, Location loc, Type mmaAtomTy,
                                                  Type /*dMemTy*/, TypeRange /*aMemTy*/,
                                                  TypeRange /*bMemTy*/, Type /*cMemTy*/,
                                                  Value atomVal, Value dPtr, ValueRange aPtrs,
                                                  ValueRange bPtrs, Value cPtr) const {
  if (aPtrs.size() != 1 || bPtrs.size() != 1) {
    emitError(loc, "this MMA atom does not support auxiliary operands");
    return failure();
  }
  Value aPtr = aPtrs.front();
  Value bPtr = bPtrs.front();

  MLIRContext *ctx = builder.getContext();

  Type abTyA = getWmmaABType(ctx, getElemTyA(), getK());
  Type abTyB = getWmmaABType(ctx, getElemTyB(), getK());
  Type accTy = getWmmaAccRawType(getElemTyAcc());
  if (!abTyA || !abTyB || !accTy)
    return failure();

  Value a = LLVM::LoadOp::create(builder, loc, abTyA, aPtr);
  Value b = LLVM::LoadOp::create(builder, loc, abTyB, bPtr);
  Value c = LLVM::LoadOp::create(builder, loc, accTy, cPtr);

  auto res = emitAtomCallSSA(builder, loc, Type{}, mmaAtomTy, accTy, abTyA, abTyB, accTy, atomVal,
                             Value{}, a, b, c);
  if (failed(res))
    return failure();
  LLVM::StoreOp::create(builder, loc, *res, dPtr);
  return success();
}

//===----------------------------------------------------------------------===//
// MmaOpGFX120X_SWMMAC (2:4 structured sparse, RDNA4 wave32)
//===----------------------------------------------------------------------===//

namespace {

// RDNA4 ISA §7.12.4 wave32 logical (M=16, K) A/B thread-value layout.
// Reference space is column-major (M=16, K) with stride (1, 16).
//   * 16-bit elements (f16/bf16, K=32): interleaved 8-element K blocks across
//     the two half-waves (g = lane / 16):
//       M = lane % 16,  K = 16 * b + 8 * g + v0  (v0 in [0, 8), b in [0, 2))
//       ((16, 2), (8, 2)) : ((1, 128), (16, 256))
//   * 8-bit / 4-bit elements (fp8/bf8/iu8 K=32, iu4 K=32/64): contiguous
//     half-wave slices along K:
//       M = lane % 16,  K = g * (K / 2) + v      (v in [0, K / 2))
//       ((16, 2), K / 2) : ((1, (K / 2) * 16), 16)
static LayoutAttr getSwmmacThrValLayoutAB(MLIRContext *ctx, int32_t k, Type elemTy) {
  auto getContext = [&]() { return ctx; };
  if (elemTy.isF16() || elemTy.isBF16()) {
    // K=32: two 8-element K blocks per lane, interleaved across g=0/1.
    return FxLayout(FxShape(FxThr(16, 2), FxVal(8, 2)), FxStride(FxThr(1, 128), FxVal(16, 256)));
  }
  int32_t valsPerLane = k / 2;
  return FxLayout(FxShape(FxThr(16, 2), FxVal(valsPerLane)),
                  FxStride(FxThr(1, valsPerLane * 16), FxVal(16)));
}

// RDNA4 wave32 SWMMAC C/D layout (contiguous for both 32-bit f32/i32 and
// 16-bit f16/bf16 accumulators; unlike gfx1250::getThrValLayoutCD which packs
// 16-bit accumulators as ((16,2),(4,2)):((16,8),(2,1))):
//   M = (lane / 16) * 8 + v,  N = lane % 16,  v in [0, 8)
// Column-major (M=16, N=16) stride (1, 16):
//   pos = M + N * 16 = (lane % 16) * 16 + (lane / 16) * 8 + v
static LayoutAttr getSwmmacThrValLayoutCD(MLIRContext *ctx) {
  auto getContext = [&]() { return ctx; };
  return FxLayout(FxShape(FxThr(16, 2), FxVal(8)), FxStride(FxThr(16, 8), FxVal(1)));
}

// Per-lane A/B operand register type on RDNA4 wave32 for stored K dimension
// `kStored` (`valsPerLane = kStored / 2` elements per lane):
//   fp16    kStored=16/32    -> vector<8xf16> / vector<16xf16>
//   bf16    kStored=16/32    -> vector<8xi16> / vector<16xi16>
//   fp8/bf8 kStored=16/32    -> vector<2xi32> / vector<4xi32>
//   iu8     kStored=16/32    -> vector<2xi32> / vector<4xi32>
//   iu4     kStored=16/32/64 -> i32 / vector<2xi32> / vector<4xi32>
static Type getSwmmacABType(MLIRContext *ctx, Type elemTy, int32_t kStored) {
  Type i32Ty = IntegerType::get(ctx, 32);
  if (elemTy.isSignlessInteger(4)) {
    if (kStored == 16)
      return i32Ty;
    if (kStored == 32)
      return VectorType::get({2}, i32Ty);
    if (kStored == 64)
      return VectorType::get({4}, i32Ty);
    return nullptr;
  }
  if (elemTy.isSignlessInteger(8) || isFp8OrBf8(elemTy)) {
    if (kStored == 16)
      return VectorType::get({2}, i32Ty);
    if (kStored == 32)
      return VectorType::get({4}, i32Ty);
    return nullptr;
  }
  if (elemTy.isBF16() && (kStored == 16 || kStored == 32))
    return VectorType::get({kStored / 2}, IntegerType::get(ctx, 16));
  if (elemTy.isF16() && (kStored == 16 || kStored == 32))
    return VectorType::get({kStored / 2}, elemTy);
  return nullptr;
}

// Accumulator/result vector type for GFX120X SWMMAC ROCDL intrinsics:
//   f32 / i32 / f16 -> vector<8xf32> / vector<8xi32> / vector<8xf16>
//   bf16            -> vector<8xi16> (rocdl.swmmac.bf16.16x16x32.bf16 ABI)
static Type getSwmmacAccRawType(MLIRContext *ctx, Type elemTyAcc) {
  if (elemTyAcc.isF32() || elemTyAcc.isSignlessInteger(32) || elemTyAcc.isF16())
    return VectorType::get({8}, elemTyAcc);
  if (elemTyAcc.isBF16())
    return VectorType::get({8}, IntegerType::get(ctx, 16));
  return nullptr;
}

static int64_t getLlvmCompatibleBitWidth(Type ty) {
  if (!LLVM::isCompatibleType(ty))
    return -1;
  if (ty.isIntOrFloat())
    return ty.getIntOrFloatBitWidth();
  if (auto vecTy = dyn_cast<VectorType>(ty)) {
    if (vecTy.getRank() == 1 && !vecTy.isScalable() && vecTy.getElementType().isIntOrFloat())
      return vecTy.getNumElements() * vecTy.getElementTypeBitWidth();
  }
  return -1;
}

static FailureOr<Value> bitcastSwmmacValue(OpBuilder &builder, Location loc, Value val,
                                           Type targetTy, StringRef role) {
  if (val.getType() == targetTy)
    return val;
  int64_t srcBits = getLlvmCompatibleBitWidth(val.getType());
  int64_t dstBits = getLlvmCompatibleBitWidth(targetTy);
  if (srcBits <= 0 || srcBits != dstBits) {
    emitError(loc) << "GFX120X SWMMAC " << role << " type " << val.getType()
                   << " cannot be bitcast to " << targetTy;
    return failure();
  }
  return LLVM::BitcastOp::create(builder, loc, targetTy, val).getResult();
}

static bool isContiguousStaticRegMemLayout(fly::LayoutAttr layoutAttr) {
  if (!layoutAttr)
    return false;
  auto coalesced = fly::core::coalesce(layoutAttr.getRef());
  if (coalesced.isError() || !coalesced.shape().isStatic() || !coalesced.stride().isStatic())
    return false;
  if (!coalesced.shape().isLeaf())
    return false;
  return coalesced.stride().isOne() || coalesced.shape().isOne();
}

static LogicalResult verifyContiguousRegMemType(Location loc, Type origTy, Type expectedRawTy,
                                                StringRef role) {
  auto memTy = dyn_cast_or_null<fly::MemRefType>(origTy);
  if (!memTy) {
    emitError(loc) << "GFX120X SWMMAC " << role << " pointer operand requires a register memref";
    return failure();
  }
  auto layoutAttr = dyn_cast<fly::LayoutAttr>(memTy.getLayout());
  Type ssaTy = fly::RegMem2SSAType(memTy, /*llvmCompatibleType=*/true);
  Type rawElemTy = fly::getRawElemType(memTy.getElemTy());
  if (!ssaTy || !isContiguousStaticRegMemLayout(layoutAttr) ||
      !memTy.getSwizzle().isTrivialSwizzle() || rawElemTy.isInteger(1)) {
    emitError(loc) << "GFX120X SWMMAC " << role
                   << " register memref cannot be loaded/stored as a contiguous vector: " << memTy;
    return failure();
  }
  int64_t actualBits = getLlvmCompatibleBitWidth(ssaTy);
  int64_t expectedBits = getLlvmCompatibleBitWidth(expectedRawTy);
  if (actualBits <= 0 || actualBits != expectedBits) {
    emitError(loc) << "GFX120X SWMMAC " << role << " register memref bit-width mismatch: got "
                   << actualBits << " bits (" << memTy << "), expected " << expectedBits
                   << " bits (" << expectedRawTy << ")";
    return failure();
  }
  return success();
}

static FailureOr<Type> resolveSwmmacIndexRegMemLoadType(Location loc, Type origTy, int32_t k) {
  auto idxMemTy = dyn_cast_or_null<fly::MemRefType>(origTy);
  if (!idxMemTy) {
    emitError(loc) << "GFX120X SWMMAC sparse index pointer operand requires a register memref";
    return failure();
  }
  auto layoutAttr = dyn_cast<fly::LayoutAttr>(idxMemTy.getLayout());
  Type idxLoadTy = fly::RegMem2SSAType(idxMemTy, /*llvmCompatibleType=*/true);
  if (!idxLoadTy || !isContiguousStaticRegMemLayout(layoutAttr) ||
      !idxMemTy.getSwizzle().isTrivialSwizzle()) {
    emitError(loc) << "GFX120X SWMMAC sparse index register memref cannot be loaded/stored "
                      "as a contiguous vector: "
                   << idxMemTy;
    return failure();
  }
  auto rawIntTy = dyn_cast<IntegerType>(fly::getRawElemType(idxMemTy.getElemTy()));
  if (!rawIntTy || !rawIntTy.isSignless() || rawIntTy.getWidth() < 8) {
    emitError(loc) << "GFX120X SWMMAC (K=" << k << ") expects a "
                   << (k == 32 ? "16-bit or 32-bit" : "32-bit")
                   << " sparse index operand (signless >=8-bit integer or 1-D vector), got "
                   << idxMemTy;
    return failure();
  }
  int64_t idxBits = getLlvmCompatibleBitWidth(idxLoadTy);
  if (idxBits != 32 && !(k == 32 && idxBits == 16)) {
    emitError(loc) << "GFX120X SWMMAC (K=" << k
                   << ") sparse index register memref bit-width mismatch: got " << idxBits
                   << " bits (" << idxMemTy << "), expected " << (k == 32 ? "16 or 32" : "32")
                   << " bits";
    return failure();
  }
  return idxLoadTy;
}

// Normalize the 2:4 sparse selector operand to i32 for `rocdl.swmmac.*`.
//   * K=32: 16 logical elements/lane -> 16 selector bits (`i16` or
//     `vector<2xi8>` from `!fly.sparse_elem<8, i8>`, zero-extended to `i32`),
//     or an explicit 32-bit word (`i32`, `vector<4xi8>`, `vector<2xi16>`).
//   * K=64: 32 logical elements/lane -> 32 selector bits (`i32`,
//     `vector<4xi8>`, `vector<2xi16>`, or `vector<1xi32>`).
static FailureOr<Value> normalizeSwmmacSparseIndex(OpBuilder &builder, Location loc,
                                                   Value sparseIdx, int32_t k) {
  MLIRContext *ctx = builder.getContext();
  Type i32Ty = IntegerType::get(ctx, 32);
  Type i16Ty = IntegerType::get(ctx, 16);
  Type ty = sparseIdx.getType();

  if (ty == i32Ty)
    return sparseIdx;

  int64_t totalBits = 0;
  if (auto intTy = dyn_cast<IntegerType>(ty)) {
    if (intTy.isSignless() && intTy.getWidth() >= 8)
      totalBits = intTy.getWidth();
  } else if (auto vecTy = dyn_cast<VectorType>(ty)) {
    auto elemIntTy = dyn_cast<IntegerType>(vecTy.getElementType());
    if (vecTy.getRank() == 1 && !vecTy.isScalable() && elemIntTy && elemIntTy.isSignless() &&
        elemIntTy.getWidth() >= 8)
      totalBits = vecTy.getNumElements() * elemIntTy.getWidth();
  }

  if (totalBits == 32)
    return LLVM::BitcastOp::create(builder, loc, i32Ty, sparseIdx).getResult();

  if (totalBits == 16 && k == 32) {
    Value asI16 = (ty == i16Ty)
                      ? sparseIdx
                      : LLVM::BitcastOp::create(builder, loc, i16Ty, sparseIdx).getResult();
    return LLVM::ZExtOp::create(builder, loc, i32Ty, asI16).getResult();
  }

  emitError(loc) << "GFX120X SWMMAC (K=" << k << ") expects a "
                 << (k == 32 ? "16-bit or 32-bit" : "32-bit")
                 << " sparse index operand (signless >=8-bit integer or 1-D vector), got " << ty;
  return failure();
}

} // namespace

bool MmaOpGFX120X_SWMMACType::isStatic() const { return true; }

Type MmaOpGFX120X_SWMMACType::getValTypeA() const {
  return fly::SparseElemType::get(getContext(), 2, getElemTyA());
}
Type MmaOpGFX120X_SWMMACType::getValTypeB() const { return getElemTyB(); }
Type MmaOpGFX120X_SWMMACType::getValTypeC() const { return getElemTyAcc(); }
Type MmaOpGFX120X_SWMMACType::getValTypeD() const { return getElemTyAcc(); }
Type MmaOpGFX120X_SWMMACType::getValTypeE() const {
  return fly::SparseElemType::get(getContext(), 8, IntegerType::get(getContext(), 8));
}

Attribute MmaOpGFX120X_SWMMACType::getThrLayout() const { return FxLayout(FxC(32), FxC(1)); }

Attribute MmaOpGFX120X_SWMMACType::getShapeMNK() const {
  return IntTupleAttr::get(ArrayAttr::get(getContext(), {FxC(getM()), FxC(getN()), FxC(getK())}));
}

// Logical A spans all (16, K) coordinates; `!fly.sparse_elem<2, elemTyA>`
// compresses physical storage and copy widths by 2x (K/4 physical elems/lane).
Attribute MmaOpGFX120X_SWMMACType::getThrValLayoutA() const {
  return getSwmmacThrValLayoutAB(getContext(), getK(), getElemTyA());
}

// Dense B spans all (16, K) coordinates (K/2 elements/lane).
Attribute MmaOpGFX120X_SWMMACType::getThrValLayoutB() const {
  return getSwmmacThrValLayoutAB(getContext(), getK(), getElemTyB());
}

Attribute MmaOpGFX120X_SWMMACType::getThrValLayoutC() const {
  return getSwmmacThrValLayoutCD(getContext());
}

Attribute MmaOpGFX120X_SWMMACType::getThrValLayoutE() const { return getThrValLayoutA(); }

LogicalResult MmaOpGFX120X_SWMMACType::verify(function_ref<InFlightDiagnostic()> emitError,
                                              int32_t m, int32_t n, int32_t k, Type elemTyA,
                                              Type elemTyB, Type elemTyAcc, bool signA, bool signB,
                                              bool clamp) {
  if (m != 16 || n != 16)
    return emitError() << "GFX120X SWMMAC requires M=N=16, got " << m << "x" << n;

  const bool isFp16 =
      elemTyA.isF16() && elemTyB.isF16() && (elemTyAcc.isF32() || elemTyAcc.isF16());
  const bool isBf16 =
      elemTyA.isBF16() && elemTyB.isBF16() && (elemTyAcc.isF32() || elemTyAcc.isBF16());
  const bool isFp8 = isFp8OrBf8(elemTyA) && isFp8OrBf8(elemTyB) && elemTyAcc.isF32();
  const bool isFp = isFp16 || isBf16 || isFp8;
  const bool isI8 = elemTyA.isSignlessInteger(8) && elemTyB.isSignlessInteger(8) &&
                    elemTyAcc.isSignlessInteger(32);
  const bool isI4 = elemTyA.isSignlessInteger(4) && elemTyB.isSignlessInteger(4) &&
                    elemTyAcc.isSignlessInteger(32);

  if (!isFp && !isI8 && !isI4) {
    return emitError() << "unsupported GFX120X SWMMAC configuration: " << m << "x" << n << "x" << k
                       << " with A=" << elemTyA << ", B=" << elemTyB << ", Acc=" << elemTyAcc;
  }

  if (isFp) {
    if (k != 32) {
      return emitError() << "GFX120X SWMMAC floating-point forms require M=N=16, K=32, got " << m
                         << "x" << n << "x" << k;
    }
    if (signA || signB || clamp) {
      return emitError() << "GFX120X SWMMAC floating-point path does not accept signA/signB/clamp "
                            "(the ROCDL fp SWMMAC intrinsics have no such operands); got signA="
                         << signA << ", signB=" << signB << ", clamp=" << clamp;
    }
  }

  if (isI8 && k != 32)
    return emitError() << "GFX120X SWMMAC IU8 requires K=32, got " << m << "x" << n << "x" << k;
  if (isI4 && k != 32 && k != 64) {
    return emitError() << "GFX120X SWMMAC IU4 requires K=32 or K=64, got " << m << "x" << n << "x"
                       << k;
  }

  return success();
}

FailureOr<Value>
MmaOpGFX120X_SWMMACType::emitAtomCallSSA(OpBuilder &builder, Location loc, Type resultTy,
                                         Type /*mmaAtomTyArg*/, Type dTyArg, TypeRange aTyArg,
                                         TypeRange bTyArg, Type cTyArg, Value /*atomVal*/, Value d,
                                         ValueRange aValues, ValueRange bValues, Value c) const {
  if (aValues.size() != 2 || bValues.size() != 1) {
    emitError(loc, "GFX120X SWMMAC expects [a, sparse_index] for A and [b] for B");
    return failure();
  }
  Value a = aValues[0];
  Value sparseIdx = aValues[1];
  Value b = bValues.front();

  int32_t m = getM();
  int32_t n = getN();
  int32_t k = getK();
  Type elemTyA = getElemTyA();
  Type elemTyB = getElemTyB();
  Type elemTyAcc = getElemTyAcc();
  MLIRContext *ctx = builder.getContext();

  if (m != 16 || n != 16)
    return failure();

  Type abTyA = getSwmmacABType(ctx, elemTyA, k / 2);
  Type abTyB = getSwmmacABType(ctx, elemTyB, k);
  Type rawAccTy = getSwmmacAccRawType(ctx, elemTyAcc);
  if (!abTyA || !abTyB || !rawAccTy)
    return failure();

  if (!resultTy && d) {
    if (!isa<LLVM::LLVMPointerType>(d.getType()) ||
        failed(verifyContiguousRegMemType(loc, dTyArg, rawAccTy, "D")))
      return failure();
  }

  const bool aIsPtr = isa<LLVM::LLVMPointerType>(a.getType());
  const bool idxIsPtr = isa<LLVM::LLVMPointerType>(sparseIdx.getType());
  const bool bIsPtr = isa<LLVM::LLVMPointerType>(b.getType());
  const bool cIsPtr = isa<LLVM::LLVMPointerType>(c.getType());

  if (aIsPtr &&
      failed(verifyContiguousRegMemType(loc, aTyArg.empty() ? Type{} : aTyArg[0], abTyA, "A")))
    return failure();
  Type idxLoadTy;
  if (idxIsPtr) {
    FailureOr<Type> resolvedIdxTy =
        resolveSwmmacIndexRegMemLoadType(loc, aTyArg.size() > 1 ? aTyArg[1] : Type{}, k);
    if (failed(resolvedIdxTy))
      return failure();
    idxLoadTy = *resolvedIdxTy;
  }
  if (bIsPtr &&
      failed(verifyContiguousRegMemType(loc, bTyArg.empty() ? Type{} : bTyArg[0], abTyB, "B")))
    return failure();
  if (cIsPtr && failed(verifyContiguousRegMemType(loc, cTyArg, rawAccTy, "C")))
    return failure();

  if (aIsPtr)
    a = LLVM::LoadOp::create(builder, loc, abTyA, a);
  if (idxIsPtr)
    sparseIdx = LLVM::LoadOp::create(builder, loc, idxLoadTy, sparseIdx);
  if (bIsPtr)
    b = LLVM::LoadOp::create(builder, loc, abTyB, b);
  if (cIsPtr)
    c = LLVM::LoadOp::create(builder, loc, rawAccTy, c);

  FailureOr<Value> castA = bitcastSwmmacValue(builder, loc, a, abTyA, "A");
  FailureOr<Value> castB = bitcastSwmmacValue(builder, loc, b, abTyB, "B");
  FailureOr<Value> castC = bitcastSwmmacValue(builder, loc, c, rawAccTy, "C");
  if (failed(castA) || failed(castB) || failed(castC))
    return failure();
  a = *castA;
  b = *castB;
  c = *castC;

  FailureOr<Value> normIdx = normalizeSwmmacSparseIndex(builder, loc, sparseIdx, k);
  if (failed(normIdx))
    return failure();
  sparseIdx = *normIdx;

  Value res;
  if (elemTyA.isF16() && elemTyB.isF16() && elemTyAcc.isF32() && k == 32) {
    res = ROCDL::swmmac_f32_16x16x32_f16::create(builder, loc, rawAccTy, a, b, c, sparseIdx)
              .getResult();
  } else if (elemTyA.isF16() && elemTyB.isF16() && elemTyAcc.isF16() && k == 32) {
    res = ROCDL::swmmac_f16_16x16x32_f16::create(builder, loc, rawAccTy, a, b, c, sparseIdx)
              .getResult();
  } else if (elemTyA.isBF16() && elemTyB.isBF16() && elemTyAcc.isF32() && k == 32) {
    res = ROCDL::swmmac_f32_16x16x32_bf16::create(builder, loc, rawAccTy, a, b, c, sparseIdx)
              .getResult();
  } else if (elemTyA.isBF16() && elemTyB.isBF16() && elemTyAcc.isBF16() && k == 32) {
    res = ROCDL::swmmac_bf16_16x16x32_bf16::create(builder, loc, rawAccTy, a, b, c, sparseIdx)
              .getResult();
  } else if (isa<Float8E4M3FNType>(elemTyA) && isa<Float8E4M3FNType>(elemTyB) &&
             elemTyAcc.isF32() && k == 32) {
    res = ROCDL::swmmac_f32_16x16x32_fp8_fp8::create(builder, loc, rawAccTy, a, b, c, sparseIdx)
              .getResult();
  } else if (isa<Float8E4M3FNType>(elemTyA) && isa<Float8E5M2Type>(elemTyB) && elemTyAcc.isF32() &&
             k == 32) {
    res = ROCDL::swmmac_f32_16x16x32_fp8_bf8::create(builder, loc, rawAccTy, a, b, c, sparseIdx)
              .getResult();
  } else if (isa<Float8E5M2Type>(elemTyA) && isa<Float8E4M3FNType>(elemTyB) && elemTyAcc.isF32() &&
             k == 32) {
    res = ROCDL::swmmac_f32_16x16x32_bf8_fp8::create(builder, loc, rawAccTy, a, b, c, sparseIdx)
              .getResult();
  } else if (isa<Float8E5M2Type>(elemTyA) && isa<Float8E5M2Type>(elemTyB) && elemTyAcc.isF32() &&
             k == 32) {
    res = ROCDL::swmmac_f32_16x16x32_bf8_bf8::create(builder, loc, rawAccTy, a, b, c, sparseIdx)
              .getResult();
  } else {
    StringRef opName;
    if (elemTyA.isSignlessInteger(8) && elemTyB.isSignlessInteger(8) &&
        elemTyAcc.isSignlessInteger(32) && k == 32)
      opName = ROCDL::swmmac_i32_16x16x32_iu8::getOperationName();
    else if (elemTyA.isSignlessInteger(4) && elemTyB.isSignlessInteger(4) &&
             elemTyAcc.isSignlessInteger(32) && k == 32)
      opName = ROCDL::swmmac_i32_16x16x32_iu4::getOperationName();
    else if (elemTyA.isSignlessInteger(4) && elemTyB.isSignlessInteger(4) &&
             elemTyAcc.isSignlessInteger(32) && k == 64)
      opName = ROCDL::swmmac_i32_16x16x64_iu4::getOperationName();

    if (opName.empty())
      return failure();

    OperationState state(loc, opName);
    state.addTypes(rawAccTy);
    state.addOperands({a, b, c, sparseIdx});
    state.addAttribute("signA", builder.getBoolAttr(getSignA()));
    state.addAttribute("signB", builder.getBoolAttr(getSignB()));
    state.addAttribute("clamp", builder.getBoolAttr(getClamp()));
    res = builder.create(state)->getResult(0);
  }

  if (!resultTy) {
    if (d)
      LLVM::StoreOp::create(builder, loc, res, d);
    return res;
  }

  FailureOr<Value> castRes = bitcastSwmmacValue(builder, loc, res, resultTy, "result");
  if (failed(castRes))
    return failure();
  return *castRes;
}

LogicalResult MmaOpGFX120X_SWMMACType::emitAtomCall(OpBuilder &builder, Location loc,
                                                    Type mmaAtomTy, Type dMemTy, TypeRange aMemTys,
                                                    TypeRange bMemTys, Type cMemTy, Value atomVal,
                                                    Value dPtr, ValueRange aPtrs, ValueRange bPtrs,
                                                    Value cPtr) const {
  return failure(failed(emitAtomCallSSA(builder, loc, Type{}, mmaAtomTy, dMemTy, aMemTys, bMemTys,
                                        cMemTy, atomVal, dPtr, aPtrs, bPtrs, cPtr)));
}

} // namespace mlir::fly_rocdl
