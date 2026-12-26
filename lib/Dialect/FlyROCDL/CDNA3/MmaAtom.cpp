// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025 FlyDSL Project Contributors

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/IR/BuiltinTypes.h"

#include "flydsl/Dialect/Fly/IR/FlyDialect.h"
#include "flydsl/Dialect/Fly/Utils/PointerUtils.h"
#include "flydsl/Dialect/Fly/Utils/ThrValLayoutMacro.h.inc"
#include "flydsl/Dialect/FlyROCDL/IR/Dialect.h"

using namespace mlir;
using namespace mlir::fly;

namespace cdna3 {

LayoutAttr getThrValLayoutAB(MLIRContext *ctx, int32_t M, int32_t N, int32_t K, Type elemTyA,
                             Type elemTyB, Type elemTyAcc) {
  auto getContext = [&]() { return ctx; };

  int MN = M;
  assert(M == N && "M and N must be equal");

  int GroupK = 64 / MN;
  int KPerThread = K / GroupK;

  return FxLayout(FxShape(FxThr(MN, GroupK), FxVal(KPerThread)),
                  FxStride(FxThr(1, MN * KPerThread), FxVal(MN)));
}

} // namespace cdna3

namespace mlir::fly_rocdl {

bool MmaOpCDNA3_MFMAType::isStatic() const { return true; }

Attribute MmaOpCDNA3_MFMAType::getThrLayout() const { return FxLayout(FxC(64), FxC(1)); }

Attribute MmaOpCDNA3_MFMAType::getShapeMNK() const {
  return IntTupleAttr::get(ArrayAttr::get(getContext(), {FxC(getM()), FxC(getN()), FxC(getK())}));
}

Type MmaOpCDNA3_MFMAType::getValTypeA() const { return getElemTyA(); }
Type MmaOpCDNA3_MFMAType::getValTypeB() const { return getElemTyB(); }
Type MmaOpCDNA3_MFMAType::getValTypeC() const { return getElemTyAcc(); }
Type MmaOpCDNA3_MFMAType::getValTypeD() const { return getElemTyAcc(); }

Attribute MmaOpCDNA3_MFMAType::getThrValLayoutA() const {
  return cdna3::getThrValLayoutAB(getContext(), getM(), getN(), getK(), getElemTyA(), getElemTyB(),
                                  getElemTyAcc());
}
Attribute MmaOpCDNA3_MFMAType::getThrValLayoutB() const {
  return cdna3::getThrValLayoutAB(getContext(), getM(), getN(), getK(), getElemTyA(), getElemTyB(),
                                  getElemTyAcc());
}
Attribute MmaOpCDNA3_MFMAType::getThrValLayoutC() const {
  int M = getM();
  int N = getN();

  int GroupM = 64 / N;
  int ValM0 = 4;
  int ValM1 = M / 4 / GroupM;

  return FxLayout(FxShape(FxThr(N, GroupM), FxVal(ValM0, ValM1)),
                  FxStride(FxThr(M, ValM0), FxVal(1, ValM0 * GroupM)));
}

LogicalResult MmaOpCDNA3_MFMAType::verify(function_ref<InFlightDiagnostic()> emitError, int32_t m,
                                          int32_t n, int32_t k, Type elemTyA, Type elemTyB,
                                          Type elemTyAcc) {
  assert(m == n && "M and N must be equal");
  if (m != n) {
    return emitError() << "invalid MNK dimensions for CDNA3 MFMA: " << m << "x" << n << "x" << k;
  }

  // Integer MFMA path (i8 inputs accumulate into i32).
  if (elemTyA.isInteger(8) || elemTyB.isInteger(8)) {
    if (!(elemTyA.isInteger(8) && elemTyB.isInteger(8)))
      return emitError() << "integer MFMA requires both A and B to be i8";
    if (!elemTyAcc.isInteger(32))
      return emitError() << "integer MFMA requires i32 accumulator, got " << elemTyAcc;
    return success();
  }

  if (!elemTyAcc.isF32())
    return emitError() << "elemTyAcc must be f32, got " << elemTyAcc;

  // FP8 / BF8 in either format: gfx942 reads the FNUZ ones, gfx950 the OCP ones.
  auto isValidElemType = [](Type ty) {
    return ty.isF16() || ty.isBF16() || ty.isF32() ||
           isa<Float8E4M3FNUZType, Float8E5M2FNUZType, Float8E4M3FNType, Float8E5M2Type>(ty);
  };
  if (!isValidElemType(elemTyA)) {
    return emitError()
           << "elemTyA must be f16, bf16, f32, f8E4M3FNUZ, f8E5M2FNUZ, f8E4M3FN, f8E5M2, got "
           << elemTyA;
  }
  if (!isValidElemType(elemTyB)) {
    return emitError()
           << "elemTyB must be f16, bf16, f32, f8E4M3FNUZ, f8E5M2FNUZ, f8E4M3FN, f8E5M2, got "
           << elemTyB;
  }
  return success();
}

static bool isFP8(Type ty) { return isa<Float8E4M3FNUZType, Float8E4M3FNType>(ty); }
static bool isBF8(Type ty) { return isa<Float8E5M2FNUZType, Float8E5M2Type>(ty); }

static Type getMfmaABType(MLIRContext *ctx, Type elemTy, int32_t mn, int32_t k = 0) {
  if (elemTy.isF32())
    return Float32Type::get(ctx);
  if (elemTy.isF16())
    return VectorType::get({mn * k / 64}, Float16Type::get(ctx));
  if (elemTy.isBF16()) {
    int vecSize = mn * k / 64;
    Type elemTy;
    if (vecSize == 8) {
      elemTy = BFloat16Type::get(ctx); // CDNA4 version
    } else {
      elemTy = IntegerType::get(ctx, 16);
    }
    return VectorType::get({vecSize}, elemTy);
  }
  if (elemTy.getIntOrFloatBitWidth() == 8) {
    // 8 bytes per lane travel as an i64, 16 bytes (gfx950 i8 16x16x64 / 32x32x32) as 4 x i32.
    int64_t bytes = mn * k / 64;
    if (bytes == 8)
      return IntegerType::get(ctx, 64);
    if (bytes == 16)
      return VectorType::get({4}, IntegerType::get(ctx, 32));
  }
  return nullptr;
}

static int64_t getMfmaAccVecSize(int32_t m, int32_t n, Type elemTyA) {
  if (m == 16 && n == 16)
    return 4;
  if (m == 32 && n == 32)
    return 16;
  return 0;
}

FailureOr<Value> MmaOpCDNA3_MFMAType::emitAtomCallSSA(OpBuilder &builder, Location loc,
                                                      Type resultTy, Type mmaAtomTyArg, Type dTyArg,
                                                      TypeRange aTyArgs, TypeRange bTyArgs,
                                                      Type cTyArg, Value atomVal, Value d,
                                                      ValueRange aValues, ValueRange bValues,
                                                      Value c) const {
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
  MLIRContext *ctx = builder.getContext();

  Type abTyA = getMfmaABType(ctx, elemTyA, m, k);
  Type abTyB = getMfmaABType(ctx, elemTyB, n, k);
  if (!abTyA || !abTyB)
    return failure();

  int64_t accVecSize = getMfmaAccVecSize(m, n, elemTyA);
  if (accVecSize == 0)
    return failure();

  Type accElemTy = getElemTyAcc();
  VectorType accTy = VectorType::get({accVecSize}, accElemTy);

  if (a.getType() != abTyA)
    a = LLVM::BitcastOp::create(builder, loc, abTyA, a);
  if (b.getType() != abTyB)
    b = LLVM::BitcastOp::create(builder, loc, abTyB, b);
  if (c.getType() != accTy)
    c = LLVM::BitcastOp::create(builder, loc, accTy, c);

#define DISPATCH_MFMA_SSA(M_, K_, PRED, OP)                                                        \
  if (m == M_ && n == M_ && k == K_ && (PRED)) {                                                   \
    return ROCDL::OP::create(builder, loc, accTy, a, b, c, (uint32_t)0, (uint32_t)0,               \
                             ROCDL::MFMAPermB::none)                                               \
        .getResult();                                                                              \
  }

  DISPATCH_MFMA_SSA(32, 1, elemTyA.isF32(), mfma_f32_32x32x1f32)
  DISPATCH_MFMA_SSA(16, 1, elemTyA.isF32(), mfma_f32_16x16x1f32)
  DISPATCH_MFMA_SSA(4, 1, elemTyA.isF32(), mfma_f32_4x4x1f32)
  DISPATCH_MFMA_SSA(32, 2, elemTyA.isF32(), mfma_f32_32x32x2f32)
  DISPATCH_MFMA_SSA(16, 4, elemTyA.isF32(), mfma_f32_16x16x4f32)

  DISPATCH_MFMA_SSA(32, 4, elemTyA.isF16(), mfma_f32_32x32x4f16)
  DISPATCH_MFMA_SSA(16, 4, elemTyA.isF16(), mfma_f32_16x16x4f16)
  DISPATCH_MFMA_SSA(4, 4, elemTyA.isF16(), mfma_f32_4x4x4f16)
  DISPATCH_MFMA_SSA(32, 8, elemTyA.isF16(), mfma_f32_32x32x8f16)
  DISPATCH_MFMA_SSA(16, 16, elemTyA.isF16(), mfma_f32_16x16x16f16)
  DISPATCH_MFMA_SSA(16, 32, elemTyA.isF16(), mfma_f32_16x16x32_f16)
  DISPATCH_MFMA_SSA(32, 16, elemTyA.isF16(), mfma_f32_32x32x16_f16)

  DISPATCH_MFMA_SSA(32, 2, elemTyA.isBF16(), mfma_f32_32x32x2bf16)
  DISPATCH_MFMA_SSA(16, 2, elemTyA.isBF16(), mfma_f32_16x16x2bf16)
  DISPATCH_MFMA_SSA(4, 2, elemTyA.isBF16(), mfma_f32_4x4x2bf16)
  DISPATCH_MFMA_SSA(32, 4, elemTyA.isBF16(), mfma_f32_32x32x4bf16)
  DISPATCH_MFMA_SSA(32, 8, elemTyA.isBF16(), mfma_f32_32x32x8bf16_1k)
  DISPATCH_MFMA_SSA(16, 8, elemTyA.isBF16(), mfma_f32_16x16x8bf16)
  DISPATCH_MFMA_SSA(16, 16, elemTyA.isBF16(), mfma_f32_16x16x16bf16_1k)
  DISPATCH_MFMA_SSA(16, 32, elemTyA.isBF16(), mfma_f32_16x16x32_bf16)
  DISPATCH_MFMA_SSA(32, 16, elemTyA.isBF16(), mfma_f32_32x32x16_bf16)

  DISPATCH_MFMA_SSA(16, 32, isFP8(elemTyA) && isFP8(elemTyB), mfma_f32_16x16x32_fp8_fp8)
  DISPATCH_MFMA_SSA(16, 32, isFP8(elemTyA) && isBF8(elemTyB), mfma_f32_16x16x32_fp8_bf8)
  DISPATCH_MFMA_SSA(16, 32, isBF8(elemTyA) && isFP8(elemTyB), mfma_f32_16x16x32_bf8_fp8)
  DISPATCH_MFMA_SSA(16, 32, isBF8(elemTyA) && isBF8(elemTyB), mfma_f32_16x16x32_bf8_bf8)
  DISPATCH_MFMA_SSA(32, 16, isFP8(elemTyA) && isFP8(elemTyB), mfma_f32_32x32x16_fp8_fp8)
  DISPATCH_MFMA_SSA(32, 16, isFP8(elemTyA) && isBF8(elemTyB), mfma_f32_32x32x16_fp8_bf8)
  DISPATCH_MFMA_SSA(32, 16, isBF8(elemTyA) && isFP8(elemTyB), mfma_f32_32x32x16_bf8_fp8)
  DISPATCH_MFMA_SSA(32, 16, isBF8(elemTyA) && isBF8(elemTyB), mfma_f32_32x32x16_bf8_bf8)

  DISPATCH_MFMA_SSA(16, 32, elemTyA.isInteger(8) && elemTyB.isInteger(8), mfma_i32_16x16x32_i8)
  DISPATCH_MFMA_SSA(32, 16, elemTyA.isInteger(8) && elemTyB.isInteger(8), mfma_i32_32x32x16_i8)
  DISPATCH_MFMA_SSA(16, 64, elemTyA.isInteger(8) && elemTyB.isInteger(8), mfma_i32_16x16x64_i8)
  DISPATCH_MFMA_SSA(32, 32, elemTyA.isInteger(8) && elemTyB.isInteger(8), mfma_i32_32x32x32_i8)

#undef DISPATCH_MFMA_SSA

  return failure();
}

LogicalResult MmaOpCDNA3_MFMAType::emitAtomCall(OpBuilder &builder, Location loc, Type mmaAtomTy,
                                                Type dMemTy, TypeRange aMemTys, TypeRange bMemTys,
                                                Type cMemTy, Value atomVal, Value dPtr,
                                                ValueRange aPtrs, ValueRange bPtrs,
                                                Value cPtr) const {
  if (aPtrs.size() != 1 || bPtrs.size() != 1) {
    emitError(loc, "this MMA atom does not support auxiliary operands");
    return failure();
  }
  Value aPtr = aPtrs.front();
  Value bPtr = bPtrs.front();

  int32_t m = getM();
  int32_t n = getN();
  int32_t k = getK();
  Type elemTyA = getElemTyA();
  Type elemTyB = getElemTyB();
  MLIRContext *ctx = builder.getContext();

  Type abTyA = getMfmaABType(ctx, elemTyA, m, k);
  Type abTyB = getMfmaABType(ctx, elemTyB, n, k);
  if (!abTyA || !abTyB)
    return failure();

  int64_t accVecSize = getMfmaAccVecSize(m, n, elemTyA);
  if (accVecSize == 0)
    return failure();

  Type accElemTy = getElemTyAcc();
  VectorType accTy = VectorType::get({accVecSize}, accElemTy);

  Value a = LLVM::LoadOp::create(builder, loc, abTyA, aPtr);
  Value b = LLVM::LoadOp::create(builder, loc, abTyB, bPtr);
  Value c = LLVM::LoadOp::create(builder, loc, accTy, cPtr);
  auto res = emitAtomCallSSA(builder, loc, accTy, mmaAtomTy, Type{}, abTyA, abTyB, accTy, atomVal,
                             Value{}, a, b, c);
  if (failed(res))
    return failure();
  LLVM::StoreOp::create(builder, loc, *res, dPtr);
  return success();
}

//===----------------------------------------------------------------------===//
// MmaOpCDNA3_SMFMAC (2:4 structured sparse, CDNA3 gfx942 & CDNA4 gfx950 wave64)
//===----------------------------------------------------------------------===//

namespace {

static bool isFnuzFP8(Type ty) { return isa<Float8E4M3FNUZType, Float8E5M2FNUZType>(ty); }
static bool isOcpFP8(Type ty) { return isa<Float8E4M3FNType, Float8E5M2Type>(ty); }

static bool isSmfmacWideShape(int32_t m, int32_t k, Type elemTy) {
  return static_cast<int64_t>(m) * k * elemTy.getIntOrFloatBitWidth() == 16384;
}

// Logical A/B operand register type for CDNA3/CDNA4 wave64 SMFMAC:
//   CDNA3 (M*K*bits == 8192):
//     f16:  A = vector<4xf16>,  B = vector<8xf16>
//     bf16: A = vector<4xi16>,  B = vector<8xi16>
//     8b:   A = vector<2xi32>,  B = vector<4xi32>
//   CDNA4 2x-K (M*K*bits == 16384):
//     f16:  A = vector<8xf16>,  B = vector<16xf16>
//     bf16: A = vector<8xbf16>, B = vector<16xbf16>
//     8b:   A = vector<4xi32>,  B = vector<8xi32>
static Type getSmfmacABType(MLIRContext *ctx, Type elemTy, int32_t mn, int32_t kStored,
                            bool isWide) {
  int64_t elemsPerLane = static_cast<int64_t>(mn) * kStored / 64;
  if (elemTy.isF16())
    return VectorType::get({elemsPerLane}, Float16Type::get(ctx));
  if (elemTy.isBF16()) {
    Type laneElem = isWide ? Type(BFloat16Type::get(ctx)) : Type(IntegerType::get(ctx, 16));
    return VectorType::get({elemsPerLane}, laneElem);
  }
  if (elemTy.getIntOrFloatBitWidth() == 8 && elemsPerLane % 4 == 0)
    return VectorType::get({elemsPerLane / 4}, IntegerType::get(ctx, 32));
  return nullptr;
}

static int64_t getSmfmacLlvmBitWidth(Type ty) {
  if (!LLVM::isCompatibleType(ty))
    return -1;
  if (ty.isIntOrFloat()) {
    unsigned width = ty.getIntOrFloatBitWidth();
    return (width >= 8 && width % 8 == 0) ? static_cast<int64_t>(width) : -1;
  }
  if (auto vecTy = dyn_cast<VectorType>(ty)) {
    if (vecTy.getRank() == 1 && !vecTy.isScalable() && vecTy.getElementType().isIntOrFloat()) {
      unsigned elemWidth = vecTy.getElementTypeBitWidth();
      if (elemWidth >= 8 && elemWidth % 8 == 0)
        return vecTy.getNumElements() * static_cast<int64_t>(elemWidth);
    }
  }
  return -1;
}

static FailureOr<Value> bitcastSmfmacValue(OpBuilder &builder, Location loc, Value val,
                                           Type targetTy, StringRef role) {
  if (val.getType() == targetTy)
    return val;
  int64_t srcBits = getSmfmacLlvmBitWidth(val.getType());
  int64_t dstBits = getSmfmacLlvmBitWidth(targetTy);
  if (srcBits <= 0 || srcBits != dstBits) {
    emitError(loc) << "CDNA3/CDNA4 SMFMAC " << role << " type " << val.getType()
                   << " cannot be bitcast to " << targetTy;
    return failure();
  }
  return LLVM::BitcastOp::create(builder, loc, targetTy, val).getResult();
}

static bool isContiguousSmfmacRegMem(fly::MemRefType memTy) {
  if (!fly::isGenericAddressSpace<fly::AddressSpace::Register>(memTy.getAddressSpace()))
    return false;
  if (!memTy.getSwizzle().isTrivialSwizzle())
    return false;
  auto layoutAttr = dyn_cast<fly::LayoutAttr>(memTy.getLayout());
  if (!layoutAttr)
    return false;
  auto coalesced = fly::core::coalesce(layoutAttr.getRef());
  if (coalesced.isError() || !coalesced.shape().isLeaf() || !coalesced.shape().isStatic() ||
      !coalesced.stride().isStatic())
    return false;
  int64_t extent = coalesced.shape().staticValue();
  if (extent <= 0 || !(coalesced.stride().isOne() || extent == 1))
    return false;
  int32_t sparsity = fly::getSparsity(memTy.getElemTy());
  return (extent % sparsity) == 0;
}

static LogicalResult verifySmfmacRegMem(Location loc, Type origTy, int64_t expectedBits,
                                        StringRef role) {
  auto memTy = dyn_cast_or_null<fly::MemRefType>(origTy);
  if (!memTy) {
    emitError(loc) << "CDNA3/CDNA4 SMFMAC " << role
                   << " pointer operand requires a register fly.memref type, got " << origTy;
    return failure();
  }
  Type ssaTy = isContiguousSmfmacRegMem(memTy)
                   ? fly::RegMem2SSAType(memTy, /*llvmCompatibleType=*/true)
                   : Type();
  if (!ssaTy) {
    emitError(loc) << "CDNA3/CDNA4 SMFMAC " << role
                   << " register memref cannot be loaded/stored as a contiguous vector: " << memTy;
    return failure();
  }
  int64_t actualBits = getSmfmacLlvmBitWidth(ssaTy);
  if (actualBits <= 0 || actualBits != expectedBits) {
    emitError(loc) << "CDNA3/CDNA4 SMFMAC " << role << " register memref physical bit width ("
                   << actualBits << ") does not match expected " << expectedBits
                   << "-bit operand: " << memTy;
    return failure();
  }
  return success();
}

static int64_t getSmfmacSparseIndexBits(Type ty) {
  if (auto intTy = dyn_cast<IntegerType>(ty)) {
    unsigned width = intTy.getWidth();
    if (intTy.isSignless() && (width == 8 || width == 16 || width == 32))
      return static_cast<int64_t>(width);
    return 0;
  }
  if (auto vecTy = dyn_cast<VectorType>(ty)) {
    auto elemIntTy = dyn_cast<IntegerType>(vecTy.getElementType());
    if (vecTy.getRank() == 1 && !vecTy.isScalable() && elemIntTy && elemIntTy.isSignless()) {
      unsigned elemWidth = elemIntTy.getWidth();
      if (elemWidth == 8 || elemWidth == 16 || elemWidth == 32)
        return vecTy.getNumElements() * static_cast<int64_t>(elemWidth);
    }
  }
  return 0;
}

static bool isValidSmfmacSparseIndexBitWidth(int64_t totalBits, int32_t kPerLane, int32_t cbsz,
                                             int32_t abid) {
  if (totalBits == 32)
    return true;
  if (cbsz == 0 && abid == 0 && (kPerLane == 8 || kPerLane == 16))
    return totalBits == kPerLane;
  return false;
}

static void emitInvalidSmfmacSparseIndexError(Location loc, Type ty, int32_t kPerLane, int32_t cbsz,
                                              int32_t abid, bool isMemRef) {
  bool requires32Bit = (cbsz != 0 || abid != 0 || kPerLane == 32);
  InFlightDiagnostic diag = emitError(loc) << "CDNA3/CDNA4 SMFMAC expects a ";
  if (requires32Bit)
    diag << "32-bit";
  else
    diag << kPerLane << "-bit or 32-bit";
  diag << " sparse index " << (isMemRef ? "register memref" : "operand")
       << " (signless i8/i16/i32 integer or 1-D vector), got " << ty;
}

static FailureOr<Type> resolveSmfmacIdxRegMem(Location loc, Type origTy, int32_t kPerLane,
                                              int32_t cbsz, int32_t abid) {
  auto idxMemTy = dyn_cast_or_null<fly::MemRefType>(origTy);
  if (!idxMemTy) {
    emitError(loc)
        << "CDNA3/CDNA4 SMFMAC sparse index pointer operand requires a register fly.memref type, "
           "got "
        << origTy;
    return failure();
  }
  Type idxLoadTy = isContiguousSmfmacRegMem(idxMemTy)
                       ? fly::RegMem2SSAType(idxMemTy, /*llvmCompatibleType=*/true)
                       : Type();
  if (!idxLoadTy) {
    emitError(loc) << "CDNA3/CDNA4 SMFMAC sparse index register memref cannot be "
                      "loaded/stored as a contiguous vector: "
                   << idxMemTy;
    return failure();
  }
  int64_t totalBits = getSmfmacSparseIndexBits(idxLoadTy);
  if (!isValidSmfmacSparseIndexBitWidth(totalBits, kPerLane, cbsz, abid)) {
    emitInvalidSmfmacSparseIndexError(loc, idxMemTy, kPerLane, cbsz, abid, /*isMemRef=*/true);
    return failure();
  }
  return idxLoadTy;
}

// Normalize the 2:4 sparse index operand to i32 for `rocdl.smfmac.*`.
// Each lane holds `kPerLane` logical elements -> `kPerLane` selector bits:
//   * kPerLane == 8  (CDNA3 f16/bf16): accepts 8b or 32b (zext/bitcast to i32).
//   * kPerLane == 16 (CDNA3 8b, CDNA4 f16/bf16): accepts 16b or 32b.
//   * kPerLane == 32 (CDNA4 8b): requires 32b.
// Non-zero abid selects upper slices of the 32-bit word and therefore requires 32b.
// Signless i1 scalars/vectors (e.g. `vector<8xi1>`) are rejected because i1 elements
// have 8-bit storage in Fly memrefs and do not represent packed 2:4 selector bytes.
static FailureOr<Value> normalizeSmfmacSparseIndex(OpBuilder &builder, Location loc,
                                                   Value sparseIdx, int32_t kPerLane, int32_t cbsz,
                                                   int32_t abid) {
  MLIRContext *ctx = builder.getContext();
  Type i32Ty = IntegerType::get(ctx, 32);
  Type ty = sparseIdx.getType();

  if (ty == i32Ty)
    return sparseIdx;

  int64_t totalBits = getSmfmacSparseIndexBits(ty);
  if (!isValidSmfmacSparseIndexBitWidth(totalBits, kPerLane, cbsz, abid)) {
    emitInvalidSmfmacSparseIndexError(loc, ty, kPerLane, cbsz, abid, /*isMemRef=*/false);
    return failure();
  }

  if (totalBits == 32)
    return LLVM::BitcastOp::create(builder, loc, i32Ty, sparseIdx).getResult();

  Type intTy = IntegerType::get(ctx, totalBits);
  Value asInt = (ty == intTy) ? sparseIdx
                              : LLVM::BitcastOp::create(builder, loc, intTy, sparseIdx).getResult();
  return LLVM::ZExtOp::create(builder, loc, i32Ty, asInt).getResult();
}

} // namespace

bool MmaOpCDNA3_SMFMACType::isStatic() const { return true; }

Type MmaOpCDNA3_SMFMACType::parse(AsmParser &parser) {
  SMLoc loc = parser.getCurrentLocation();
  int32_t m = 0, n = 0, k = 0;
  Type elemTyA, elemTyB, elemTyAcc;
  int32_t cbsz = 0, abid = 0;
  if (parser.parseLess() || fly::parseMNKDimensionList(parser, m, n, k) || parser.parseComma() ||
      parser.parseLParen() || parser.parseType(elemTyA) || parser.parseComma() ||
      parser.parseType(elemTyB) || parser.parseRParen() || parser.parseArrow() ||
      parser.parseType(elemTyAcc))
    return {};

  bool seenCbsz = false, seenAbid = false;
  while (succeeded(parser.parseOptionalComma())) {
    StringRef kw;
    if (parser.parseKeyword(&kw) || parser.parseEqual())
      return {};
    if (kw == "cbsz" && !seenCbsz) {
      if (parser.parseInteger(cbsz))
        return {};
      seenCbsz = true;
    } else if (kw == "abid" && !seenAbid) {
      if (parser.parseInteger(abid))
        return {};
      seenAbid = true;
    } else {
      parser.emitError(parser.getCurrentLocation())
          << "unexpected or duplicate keyword '" << kw << "' in cdna3.smfmac type";
      return {};
    }
  }
  if (parser.parseGreater())
    return {};
  return parser.getChecked<MmaOpCDNA3_SMFMACType>(loc, parser.getContext(), m, n, k, elemTyA,
                                                  elemTyB, elemTyAcc, cbsz, abid);
}

void MmaOpCDNA3_SMFMACType::print(AsmPrinter &printer) const {
  printer << "<";
  fly::printMNKDimensionList(printer, getM(), getN(), getK());
  printer << ", (" << getElemTyA() << ", " << getElemTyB() << ") -> " << getElemTyAcc();
  if (getCbsz() != 0)
    printer << ", cbsz = " << getCbsz();
  if (getAbid() != 0)
    printer << ", abid = " << getAbid();
  printer << ">";
}

Attribute MmaOpCDNA3_SMFMACType::getThrLayout() const { return FxLayout(FxC(64), FxC(1)); }

Attribute MmaOpCDNA3_SMFMACType::getShapeMNK() const {
  return IntTupleAttr::get(ArrayAttr::get(getContext(), {FxC(getM()), FxC(getN()), FxC(getK())}));
}

Type MmaOpCDNA3_SMFMACType::getValTypeA() const {
  return fly::SparseElemType::get(getContext(), 2, getElemTyA());
}
Type MmaOpCDNA3_SMFMACType::getValTypeB() const { return getElemTyB(); }
Type MmaOpCDNA3_SMFMACType::getValTypeC() const { return getElemTyAcc(); }
Type MmaOpCDNA3_SMFMACType::getValTypeD() const { return getElemTyAcc(); }
Type MmaOpCDNA3_SMFMACType::getValTypeE() const {
  return fly::SparseElemType::get(getContext(), 8, IntegerType::get(getContext(), 8));
}

// Hardware-exact logical (M, K) A & E layouts across all 28 CDNA3/CDNA4 SMFMAC ops
// (per CDNA3/CDNA4 V_SMFMAC ISA lane/VGPR operand mappings):
//   * 16-bit (CDNA3 K=32/16, CDNA4 K=64/32): contiguous KPerLane per lane
//       ((MN, GroupK), KPerLane) : ((1, MN * KPerLane), MN)
//   * 8-bit 1x-K (16x16x64, 32x32x32): two 8-element K chunks striped across K/2
//       ((MN, GroupK), (8, 2)) : ((1, MN * 8), (MN, 512))
//   * 8-bit 2x-K (CDNA4 16x16x128, 32x32x64): four 8-element K chunks per lane
//       16x16x128 -> ((16, 2, 2), (8, 2, 2)) : ((1, 256, 1024), (16, 512, 128))
//       32x32x64  -> ((32, 2),    (8, 2, 2)) : ((1, 1024),      (32, 512, 256))
Attribute MmaOpCDNA3_SMFMACType::getThrValLayoutA() const {
  int32_t mn = getM();
  int32_t k = getK();
  Type elemTy = getElemTyA();
  int32_t groupK = 64 / mn;
  int32_t kPerLane = k / groupK;
  if (elemTy.isF16() || elemTy.isBF16()) {
    return FxLayout(FxShape(FxThr(mn, groupK), FxVal(kPerLane)),
                    FxStride(FxThr(1, mn * kPerLane), FxVal(mn)));
  }
  if (!isSmfmacWideShape(mn, k, elemTy)) {
    return FxLayout(FxShape(FxThr(mn, groupK), FxVal(8, 2)),
                    FxStride(FxThr(1, mn * 8), FxVal(mn, 512)));
  }
  if (mn == 16) {
    return FxLayout(FxShape(FxThr(16, 2, 2), FxVal(8, 2, 2)),
                    FxStride(FxThr(1, 256, 1024), FxVal(16, 512, 128)));
  }
  return FxLayout(FxShape(FxThr(32, 2), FxVal(8, 2, 2)),
                  FxStride(FxThr(1, 1024), FxVal(32, 512, 256)));
}

// Hardware-exact dense (N, K) B layouts across all 28 CDNA3/CDNA4 SMFMAC ops
// (per CDNA3/CDNA4 V_SMFMAC ISA dense B operand mappings):
//   * CDNA3 16-bit (kPerLane == 8): ((MN, GroupK), 8) : ((1, MN * 8), MN)
//   * All kPerLane >= 16 forms (CDNA4 16-bit, CDNA3/4 8-bit 1x-K, CDNA4 8-bit 2x-K):
//       ((MN, GroupK), (8, kPerLane / 8)) : ((1, MN * 8), (MN, 512))
Attribute MmaOpCDNA3_SMFMACType::getThrValLayoutB() const {
  int32_t mn = getN();
  int32_t k = getK();
  int32_t groupK = 64 / mn;
  int32_t kPerLane = k / groupK;
  if (kPerLane == 8) {
    return FxLayout(FxShape(FxThr(mn, groupK), FxVal(8)), FxStride(FxThr(1, mn * 8), FxVal(mn)));
  }
  return FxLayout(FxShape(FxThr(mn, groupK), FxVal(8, kPerLane / 8)),
                  FxStride(FxThr(1, mn * 8), FxVal(mn, 512)));
}

Attribute MmaOpCDNA3_SMFMACType::getThrValLayoutC() const {
  int32_t m = getM();
  int32_t n = getN();
  int32_t groupM = 64 / n;
  int32_t valM0 = 4;
  int32_t valM1 = m / 4 / groupM;
  return FxLayout(FxShape(FxThr(n, groupM), FxVal(valM0, valM1)),
                  FxStride(FxThr(m, valM0), FxVal(1, valM0 * groupM)));
}

Attribute MmaOpCDNA3_SMFMACType::getThrValLayoutE() const { return getThrValLayoutA(); }

LogicalResult MmaOpCDNA3_SMFMACType::verify(function_ref<InFlightDiagnostic()> emitError, int32_t m,
                                            int32_t n, int32_t k, Type elemTyA, Type elemTyB,
                                            Type elemTyAcc, int32_t cbsz, int32_t abid) {
  if (m != n || (m != 16 && m != 32))
    return emitError() << "CDNA3/CDNA4 SMFMAC requires M=N=16 or M=N=32, got " << m << "x" << n;

  const bool isF16 = elemTyA.isF16() && elemTyB.isF16() && elemTyAcc.isF32();
  const bool isBF16 = elemTyA.isBF16() && elemTyB.isBF16() && elemTyAcc.isF32();
  const bool isI8 = elemTyA.isSignlessInteger(8) && elemTyB.isSignlessInteger(8) &&
                    elemTyAcc.isSignlessInteger(32);
  const bool isBothFnuz = isFnuzFP8(elemTyA) && isFnuzFP8(elemTyB) && elemTyAcc.isF32();
  const bool isBothOcp = isOcpFP8(elemTyA) && isOcpFP8(elemTyB) && elemTyAcc.isF32();

  if (!isF16 && !isBF16 && !isI8 && !isBothFnuz && !isBothOcp) {
    return emitError() << "unsupported CDNA3/CDNA4 SMFMAC configuration: " << m << "x" << n << "x"
                       << k << " with A=" << elemTyA << ", B=" << elemTyB << ", Acc=" << elemTyAcc;
  }

  const int32_t cdna3K = (isF16 || isBF16) ? (m == 16 ? 32 : 16) : (m == 16 ? 64 : 32);
  const int32_t cdna4K = cdna3K * 2;
  if (k != cdna3K && k != cdna4K) {
    return emitError() << "unsupported K=" << k << " for " << m << "x" << n
                       << " SMFMAC with A=" << elemTyA << " (expected K=" << cdna3K
                       << " for CDNA3 or K=" << cdna4K << " for CDNA4)";
  }

  if (k == cdna4K && isBothFnuz) {
    return emitError() << "CDNA4 2x-K SMFMAC (" << m << "x" << n << "x" << k
                       << ") requires OCP FP8 (f8E4M3FN/f8E5M2), not FNUZ";
  }

  if (cbsz != 0) {
    return emitError() << "CDNA3/CDNA4 SMFMAC requires cbsz = 0 (non-zero cbsz disables abid "
                          "index selection in hardware), got cbsz="
                       << cbsz;
  }

  const int32_t kPerLane = k / (64 / m);
  const int32_t maxAbid = (32 / kPerLane) - 1;
  if (abid < 0 || abid > maxAbid) {
    if (maxAbid == 0) {
      return emitError() << "CDNA4 8-bit 2x-K SMFMAC (" << m << "x" << n << "x" << k
                         << ") consumes all 32 index bits and requires cbsz=0, abid=0";
    }
    return emitError() << "CDNA3/CDNA4 SMFMAC (" << m << "x" << n << "x" << k
                       << ") requires abid in [0, " << maxAbid << "], got abid=" << abid;
  }

  return success();
}

FailureOr<Value>
MmaOpCDNA3_SMFMACType::emitAtomCallSSA(OpBuilder &builder, Location loc, Type resultTy,
                                       Type /*mmaAtomTyArg*/, Type dTyArg, TypeRange aTyArgs,
                                       TypeRange bTyArgs, Type cTyArg, Value /*atomVal*/, Value d,
                                       ValueRange aValues, ValueRange bValues, Value c) const {
  if (aValues.size() != 2 || bValues.size() != 1) {
    emitError(loc, "CDNA3/CDNA4 SMFMAC expects [a, sparse_index] for A and [b] for B");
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

  bool isWide = isSmfmacWideShape(m, k, elemTyA);
  Type abTyA = getSmfmacABType(ctx, elemTyA, m, k / 2, isWide);
  Type abTyB = getSmfmacABType(ctx, elemTyB, n, k, isWide);
  int64_t accVecSize = getMfmaAccVecSize(m, n, elemTyA);
  if (!abTyA || !abTyB || accVecSize == 0)
    return failure();

  VectorType accTy = VectorType::get({accVecSize}, elemTyAcc);
  int64_t expectedBitsA = getSmfmacLlvmBitWidth(abTyA);
  int64_t expectedBitsB = getSmfmacLlvmBitWidth(abTyB);
  int64_t expectedBitsAcc = getSmfmacLlvmBitWidth(accTy);
  int32_t kPerLane = k / (64 / m);

  if (!resultTy && d) {
    if (!isa<LLVM::LLVMPointerType>(d.getType()) ||
        failed(verifySmfmacRegMem(loc, dTyArg, expectedBitsAcc, "D")))
      return failure();
  }

  if (isa<LLVM::LLVMPointerType>(a.getType())) {
    Type aOrigTy = !aTyArgs.empty() ? aTyArgs[0] : Type();
    if (failed(verifySmfmacRegMem(loc, aOrigTy, expectedBitsA, "A")))
      return failure();
    a = LLVM::LoadOp::create(builder, loc, abTyA, a);
  }
  if (isa<LLVM::LLVMPointerType>(sparseIdx.getType())) {
    Type idxOrigTy = (aTyArgs.size() > 1) ? aTyArgs[1] : Type();
    FailureOr<Type> idxLoadTy =
        resolveSmfmacIdxRegMem(loc, idxOrigTy, kPerLane, getCbsz(), getAbid());
    if (failed(idxLoadTy))
      return failure();
    sparseIdx = LLVM::LoadOp::create(builder, loc, *idxLoadTy, sparseIdx);
  }
  if (isa<LLVM::LLVMPointerType>(b.getType())) {
    Type bOrigTy = !bTyArgs.empty() ? bTyArgs[0] : Type();
    if (failed(verifySmfmacRegMem(loc, bOrigTy, expectedBitsB, "B")))
      return failure();
    b = LLVM::LoadOp::create(builder, loc, abTyB, b);
  }
  if (isa<LLVM::LLVMPointerType>(c.getType())) {
    if (failed(verifySmfmacRegMem(loc, cTyArg, expectedBitsAcc, "C")))
      return failure();
    c = LLVM::LoadOp::create(builder, loc, accTy, c);
  }

  FailureOr<Value> castA = bitcastSmfmacValue(builder, loc, a, abTyA, "A");
  FailureOr<Value> castB = bitcastSmfmacValue(builder, loc, b, abTyB, "B");
  FailureOr<Value> castC = bitcastSmfmacValue(builder, loc, c, accTy, "C");
  if (failed(castA) || failed(castB) || failed(castC))
    return failure();
  a = *castA;
  b = *castB;
  c = *castC;

  FailureOr<Value> normIdx =
      normalizeSmfmacSparseIndex(builder, loc, sparseIdx, kPerLane, getCbsz(), getAbid());
  if (failed(normIdx))
    return failure();
  sparseIdx = *normIdx;

  uint32_t cbsz = static_cast<uint32_t>(getCbsz());
  uint32_t abid = static_cast<uint32_t>(getAbid());

  Value res;

#define DISPATCH_SMFMAC_SSA(M_, K_, PRED, OP)                                                      \
  if (!res && m == M_ && n == M_ && k == K_ && (PRED)) {                                           \
    res = ROCDL::OP::create(builder, loc, accTy, a, b, c, sparseIdx, cbsz, abid).getResult();      \
  }

#define DISPATCH_SMFMAC_FP8(M_, K_)                                                                \
  DISPATCH_SMFMAC_SSA(M_, K_, isFP8(elemTyA) && isFP8(elemTyB),                                    \
                      smfmac_f32_##M_##x##M_##x##K_##_fp8_fp8)                                     \
  DISPATCH_SMFMAC_SSA(M_, K_, isFP8(elemTyA) && isBF8(elemTyB),                                    \
                      smfmac_f32_##M_##x##M_##x##K_##_fp8_bf8)                                     \
  DISPATCH_SMFMAC_SSA(M_, K_, isBF8(elemTyA) && isFP8(elemTyB),                                    \
                      smfmac_f32_##M_##x##M_##x##K_##_bf8_fp8)                                     \
  DISPATCH_SMFMAC_SSA(M_, K_, isBF8(elemTyA) && isBF8(elemTyB),                                    \
                      smfmac_f32_##M_##x##M_##x##K_##_bf8_bf8)

  // CDNA3 (gfx942 & gfx950) — 14 instructions
  DISPATCH_SMFMAC_SSA(16, 32, elemTyA.isF16(), smfmac_f32_16x16x32_f16)
  DISPATCH_SMFMAC_SSA(32, 16, elemTyA.isF16(), smfmac_f32_32x32x16_f16)
  DISPATCH_SMFMAC_SSA(16, 32, elemTyA.isBF16(), smfmac_f32_16x16x32_bf16)
  DISPATCH_SMFMAC_SSA(32, 16, elemTyA.isBF16(), smfmac_f32_32x32x16_bf16)
  DISPATCH_SMFMAC_SSA(16, 64, elemTyA.isSignlessInteger(8), smfmac_i32_16x16x64_i8)
  DISPATCH_SMFMAC_SSA(32, 32, elemTyA.isSignlessInteger(8), smfmac_i32_32x32x32_i8)
  DISPATCH_SMFMAC_FP8(16, 64)
  DISPATCH_SMFMAC_FP8(32, 32)

  // CDNA4 2x-K (gfx950) — 14 instructions
  DISPATCH_SMFMAC_SSA(16, 64, elemTyA.isF16(), smfmac_f32_16x16x64_f16)
  DISPATCH_SMFMAC_SSA(32, 32, elemTyA.isF16(), smfmac_f32_32x32x32_f16)
  DISPATCH_SMFMAC_SSA(16, 64, elemTyA.isBF16(), smfmac_f32_16x16x64_bf16)
  DISPATCH_SMFMAC_SSA(32, 32, elemTyA.isBF16(), smfmac_f32_32x32x32_bf16)
  DISPATCH_SMFMAC_SSA(16, 128, elemTyA.isSignlessInteger(8), smfmac_i32_16x16x128_i8)
  DISPATCH_SMFMAC_SSA(32, 64, elemTyA.isSignlessInteger(8), smfmac_i32_32x32x64_i8)
  DISPATCH_SMFMAC_FP8(16, 128)
  DISPATCH_SMFMAC_FP8(32, 64)

#undef DISPATCH_SMFMAC_FP8
#undef DISPATCH_SMFMAC_SSA

  if (!res)
    return failure();

  if (!resultTy) {
    if (d)
      LLVM::StoreOp::create(builder, loc, res, d);
    return res;
  }

  FailureOr<Value> castRes = bitcastSmfmacValue(builder, loc, res, resultTy, "result");
  if (failed(castRes))
    return failure();
  return *castRes;
}

LogicalResult MmaOpCDNA3_SMFMACType::emitAtomCall(OpBuilder &builder, Location loc, Type mmaAtomTy,
                                                  Type dMemTy, TypeRange aMemTys, TypeRange bMemTys,
                                                  Type cMemTy, Value atomVal, Value dPtr,
                                                  ValueRange aPtrs, ValueRange bPtrs,
                                                  Value cPtr) const {
  if (aPtrs.size() != 2 || bPtrs.size() != 1 || aMemTys.size() != 2 || bMemTys.size() != 1) {
    emitError(loc, "CDNA3/CDNA4 SMFMAC expects [a, sparse_index] for A and [b] for B");
    return failure();
  }
  return success(
      succeeded(emitAtomCallSSA(builder, loc, /*resultTy=*/Type{}, mmaAtomTy, dMemTy, aMemTys,
                                bMemTys, cMemTy, atomVal, dPtr, aPtrs, bPtrs, cPtr)));
}

} // namespace mlir::fly_rocdl
