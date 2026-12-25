#include "flydsl/Dialect/Fly/IR/FlyDialect.h"
#include "flydsl/Dialect/Fly/Utils/PointerUtils.h"
#include "flydsl/Dialect/FlyROCDL/IR/Dialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/IR/BuiltinTypes.h"

#include "flydsl/Dialect/Fly/Utils/ThrValLayoutMacro.h.inc"

#include "WmmaLayout.h"

using namespace mlir;
using namespace mlir::fly;

namespace gfx1250 {

// A/B matrix register layout for GFX1250 WMMA (wave32).
//
// The A matrix is M×K (M=16, K varies by instruction). The 32 lanes split
// into two groups of 16 (group = lane/16). Both groups hold different slices
// of the K dimension.
//
// For 32-bit elements (f32, K=4):
//   Each lane holds K/2 values. Group g covers K = g*(K/2) .. (g+1)*(K/2)-1.
//   No sub-element packing. 2 VGPRs per lane.
//   Formula: K = (l/16)*2 + v
//
// For sub-32-bit elements (f16/bf16 K=32, fp8/bf8/i8 K=64/128):
//   Each lane holds K/2 values, organized in blocks of 8. Within each
//   block, group 0 holds the lower 8 K-values, group 1 holds the upper 8.
//   Formula: K = block*16 + (l/16)*8 + within_block
//   where block = flat_val / 8, within_block = flat_val % 8.
//
// Reference space is column-major (M,K) with stride (1, M=16).
// The B matrix (N×K) uses the identical layout with N substituted for M.
LayoutAttr getThrValLayoutAB(MLIRContext *ctx, int32_t K, Type elemTy) {
  auto getContext = [&]() { return ctx; };

  int elemBits = elemTy.getIntOrFloatBitWidth();
  int valsPerLane = K / 2;

  if (elemBits == 32) {
    // f32 16×4: 2 values/lane, no sub-element packing.
    // pos = (l%16)*1 + (l/16)*(valsPerLane*16) + v*16
    return FxLayout(FxShape(FxThr(16, 2), FxVal(valsPerLane)),
                    FxStride(FxThr(1, valsPerLane * 16), FxVal(16)));
  }

  // Sub-32-bit: interleaving block of 8 values between lane groups.
  // pos = (l%16)*1 + (l/16)*128 + val_within*16 [+ block*256]
  int numBlocks = valsPerLane / 8;
  if (numBlocks == 1) {
    return FxLayout(FxShape(FxThr(16, 2), FxVal(8)), FxStride(FxThr(1, 128), FxVal(16)));
  }
  return FxLayout(FxShape(FxThr(16, 2), FxVal(8, numBlocks)),
                  FxStride(FxThr(1, 128), FxVal(16, 256)));
}

// C/D matrix register layout for GFX1250 WMMA (wave32).
//
// C/D is always 16×16 (M×N). Lane l covers N = l%16. The two lane groups
// cover M=0..7 (group 0) and M=8..15 (group 1).
//
// 32-bit accumulator (f32, i32): 8 VGPRs, one element per VGPR.
//   M = (l/16)*8 + v
//
// 16-bit accumulator (f16, bf16): 4 VGPRs, two packed sub-elements each.
//   M = (l/16)*8 + v*2 + s
//
// Reference space is column-major (M,N) with stride (1, M=16).
LayoutAttr getThrValLayoutCD(MLIRContext *ctx, Type elemTyAcc) {
  auto getContext = [&]() { return ctx; };

  int elemBits = elemTyAcc.getIntOrFloatBitWidth();
  if (elemBits >= 32) {
    return FxLayout(FxShape(FxThr(16, 2), FxVal(8)), FxStride(FxThr(16, 8), FxVal(1)));
  }
  // 16-bit: 4 VGPRs × 2 sub-elements = 8 values.
  return FxLayout(FxShape(FxThr(16, 2), FxVal(4, 2)), FxStride(FxThr(16, 8), FxVal(2, 1)));
}

} // namespace gfx1250

namespace mlir::fly_rocdl {

bool MmaOpGFX1250_WMMAType::isStatic() const { return true; }

Type MmaOpGFX1250_WMMAType::getValTypeA() const { return getElemTyA(); }
Type MmaOpGFX1250_WMMAType::getValTypeB() const { return getElemTyB(); }
Type MmaOpGFX1250_WMMAType::getValTypeC() const { return getElemTyAcc(); }
Type MmaOpGFX1250_WMMAType::getValTypeD() const { return getElemTyAcc(); }

Attribute MmaOpGFX1250_WMMAType::getThrLayout() const { return FxLayout(FxC(32), FxC(1)); }

Attribute MmaOpGFX1250_WMMAType::getShapeMNK() const {
  return FxT(FxC(getM()), FxC(getN()), FxC(getK()));
}

Attribute MmaOpGFX1250_WMMAType::getThrValLayoutA() const {
  return gfx1250::getThrValLayoutAB(getContext(), getK(), getElemTyA());
}

Attribute MmaOpGFX1250_WMMAType::getThrValLayoutB() const {
  return gfx1250::getThrValLayoutAB(getContext(), getK(), getElemTyB());
}

Attribute MmaOpGFX1250_WMMAType::getThrValLayoutC() const {
  return gfx1250::getThrValLayoutCD(getContext(), getElemTyAcc());
}

LogicalResult MmaOpGFX1250_WMMAType::verify(function_ref<InFlightDiagnostic()> emitError, int32_t m,
                                            int32_t n, int32_t k, Type elemTyA, Type elemTyB,
                                            Type elemTyAcc, bool signA, bool signB, bool clamp,
                                            int32_t modC, bool reuseA, bool reuseB) {
  if (m != 16 || n != 16)
    return emitError() << "GFX1250 WMMA requires M=N=16, got " << m << "x" << n;

  // signA/signB/clamp are integer-only controls (iu4 / iu8). Reject them on the
  // float paths, where the ROCDL intrinsic has no such operands.
  if ((signA || signB || clamp) && !(elemTyA.isInteger(4) || elemTyA.isInteger(8)))
    return emitError() << "signA/signB/clamp are only valid for integer (iu4/iu8) WMMA, got A="
                       << elemTyA;

  // gfx1250 has native OCP fp8 (E4M3FN / E5M2), not the CDNA FNUZ variants.
  auto isF8 = [](Type ty) { return isa<Float8E4M3FNType>(ty) || isa<Float8E5M2Type>(ty); };

  bool valid = false;

  if (k == 4 && elemTyA.isF32() && elemTyB.isF32() && elemTyAcc.isF32())
    valid = true;

  if (k == 32 && elemTyA.isF16() && elemTyB.isF16() && (elemTyAcc.isF32() || elemTyAcc.isF16()))
    valid = true;
  if (k == 32 && elemTyA.isBF16() && elemTyB.isBF16() && (elemTyAcc.isF32() || elemTyAcc.isBF16()))
    valid = true;

  if ((k == 64 || k == 128) && isF8(elemTyA) && isF8(elemTyB) &&
      (elemTyAcc.isF32() || elemTyAcc.isF16()))
    valid = true;

  if (k == 64 && elemTyA.isInteger(8) && elemTyB.isInteger(8) && elemTyAcc.isInteger(32))
    valid = true;

  if (k == 32 && elemTyA.isInteger(4) && elemTyB.isInteger(4) && elemTyAcc.isInteger(32))
    valid = true;

  if (!valid) {
    return emitError() << "unsupported GFX1250 WMMA configuration: " << m << "x" << n << "x" << k
                       << " with A=" << elemTyA << ", B=" << elemTyB << ", Acc=" << elemTyAcc;
  }
  return success();
}

static bool isFP8(Type ty) { return isa<Float8E4M3FNType>(ty); }
static bool isBF8(Type ty) { return isa<Float8E5M2Type>(ty); }
static bool isF8(Type ty) { return isFP8(ty) || isBF8(ty); }

static Type getWmmaABType(MLIRContext *ctx, int32_t m, int32_t k, Type elemTy) {
  if (m <= 0 || k <= 0)
    return nullptr;

  Type i32Ty = IntegerType::get(ctx, 32);

  if (isF8(elemTy)) {
    if (k == 16)
      return VectorType::get({2}, i32Ty);
    if (k == 64)
      return VectorType::get({8}, i32Ty);
    if (k == 128)
      return VectorType::get({16}, i32Ty);
    return nullptr;
  }

  if (elemTy.isInteger(8)) {
    if (k == 16 || k == 32)
      return VectorType::get({4}, i32Ty);
    if (k == 64)
      return VectorType::get({8}, i32Ty);
    return nullptr;
  }

  if (elemTy.isInteger(4)) {
    if (k == 32)
      return VectorType::get({2}, i32Ty);
    return nullptr;
  }

  int64_t abElemsPerLane = static_cast<int64_t>(m) * static_cast<int64_t>(k) / 32;
  if (abElemsPerLane <= 0 || (static_cast<int64_t>(m) * static_cast<int64_t>(k)) % 32 != 0)
    return nullptr;
  return VectorType::get({abElemsPerLane}, elemTy);
}

static int64_t getWmmaAccVecSize(int32_t m, int32_t k, Type elemTyA, Type elemTyB, Type elemTyAcc) {
  if (m != 16)
    return 0;

  if (k == 4 && elemTyA.isF32() && elemTyB.isF32() && elemTyAcc.isF32())
    return 8;

  if (k == 32 && elemTyA.isF16() && elemTyB.isF16() && elemTyAcc.isF32())
    return 8;
  if (k == 32 && elemTyA.isF16() && elemTyB.isF16() && elemTyAcc.isF16())
    return 8;
  if (k == 32 && elemTyA.isBF16() && elemTyB.isBF16() && elemTyAcc.isF32())
    return 8;
  if (k == 32 && elemTyA.isBF16() && elemTyB.isBF16() && elemTyAcc.isBF16())
    return 8;

  if (k == 64 && isF8(elemTyA) && isF8(elemTyB) && elemTyAcc.isF32())
    return 8;
  if (k == 64 && isF8(elemTyA) && isF8(elemTyB) && elemTyAcc.isF16())
    return 8;
  if (k == 128 && isF8(elemTyA) && isF8(elemTyB) && elemTyAcc.isF32())
    return 8;
  if (k == 128 && isF8(elemTyA) && isF8(elemTyB) && elemTyAcc.isF16())
    return 8;

  if (k == 64 && elemTyA.isInteger(8) && elemTyB.isInteger(8) && elemTyAcc.isInteger(32))
    return 8;

  if (k == 32 && elemTyA.isInteger(4) && elemTyB.isInteger(4) && elemTyAcc.isInteger(32))
    return 8;

  return 0;
}

enum class WmmaVariant { ModsAllReuse, ModsC, ModsABClamp, ModsIUClamp };

template <typename WmmaOp, WmmaVariant Variant>
static FailureOr<Value> emitWmmaSSA(OpBuilder &builder, Location loc, VectorType accTy, Value a,
                                    Value b, Value c, bool signA = false, bool signB = false,
                                    bool clamp = false, int32_t modC = 0, bool reuseA = false,
                                    bool reuseB = false) {
  Value res;
  if constexpr (Variant == WmmaVariant::ModsAllReuse) {
    res = WmmaOp::create(builder, loc, accTy, a, b, static_cast<ROCDL::WMMACModifier>(modC), c,
                         reuseA, reuseB)
              .getResult();
  } else if constexpr (Variant == WmmaVariant::ModsC) {
    res = WmmaOp::create(builder, loc, accTy, a, b, static_cast<ROCDL::WMMACModifier>(modC), c,
                         reuseA, reuseB)
              .getResult();
  } else if constexpr (Variant == WmmaVariant::ModsABClamp) {
    res = WmmaOp::create(builder, loc, accTy, signA, a, signB, b, c, reuseA, reuseB, clamp)
              .getResult();
  } else {
    static_assert(Variant == WmmaVariant::ModsIUClamp);
    res = WmmaOp::create(builder, loc, accTy, signA, a, signB, b, c, clamp).getResult();
  }
  return res;
}

FailureOr<Value> MmaOpGFX1250_WMMAType::emitAtomCallSSA(OpBuilder &builder, Location loc,
                                                        Type resultTy, Type mmaAtomTyArg,
                                                        Type dTyArg, TypeRange aTyArgs,
                                                        TypeRange bTyArgs, Type cTyArg,
                                                        Value atomVal, Value d, ValueRange aValues,
                                                        ValueRange bValues, Value c) const {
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

  Type abTyA = getWmmaABType(ctx, m, k, elemTyA);
  Type abTyB = getWmmaABType(ctx, m, k, elemTyB);
  if (!abTyA || !abTyB)
    return failure();

  int64_t accVecSize = getWmmaAccVecSize(m, k, elemTyA, elemTyB, elemTyAcc);
  if (accVecSize == 0)
    return failure();

  VectorType accTy = VectorType::get({accVecSize}, elemTyAcc);

  if (a.getType() != abTyA)
    a = LLVM::BitcastOp::create(builder, loc, abTyA, a);
  if (b.getType() != abTyB)
    b = LLVM::BitcastOp::create(builder, loc, abTyB, b);
  if (c.getType() != accTy)
    c = LLVM::BitcastOp::create(builder, loc, accTy, c);

  // Integer (iu4/iu8) sign/clamp controls; false/ignored on the float paths.
  bool signA = getSignA();
  bool signB = getSignB();
  bool clamp = getClamp();
  int32_t modC = getModC();
  bool reuseA = getReuseA();
  bool reuseB = getReuseB();

#define DISPATCH_WMMA_SSA(M_, K_, PRED, OP, VARIANT)                                               \
  if (m == M_ && n == M_ && k == K_ && (PRED)) {                                                   \
    return emitWmmaSSA<ROCDL::OP, WmmaVariant::VARIANT>(builder, loc, accTy, a, b, c, signA,       \
                                                        signB, clamp, modC, reuseA, reuseB);       \
  }

#define DISPATCH_WMMA_SSA_FP8(K_, ACC_PRED, ACC_PREFIX)                                            \
  DISPATCH_WMMA_SSA(16, K_, isFP8(elemTyA) && isFP8(elemTyB) && ACC_PRED,                          \
                    wmma_##ACC_PREFIX##_16x16x##K_##_fp8_fp8, ModsC)                               \
  DISPATCH_WMMA_SSA(16, K_, isFP8(elemTyA) && isBF8(elemTyB) && ACC_PRED,                          \
                    wmma_##ACC_PREFIX##_16x16x##K_##_fp8_bf8, ModsC)                               \
  DISPATCH_WMMA_SSA(16, K_, isBF8(elemTyA) && isFP8(elemTyB) && ACC_PRED,                          \
                    wmma_##ACC_PREFIX##_16x16x##K_##_bf8_fp8, ModsC)                               \
  DISPATCH_WMMA_SSA(16, K_, isBF8(elemTyA) && isBF8(elemTyB) && ACC_PRED,                          \
                    wmma_##ACC_PREFIX##_16x16x##K_##_bf8_bf8, ModsC)

  DISPATCH_WMMA_SSA(16, 4, elemTyA.isF32() && elemTyB.isF32() && elemTyAcc.isF32(),
                    wmma_f32_16x16x4_f32, ModsAllReuse)

  DISPATCH_WMMA_SSA(16, 32, elemTyA.isF16() && elemTyB.isF16() && elemTyAcc.isF32(),
                    wmma_f32_16x16x32_f16, ModsAllReuse)
  DISPATCH_WMMA_SSA(16, 32, elemTyA.isBF16() && elemTyB.isBF16() && elemTyAcc.isF32(),
                    wmma_f32_16x16x32_bf16, ModsAllReuse)
  DISPATCH_WMMA_SSA(16, 32, elemTyA.isF16() && elemTyB.isF16() && elemTyAcc.isF16(),
                    wmma_f16_16x16x32_f16, ModsAllReuse)
  DISPATCH_WMMA_SSA(16, 32, elemTyA.isBF16() && elemTyB.isBF16() && elemTyAcc.isBF16(),
                    wmma_bf16_16x16x32_bf16, ModsAllReuse)

  DISPATCH_WMMA_SSA_FP8(64, elemTyAcc.isF32(), f32)
  DISPATCH_WMMA_SSA_FP8(64, elemTyAcc.isF16(), f16)
  DISPATCH_WMMA_SSA_FP8(128, elemTyAcc.isF32(), f32)
  DISPATCH_WMMA_SSA_FP8(128, elemTyAcc.isF16(), f16)

  DISPATCH_WMMA_SSA(16, 64, elemTyA.isInteger(8) && elemTyB.isInteger(8) && elemTyAcc.isInteger(32),
                    wmma_i32_16x16x64_iu8, ModsABClamp)

  DISPATCH_WMMA_SSA(16, 32, elemTyA.isInteger(4) && elemTyB.isInteger(4) && elemTyAcc.isInteger(32),
                    wmma_i32_16x16x32_iu4, ModsIUClamp)

#undef DISPATCH_WMMA_SSA_FP8
#undef DISPATCH_WMMA_SSA

  return failure();
}

LogicalResult MmaOpGFX1250_WMMAType::emitAtomCall(OpBuilder &builder, Location loc, Type mmaAtomTy,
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
  Type elemTyAcc = getElemTyAcc();
  MLIRContext *ctx = builder.getContext();

  Type abTyA = getWmmaABType(ctx, m, k, elemTyA);
  Type abTyB = getWmmaABType(ctx, n, k, elemTyB);
  if (!abTyA || !abTyB)
    return failure();

  int64_t accVecSize = getWmmaAccVecSize(m, k, elemTyA, elemTyB, elemTyAcc);
  if (accVecSize == 0)
    return failure();

  VectorType accTy = VectorType::get({accVecSize}, elemTyAcc);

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
// MmaOpGFX1250_SWMMAC (2:4 structured sparse, GFX1250 wave32)
//===----------------------------------------------------------------------===//

namespace {

// GFX1250 wave32 SWMMAC logical (M=16, K) A/B thread-value layout.
// Reference space is column-major (M=16, K) with stride (1, 16).
// Both K=64 (f16/bf16) and K=128 (fp8/bf8/iu8) interleave two blocks of
// `blockK = K / 4` logical elements across the two half-waves (g = lane / 16):
//   M = lane % 16,  K = b * (K / 2) + g * blockK + v0  (v0 in [0, blockK), b in [0, 2))
//   K=64:  ((16, 2), (16, 2)) : ((1, 256), (16, 512))
//   K=128: ((16, 2), (32, 2)) : ((1, 512), (16, 1024))
// Note: sparse index metadata E is read contiguously per half-wave
// (`((16, 2), K / 2) : ((1, (K / 2) * 16), 16)`), NOT interleaved like A/B.
static LayoutAttr getGfx1250SwmmacThrValLayoutAB(MLIRContext *ctx, int32_t k) {
  auto getContext = [&]() { return ctx; };
  int32_t blockK = k / 4;
  return FxLayout(FxShape(FxThr(16, 2), FxVal(blockK, 2)),
                  FxStride(FxThr(1, blockK * 16), FxVal(16, blockK * 32)));
}

static LayoutAttr getGfx1250SwmmacThrValLayoutE(MLIRContext *ctx, int32_t k) {
  auto getContext = [&]() { return ctx; };
  int32_t halfK = k / 2;
  return FxLayout(FxShape(FxThr(16, 2), FxVal(halfK)), FxStride(FxThr(1, halfK * 16), FxVal(16)));
}

// GFX1250 wave32 SWMMAC C/D layout (contiguous 8 elements/lane for both 32-bit
// f32/i32 and 16-bit f16/bf16 accumulators):
//   M = (lane / 16) * 8 + v,  N = lane % 16,  v in [0, 8)
static LayoutAttr getGfx1250SwmmacThrValLayoutCD(MLIRContext *ctx) {
  auto getContext = [&]() { return ctx; };
  return FxLayout(FxShape(FxThr(16, 2), FxVal(8)), FxStride(FxThr(16, 8), FxVal(1)));
}

// Per-lane A/B operand register type on GFX1250 wave32 for stored K dimension:
//   f16/bf16 (kStored=32/64)    -> vector<16xf16|bf16> / vector<32xf16|bf16>
//   fp8/bf8/iu8 (kStored=64/128)-> vector<8xi32>       / vector<16xi32>
static Type getGfx1250SwmmacABType(MLIRContext *ctx, Type elemTy, int32_t kStored) {
  if ((elemTy.isF16() || elemTy.isBF16()) && (kStored == 32 || kStored == 64))
    return VectorType::get({kStored / 2}, elemTy);
  if ((isF8(elemTy) || elemTy.isSignlessInteger(8)) && (kStored == 64 || kStored == 128))
    return VectorType::get({kStored / 8}, IntegerType::get(ctx, 32));
  return nullptr;
}

static int64_t getGfx1250SwmmacLlvmBitWidth(Type ty) {
  if (!LLVM::isCompatibleType(ty))
    return -1;
  if (auto intTy = dyn_cast<IntegerType>(ty))
    return (intTy.getWidth() >= 8 && intTy.getWidth() % 8 == 0) ? intTy.getWidth() : -1;
  if (isa<FloatType>(ty))
    return ty.getIntOrFloatBitWidth();
  if (auto vecTy = dyn_cast<VectorType>(ty)) {
    if (vecTy.getRank() != 1 || vecTy.isScalable())
      return -1;
    Type elemTy = vecTy.getElementType();
    if (auto intTy = dyn_cast<IntegerType>(elemTy))
      return (intTy.getWidth() >= 8 && intTy.getWidth() % 8 == 0)
                 ? vecTy.getNumElements() * intTy.getWidth()
                 : -1;
    if (isa<FloatType>(elemTy))
      return vecTy.getNumElements() * elemTy.getIntOrFloatBitWidth();
  }
  return -1;
}

static FailureOr<Value> bitcastGfx1250SwmmacValue(OpBuilder &builder, Location loc, Value val,
                                                  Type targetTy, StringRef role) {
  if (val.getType() == targetTy)
    return val;
  int64_t srcBits = getGfx1250SwmmacLlvmBitWidth(val.getType());
  int64_t dstBits = getGfx1250SwmmacLlvmBitWidth(targetTy);
  if (srcBits <= 0 || srcBits != dstBits) {
    emitError(loc) << "GFX1250 SWMMAC " << role << " type " << val.getType()
                   << " cannot be bitcast to " << targetTy;
    return failure();
  }
  return LLVM::BitcastOp::create(builder, loc, targetTy, val).getResult();
}

static bool
hasInterleavedGfx1250AMetadataShape(const fly::core::IntTuple<fly::core::Trait> &shapeRef,
                                    int32_t k) {
  if (shapeRef.isLeaf())
    return false;
  int32_t r = fly::core::rank(shapeRef);
  if (r >= 2) {
    auto s0 = fly::core::size(fly::core::get(shapeRef, 0));
    auto s1 = fly::core::size(fly::core::get(shapeRef, 1));
    if (s0.isStatic() && s1.isStatic() && s0.staticValue() == k / 4 && s1.staticValue() == 2) {
      bool trailingUnit = true;
      for (int32_t i = 2; i < r; ++i) {
        auto si = fly::core::size(fly::core::get(shapeRef, i));
        if (!si.isStatic() || si.staticValue() != 1) {
          trailingUnit = false;
          break;
        }
      }
      if (trailingUnit)
        return true;
    }
  }
  if (r >= 1)
    return hasInterleavedGfx1250AMetadataShape(fly::core::get(shapeRef, 0), k);
  return false;
}

static LogicalResult verifyGfx1250MetadataNotInterleavedA(Location loc, fly::MemRefType idxMemTy,
                                                          int32_t k) {
  if (!isa<fly::SparseElemType>(idxMemTy.getElemTy()))
    return success();
  auto layoutAttr = dyn_cast<fly::LayoutAttr>(idxMemTy.getLayout());
  if (!layoutAttr)
    return success();
  if (hasInterleavedGfx1250AMetadataShape(layoutAttr.getRef().shape(), k)) {
    emitError(loc) << "GFX1250 SWMMAC metadata fragment has interleaved A layout "
                   << idxMemTy.getLayout()
                   << ", which corrupts half-wave selectors on GFX1250; partition metadata "
                      "with make_fragment_E / make_tiled_copy_E (contiguous "
                   << (k / 2) << ":1 layout)";
    return failure();
  }
  return success();
}

static FailureOr<Type> resolveGfx1250RegMemSSAType(Location loc, Type origTy, int64_t expectedBits,
                                                   StringRef role) {
  auto memTy = dyn_cast_or_null<fly::MemRefType>(origTy);
  if (!memTy) {
    emitError(loc) << "GFX1250 SWMMAC " << role << " expected register memref type, got " << origTy;
    return failure();
  }
  if (!memTy.getSwizzle().isTrivialSwizzle()) {
    emitError(loc) << "GFX1250 SWMMAC " << role
                   << " register memref must not have a swizzle: " << memTy;
    return failure();
  }
  Type rawElemTy = fly::getRawElemType(memTy.getElemTy());
  if (!rawElemTy.isIntOrFloat() || rawElemTy.getIntOrFloatBitWidth() < 8 ||
      rawElemTy.getIntOrFloatBitWidth() % 8 != 0) {
    emitError(loc) << "GFX1250 SWMMAC " << role
                   << " register memref requires byte-aligned element width (>= 8 bits): " << memTy;
    return failure();
  }
  Type ssaTy = fly::RegMem2SSAType(memTy, /*llvmCompatibleType=*/true);
  if (!ssaTy) {
    emitError(loc) << "GFX1250 SWMMAC " << role
                   << " register memref cannot be loaded/stored as a contiguous vector: " << memTy;
    return failure();
  }
  int64_t actualBits = getGfx1250SwmmacLlvmBitWidth(ssaTy);
  if (actualBits != expectedBits) {
    emitError(loc) << "GFX1250 SWMMAC " << role << " register memref " << memTy << " has "
                   << actualBits << " physical bits, expected " << expectedBits << " bits";
    return failure();
  }
  return ssaTy;
}

// Normalize the 2:4 sparse selector operand:
//   * K=64  -> i32 (accepts i32, vector<4xi8>, vector<2xi16>, vector<1xi32>)
//   * K=128 -> i64 (accepts i64, vector<8xi8>, vector<4xi16>, vector<2xi32>, vector<1xi64>)
static FailureOr<Value> normalizeGfx1250SwmmacSparseIndex(OpBuilder &builder, Location loc,
                                                          Value sparseIdx, int32_t k) {
  MLIRContext *ctx = builder.getContext();
  int32_t targetBits = (k == 128) ? 64 : 32;
  Type targetTy = IntegerType::get(ctx, targetBits);
  Type ty = sparseIdx.getType();

  if (ty == targetTy)
    return sparseIdx;

  auto isValidIdxIntWidth = [](unsigned w) { return w == 8 || w == 16 || w == 32 || w == 64; };
  int64_t totalBits = 0;
  if (auto intTy = dyn_cast<IntegerType>(ty)) {
    if (intTy.isSignless() && isValidIdxIntWidth(intTy.getWidth()))
      totalBits = intTy.getWidth();
  } else if (auto vecTy = dyn_cast<VectorType>(ty)) {
    auto elemIntTy = dyn_cast<IntegerType>(vecTy.getElementType());
    if (vecTy.getRank() == 1 && !vecTy.isScalable() && elemIntTy && elemIntTy.isSignless() &&
        isValidIdxIntWidth(elemIntTy.getWidth()))
      totalBits = vecTy.getNumElements() * elemIntTy.getWidth();
  }

  if (totalBits == targetBits)
    return LLVM::BitcastOp::create(builder, loc, targetTy, sparseIdx).getResult();

  emitError(loc) << "GFX1250 SWMMAC (K=" << k << ") expects a " << targetBits
                 << "-bit sparse index operand (signless integer or 1-D vector), got " << ty;
  return failure();
}

} // namespace

bool MmaOpGFX1250_SWMMACType::isStatic() const { return true; }

static ParseResult parseBoolKeywordValue(AsmParser &parser, bool &out) {
  StringRef kw;
  if (parser.parseKeyword(&kw))
    return failure();
  if (kw == "true") {
    out = true;
    return success();
  }
  if (kw == "false") {
    out = false;
    return success();
  }
  return parser.emitError(parser.getCurrentLocation(), "expected 'true' or 'false'");
}

Type MmaOpGFX1250_SWMMACType::parse(AsmParser &parser) {
  SMLoc loc = parser.getCurrentLocation();
  int32_t m = 0, n = 0, k = 0;
  Type elemTyA, elemTyB, elemTyAcc;
  bool signA = false, signB = false, clamp = false;
  bool reuseA = false, reuseB = false;

  if (parser.parseLess() || fly::parseMNKDimensionList(parser, m, n, k) || parser.parseComma() ||
      parser.parseLParen() || parser.parseType(elemTyA) || parser.parseComma() ||
      parser.parseType(elemTyB) || parser.parseRParen() || parser.parseArrow() ||
      parser.parseType(elemTyAcc) || parser.parseComma() || parser.parseKeyword("signA") ||
      parser.parseEqual() || parseBoolKeywordValue(parser, signA) || parser.parseComma() ||
      parser.parseKeyword("signB") || parser.parseEqual() || parseBoolKeywordValue(parser, signB) ||
      parser.parseComma() || parser.parseKeyword("clamp") || parser.parseEqual() ||
      parseBoolKeywordValue(parser, clamp))
    return {};

  bool seenReuseA = false, seenReuseB = false;
  while (succeeded(parser.parseOptionalComma())) {
    StringRef kw;
    if (parser.parseKeyword(&kw) || parser.parseEqual())
      return {};
    if (kw == "reuseA" && !seenReuseA && !seenReuseB) {
      if (parseBoolKeywordValue(parser, reuseA))
        return {};
      seenReuseA = true;
    } else if (kw == "reuseB" && !seenReuseB) {
      if (parseBoolKeywordValue(parser, reuseB))
        return {};
      seenReuseB = true;
    } else {
      parser.emitError(parser.getCurrentLocation())
          << "unexpected or duplicate keyword '" << kw << "' in gfx1250.swmmac type";
      return {};
    }
  }

  if (parser.parseGreater())
    return {};
  return parser.getChecked<MmaOpGFX1250_SWMMACType>(loc, parser.getContext(), m, n, k, elemTyA,
                                                    elemTyB, elemTyAcc, signA, signB, clamp, reuseA,
                                                    reuseB);
}

void MmaOpGFX1250_SWMMACType::print(AsmPrinter &printer) const {
  printer << "<";
  fly::printMNKDimensionList(printer, getM(), getN(), getK());
  printer << ", (" << getElemTyA() << ", " << getElemTyB() << ") -> " << getElemTyAcc()
          << ", signA = " << (getSignA() ? "true" : "false")
          << ", signB = " << (getSignB() ? "true" : "false")
          << ", clamp = " << (getClamp() ? "true" : "false");
  if (getReuseA())
    printer << ", reuseA = true";
  if (getReuseB())
    printer << ", reuseB = true";
  printer << ">";
}

Type MmaOpGFX1250_SWMMACType::getValTypeA() const {
  return fly::SparseElemType::get(getContext(), 2, getElemTyA());
}
Type MmaOpGFX1250_SWMMACType::getValTypeB() const { return getElemTyB(); }
Type MmaOpGFX1250_SWMMACType::getValTypeC() const { return getElemTyAcc(); }
Type MmaOpGFX1250_SWMMACType::getValTypeD() const { return getElemTyAcc(); }
Type MmaOpGFX1250_SWMMACType::getValTypeE() const {
  return fly::SparseElemType::get(getContext(), 8, IntegerType::get(getContext(), 8));
}

Attribute MmaOpGFX1250_SWMMACType::getThrLayout() const { return FxLayout(FxC(32), FxC(1)); }

Attribute MmaOpGFX1250_SWMMACType::getShapeMNK() const {
  return FxT(FxC(getM()), FxC(getN()), FxC(getK()));
}

Attribute MmaOpGFX1250_SWMMACType::getThrValLayoutA() const {
  return getGfx1250SwmmacThrValLayoutAB(getContext(), getK());
}

Attribute MmaOpGFX1250_SWMMACType::getThrValLayoutB() const {
  return getGfx1250SwmmacThrValLayoutAB(getContext(), getK());
}

Attribute MmaOpGFX1250_SWMMACType::getThrValLayoutC() const {
  return getGfx1250SwmmacThrValLayoutCD(getContext());
}

Attribute MmaOpGFX1250_SWMMACType::getThrValLayoutE() const {
  return getGfx1250SwmmacThrValLayoutE(getContext(), getK());
}

LogicalResult MmaOpGFX1250_SWMMACType::verify(function_ref<InFlightDiagnostic()> emitError,
                                              int32_t m, int32_t n, int32_t k, Type elemTyA,
                                              Type elemTyB, Type elemTyAcc, bool signA, bool signB,
                                              bool clamp, bool /*reuseA*/, bool /*reuseB*/) {
  if (m != 16 || n != 16)
    return emitError() << "GFX1250 SWMMAC requires M=N=16, got " << m << "x" << n;

  const bool isF16 = elemTyA.isF16() && elemTyB.isF16() && (elemTyAcc.isF32() || elemTyAcc.isF16());
  const bool isBF16 =
      elemTyA.isBF16() && elemTyB.isBF16() && (elemTyAcc.isF32() || elemTyAcc.isBF16());
  const bool isFp8 = isF8(elemTyA) && isF8(elemTyB) && (elemTyAcc.isF32() || elemTyAcc.isF16());
  const bool isIu8 = elemTyA.isSignlessInteger(8) && elemTyB.isSignlessInteger(8) &&
                     elemTyAcc.isSignlessInteger(32);

  if (!isF16 && !isBF16 && !isFp8 && !isIu8) {
    return emitError() << "unsupported GFX1250 SWMMAC configuration: " << m << "x" << n << "x" << k
                       << " with A=" << elemTyA << ", B=" << elemTyB << ", Acc=" << elemTyAcc;
  }

  if ((isF16 || isBF16) && k != 64) {
    return emitError() << "GFX1250 SWMMAC f16/bf16 forms require M=N=16, K=64, got " << m << "x"
                       << n << "x" << k;
  }
  if ((isFp8 || isIu8) && k != 128) {
    return emitError() << "GFX1250 SWMMAC fp8/bf8/iu8 forms require M=N=16, K=128, got " << m << "x"
                       << n << "x" << k;
  }
  if (!isIu8 && (signA || signB || clamp)) {
    return emitError() << "GFX1250 SWMMAC floating-point path does not accept signA/signB/clamp; "
                          "got signA="
                       << signA << ", signB=" << signB << ", clamp=" << clamp;
  }
  return success();
}

LogicalResult MmaOpGFX1250_SWMMACType::verifyAtomCall(Location loc, Type dMemTy, TypeRange aMemTys,
                                                      TypeRange bMemTys, Type cMemTy) const {
  auto checkTrivialSwizzle = [&](Type ty) -> LogicalResult {
    if (auto memTy = dyn_cast_or_null<fly::MemRefType>(ty)) {
      if (!memTy.getSwizzle().isTrivialSwizzle()) {
        emitError(loc) << "GFX1250 SWMMAC register memref must not have a swizzle: " << memTy;
        return failure();
      }
    }
    return success();
  };
  if (failed(checkTrivialSwizzle(dMemTy)) || failed(checkTrivialSwizzle(cMemTy)))
    return failure();
  for (Type ty : aMemTys)
    if (failed(checkTrivialSwizzle(ty)))
      return failure();
  for (Type ty : bMemTys)
    if (failed(checkTrivialSwizzle(ty)))
      return failure();
  if (aMemTys.size() == 2) {
    if (auto idxMemTy = dyn_cast<fly::MemRefType>(aMemTys[1])) {
      if (failed(verifyGfx1250MetadataNotInterleavedA(loc, idxMemTy, getK())))
        return failure();
    }
  }
  return success();
}

FailureOr<Value>
MmaOpGFX1250_SWMMACType::emitAtomCallSSA(OpBuilder &builder, Location loc, Type resultTy,
                                         Type /*mmaAtomTyArg*/, Type dTyArg, TypeRange aTyArgs,
                                         TypeRange bTyArgs, Type cTyArg, Value /*atomVal*/, Value d,
                                         ValueRange aValues, ValueRange bValues, Value c) const {
  if (aValues.size() != 2 || bValues.size() != 1) {
    emitError(loc, "GFX1250 SWMMAC expects [a, sparse_index] for A and [b] for B");
    return failure();
  }
  Value a = aValues[0];
  Value sparseIdx = aValues[1];
  Value b = bValues.front();

  int32_t k = getK();
  Type elemTyA = getElemTyA();
  Type elemTyB = getElemTyB();
  Type elemTyAcc = getElemTyAcc();
  MLIRContext *ctx = builder.getContext();

  Type abTyA = getGfx1250SwmmacABType(ctx, elemTyA, k / 2);
  Type abTyB = getGfx1250SwmmacABType(ctx, elemTyB, k);
  if (!abTyA || !abTyB)
    return failure();
  VectorType accTy = VectorType::get({8}, elemTyAcc);

  int64_t aBits = getGfx1250SwmmacLlvmBitWidth(abTyA);
  int64_t bBits = getGfx1250SwmmacLlvmBitWidth(abTyB);
  int64_t accBits = getGfx1250SwmmacLlvmBitWidth(accTy);
  int64_t idxBits = (k == 128) ? 64 : 32;

  if (!resultTy && d) {
    if (!isa<LLVM::LLVMPointerType>(d.getType()) ||
        failed(resolveGfx1250RegMemSSAType(loc, dTyArg, accBits, "D")))
      return failure();
  }

  if (isa<LLVM::LLVMPointerType>(a.getType())) {
    if (aTyArgs.empty() || failed(resolveGfx1250RegMemSSAType(loc, aTyArgs[0], aBits, "A")))
      return failure();
    a = LLVM::LoadOp::create(builder, loc, abTyA, a);
  }
  if (isa<LLVM::LLVMPointerType>(sparseIdx.getType())) {
    if (aTyArgs.size() < 2) {
      emitError(loc, "GFX1250 SWMMAC missing sparse index memref type");
      return failure();
    }
    if (auto idxMemTy = dyn_cast<fly::MemRefType>(aTyArgs[1])) {
      if (failed(verifyGfx1250MetadataNotInterleavedA(loc, idxMemTy, k)))
        return failure();
    }
    FailureOr<Type> resolvedTy =
        resolveGfx1250RegMemSSAType(loc, aTyArgs[1], idxBits, "sparse index");
    if (failed(resolvedTy))
      return failure();
    sparseIdx = LLVM::LoadOp::create(builder, loc, *resolvedTy, sparseIdx);
  }
  if (isa<LLVM::LLVMPointerType>(b.getType())) {
    if (bTyArgs.empty() || failed(resolveGfx1250RegMemSSAType(loc, bTyArgs[0], bBits, "B")))
      return failure();
    b = LLVM::LoadOp::create(builder, loc, abTyB, b);
  }
  if (isa<LLVM::LLVMPointerType>(c.getType())) {
    if (failed(resolveGfx1250RegMemSSAType(loc, cTyArg, accBits, "C")))
      return failure();
    c = LLVM::LoadOp::create(builder, loc, accTy, c);
  }

  FailureOr<Value> castA = bitcastGfx1250SwmmacValue(builder, loc, a, abTyA, "A");
  FailureOr<Value> castB = bitcastGfx1250SwmmacValue(builder, loc, b, abTyB, "B");
  FailureOr<Value> castC = bitcastGfx1250SwmmacValue(builder, loc, c, accTy, "C");
  if (failed(castA) || failed(castB) || failed(castC))
    return failure();
  a = *castA;
  b = *castB;
  c = *castC;

  FailureOr<Value> normIdx = normalizeGfx1250SwmmacSparseIndex(builder, loc, sparseIdx, k);
  if (failed(normIdx))
    return failure();
  sparseIdx = *normIdx;

  bool reuseA = getReuseA();
  bool reuseB = getReuseB();

  Value res;

  // K=64 (32-bit index): emit ROCDL dialect ops directly.
  if (k == 64) {
    if (elemTyA.isF16() && elemTyB.isF16() && elemTyAcc.isF32()) {
      res = ROCDL::swmmac_f32_16x16x64_f16::create(builder, loc, accTy, false, a, false, b, c,
                                                   sparseIdx, reuseA, reuseB)
                .getResult();
    } else if (elemTyA.isF16() && elemTyB.isF16() && elemTyAcc.isF16()) {
      res = ROCDL::swmmac_f16_16x16x64_f16::create(builder, loc, accTy, false, a, false, b, c,
                                                   sparseIdx, reuseA, reuseB)
                .getResult();
    } else if (elemTyA.isBF16() && elemTyB.isBF16() && elemTyAcc.isF32()) {
      res = ROCDL::swmmac_f32_16x16x64_bf16::create(builder, loc, accTy, false, a, false, b, c,
                                                    sparseIdx, reuseA, reuseB)
                .getResult();
    } else if (elemTyA.isBF16() && elemTyB.isBF16() && elemTyAcc.isBF16()) {
      res = ROCDL::swmmac_bf16_16x16x64_bf16::create(builder, loc, accTy, false, a, false, b, c,
                                                     sparseIdx, reuseA, reuseB)
                .getResult();
    }
  } else {
    // K=128 (64-bit index): emit llvm.call_intrinsic directly with i64 index so
    // all 64 selector bits reach the hardware instruction (upstream MLIR
    // ROCDLOps.td types the K=128 swmmac index operand as I32, which truncates
    // the upper 32 index bits during AMDGPU ISel).
    Type i1Ty = IntegerType::get(ctx, 1);
    auto mkI1 = [&](bool v) -> Value {
      return LLVM::ConstantOp::create(builder, loc, i1Ty, builder.getBoolAttr(v));
    };

    if (elemTyA.isSignlessInteger(8) && elemTyB.isSignlessInteger(8) &&
        elemTyAcc.isSignlessInteger(32)) {
      SmallVector<Value, 9> args{
          mkI1(getSignA()), a, mkI1(getSignB()), b, c, sparseIdx, mkI1(reuseA), mkI1(reuseB),
          mkI1(getClamp())};
      res = LLVM::CallIntrinsicOp::create(
                builder, loc, accTy, builder.getStringAttr("llvm.amdgcn.swmmac.i32.16x16x128.iu8"),
                args)
                .getResult(0);
    } else if (isF8(elemTyA) && isF8(elemTyB) && (elemTyAcc.isF32() || elemTyAcc.isF16())) {
      StringRef accStr = elemTyAcc.isF32() ? "f32" : "f16";
      StringRef aStr = isFP8(elemTyA) ? "fp8" : "bf8";
      StringRef bStr = isFP8(elemTyB) ? "fp8" : "bf8";
      SmallString<64> intrName;
      llvm::raw_svector_ostream os(intrName);
      os << "llvm.amdgcn.swmmac." << accStr << ".16x16x128." << aStr << "." << bStr;
      SmallVector<Value, 6> args{a, b, c, sparseIdx, mkI1(reuseA), mkI1(reuseB)};
      res =
          LLVM::CallIntrinsicOp::create(builder, loc, accTy, builder.getStringAttr(intrName), args)
              .getResult(0);
    }
  }

  if (!res)
    return failure();

  if (!resultTy) {
    if (d)
      LLVM::StoreOp::create(builder, loc, res, d);
    return res;
  }

  FailureOr<Value> castRes = bitcastGfx1250SwmmacValue(builder, loc, res, resultTy, "result");
  if (failed(castRes))
    return failure();
  return *castRes;
}

LogicalResult MmaOpGFX1250_SWMMACType::emitAtomCall(OpBuilder &builder, Location loc,
                                                    Type mmaAtomTy, Type dMemTy, TypeRange aMemTys,
                                                    TypeRange bMemTys, Type cMemTy, Value atomVal,
                                                    Value dPtr, ValueRange aPtrs, ValueRange bPtrs,
                                                    Value cPtr) const {
  return failure(
      failed(emitAtomCallSSA(builder, loc, /*resultTy=*/Type{}, mmaAtomTy, dMemTy, aMemTys, bMemTys,
                             cMemTy, atomVal, dPtr, aPtrs, bPtrs, cPtr)));
}

} // namespace mlir::fly_rocdl
