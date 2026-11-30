// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025 FlyDSL Project Contributors

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/IR/BuiltinTypes.h"

#include <cassert>

#include "WmmaLayout.h"

#include "flydsl/Dialect/Fly/IR/FlyDialect.h"
#include "flydsl/Dialect/Fly/Utils/ThrValLayoutMacro.h.inc"
#include "flydsl/Dialect/FlyROCDL/IR/Dialect.h"

using namespace mlir;
using namespace mlir::fly;

namespace mlir::fly_rocdl {

//===----------------------------------------------------------------------===//
// MmaOpGFX1250_WMMAScaleType — MX-scaled WMMA (E8M0 block scale)
//
// gfx1250 wave32 scaled WMMA for the unified f8/f6/f4 operand format. Per-operand
// E8M0 scales are carried as atom state (ScaleA / ScaleB): i32 for block-32,
// i64 for block-16. An extra scale operand in an atom-call group overrides the
// corresponding state for that call. Omitted scale operands use atom state.
//===----------------------------------------------------------------------===//

// The shape constants come from WmmaLayout.h, shared with the plain WMMA
// layouts on this target. The hand-over table below does not: the plain side is
// also used by another target and disagrees about how wide a chunk of K is, so
// each side keeps its own. Reusing one another's widths is exactly the bug this
// layout once had.

// How many consecutive K values a lane half takes before the other half takes
// over, keyed by element width. The 8-bit formats hand over twice as often as
// the narrower ones.
struct KChunkRule {
  int elemBits;
  int chunkK;
};

constexpr int kNoKChunkRule = -1;

template <size_t N> constexpr int lookupChunkK(const KChunkRule (&rules)[N], int elemBits) {
  for (const KChunkRule &rule : rules)
    if (rule.elemBits == elemBits)
      return rule.chunkK;
  return kNoKChunkRule;
}

constexpr KChunkRule kScaledKChunks[] = {
    // fp8 / bf8.
    {8, 16},
    // fp6 / bf6.
    {6, 32},
    // fp4.
    {4, 32},
};

std::optional<unsigned> MmaOpGFX1250_WMMAScaleType::getFieldIndex(AtomStateField field) {
  switch (field) {
  case AtomStateField::ScaleA:
    return 0;
  case AtomStateField::ScaleB:
    return 1;
  default:
    return std::nullopt;
  }
}

Type MmaOpGFX1250_WMMAScaleType::getConvertedType(MLIRContext *ctx) const {
  // block-16 (V_WMMA_SCALE16) carries i64 scale operands; block-32 carries i32.
  auto scaleTy = IntegerType::get(ctx, getBlockSize() == 16 ? 64 : 32);
  return LLVM::LLVMStructType::getLiteral(ctx, {scaleTy, scaleTy});
}

Value MmaOpGFX1250_WMMAScaleType::getDefaultState(OpBuilder &builder, Location loc) const {
  auto structTy = cast<LLVM::LLVMStructType>(getConvertedType(builder.getContext()));
  Value state = LLVM::UndefOp::create(builder, loc, structTy);
  Value zero = arith::ConstantIntOp::create(builder, loc, 0, getBlockSize() == 16 ? 64 : 32);
  state = LLVM::InsertValueOp::create(builder, loc, state, zero,
                                      ArrayRef<int64_t>{*getFieldIndex(AtomStateField::ScaleA)});
  state = LLVM::InsertValueOp::create(builder, loc, state, zero,
                                      ArrayRef<int64_t>{*getFieldIndex(AtomStateField::ScaleB)});
  return state;
}

Value MmaOpGFX1250_WMMAScaleType::setAtomState(OpBuilder &builder, Location loc, Value atomStruct,
                                               Attribute fieldAttr, Value fieldValue) const {
  auto fieldStr = dyn_cast<StringAttr>(fieldAttr);
  if (!fieldStr)
    return nullptr;
  auto field = symbolizeAtomStateField(fieldStr.getValue());
  if (!field)
    return nullptr;
  auto idx = getFieldIndex(*field);
  if (!idx)
    return nullptr;
  Value scaleVal = fieldValue;
  Type srcTy = scaleVal.getType();
  // block-16 scales are i64 (8 e8m0 bytes over K=128); block-32 are i32.
  unsigned scaleBits = getBlockSize() == 16 ? 64 : 32;
  Type wantTy = IntegerType::get(builder.getContext(), scaleBits);
  if (srcTy != wantTy) {
    auto bitWidthOf = [](Type t) -> unsigned {
      if (auto vec = dyn_cast<VectorType>(t)) {
        Type elt = vec.getElementType();
        if (!elt.isIntOrFloat())
          return 0;
        return elt.getIntOrFloatBitWidth() * vec.getNumElements();
      }
      if (auto intTy = dyn_cast<IntegerType>(t))
        return intTy.getWidth();
      return 0;
    };
    if (bitWidthOf(srcTy) != scaleBits)
      return nullptr;
    scaleVal = LLVM::BitcastOp::create(builder, loc, wantTy, scaleVal);
  }
  return LLVM::InsertValueOp::create(builder, loc, atomStruct, scaleVal, ArrayRef<int64_t>{*idx});
}

Attribute MmaOpGFX1250_WMMAScaleType::getThrLayout() const {
  return FxLayout(FxC(gfx1250::kWaveSize), FxC(1));
}

Attribute MmaOpGFX1250_WMMAScaleType::getShapeMNK() const {
  return FxT(FxC(getM()), FxC(getN()), FxC(getK()));
}

Type MmaOpGFX1250_WMMAScaleType::getValTypeA() const { return getElemTyA(); }
Type MmaOpGFX1250_WMMAScaleType::getValTypeB() const { return getElemTyB(); }
Type MmaOpGFX1250_WMMAScaleType::getValTypeC() const { return getElemTyAcc(); }
Type MmaOpGFX1250_WMMAScaleType::getValTypeD() const { return getElemTyAcc(); }

// gfx1250 block-scaled WMMA A/B layout.
// The scaled instruction has its own register layouts, separate from plain WMMA:
// K is split into per-format chunks that alternate between the two lane halves.
// V_WMMA_SCALE picks each value's block scale by its register slot, so A and B
// must both match the hardware exactly (a shared K permutation is not enough).
//   FP8:     16-wide chunks, k = (l/16)*16 + v%16 + (v/16)*32
//   FP6/FP4: 32-wide chunks, k = (l/16)*32 + v%32 + (v/32)*64
// A 32-row operand (the 32x16x128 f4 form) is two 16-row operands stacked in
// consecutive VGPRs, rows 16..31 in the second half of the slots:
//   m = l%16 + (v/64)*16, k = (l/16)*32 + v%32 + ((v/32)%2)*64
// Reference (rows, K) space is column-major with stride (1, rows).
static Attribute scaledLayoutAB(MLIRContext *ctx, int32_t rows, int32_t k, Type elemTy) {
  auto getContext = [&]() { return ctx; };
  const int chunk = lookupChunkK(kScaledKChunks, elemTy.getIntOrFloatBitWidth());
  assert(chunk != kNoKChunkRule && "no scaled K hand-over rule for this element width");
  const int kStride = rows;                                   // step K by one
  const int chunkStride = chunk * kStride;                    // skip one chunk of K
  const int roundStride = gfx1250::kLaneHalves * chunkStride; // skip both halves' chunks
  const int chunksPerLane = k / (gfx1250::kLaneHalves * chunk);
  const int rowBlocks = rows / gfx1250::kRowsPerBlock; // 1, or 2 for the 32-row A
  if (rowBlocks == 1) {
    return FxLayout(
        FxShape(FxThr(gfx1250::kLaneHalfSize, gfx1250::kLaneHalves), FxVal(chunk, chunksPerLane)),
        FxStride(FxThr(1, chunkStride), FxVal(kStride, roundStride)));
  }
  return FxLayout(
      FxShape(FxThr(gfx1250::kLaneHalfSize, gfx1250::kLaneHalves),
              FxVal(chunk, chunksPerLane, rowBlocks)),
      FxStride(FxThr(1, chunkStride), FxVal(kStride, roundStride, gfx1250::kRowsPerBlock)));
}

// C/D accumulator for the block-scaled form; always f32 (see verify()).
// Same chunking idea as A/B, but the hand-over runs along M rather than K: a
// lane half takes kAccChunkM consecutive rows, the columns spread across the
// 16 lanes within a half, and a 32-row C is two 16x16 halves in consecutive
// VGPRs (M 16-31 in the second).
//   n = l%16, m = (v/8)*16 + (l/16)*8 + v%8
// Reference (M, N) space is column-major with stride (1, rows).
static Attribute scaledLayoutC(MLIRContext *ctx, int32_t rows) {
  auto getContext = [&]() { return ctx; };
  const int nStride = rows; // step N by one
  const int rowBlocks = rows / gfx1250::kRowsPerBlock;
  if (rowBlocks == 1) {
    return FxLayout(
        FxShape(FxThr(gfx1250::kLaneHalfSize, gfx1250::kLaneHalves), FxVal(gfx1250::kAccChunkM)),
        FxStride(FxThr(nStride, gfx1250::kAccChunkM), FxVal(1)));
  }
  return FxLayout(FxShape(FxThr(gfx1250::kLaneHalfSize, gfx1250::kLaneHalves),
                          FxVal(gfx1250::kAccChunkM, rowBlocks)),
                  FxStride(FxThr(nStride, gfx1250::kAccChunkM), FxVal(1, gfx1250::kRowsPerBlock)));
}

Attribute MmaOpGFX1250_WMMAScaleType::getThrValLayoutA() const {
  return scaledLayoutAB(getContext(), getM(), getK(), getElemTyA());
}

Attribute MmaOpGFX1250_WMMAScaleType::getThrValLayoutB() const {
  // B is N rows, which is 16 for both supported shapes.
  return scaledLayoutAB(getContext(), getN(), getK(), getElemTyB());
}

Attribute MmaOpGFX1250_WMMAScaleType::getThrValLayoutC() const {
  return scaledLayoutC(getContext(), getM());
}

static bool isSupportedScaledElemTy(Type ty) {
  return isa<Float8E4M3FNType, Float8E5M2Type, Float6E2M3FNType, Float6E3M2FNType,
             Float4E2M1FNType>(ty);
}

LogicalResult MmaOpGFX1250_WMMAScaleType::verify(function_ref<InFlightDiagnostic()> emitError,
                                                 int32_t m, int32_t n, int32_t k, Type elemTyA,
                                                 Type elemTyB, Type elemTyAcc, int32_t opselA,
                                                 int32_t opselB, int32_t modC, int32_t blockSize) {
  if (blockSize != 16 && blockSize != 32)
    return emitError() << "blockSize must be 16 or 32, got " << blockSize;
  bool is16 = (m == 16 && n == 16 && k == 128);
  bool is32x16 = (m == 32 && n == 16 && k == 128);
  if (!is16 && !is32x16) {
    return emitError() << "unsupported MNK for GFX1250 WMMA_Scale: " << m << "x" << n << "x" << k
                       << " (expected 16x16x128 or 32x16x128)";
  }
  if (!elemTyAcc.isF32())
    return emitError() << "elemTyAcc must be f32, got " << elemTyAcc;
  // The 32x16x128 form maps to wmma.scale.f32.32x16x128.f4, which is fp4-only.
  if (is32x16 && !(isa<Float4E2M1FNType>(elemTyA) && isa<Float4E2M1FNType>(elemTyB))) {
    return emitError() << "GFX1250 WMMA_Scale 32x16x128 requires f4E2M1FN A and B, got A="
                       << elemTyA << ", B=" << elemTyB;
  }
  if (!isSupportedScaledElemTy(elemTyA)) {
    return emitError() << "elemTyA must be one of f8E4M3FN, f8E5M2, f6E2M3FN, "
                          "f6E3M2FN, f4E2M1FN, got "
                       << elemTyA;
  }
  if (!isSupportedScaledElemTy(elemTyB)) {
    return emitError() << "elemTyB must be one of f8E4M3FN, f8E5M2, f6E2M3FN, "
                          "f6E3M2FN, f4E2M1FN, got "
                       << elemTyB;
  }
  if (opselA < 0 || opselA > 1)
    return emitError() << "opselA must be in [0, 1] (row0/row1), got " << opselA;
  if (opselB < 0 || opselB > 1)
    return emitError() << "opselB must be in [0, 1] (row0/row1), got " << opselB;
  if (modC < 0 || modC > 0xFFFF)
    return emitError() << "modC must fit the i16 intrinsic field [0, 65535], got " << modC;
  return success();
}

// Element format code for the f8f6f4 unified operand (matches CDNA4 MFMA_Scale
// / the hardware V_WMMA_SCALE cbsz/blgp encoding).
static std::optional<uint32_t> wmmaScaleFmtEncode(Type elemTy) {
  if (isa<Float8E4M3FNType>(elemTy))
    return 0u;
  if (isa<Float8E5M2Type>(elemTy))
    return 1u;
  if (isa<Float6E2M3FNType>(elemTy))
    return 2u;
  if (isa<Float6E3M2FNType>(elemTy))
    return 3u;
  if (isa<Float4E2M1FNType>(elemTy))
    return 4u;
  return std::nullopt;
}

// A/B operand vector<Nxi32> for a `rows x K` operand: N = rows * K * elemBits /
// 1024 (e.g. 16x16x128 fp8 -> vector<16xi32>, fp6 -> 12, fp4 -> 8).
static Type getScaledWmmaABType(MLIRContext *ctx, int32_t rows, int32_t k, Type elemTy) {
  if (!isSupportedScaledElemTy(elemTy))
    return nullptr;
  int64_t elemBits = elemTy.getIntOrFloatBitWidth();
  int64_t i32count = static_cast<int64_t>(rows) * k * elemBits / 1024;
  if (i32count <= 0)
    return nullptr;
  return VectorType::get({i32count}, IntegerType::get(ctx, 32));
}

FailureOr<Value>
MmaOpGFX1250_WMMAScaleType::emitAtomCallSSA(OpBuilder &builder, Location loc, Type resultTy,
                                            Type mmaAtomTyArg, Type dTyArg, TypeRange aTyArgs,
                                            TypeRange bTyArgs, Type cTyArg, Value atomVal, Value d,
                                            ValueRange aValues, ValueRange bValues, Value c) const {
  return emitAtomCallSSA(builder, loc, resultTy, mmaAtomTyArg, dTyArg, aTyArgs, bTyArgs, cTyArg,
                         atomVal, d, aValues, bValues, c, /*reuseA=*/false, /*reuseB=*/false);
}

FailureOr<Value> MmaOpGFX1250_WMMAScaleType::emitAtomCallSSA(
    OpBuilder &builder, Location loc, Type resultTy, Type mmaAtomTyArg, Type dTyArg,
    TypeRange aTyArgs, TypeRange bTyArgs, Type cTyArg, Value atomVal, Value d, ValueRange aValues,
    ValueRange bValues, Value c, bool reuseA, bool reuseB) const {
  if (aValues.empty() || aValues.size() > 2 || bValues.empty() || bValues.size() > 2) {
    emitError(loc, "scaled MMA expects [data] or [data, scale] for each operand");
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

  Type abTyA = getScaledWmmaABType(ctx, m, k, elemTyA);
  Type abTyB = getScaledWmmaABType(ctx, n, k, elemTyB);
  if (!abTyA || !abTyB)
    return failure();

  VectorType accTy = VectorType::get({static_cast<int64_t>(m) * n / 32}, getElemTyAcc());

  if (a.getType() != abTyA)
    a = LLVM::BitcastOp::create(builder, loc, abTyA, a);
  if (b.getType() != abTyB)
    b = LLVM::BitcastOp::create(builder, loc, abTyB, b);
  if (c.getType() != accTy)
    c = LLVM::BitcastOp::create(builder, loc, accTy, c);

  Type scaleType = builder.getIntegerType(getBlockSize() == 16 ? 64 : 32);
  Value scaleA = aValues.size() == 2
                     ? aValues[1]
                     : builder.createOrFold<LLVM::ExtractValueOp>(
                           loc, atomVal, ArrayRef<int64_t>{*getFieldIndex(AtomStateField::ScaleA)});
  Value scaleB = bValues.size() == 2
                     ? bValues[1]
                     : builder.createOrFold<LLVM::ExtractValueOp>(
                           loc, atomVal, ArrayRef<int64_t>{*getFieldIndex(AtomStateField::ScaleB)});
  if (scaleA.getType() != scaleType)
    scaleA = LLVM::BitcastOp::create(builder, loc, scaleType, scaleA);
  if (scaleB.getType() != scaleType)
    scaleB = LLVM::BitcastOp::create(builder, loc, scaleType, scaleB);

  // fmtScaleA / fmtScaleB default to 0 (E8M0). modC comes from the atom's
  // compile-time params, reuseA / reuseB from the call. block-16 selects the
  // V_WMMA_SCALE16 form (i64 scale operands); block-32 the V_WMMA_SCALE form
  // (i32 scale operands).
  bool block16 = getBlockSize() == 16;
  auto modC = static_cast<ROCDL::WMMACModifier>(getModC());
  auto scaleAType = static_cast<ROCDL::WMMAMatrixScale>(getOpselA());
  auto scaleBType = static_cast<ROCDL::WMMAMatrixScale>(getOpselB());
  auto fmtScale0 = static_cast<ROCDL::WMMAMatrixScaleFormat>(0);

  if (m == 32 && n == 16 && k == 128) {
    if (block16)
      return ROCDL::wmma_scale16_f32_32x16x128_f4::create(builder, loc, accTy, a, b, modC, c,
                                                          scaleAType, fmtScale0, scaleA, scaleBType,
                                                          fmtScale0, scaleB, reuseA, reuseB)
          .getResult();
    return ROCDL::wmma_scale_f32_32x16x128_f4::create(builder, loc, accTy, a, b, modC, c,
                                                      scaleAType, fmtScale0, scaleA, scaleBType,
                                                      fmtScale0, scaleB, reuseA, reuseB)
        .getResult();
  }

  std::optional<uint32_t> aFmt = wmmaScaleFmtEncode(elemTyA);
  std::optional<uint32_t> bFmt = wmmaScaleFmtEncode(elemTyB);
  if (!aFmt || !bFmt)
    return failure();

  auto fmtA = static_cast<ROCDL::MatrixFormat>(*aFmt);
  auto fmtB = static_cast<ROCDL::MatrixFormat>(*bFmt);

  if (block16)
    return ROCDL::wmma_scale16_f32_16x16x128_f8f6f4::create(
               builder, loc, accTy, fmtA, a, fmtB, b, modC, c, scaleAType, fmtScale0, scaleA,
               scaleBType, fmtScale0, scaleB, reuseA, reuseB)
        .getResult();
  return ROCDL::wmma_scale_f32_16x16x128_f8f6f4::create(
             builder, loc, accTy, fmtA, a, fmtB, b, modC, c, scaleAType, fmtScale0, scaleA,
             scaleBType, fmtScale0, scaleB, reuseA, reuseB)
      .getResult();
}

LogicalResult MmaOpGFX1250_WMMAScaleType::emitAtomCall(OpBuilder &builder, Location loc,
                                                       Type mmaAtomTy, Type dMemTy,
                                                       TypeRange aMemTys, TypeRange bMemTys,
                                                       Type cMemTy, Value atomVal, Value dPtr,
                                                       ValueRange aPtrs, ValueRange bPtrs,
                                                       Value cPtr) const {
  return emitAtomCall(builder, loc, mmaAtomTy, dMemTy, aMemTys, bMemTys, cMemTy, atomVal, dPtr,
                      aPtrs, bPtrs, cPtr, /*reuseA=*/false, /*reuseB=*/false);
}

LogicalResult MmaOpGFX1250_WMMAScaleType::emitAtomCall(OpBuilder &builder, Location loc,
                                                       Type mmaAtomTy, Type dMemTy,
                                                       TypeRange aMemTys, TypeRange bMemTys,
                                                       Type cMemTy, Value atomVal, Value dPtr,
                                                       ValueRange aPtrs, ValueRange bPtrs,
                                                       Value cPtr, bool reuseA, bool reuseB) const {
  if (aPtrs.empty() || aPtrs.size() > 2 || bPtrs.empty() || bPtrs.size() > 2) {
    emitError(loc, "scaled MMA expects [data] or [data, scale] for each operand");
    return failure();
  }
  Value aPtr = aPtrs.front();
  Value bPtr = bPtrs.front();

  MLIRContext *ctx = builder.getContext();
  Type abTyA = getScaledWmmaABType(ctx, getM(), getK(), getElemTyA());
  Type abTyB = getScaledWmmaABType(ctx, getN(), getK(), getElemTyB());
  if (!abTyA || !abTyB)
    return failure();

  VectorType accTy = VectorType::get({static_cast<int64_t>(getM()) * getN() / 32}, getElemTyAcc());

  Value a = LLVM::LoadOp::create(builder, loc, abTyA, aPtr);
  Value b = LLVM::LoadOp::create(builder, loc, abTyB, bPtr);
  Value c = LLVM::LoadOp::create(builder, loc, accTy, cPtr);
  SmallVector<Value> aValues{a}, bValues{b};
  Type scaleType = builder.getIntegerType(getBlockSize() == 16 ? 64 : 32);
  if (aPtrs.size() == 2)
    aValues.push_back(LLVM::LoadOp::create(builder, loc, scaleType, aPtrs[1]));
  if (bPtrs.size() == 2)
    bValues.push_back(LLVM::LoadOp::create(builder, loc, scaleType, bPtrs[1]));
  auto res = emitAtomCallSSA(builder, loc, accTy, mmaAtomTy, Type{}, ValueRange(aValues).getTypes(),
                             ValueRange(bValues).getTypes(), accTy, atomVal, Value{}, aValues,
                             bValues, c, reuseA, reuseB);
  if (failed(res))
    return failure();
  LLVM::StoreOp::create(builder, loc, *res, dPtr);
  return success();
}

} // namespace mlir::fly_rocdl
