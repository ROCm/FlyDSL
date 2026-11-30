// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025 FlyDSL Project Contributors

#ifndef FLYROCDL_MMAATOM
#define FLYROCDL_MMAATOM

include "flydsl/Dialect/FlyROCDL/IR/Dialect.td"

//===----------------------------------------------------------------------===//
// MmaOp CDNA3
//===----------------------------------------------------------------------===//

def FlyROCDL_MmaOpCDNA3_MFMA : FlyROCDL_MmaOp<"MmaOpCDNA3_MFMA", "cdna3.mfma", []> {
  let parameters = (ins
    "int32_t":$m,
    "int32_t":$n,
    "int32_t":$k,
    "Type":$elemTyA,
    "Type":$elemTyB,
    "Type":$elemTyAcc
  );
  let assemblyFormat = "`<` custom<MNKDimensionList>($m, $n, $k) `,` `(` $elemTyA `,` $elemTyB `)` `->` $elemTyAcc `>`";

  let builders = [
    TypeBuilderWithInferredContext<(ins "int32_t":$m, "int32_t":$n, "int32_t":$k, "Type":$elemTyA, "Type":$elemTyB, "Type":$elemTyAcc), [{
      return $_get(elemTyA.getContext(), m, n, k, elemTyA, elemTyB, elemTyAcc);
    }]>
  ];
  let genVerifyDecl = 1;
}

//===----------------------------------------------------------------------===//
// MmaOp CDNA4
//===----------------------------------------------------------------------===//

def FlyROCDL_MmaOpCDNA4_MFMAScale : FlyROCDL_StatefulMmaOp<"MmaOpCDNA4_MFMAScale", "cdna4.mfma_scale", []> {
  let parameters = (ins
    "int32_t":$m,
    "int32_t":$n,
    "int32_t":$k,
    "Type":$elemTyA,
    "Type":$elemTyB,
    "Type":$elemTyAcc,
    "int32_t":$opselA,
    "int32_t":$opselB
  );
  let assemblyFormat = [{
    `<` custom<MNKDimensionList>($m, $n, $k) `,` `(` $elemTyA `,` $elemTyB `)` `->` $elemTyAcc
    `,` `opselA` `=` $opselA `,` `opselB` `=` $opselB `>`
  }];

  let builders = [
    TypeBuilderWithInferredContext<(ins
      "int32_t":$m, "int32_t":$n, "int32_t":$k,
      "Type":$elemTyA, "Type":$elemTyB, "Type":$elemTyAcc), [{
      return $_get(elemTyA.getContext(), m, n, k, elemTyA, elemTyB, elemTyAcc,
                   /*opselA=*/0, /*opselB=*/0);
    }]>,
    TypeBuilderWithInferredContext<(ins
      "int32_t":$m, "int32_t":$n, "int32_t":$k,
      "Type":$elemTyA, "Type":$elemTyB, "Type":$elemTyAcc,
      "int32_t":$opselA, "int32_t":$opselB), [{
      return $_get(elemTyA.getContext(), m, n, k, elemTyA, elemTyB, elemTyAcc,
                   opselA, opselB);
    }]>
  ];
  let genVerifyDecl = 1;
}

//===----------------------------------------------------------------------===//
// MmaOp GFX1250 — WMMA wave32
//===----------------------------------------------------------------------===//

// The atom-call lowerings of an MMA op whose instruction encodes operand-reuse
// hints, taking the hints of the call. The interface methods are these with
// both hints off.
defvar FlyROCDL_ReuseAtomCallDecls = [{
    ::mlir::LogicalResult emitAtomCall(
        ::mlir::OpBuilder &builder, ::mlir::Location loc, ::mlir::Type mmaAtomTy,
        ::mlir::Type dMemTy, ::mlir::TypeRange aMemTys, ::mlir::TypeRange bMemTys,
        ::mlir::Type cMemTy, ::mlir::Value atomVal, ::mlir::Value d, ::mlir::ValueRange a,
        ::mlir::ValueRange b, ::mlir::Value c, bool reuseA, bool reuseB) const;
    ::mlir::FailureOr<::mlir::Value> emitAtomCallSSA(
        ::mlir::OpBuilder &builder, ::mlir::Location loc, ::mlir::Type resultTy,
        ::mlir::Type mmaAtomTy, ::mlir::Type dTy, ::mlir::TypeRange aTys,
        ::mlir::TypeRange bTys, ::mlir::Type cTy, ::mlir::Value atomVal, ::mlir::Value d,
        ::mlir::ValueRange a, ::mlir::ValueRange b, ::mlir::Value c, bool reuseA,
        bool reuseB) const;
}];

def FlyROCDL_MmaOpGFX1250_WMMA : FlyROCDL_MmaOp<"MmaOpGFX1250_WMMA", "gfx1250.wmma", []> {
  let parameters = (ins
    "int32_t":$m,
    "int32_t":$n,
    "int32_t":$k,
    "Type":$elemTyA,
    "Type":$elemTyB,
    "Type":$elemTyAcc,
    // Integer-WMMA (iu4 / iu8) controls forwarded to the ROCDL intrinsic:
    // signA/signB select signed operands; clamp saturates the i32 accumulator.
    // Ignored on the float paths (verify() requires them false there). Default
    // false = unsigned, no clamp.
    "bool":$signA,
    "bool":$signB,
    "bool":$clamp,
    // Intrinsic attribute forwarded to the ROCDL WMMA op: modC (I16 C-operand
    // modifier). Default 0; elided from the assembly when at the default.
    DefaultValuedParameter<"int32_t", "0">:$modC
  );
  let assemblyFormat = [{
    `<` custom<MNKDimensionList>($m, $n, $k) `,` `(` $elemTyA `,` $elemTyB `)` `->` $elemTyAcc
    `,` `signA` `=` $signA `,` `signB` `=` $signB `,` `clamp` `=` $clamp
    (`,` `modC` `=` $modC^)? `>`
  }];

  let builders = [
    // Back-compat: default sign/clamp/modC to false/0.
    TypeBuilderWithInferredContext<(ins "int32_t":$m, "int32_t":$n, "int32_t":$k, "Type":$elemTyA, "Type":$elemTyB, "Type":$elemTyAcc), [{
      return $_get(elemTyA.getContext(), m, n, k, elemTyA, elemTyB, elemTyAcc,
                   /*signA=*/false, /*signB=*/false, /*clamp=*/false, /*modC=*/0);
    }]>,
    TypeBuilderWithInferredContext<(ins "int32_t":$m, "int32_t":$n, "int32_t":$k, "Type":$elemTyA, "Type":$elemTyB, "Type":$elemTyAcc, "bool":$signA, "bool":$signB, "bool":$clamp), [{
      return $_get(elemTyA.getContext(), m, n, k, elemTyA, elemTyB, elemTyAcc,
                   signA, signB, clamp, /*modC=*/0);
    }]>,
    TypeBuilderWithInferredContext<(ins "int32_t":$m, "int32_t":$n, "int32_t":$k, "Type":$elemTyA, "Type":$elemTyB, "Type":$elemTyAcc, "bool":$signA, "bool":$signB, "bool":$clamp, "int32_t":$modC), [{
      return $_get(elemTyA.getContext(), m, n, k, elemTyA, elemTyB, elemTyAcc,
                   signA, signB, clamp, modC);
    }]>
  ];
  let extraClassDeclaration = FlyROCDL_ReuseAtomCallDecls;
  let genVerifyDecl = 1;
}

//===----------------------------------------------------------------------===//
// MmaOp GFX1250 — MX-scaled WMMA wave32 (E8M0 block scale, V_WMMA_SCALE)
//===----------------------------------------------------------------------===//

def FlyROCDL_MmaOpGFX1250_WMMAScale : FlyROCDL_StatefulMmaOp<"MmaOpGFX1250_WMMAScale", "gfx1250.wmma_scale", []> {
  let parameters = (ins
    "int32_t":$m,
    "int32_t":$n,
    "int32_t":$k,
    "Type":$elemTyA,
    "Type":$elemTyB,
    "Type":$elemTyAcc,
    // opselA/opselB are forwarded verbatim as the intrinsic's scaleAType /
    // scaleBType operands (the scale-format / lane selector into the scale
    // vector), NOT an output opsel; named opsel* only for consistency with the
    // plain WMMA atom. Valid range [0, 3].
    "int32_t":$opselA,
    "int32_t":$opselB,
    // Intrinsic attribute forwarded to V_WMMA_SCALE: modC (I16 C-operand
    // modifier). Always printed for clarity; the default 0 leaves it elided
    // from the emitted rocdl op.
    "int32_t":$modC,
    // MX block size (elements per shared E8M0 scale): 32 selects the block-32
    // V_WMMA_SCALE form (i32 scale operands), 16 selects the block-16
    // V_WMMA_SCALE16 form (i64 scale operands). Default 32.
    "int32_t":$blockSize
  );
  let assemblyFormat = [{
    `<` custom<MNKDimensionList>($m, $n, $k) `,` `(` $elemTyA `,` $elemTyB `)` `->` $elemTyAcc
    `,` `opselA` `=` $opselA `,` `opselB` `=` $opselB
    `,` `modC` `=` $modC
    `,` `blockSize` `=` $blockSize `>`
  }];

  let builders = [
    TypeBuilderWithInferredContext<(ins
      "int32_t":$m, "int32_t":$n, "int32_t":$k,
      "Type":$elemTyA, "Type":$elemTyB, "Type":$elemTyAcc), [{
      return $_get(elemTyA.getContext(), m, n, k, elemTyA, elemTyB, elemTyAcc,
                   /*opselA=*/0, /*opselB=*/0, /*modC=*/0, /*blockSize=*/32);
    }]>,
    TypeBuilderWithInferredContext<(ins
      "int32_t":$m, "int32_t":$n, "int32_t":$k,
      "Type":$elemTyA, "Type":$elemTyB, "Type":$elemTyAcc,
      "int32_t":$opselA, "int32_t":$opselB), [{
      return $_get(elemTyA.getContext(), m, n, k, elemTyA, elemTyB, elemTyAcc,
                   opselA, opselB, /*modC=*/0, /*blockSize=*/32);
    }]>,
    TypeBuilderWithInferredContext<(ins
      "int32_t":$m, "int32_t":$n, "int32_t":$k,
      "Type":$elemTyA, "Type":$elemTyB, "Type":$elemTyAcc,
      "int32_t":$opselA, "int32_t":$opselB,
      "int32_t":$modC), [{
      return $_get(elemTyA.getContext(), m, n, k, elemTyA, elemTyB, elemTyAcc,
                   opselA, opselB, modC, /*blockSize=*/32);
    }]>,
    TypeBuilderWithInferredContext<(ins
      "int32_t":$m, "int32_t":$n, "int32_t":$k,
      "Type":$elemTyA, "Type":$elemTyB, "Type":$elemTyAcc,
      "int32_t":$opselA, "int32_t":$opselB,
      "int32_t":$modC,
      "int32_t":$blockSize), [{
      return $_get(elemTyA.getContext(), m, n, k, elemTyA, elemTyB, elemTyAcc,
                   opselA, opselB, modC, blockSize);
    }]>
  ];
  let extraClassDeclaration = !strconcat([{
    static std::optional<unsigned> getFieldIndex(AtomStateField field);
  }], FlyROCDL_ReuseAtomCallDecls);
  let genVerifyDecl = 1;
}

//===----------------------------------------------------------------------===//
// MmaOp GFX11 — WMMA wave32 (RDNA3 / RDNA3.5: gfx1100, gfx1101, gfx1102,
// gfx1103, gfx1150, gfx1151, gfx1152)
//===----------------------------------------------------------------------===//

def FlyROCDL_MmaOpGFX11_WMMA : FlyROCDL_MmaOp<"MmaOpGFX11_WMMA", "gfx11.wmma", []> {
  let parameters = (ins
    "int32_t":$m,
    "int32_t":$n,
    "int32_t":$k,
    "Type":$elemTyA,
    "Type":$elemTyB,
    "Type":$elemTyAcc,
    // Integer-WMMA controls, forwarded to the ROCDL iu8/iu4 intrinsic. Ignored
    // (and required to be false) on fp16/bf16 paths — those intrinsics have no
    // such operands. Always-printed in the assembly format for clarity.
    "bool":$signA,
    "bool":$signB,
    "bool":$clamp
  );
  let assemblyFormat = "`<` custom<MNKDimensionList>($m, $n, $k) `,` `(` $elemTyA `,` $elemTyB `)` `->` $elemTyAcc `,` `signA` `=` $signA `,` `signB` `=` $signB `,` `clamp` `=` $clamp `>`";

  let builders = [
    // Legacy 6-arg builder: defaults signA/signB/clamp=false. Backward-compat
    // for fp16/bf16 callers; integer callers should use the 9-arg form below.
    TypeBuilderWithInferredContext<(ins "int32_t":$m, "int32_t":$n, "int32_t":$k, "Type":$elemTyA, "Type":$elemTyB, "Type":$elemTyAcc), [{
      return $_get(elemTyA.getContext(), m, n, k, elemTyA, elemTyB, elemTyAcc, false, false, false);
    }]>,
    // Explicit 9-arg builder for integer-WMMA callers.
    TypeBuilderWithInferredContext<(ins "int32_t":$m, "int32_t":$n, "int32_t":$k, "Type":$elemTyA, "Type":$elemTyB, "Type":$elemTyAcc, "bool":$signA, "bool":$signB, "bool":$clamp), [{
      return $_get(elemTyA.getContext(), m, n, k, elemTyA, elemTyB, elemTyAcc, signA, signB, clamp);
    }]>
  ];
  let genVerifyDecl = 1;
}

//===----------------------------------------------------------------------===//
// MmaOp GFX120X — WMMA wave32 (RDNA4: gfx1200, gfx1201)
//===----------------------------------------------------------------------===//
//
// RDNA4 shares the v8-operand WMMA register ABI with gfx1250 (each lane holds
// K/2 A/B elements, accumulator rows blocked 8-per-lane-half) but its supported
// floating-point forms use 16x16x16 and the 3-operand ROCDL intrinsic form.
// gfx1250 uses different floating-point shapes and the mods/reuse operand form,
// so it keeps its own `gfx1250.wmma` atom. Hence `gfx120x` rather than `gfx12`
// in the name — this atom covers gfx1200 / gfx1201 only.

def FlyROCDL_MmaOpGFX120X_WMMA : FlyROCDL_MmaOp<"MmaOpGFX120X_WMMA", "gfx120x.wmma", []> {
  let parameters = (ins
    "int32_t":$m,
    "int32_t":$n,
    "int32_t":$k,
    "Type":$elemTyA,
    "Type":$elemTyB,
    "Type":$elemTyAcc,
    // Integer-WMMA controls, forwarded to the ROCDL iu8/iu4 intrinsic. Ignored
    // (and required to be false) on the floating-point paths. Always printed.
    "bool":$signA,
    "bool":$signB,
    "bool":$clamp
  );
  let assemblyFormat = "`<` custom<MNKDimensionList>($m, $n, $k) `,` `(` $elemTyA `,` $elemTyB `)` `->` $elemTyAcc `,` `signA` `=` $signA `,` `signB` `=` $signB `,` `clamp` `=` $clamp `>`";

  let builders = [
    TypeBuilderWithInferredContext<(ins "int32_t":$m, "int32_t":$n, "int32_t":$k, "Type":$elemTyA, "Type":$elemTyB, "Type":$elemTyAcc), [{
      return $_get(elemTyA.getContext(), m, n, k, elemTyA, elemTyB, elemTyAcc, false, false, false);
    }]>,
    TypeBuilderWithInferredContext<(ins "int32_t":$m, "int32_t":$n, "int32_t":$k, "Type":$elemTyA, "Type":$elemTyB, "Type":$elemTyAcc, "bool":$signA, "bool":$signB, "bool":$clamp), [{
      return $_get(elemTyA.getContext(), m, n, k, elemTyA, elemTyB, elemTyAcc, signA, signB, clamp);
    }]>
  ];
  let genVerifyDecl = 1;
}

#endif // FLYROCDL_MMAATOM
