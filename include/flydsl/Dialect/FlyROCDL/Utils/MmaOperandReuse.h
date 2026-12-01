// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors

#ifndef FLYDSL_DIALECT_FLYROCDL_UTILS_MMAOPERANDREUSE_H
#define FLYDSL_DIALECT_FLYROCDL_UTILS_MMAOPERANDREUSE_H

#include "flydsl/Dialect/FlyROCDL/IR/Dialect.h"

namespace mlir::fly_rocdl {

/// Whether the instruction this MMA atom lowers to encodes operand-reuse hints.
/// `mmaAtomTy` is a `fly::MmaAtomType`.
bool mmaOpTakesOperandReuse(Type mmaAtomTy);

/// Emit one MMA atom call that carries operand-reuse hints, in memory form and
/// in SSA form. Kept off `MmaOpTypeInterface` because only some atoms have an
/// instruction that encodes the hints: every other atom would carry parameters
/// it can never use, and is reported here instead.
LogicalResult emitMmaAtomCallWithReuse(OpBuilder &builder, Location loc, Type mmaAtomTy,
                                       Type dMemTy, TypeRange aMemTys, TypeRange bMemTys,
                                       Type cMemTy, Value atomVal, Value d, ValueRange a,
                                       ValueRange b, Value c, bool reuseA, bool reuseB);
FailureOr<Value> emitMmaAtomCallSSAWithReuse(OpBuilder &builder, Location loc, Type resultTy,
                                             Type mmaAtomTy, Type dTy, TypeRange aTys,
                                             TypeRange bTys, Type cTy, Value atomVal, Value d,
                                             ValueRange a, ValueRange b, Value c, bool reuseA,
                                             bool reuseB);

} // namespace mlir::fly_rocdl

#endif // FLYDSL_DIALECT_FLYROCDL_UTILS_MMAOPERANDREUSE_H
