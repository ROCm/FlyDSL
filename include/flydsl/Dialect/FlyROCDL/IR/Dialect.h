// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025 FlyDSL Project Contributors

#ifndef FLYDSL_DIALECT_FLYROCDL_IR_DIALECT_H
#define FLYDSL_DIALECT_FLYROCDL_IR_DIALECT_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/Types.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "flydsl/Dialect/Fly/IR/FlyDialect.h"

#include "flydsl/Dialect/FlyROCDL/IR/AtomStateEnums.h.inc"
#include "flydsl/Dialect/FlyROCDL/IR/AttrEnums.h.inc"
#include "flydsl/Dialect/FlyROCDL/IR/Dialect.h.inc"

#define GET_TYPEDEF_CLASSES
#include "flydsl/Dialect/FlyROCDL/IR/Atom.h.inc"
#define GET_ATTRDEF_CLASSES
#include "flydsl/Dialect/FlyROCDL/IR/AttrDefs.h.inc"
#define GET_OP_CLASSES
#include "flydsl/Dialect/FlyROCDL/IR/Ops.h.inc"

namespace mlir::fly_rocdl {

/// Attach fly::GPUTargetInfoAttrInterface to #rocdl.target.
void registerTargetInfoExternalModels(DialectRegistry &registry);

/// Whether the LLVM AMDGPU subtarget of `target` (chip plus features) has `feature`, e.g.
/// "wmma-f4-insts". std::nullopt when LLVM does not know the chip.
std::optional<bool> targetHasFeature(ROCDL::ROCDLTargetAttr target, StringRef feature);

} // namespace mlir::fly_rocdl

#endif // FLYDSL_DIALECT_FLYROCDL_IR_DIALECT_H
