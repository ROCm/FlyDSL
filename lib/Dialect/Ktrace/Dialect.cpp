// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025 FlyDSL Project Contributors

#include "mlir/IR/DialectImplementation.h"

#include "flydsl/Dialect/Ktrace/IR/Dialect.h"

using namespace mlir;
using namespace mlir::ktrace;

#include "flydsl/Dialect/Ktrace/IR/Dialect.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "flydsl/Dialect/Ktrace/IR/TypeDefs.cpp.inc"

#define GET_OP_CLASSES
#include "flydsl/Dialect/Ktrace/IR/Ops.cpp.inc"

void KtraceDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "flydsl/Dialect/Ktrace/IR/TypeDefs.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "flydsl/Dialect/Ktrace/IR/Ops.cpp.inc"
      >();
}
