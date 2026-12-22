// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinTypes.h"

#include "flydsl/Dialect/Fly/IR/FlyDialect.h"
#include "flydsl/Dialect/FlyROCDL/IR/Dialect.h"
#include "flydsl/Dialect/FlyROCDL/Utils/BufferFatPtr.h"

using namespace mlir;
using namespace mlir::fly;
using namespace mlir::fly_rocdl;

static LogicalResult verifyBufferPointer(Type type, std::optional<Location> location,
                                         StringRef opName) {
  auto ptrTy = dyn_cast<PointerType>(type);
  if (!ptrTy)
    return emitOptionalError(location, opName, ": expected a fly.ptr, got ", type);
  if (!isTargetAddressSpace<BufferDescAddressAttr>(ptrTy.getAddressSpace()))
    return emitOptionalError(location, opName,
                             ": expected a buffer_desc address space pointer, got ",
                             ptrTy.getAddressSpace());
  return success();
}

LogicalResult GetBufferRsrcOp::inferReturnTypes(MLIRContext *context,
                                                std::optional<Location> location,
                                                ValueRange operands, DictionaryAttr attributes,
                                                PropertyRef properties, RegionRange regions,
                                                SmallVectorImpl<Type> &inferredReturnTypes) {
  if (failed(verifyBufferPointer(operands[0].getType(), location, getOperationName())))
    return failure();
  inferredReturnTypes.assign({BufferFatPtr::getRsrcPtrType(context)});
  return success();
}

LogicalResult GetBufferByteOffsetOp::verify() {
  return verifyBufferPointer(getPtr().getType(), getLoc(), getOperationName());
}
