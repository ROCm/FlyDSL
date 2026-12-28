// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025 FlyDSL Project Contributors

#include "flydsl-c/FlyROCDLDialect.h"

#include "flydsl/Conversion/Passes.h"
#include "flydsl/Dialect/FlyROCDL/IR/Dialect.h"
#include "flydsl/Dialect/FlyROCDL/Transforms/Passes.h"
#include "mlir/CAPI/IR.h"
#include "mlir/CAPI/Registration.h"
#include "mlir/CAPI/Support.h"
#include "mlir/Target/LLVM/ROCDL/Utils.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"
#if __has_include("llvm/Target/AMDGPUFlyMachineOp.h")
#include "llvm/Target/AMDGPUFlyMachineOp.h"
#endif

#include <cstdio>

MLIR_DEFINE_CAPI_DIALECT_REGISTRATION(FlyROCDL, fly_rocdl, mlir::fly_rocdl::FlyROCDLDialect)

void mlirRegisterConvertROCDLMathOpsPass(void) { mlir::registerConvertROCDLMathOpsPass(); }
void mlirRegisterFlyToROCDLConversionPass(void) { mlir::registerFlyToROCDLConversionPass(); }
void mlirRegisterKtraceToROCDLConversionPass(void) { mlir::registerKtraceToROCDLConversionPass(); }
void mlirRegisterFlyEmitGPUBinaryPass(void) { mlir::registerFlyEmitGPUBinaryPass(); }

bool flydsl_has_inprocess_lld(void) {
#ifdef FLYDSL_HAS_LLD_LIBRARY
  return true;
#else
  return false;
#endif
}

bool flydsl_link_hsaco(const char *objectPath, const char *hsacoPath, char *error,
                       size_t errorSize) {
#ifdef FLYDSL_HAS_LLD_LIBRARY
  std::optional<std::string> diag = mlir::fly::linkHsacoInProcess(objectPath, hsacoPath);
  if (!diag)
    return true;
#else
  std::optional<std::string> diag = "FlyDSL was built without in-process LLD";
#endif
  if (error && errorSize)
    snprintf(error, errorSize, "%s", diag->c_str());
  return false;
}

bool flydsl_assemble_gcn(const char *asmPath, const char *objectPath, const char *triple,
                         const char *chip, char *error, size_t errorSize) {
  mlir::ROCDL::SerializeGPUModuleBase::init();

  auto asmBuf = llvm::MemoryBuffer::getFile(asmPath, /*IsText=*/true);
  if (!asmBuf) {
    if (error && errorSize)
      snprintf(error, errorSize, "failed to read %s", asmPath);
    return false;
  }

  // assembleIsa reports target-lookup failures through InFlightDiagnostic;
  // capture them into diagMsg via a throwaway MLIRContext.
  std::string diagMsg;
  mlir::MLIRContext ctx;
  ctx.getDiagEngine().registerHandler([&](mlir::Diagnostic &diag) {
    llvm::raw_string_ostream os(diagMsg);
    diag.print(os);
    return mlir::success();
  });
  auto emitError = [&]() -> mlir::InFlightDiagnostic {
    return mlir::emitError(mlir::UnknownLoc::get(&ctx));
  };

  mlir::FailureOr<llvm::SmallVector<char, 0>> objectCode =
      mlir::ROCDL::assembleIsa((*asmBuf)->getBuffer(), triple, chip,
                               /*features=*/"", emitError);
  if (mlir::failed(objectCode)) {
    if (error && errorSize) {
      if (diagMsg.empty())
        snprintf(error, errorSize, "assembly failed for %s (triple=%s chip=%s)", asmPath, triple,
                 chip);
      else
        snprintf(error, errorSize, "%s", diagMsg.c_str());
    }
    return false;
  }

  std::error_code ec;
  llvm::raw_fd_ostream out(objectPath, ec, llvm::sys::fs::OF_None);
  if (ec) {
    if (error && errorSize)
      snprintf(error, errorSize, "failed to write %s: %s", objectPath, ec.message().c_str());
    return false;
  }
  out.write(objectCode->data(), objectCode->size());
  out.close();
  if (out.has_error()) {
    out.clear_error();
    if (error && errorSize)
      snprintf(error, errorSize, "write error on %s", objectPath);
    return false;
  }
  return true;
}

void flydsl_register_rocdl_dialects(MlirDialectRegistry registry) {
  unwrap(registry)->insert<mlir::fly_rocdl::FlyROCDLDialect>();
  mlir::fly_rocdl::registerTargetInfoExternalModels(*unwrap(registry));
}

void flydsl_register_rocdl_passes(void) {
  mlirRegisterConvertROCDLMathOpsPass();
  mlirRegisterFlyToROCDLConversionPass();
  mlirRegisterFlyEmitGPUBinaryPass();
  mlir::fly_rocdl::registerFlyROCDLPasses();
  mlirRegisterKtraceToROCDLConversionPass();
}

MlirStringRef mlirFlyROCDLGetROCMPath(void) { return wrap(mlir::ROCDL::getROCMPath()); }

MlirStringRef flydsl_lookup_mir(MlirStringRef name, MlirStringRef *dst, bool *secondMask,
                                bool *sideEffects) {
#if __has_include("llvm/Target/AMDGPUFlyMachineOp.h")
  mlir::ROCDL::SerializeGPUModuleBase::init();
  auto info = llvm::AMDGPU::lookupFlyMachineOp(unwrap(name));
  *dst = wrap(info.DstVT);
  *secondMask = info.SecondMask;
  *sideEffects = info.SideEffects;
  return wrap(info.Opcode);
#else
  return {};
#endif
}
