// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025 FlyDSL Project Contributors

#ifndef FLYDSL_CAPI_LLVM_H
#define FLYDSL_CAPI_LLVM_H

#include "mlir-c/Support.h"

#ifdef __cplusplus
extern "C" {
#endif

/// Set an LLVM cl::opt value at runtime and return the previous value.
/// Returns 0 on success, 1 if the option was not found, 2 on type mismatch.
MLIR_CAPI_EXPORTED int flydslSetLLVMOptionBool(const char *name, bool value, bool *oldValue);
MLIR_CAPI_EXPORTED int flydslSetLLVMOptionInt(const char *name, int value, int *oldValue);
MLIR_CAPI_EXPORTED int flydslSetLLVMOptionStr(const char *name, const char *value, char **oldValue);
MLIR_CAPI_EXPORTED void flydslFreeLLVMOptionStr(char *str);

/// Set an LLVM CodeGenOption by name via the generated OptTable.
/// Returns 0 on success, 1 if the option is unknown, 2 if the value is invalid.
MLIR_CAPI_EXPORTED int flydslSetCodeGenOption(const char *name, const char *value);

/// Save a snapshot of CodeGenOptions::Global. The caller owns the returned
/// pointer and must pass it to flydslRestoreCodeGenOptions to free it.
MLIR_CAPI_EXPORTED void *flydslSaveCodeGenOptions(void);

/// Restore CodeGenOptions::Global from a snapshot and free it.
MLIR_CAPI_EXPORTED void flydslRestoreCodeGenOptions(void *snapshot);

#ifdef __cplusplus
}
#endif

#endif // FLYDSL_CAPI_LLVM_H
