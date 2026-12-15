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

/// Set any LLVM option from its command-line spelling (as `-<name>=<value>`),
/// without reading its old value. Works for every cl::opt type, including
/// parser, enum, unsigned and external-storage options that the typed setters
/// above cannot read back, and for library options. Its previous value cannot
/// be read back. Returns 0 on success, 1 if no such option exists, 2 if the
/// value is invalid.
MLIR_CAPI_EXPORTED int flydslSetLLVMOptionRaw(const char *name, const char *value);

/// Set an LLVM library option (one declared in TableGen, such as the
/// CodeGenOptions that replaced TargetPassConfig's cl::opts) by parsing
/// "-<name>=<value>" with cl::ParseCommandLineOptions. Its previous value
/// cannot be read back. Returns 0 on success, 1 if no such option exists,
/// 2 if the value is invalid, 3 if \p name is a cl::opt (use the setters above).
MLIR_CAPI_EXPORTED int flydslSetLLVMLibraryOption(const char *name, const char *value);

/// Reset every cl::opt and library option to its default
/// (cl::ResetAllOptionOccurrences).
MLIR_CAPI_EXPORTED void flydslResetLLVMOptions(void);

#ifdef __cplusplus
}
#endif

#endif // FLYDSL_CAPI_LLVM_H
