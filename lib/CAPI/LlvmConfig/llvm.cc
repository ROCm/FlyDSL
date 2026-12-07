// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025 FlyDSL Project Contributors
//
// LLVM cl::opt runtime control.
// Linked into libFlyPythonCAPI.so to share the cl::opt registry with MLIR.
// Uses addOccurrence() so getNumOccurrences()-guarded options work correctly.

#include "LlvmConfig/llvm.h"

#if defined(FLYDSL_HAS_CODEGEN_OPTIONS) || defined(FLYDSL_HAS_SCALAR_OPTIONS)
#include "llvm/Option/ArgList.h"
#include "llvm/Option/OptTable.h"
#include "llvm/Option/Option.h"
#endif

#ifdef FLYDSL_HAS_CODEGEN_OPTIONS
#include "CodeGenOptions.h"
#endif
#ifdef FLYDSL_HAS_SCALAR_OPTIONS
#include "ScalarOptions.h"
#endif

#include "llvm/Support/CommandLine.h"

#include <cstdlib>
#include <cstring>
#include <string>

using namespace llvm;

namespace {

/// Find a registered cl::Option by name.  Returns nullptr if not found.
cl::Option *findOption(const std::string &name) {
  auto options = cl::getRegisteredOptions();
  auto it = options.find(name);
  return it == options.end() ? nullptr : it->second;
}

/// Check whether \p opt is a bool-valued option (ValueOptional / ValueDisallowed)
/// vs. a value-required option (int / string / enum).
/// LLVM is built without RTTI, so dynamic_cast is unavailable; we use the
/// ValueExpected flag as a proxy for the underlying C++ type.
bool isBoolOption(cl::Option *opt) { return opt->getValueExpectedFlag() != cl::ValueRequired; }

#if defined(FLYDSL_HAS_CODEGEN_OPTIONS) || defined(FLYDSL_HAS_SCALAR_OPTIONS)
/// Try to set an option in a single TableGen'd Options struct.
/// Returns 0 on success, 1 if the option is unknown to this table, 2 if the
/// value is invalid.
template <typename T> int trySetLibraryOption(const char *name, const char *value) {
  std::string arg = std::string("-") + name + "=" + value;
  const char *args[] = {arg.c_str()};
  opt::InputArgList list(args, args + 1);
  unsigned consumed = 0;
  auto a = T::optTable().ParseOneArg(list, consumed);
  if (!a || a->getOption().getKind() == opt::Option::UnknownClass)
    return 1;
  BumpPtrAllocator alloc;
  if (!T::Global.apply(*a, alloc))
    return 2;
  return 0;
}

struct LibraryOptionsSnapshot {
#ifdef FLYDSL_HAS_CODEGEN_OPTIONS
  CodeGenOptions codegen;
#endif
#ifdef FLYDSL_HAS_SCALAR_OPTIONS
  ScalarOptions scalar;
#endif
};
#endif

} // namespace

// ---------------------------------------------------------------------------
// C API
// ---------------------------------------------------------------------------

extern "C" {

__attribute__((visibility("default"))) int flydslSetLLVMOptionBool(const char *name, bool value,
                                                                   bool *oldValue) {
  cl::Option *opt = findOption(name);
  if (!opt)
    return 1;
  if (!isBoolOption(opt))
    return 2; // type mismatch: option is not bool
  auto *typed = static_cast<cl::opt<bool> *>(opt);
  if (oldValue)
    *oldValue = typed->getValue();
  opt->addOccurrence(1, name, value ? "true" : "false");
  return 0;
}

__attribute__((visibility("default"))) int flydslSetLLVMOptionInt(const char *name, int value,
                                                                  int *oldValue) {
  cl::Option *opt = findOption(name);
  if (!opt)
    return 1;
  if (isBoolOption(opt))
    return 2; // type mismatch: option is bool, not int
  auto *typed = static_cast<cl::opt<int> *>(opt);
  if (oldValue)
    *oldValue = typed->getValue();
  opt->addOccurrence(1, name, std::to_string(value));
  return 0;
}

__attribute__((visibility("default"))) int
flydslSetLLVMOptionStr(const char *name, const char *value, char **oldValue) {
  cl::Option *opt = findOption(name);
  if (!opt)
    return 1;
  if (isBoolOption(opt))
    return 2; // type mismatch: option is bool, not string
  auto *typed = static_cast<cl::opt<std::string> *>(opt);
  if (oldValue) {
    std::string prev = typed->getValue();
    *oldValue = static_cast<char *>(std::malloc(prev.size() + 1));
    std::memcpy(*oldValue, prev.c_str(), prev.size() + 1);
  }
  opt->addOccurrence(1, name, value);
  return 0;
}

__attribute__((visibility("default"))) void flydslFreeLLVMOptionStr(char *str) { std::free(str); }

// ---------------------------------------------------------------------------
// Library options (TableGen'd structs: CodeGenOptions, ScalarOptions, …)
// ---------------------------------------------------------------------------

#if defined(FLYDSL_HAS_CODEGEN_OPTIONS) || defined(FLYDSL_HAS_SCALAR_OPTIONS)

__attribute__((visibility("default"))) int flydslSetCodeGenOption(const char *name,
                                                                  const char *value) {
  int rc;
#ifdef FLYDSL_HAS_CODEGEN_OPTIONS
  rc = trySetLibraryOption<CodeGenOptions>(name, value);
  if (rc != 1)
    return rc;
#endif
#ifdef FLYDSL_HAS_SCALAR_OPTIONS
  rc = trySetLibraryOption<ScalarOptions>(name, value);
  if (rc != 1)
    return rc;
#endif
  return 1;
}

__attribute__((visibility("default"))) void *flydslSaveCodeGenOptions() {
  auto *snap = new LibraryOptionsSnapshot();
#ifdef FLYDSL_HAS_CODEGEN_OPTIONS
  snap->codegen = CodeGenOptions::Global;
#endif
#ifdef FLYDSL_HAS_SCALAR_OPTIONS
  snap->scalar = ScalarOptions::Global;
#endif
  return snap;
}

__attribute__((visibility("default"))) void flydslRestoreCodeGenOptions(void *snapshot) {
  auto *snap = static_cast<LibraryOptionsSnapshot *>(snapshot);
#ifdef FLYDSL_HAS_CODEGEN_OPTIONS
  CodeGenOptions::Global = snap->codegen;
#endif
#ifdef FLYDSL_HAS_SCALAR_OPTIONS
  ScalarOptions::Global = snap->scalar;
#endif
  delete snap;
}

#else

__attribute__((visibility("default"))) int flydslSetCodeGenOption(const char *, const char *) {
  return 1; // not available
}
__attribute__((visibility("default"))) void *flydslSaveCodeGenOptions() { return nullptr; }
__attribute__((visibility("default"))) void flydslRestoreCodeGenOptions(void *) {}

#endif

} // extern "C"
