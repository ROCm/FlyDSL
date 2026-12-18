// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025 FlyDSL Project Contributors
//
// LLVM cl::opt runtime control.
// Linked into libFlyPythonCAPI.so to share the cl::opt registry with MLIR.
// Uses addOccurrence() so getNumOccurrences()-guarded options work correctly.

#include "LlvmConfig/llvm.h"

#include "llvm/Support/CommandLine.h"
#include "llvm/Support/LibraryOptionsContext.h"
#include "llvm/Support/raw_ostream.h"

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

/// Reject cl::list / cl::bits options (multi-value).  Casting them to
/// cl::opt<T>* and calling getValue() is undefined behavior.
bool isMultiValueOption(cl::Option *opt) {
  auto nf = opt->getNumOccurrencesFlag();
  return nf == cl::ZeroOrMore || nf == cl::OneOrMore;
}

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
  if (isBoolOption(opt) || isMultiValueOption(opt))
    return 2; // type mismatch: option is not a single-value int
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
  if (isBoolOption(opt) || isMultiValueOption(opt))
    return 2; // type mismatch: option is not a single-value string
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

// LLVM moves options out of cl::opt into TableGen'd library option structs
// (e.g. VectorizeOptions' slp-threshold now lives in a per-LLVMContext struct).
// They are not in cl::getRegisteredOptions().
//
// Route through the CAPI library-options context so that ModuleToObject::run()
// (which copies from getCAPILibraryOptions()) picks them up.  Also replay into
// the global defaults for code that reads T::Global directly.
__attribute__((visibility("default"))) int flydslSetLLVMLibraryOption(const char *name,
                                                                      const char *value) {
  if (findOption(name))
    return 3; // a cl::opt: use the typed setters, which also return the old value
  std::string arg = std::string("-") + name + "=" + value;
  const char *argv[] = {"flydsl", arg.c_str()};
  std::string errors;
  raw_string_ostream errs(errors);
  // Parse into the CAPI context (inherited by new LLVMContexts).
  if (!cl::parseCommandLineOptions(cl::getCAPILibraryOptions(),
                                   ArrayRef<const char *>(argv, 2), "", &errs)) {
    errs.flush();
    return StringRef(errors).contains("Unknown command line argument") ? 1 : 2;
  }
  // Also set the process-wide global defaults (for code without a context).
  cl::ParseCommandLineOptions(2, argv, "", &errs);
  return 0;
}

__attribute__((visibility("default"))) void flydslResetLLVMOptions() {
  cl::ResetAllOptionOccurrences();
  // Also clear per-context library options set via flydslSetLLVMLibraryOption,
  // so the next compilation's LLVMContext starts fresh.
  cl::LibraryOptionsContext empty;
  cl::getCAPILibraryOptions().assign(empty);
}

} // extern "C"
