// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025 FlyDSL Project Contributors
//
// LLVM cl::opt runtime control.
// Linked into libFlyPythonCAPI.so to share the cl::opt registry with MLIR.
// Uses addOccurrence() so getNumOccurrences()-guarded options work correctly.

#include "LlvmConfig/llvm.h"

#include "llvm/Support/CommandLine.h"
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

// Set an option from its command-line spelling, without reading its old value.
// The typed setters above static_cast the option to cl::opt<bool|int|string> to
// read the old value; for any other option type (parser options such as
// pre-RA-sched, enum, unsigned or external-storage options) that read is
// undefined behaviour. addOccurrence parses \p value with the option's own
// parser, so this is safe for every cl::opt; an option that is not a cl::opt
// goes through cl::ParseCommandLineOptions like a library option.
__attribute__((visibility("default"))) int flydslSetLLVMOptionRaw(const char *name,
                                                                 const char *value) {
  cl::Option *opt = findOption(name);
  if (!opt)
    return flydslSetLLVMLibraryOption(name, value);
  // addOccurrence reports a parse error on stderr and returns true; it never
  // exits.
  if (opt->addOccurrence(1, name, value))
    return 2;
  return 0;
}

__attribute__((visibility("default"))) void flydslFreeLLVMOptionStr(char *str) { std::free(str); }

// LLVM moves options out of cl::opt into TableGen'd library option structs
// (e.g. TargetPassConfig's disable-machine-licm / disable-machine-sink now live
// in llvm::CodeGenOptions). They are not in cl::getRegisteredOptions(); only
// cl::ParseCommandLineOptions reaches them, and their values cannot be read back.
__attribute__((visibility("default"))) int flydslSetLLVMLibraryOption(const char *name,
                                                                      const char *value) {
  if (findOption(name))
    return 3; // a cl::opt: use the typed setters, which also return the old value
  std::string arg = std::string("-") + name + "=" + value;
  const char *argv[] = {"flydsl", arg.c_str()};
  std::string errors;
  raw_string_ostream errs(errors);
  // A non-null error stream makes a parse error return false instead of exit().
  if (cl::ParseCommandLineOptions(2, argv, "", &errs))
    return 0;
  errs.flush();
  return StringRef(errors).contains("Unknown command line argument") ? 1 : 2;
}

__attribute__((visibility("default"))) void flydslResetLLVMOptions() {
  cl::ResetAllOptionOccurrences();
}

} // extern "C"
