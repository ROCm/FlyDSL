// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025 FlyDSL Project Contributors
//
// LLVM cl::opt runtime control.
// Linked into libFlyPythonCAPI.so to share the cl::opt registry with MLIR.
// Uses addOccurrence() so getNumOccurrences()-guarded options work correctly.

#include "LlvmConfig/llvm.h"

#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"

#include <climits>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>

using namespace llvm;

namespace {

/// Find a registered cl::Option by name.  Returns nullptr if not found.
cl::Option *findOption(const std::string &name) {
  auto options = cl::getRegisteredOptions();
  auto it = options.find(name);
  return it == options.end() ? nullptr : it->second;
}

const void *vtableOf(const cl::Option &opt) {
  const void *vtable;
  std::memcpy(&vtable, static_cast<const void *>(&opt), sizeof(vtable));
  return vtable;
}

/// Return \p opt as an \p OptT if that is exactly its dynamic type, else nullptr.
///
/// LLVM is built without RTTI, and nothing in cl::Option's interface names the value type: an enum,
/// an unsigned and a string option all report cl::ValueRequired. The vtable does identify it, since
/// every cl::opt<DataType, ExternalStorage, ParserClass> overrides cl::Option's pure virtuals. Its
/// address is the first word of the object because cl::Option is polymorphic and the first,
/// non-virtual base of cl::opt (Itanium and MSVC ABIs). LLVM is linked statically into this
/// library, so a type has one vtable here; a second copy would make an option be refused, not
/// misread.
template <typename OptT> OptT *dynCastOption(cl::Option *opt) {
  // An option without a name is not entered in the registry.
  static OptT probe(cl::ReallyHidden);
  return vtableOf(*opt) == vtableOf(probe) ? static_cast<OptT *>(opt) : nullptr;
}

/// Read \p opt if it is a cl::opt<T>, which holds its value itself or in a cl::location.
template <typename T> std::optional<T> readOption(cl::Option *opt) {
  if (auto *typed = dynCastOption<cl::opt<T>>(opt))
    return typed->getValue();
  if (auto *typed = dynCastOption<cl::opt<T, /*ExternalStorage=*/true>>(opt))
    return typed->getValue();
  return std::nullopt;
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
  std::optional<bool> prev = readOption<bool>(opt);
  if (!prev)
    return 2;
  if (oldValue)
    *oldValue = *prev;
  opt->addOccurrence(1, name, value ? "true" : "false");
  return 0;
}

__attribute__((visibility("default"))) int flydslSetLLVMOptionInt(const char *name, int value,
                                                                  int *oldValue) {
  cl::Option *opt = findOption(name);
  if (!opt)
    return 1;
  std::optional<int> prev = readOption<int>(opt);
  if (!prev) {
    // An unsigned option qualifies while both its values, old and new, fit in an int.
    std::optional<unsigned> prevUnsigned = readOption<unsigned>(opt);
    if (!prevUnsigned || *prevUnsigned > static_cast<unsigned>(INT_MAX) || value < 0)
      return 2;
    prev = static_cast<int>(*prevUnsigned);
  }
  if (oldValue)
    *oldValue = *prev;
  opt->addOccurrence(1, name, std::to_string(value));
  return 0;
}

__attribute__((visibility("default"))) int
flydslSetLLVMOptionStr(const char *name, const char *value, char **oldValue) {
  cl::Option *opt = findOption(name);
  if (!opt)
    return 1;
  std::optional<std::string> prev = readOption<std::string>(opt);
  if (!prev)
    return 2;
  if (oldValue) {
    char *copy = static_cast<char *>(std::malloc(prev->size() + 1));
    if (!copy) {
      *oldValue = nullptr;
      return 3;
    }
    std::memcpy(copy, prev->c_str(), prev->size() + 1);
    *oldValue = copy;
  }
  opt->addOccurrence(1, name, value);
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
