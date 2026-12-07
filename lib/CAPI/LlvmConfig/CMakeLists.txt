# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

# LLVM library-options structs (CodeGenOptions, ScalarOptions, …) live in
# private headers with generated .inc files.  Neither is installed, so callers
# pass the LLVM source and build trees explicitly:
#   -DFLYDSL_LLVM_SRC_DIR=<llvm-project>/llvm
#   -DFLYDSL_LLVM_BUILD_DIR=<llvm-project>/build-flydsl
# build.sh auto-detects both from MLIR_PATH when available.  build_llvm.sh
# bundles copies into mlir_install/_llvm_private/ so CI cache-hit builds
# (which only have the install prefix) also find them.
set(FLYDSL_LLVM_SRC_DIR "" CACHE PATH "LLVM source tree (contains lib/CodeGen/CodeGenOptions.h)")
set(FLYDSL_LLVM_BUILD_DIR "" CACHE PATH "LLVM build tree (contains lib/CodeGen/CodeGenOptions.inc)")

set(_LIB_OPT_INCLUDE_DIRS "")
set(_LIB_OPT_DEFINITIONS "")

# CodeGenOptions (disable-machine-sink, disable-machine-licm, …)
if(FLYDSL_LLVM_SRC_DIR AND FLYDSL_LLVM_BUILD_DIR
    AND EXISTS "${FLYDSL_LLVM_SRC_DIR}/lib/CodeGen/CodeGenOptions.h"
    AND EXISTS "${FLYDSL_LLVM_BUILD_DIR}/lib/CodeGen/CodeGenOptions.inc")
  list(APPEND _LIB_OPT_INCLUDE_DIRS
    "${FLYDSL_LLVM_SRC_DIR}/lib/CodeGen" "${FLYDSL_LLVM_BUILD_DIR}/lib/CodeGen")
  list(APPEND _LIB_OPT_DEFINITIONS FLYDSL_HAS_CODEGEN_OPTIONS)
  message(STATUS "CodeGenOptions: found")
else()
  message(STATUS "CodeGenOptions: not found (disabled)")
endif()

# ScalarOptions (lsr-drop-solution, …)
if(FLYDSL_LLVM_SRC_DIR AND FLYDSL_LLVM_BUILD_DIR
    AND EXISTS "${FLYDSL_LLVM_SRC_DIR}/lib/Transforms/Scalar/ScalarOptions.h"
    AND EXISTS "${FLYDSL_LLVM_BUILD_DIR}/lib/Transforms/Scalar/ScalarOptions.inc")
  list(APPEND _LIB_OPT_INCLUDE_DIRS
    "${FLYDSL_LLVM_SRC_DIR}/lib/Transforms/Scalar"
    "${FLYDSL_LLVM_BUILD_DIR}/lib/Transforms/Scalar")
  list(APPEND _LIB_OPT_DEFINITIONS FLYDSL_HAS_SCALAR_OPTIONS)
  message(STATUS "ScalarOptions: found")
else()
  message(STATUS "ScalarOptions: not found (disabled)")
endif()

add_mlir_public_c_api_library(MLIRCPILLVMOption
  llvm.cc
  LINK_LIBS PUBLIC
  LLVMSupport
  LLVMOption
  LLVMCodeGen
)
if(_LIB_OPT_INCLUDE_DIRS)
  target_include_directories(obj.MLIRCPILLVMOption PRIVATE ${_LIB_OPT_INCLUDE_DIRS})
  target_compile_definitions(obj.MLIRCPILLVMOption PRIVATE ${_LIB_OPT_DEFINITIONS})
endif()
