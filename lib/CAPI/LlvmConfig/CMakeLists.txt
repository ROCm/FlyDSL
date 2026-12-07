# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

# CodeGenOptions is a private LLVM header (llvm/lib/CodeGen/CodeGenOptions.h)
# with a generated .inc (build-dir/lib/CodeGen/CodeGenOptions.inc).  Neither is
# installed, so callers must pass the LLVM source and build trees explicitly:
#   -DFLYDSL_LLVM_SRC_DIR=<llvm-project>/llvm
#   -DFLYDSL_LLVM_BUILD_DIR=<llvm-project>/build-flydsl
# build.sh auto-detects both from MLIR_PATH when available.
set(FLYDSL_LLVM_SRC_DIR "" CACHE PATH "LLVM source tree (contains lib/CodeGen/CodeGenOptions.h)")
set(FLYDSL_LLVM_BUILD_DIR "" CACHE PATH "LLVM build tree (contains lib/CodeGen/CodeGenOptions.inc)")

set(_CODEGEN_SRC_DIR "")
set(_CODEGEN_BUILD_DIR "")
if(FLYDSL_LLVM_SRC_DIR AND EXISTS "${FLYDSL_LLVM_SRC_DIR}/lib/CodeGen/CodeGenOptions.h")
  get_filename_component(_CODEGEN_SRC_DIR "${FLYDSL_LLVM_SRC_DIR}/lib/CodeGen" ABSOLUTE)
endif()
if(FLYDSL_LLVM_BUILD_DIR AND EXISTS "${FLYDSL_LLVM_BUILD_DIR}/lib/CodeGen/CodeGenOptions.inc")
  get_filename_component(_CODEGEN_BUILD_DIR "${FLYDSL_LLVM_BUILD_DIR}/lib/CodeGen" ABSOLUTE)
endif()

add_mlir_public_c_api_library(MLIRCPILLVMOption
  llvm.cc
  LINK_LIBS PUBLIC
  LLVMSupport
  LLVMOption
  LLVMCodeGen
)
if(_CODEGEN_SRC_DIR AND _CODEGEN_BUILD_DIR)
  message(STATUS "CodeGenOptions: ${_CODEGEN_SRC_DIR} / ${_CODEGEN_BUILD_DIR}")
  target_include_directories(obj.MLIRCPILLVMOption PRIVATE
    "${_CODEGEN_SRC_DIR}" "${_CODEGEN_BUILD_DIR}")
  target_compile_definitions(obj.MLIRCPILLVMOption PRIVATE FLYDSL_HAS_CODEGEN_OPTIONS)
else()
  message(STATUS "CodeGenOptions private header not found; "
                 "codegen-option snapshot/restore disabled")
endif()
