#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BASE_DIR="$(cd "${REPO_ROOT}/.." && pwd)"

# ---------------------------------------------------------------------------
# Build directory (default: build-fly/, overridable via FLY_BUILD_DIR)
# ---------------------------------------------------------------------------
BUILD_DIR="${FLY_BUILD_DIR:-${REPO_ROOT}/build-fly}"
if [[ "${BUILD_DIR}" != /* ]]; then
  BUILD_DIR="${REPO_ROOT}/${BUILD_DIR}"
fi

# ---------------------------------------------------------------------------
# Parallelism: default $(nproc), overridable via -jN argument
# ---------------------------------------------------------------------------
PARALLEL_JOBS=$(nproc)
for arg in "$@"; do
  if [[ "$arg" =~ ^-j([0-9]+)$ ]]; then
    PARALLEL_JOBS="${BASH_REMATCH[1]}"
  fi
done

# ---------------------------------------------------------------------------
# Discover MLIR_PATH
# ---------------------------------------------------------------------------
if [ -z "${MLIR_PATH:-}" ]; then
  candidates=(
    "${BASE_DIR}/llvm-project-flydsl/build-flydsl/mlir_install"
    "${BASE_DIR}/llvm-project/build-flydsl/mlir_install"
    "${BASE_DIR}/llvm-project/mlir_install"
  )
  for p in "${candidates[@]}"; do
    if [ -d "${p}/lib/cmake/mlir" ]; then
      echo "Auto-detected MLIR_PATH: ${p}"
      export MLIR_PATH="${p}"
      break
    fi
  done
fi

if [ -z "${MLIR_PATH:-}" ]; then
  echo "Error: MLIR_PATH not set and could not be auto-detected." >&2
  echo "Build LLVM/MLIR first:  bash scripts/build_llvm.sh" >&2
  echo "Or set:  export MLIR_PATH=/path/to/mlir_install" >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# CMake generator: prefer Ninja, fall back to Unix Makefiles.
# If a CMakeCache.txt already exists, reuse its generator to avoid mismatch.
# ---------------------------------------------------------------------------
_CMAKE_CACHE="${BUILD_DIR}/CMakeCache.txt"
if [ -f "${_CMAKE_CACHE}" ]; then
  CACHED_GENERATOR=$(awk '/^CMAKE_GENERATOR:INTERNAL=/{sub(/^CMAKE_GENERATOR:INTERNAL=/, ""); print; exit}' "${_CMAKE_CACHE}" || true)
  if [ -n "${CACHED_GENERATOR}" ]; then
    GENERATOR="${CACHED_GENERATOR}"
  fi
else
  GENERATOR="Unix Makefiles"
  if command -v ninja &> /dev/null; then
    GENERATOR="Ninja"
  fi
fi

echo "=============================================="
echo "FlyDSL Build"
echo "  REPO_ROOT:  ${REPO_ROOT}"
echo "  BUILD_DIR:  ${BUILD_DIR}"
echo "  MLIR_PATH:  ${MLIR_PATH}"
echo "  PARALLEL:   -j${PARALLEL_JOBS}"
echo "  GENERATOR:  ${GENERATOR}"
echo "  HIP_PLATFORM: ${HIP_PLATFORM:-amd (default)}"
echo "=============================================="

# ---------------------------------------------------------------------------
# Initialize git submodules if needed
# ---------------------------------------------------------------------------
if [ ! -f "${REPO_ROOT}/thirdparty/dlpack/include/dlpack/dlpack.h" ]; then
  echo "Initializing git submodules..."
  git -C "${REPO_ROOT}" submodule update --init --recursive
fi

# ---------------------------------------------------------------------------
# Remove editable-install symlink that would cause CopyFlyPythonSources to
# overwrite the freshly built _mlir_libs with files from a different build.
# ---------------------------------------------------------------------------
_EDITABLE_MLIR_LINK="${REPO_ROOT}/python/flydsl/_mlir"
if [ -L "${_EDITABLE_MLIR_LINK}" ]; then
  echo "Removing editable-install symlink: ${_EDITABLE_MLIR_LINK}"
  rm -f "${_EDITABLE_MLIR_LINK}"
fi

# ---------------------------------------------------------------------------
# CMake configure
# ---------------------------------------------------------------------------
# Pin the MLIR Python bindings to one interpreter and locate nanobind from it.
# MLIR detects Python twice (Python3_ for the project, Python_ for nanobind), so
# pinning only Python3_EXECUTABLE lets the bindings build against a different
# interpreter and land under the wrong ABI tag.
source "${SCRIPT_DIR}/python_interpreter.sh"

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

# HIP_PLATFORM: required by /opt/rocm/lib/cmake/hip/hip-config.cmake.
# The shipped hip-config.cmake has `if("OFF") ... set(hip_HIPCONFIG_EXECUTABLE) ...`
# so it cannot auto-detect the platform and relies on HIP_PLATFORM being
# provided as a CMake cache variable or environment variable.
HIP_PLATFORM="${HIP_PLATFORM:-amd}"

# ---------------------------------------------------------------------------
# Discover LLVM source / build trees for private CodeGenOptions header.
# Only needed at compile time; the wheel ships the resulting .so.
# ---------------------------------------------------------------------------
_llvm_codegen_args=()
_mlir_parent="$(cd "${MLIR_PATH}/.." && pwd)"
for _src_candidate in \
    "${MLIR_PATH}/_llvm_private" \
    "${_mlir_parent}/llvm" \
    "${_mlir_parent}/../llvm"; do
  if [ -f "${_src_candidate}/lib/CodeGen/CodeGenOptions.h" ]; then
    _llvm_codegen_args+=("-DFLYDSL_LLVM_SRC_DIR=$(cd "${_src_candidate}" && pwd)")
    break
  fi
done
for _build_candidate in \
    "${MLIR_PATH}/_llvm_private" \
    "${_mlir_parent}/build-flydsl" \
    "${_mlir_parent}"; do
  if [ -f "${_build_candidate}/lib/CodeGen/CodeGenOptions.inc" ]; then
    _llvm_codegen_args+=("-DFLYDSL_LLVM_BUILD_DIR=$(cd "${_build_candidate}" && pwd)")
    break
  fi
done

cmake_args=(
  -G "${GENERATOR}"
  "${REPO_ROOT}"
  -DMLIR_DIR="${MLIR_PATH}/lib/cmake/mlir"
  "${FLY_PYTHON_CMAKE_ARGS[@]}"
  -DHIP_PLATFORM="${HIP_PLATFORM}"
  "${_llvm_codegen_args[@]}"
)

echo "Configuring CMake..."
cmake "${cmake_args[@]}"

# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
echo "Building with -j${PARALLEL_JOBS}..."
cmake --build . -j"${PARALLEL_JOBS}"

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------
PYTHON_PKG_DIR="${BUILD_DIR}/python_packages"

echo ""
echo "=============================================="
echo "Build complete!"
echo ""
echo "Usage (no install):"
echo "  export PYTHONPATH=${PYTHON_PKG_DIR}:\${PYTHONPATH}"
echo ""
echo "Or install as editable package:"
echo "  cd ${REPO_ROOT} && pip install -e ."
echo "=============================================="
