//===- FlyRocmRuntimeWrappers.cpp - ROCm runtime with module caching ------===//
//
// Derived from LLVM Project: mlir/lib/ExecutionEngine/RocmRuntimeWrappers.cpp
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Thin ROCm runtime wrappers for MLIR ExecutionEngine JIT.
//
//===----------------------------------------------------------------------===//

#include <cassert>
#include <cstdio>
#ifndef _WIN32
#include <dlfcn.h>
#endif
#include <vector>

#include "FlyRocmRuntimeError.h"
#include "hip/hip_runtime.h"
#include "mlir/ExecutionEngine/CRunnerUtils.h"

thread_local static int32_t defaultDevice = 0;

// Opt-in through FLYDSL_RUNTIME_LINE_BUFFERED_STDOUT. The HIP runtime writes device printf
// (gpu.printf) output to the C stdout stream. That stream is fully buffered when stdout is a pipe
// or a file (Jupyter, redirected logs), so the output stays in the buffer until the process exits.
// With line buffering each line is written out as soon as the runtime prints it.
extern "C" void mgpuSetStdoutLineBuffered() {
#ifndef _WIN32
  // The MSVC CRT has no line-buffered mode. The C standard leaves setvbuf on a stream that was
  // already written to undefined; glibc accepts it.
  setvbuf(stdout, nullptr, _IOLBF, 0);
#endif
}

extern "C" hipModule_t mgpuModuleLoad(void *data, size_t /*gpuBlobSize*/) {
  hipModule_t module = nullptr;
  HIP_REPORT_IF_ERROR(hipModuleLoadData(&module, data));
  return module;
}

extern "C" hipModule_t mgpuModuleLoadJIT(void *data, int optLevel) {
  (void)data;
  (void)optLevel;
  assert(false && "This function is not available in HIP.");
  return nullptr;
}

extern "C" void mgpuModuleUnload(hipModule_t module) {
  HIP_REPORT_IF_ERROR(hipModuleUnload(module));
}

extern "C" hipFunction_t mgpuModuleGetFunction(hipModule_t module, const char *name) {
  hipFunction_t function = nullptr;
  HIP_REPORT_IF_ERROR(hipModuleGetFunction(&function, module, name));
  return function;
}

// Max active blocks of kernel `name` per CU; loads a temporary module, launches nothing.
extern "C" int32_t mgpuModuleOccupancyMaxActiveBlocks(void *data, const char *name,
                                                      int32_t blockSize, int32_t smem) {
  hipModule_t module = mgpuModuleLoad(data, /*gpuBlobSize=*/0);
  if (!module)
    return 0;
  int blocks = 0;
  if (hipFunction_t function = mgpuModuleGetFunction(module, name))
    HIP_REPORT_IF_ERROR(
        hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, function, blockSize, smem));
  mgpuModuleUnload(module);
  return blocks;
}

extern "C" void mgpuLaunchKernel(hipFunction_t function, intptr_t gridX, intptr_t gridY,
                                 intptr_t gridZ, intptr_t blockX, intptr_t blockY, intptr_t blockZ,
                                 int32_t smem, hipStream_t stream, void **params, void **extra,
                                 size_t /*paramsCount*/) {
  // A null function means resolving it already failed and recorded an error.
  if (!function)
    return;
  HIP_REPORT_IF_ERROR(hipModuleLaunchKernel(function, gridX, gridY, gridZ, blockX, blockY, blockZ,
                                            smem, stream, params, extra));
}

extern "C" void mgpuLaunchClusterKernel(hipFunction_t function, intptr_t clusterX,
                                        intptr_t clusterY, intptr_t clusterZ, intptr_t gridX,
                                        intptr_t gridY, intptr_t gridZ, intptr_t blockX,
                                        intptr_t blockY, intptr_t blockZ, int32_t smem,
                                        hipStream_t stream, void **params, void **extra,
                                        size_t /*paramsCount*/) {
  if (!function)
    return;
  // Resolve hipDrvLaunchKernelEx at runtime via dlsym so that the same
  // shared library works across HIP versions (required for wheel builds).
  // Mirrors Triton's approach: triton/third_party/amd/backend/driver.c.
  using LaunchKernelExFn =
      hipError_t (*)(const HIP_LAUNCH_CONFIG *, hipFunction_t, void **, void **);
#ifdef _WIN32
  // Windows has no dlfcn, and needs no lookup: the import library pins this DLL
  // to amdhip64_7.dll, which exports hipDrvLaunchKernelEx.
  static LaunchKernelExFn launchKernelEx = &hipDrvLaunchKernelEx;
#else
  static auto launchKernelEx =
      reinterpret_cast<LaunchKernelExFn>(dlsym(RTLD_DEFAULT, "hipDrvLaunchKernelEx"));
#endif

  if (launchKernelEx) {
    hipLaunchAttribute attrs[1];
    // hipLaunchAttributeClusterDimension == 4, hardcoded to avoid a
    // compile-time dependency on HIP headers that define the enum value.
    attrs[0].id = static_cast<hipLaunchAttributeID>(4);
    auto *clusterDims = reinterpret_cast<unsigned *>(attrs[0].value.pad);
    clusterDims[0] = static_cast<unsigned>(clusterX);
    clusterDims[1] = static_cast<unsigned>(clusterY);
    clusterDims[2] = static_cast<unsigned>(clusterZ);

    HIP_LAUNCH_CONFIG config{};
    config.gridDimX = static_cast<unsigned>(gridX);
    config.gridDimY = static_cast<unsigned>(gridY);
    config.gridDimZ = static_cast<unsigned>(gridZ);
    config.blockDimX = static_cast<unsigned>(blockX);
    config.blockDimY = static_cast<unsigned>(blockY);
    config.blockDimZ = static_cast<unsigned>(blockZ);
    config.sharedMemBytes = static_cast<unsigned>(smem);
    config.hStream = stream;
    config.attrs = attrs;
    config.numAttrs = 1;

    HIP_REPORT_IF_ERROR(launchKernelEx(&config, function, params, extra));
  } else {
    if ((clusterX > 1) || (clusterY > 1) || (clusterZ > 1)) {
      fprintf(stderr,
              "[mgpuLaunchClusterKernel] cluster=(%ld,%ld,%ld) requested but "
              "hipDrvLaunchKernelEx is unavailable; "
              "falling back to hipModuleLaunchKernel.\n",
              static_cast<long>(clusterX), static_cast<long>(clusterY),
              static_cast<long>(clusterZ));
    }
    HIP_REPORT_IF_ERROR(hipModuleLaunchKernel(function, gridX, gridY, gridZ, blockX, blockY, blockZ,
                                              smem, stream, params, extra));
  }
}

extern "C" hipStream_t mgpuStreamCreate() {
  hipStream_t stream = nullptr;
  HIP_REPORT_IF_ERROR(hipStreamCreate(&stream));
  return stream;
}

extern "C" void mgpuStreamDestroy(hipStream_t stream) {
  HIP_REPORT_IF_ERROR(hipStreamDestroy(stream));
}

extern "C" void mgpuStreamSynchronize(hipStream_t stream) {
  HIP_REPORT_IF_ERROR(hipStreamSynchronize(stream));
}

extern "C" void mgpuStreamWaitEvent(hipStream_t stream, hipEvent_t event) {
  HIP_REPORT_IF_ERROR(hipStreamWaitEvent(stream, event, /*flags=*/0));
}

extern "C" hipEvent_t mgpuEventCreate() {
  hipEvent_t event = nullptr;
  HIP_REPORT_IF_ERROR(hipEventCreateWithFlags(&event, hipEventDisableTiming));
  return event;
}

extern "C" void mgpuEventDestroy(hipEvent_t event) { HIP_REPORT_IF_ERROR(hipEventDestroy(event)); }

extern "C" void mgpuEventSynchronize(hipEvent_t event) {
  HIP_REPORT_IF_ERROR(hipEventSynchronize(event));
}

extern "C" void mgpuEventRecord(hipEvent_t event, hipStream_t stream) {
  HIP_REPORT_IF_ERROR(hipEventRecord(event, stream));
}

extern "C" void *mgpuMemAlloc(uint64_t sizeBytes, hipStream_t /*stream*/, bool /*isHostShared*/) {
  void *ptr = nullptr;
  HIP_REPORT_IF_ERROR(hipMalloc(&ptr, sizeBytes));
  return ptr;
}

extern "C" void mgpuMemFree(void *ptr, hipStream_t /*stream*/) {
  HIP_REPORT_IF_ERROR(hipFree(ptr));
}

extern "C" void mgpuMemcpy(void *dst, void *src, size_t sizeBytes, hipStream_t stream) {
  HIP_REPORT_IF_ERROR(hipMemcpyAsync(dst, src, sizeBytes, hipMemcpyDefault, stream));
}

extern "C" void mgpuMemset32(void *dst, int value, size_t count, hipStream_t stream) {
  HIP_REPORT_IF_ERROR(
      hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(dst), value, count, stream));
}

extern "C" void mgpuMemset16(void *dst, int shortValue, size_t count, hipStream_t stream) {
  HIP_REPORT_IF_ERROR(
      hipMemsetD16Async(reinterpret_cast<hipDeviceptr_t>(dst), shortValue, count, stream));
}

extern "C" int mgpuTraceBufferClear(void *ptr, uint64_t sizeBytes) {
  // Kernels on other streams may still be writing; the clear must also finish before the next
  // traced launch on any stream.
  hipError_t err = hipDeviceSynchronize();
  if (err != hipSuccess)
    return err;
  err = hipMemset(ptr, 0, sizeBytes);
  if (err != hipSuccess)
    return err;
  return hipDeviceSynchronize();
}

extern "C" int mgpuTraceBufferRead(void *dst, void *src, uint64_t sizeBytes) {
  hipError_t err = hipDeviceSynchronize();
  if (err != hipSuccess)
    return err;
  return hipMemcpy(dst, src, sizeBytes, hipMemcpyDeviceToHost);
}

extern "C" void mgpuMemHostRegister(void *ptr, uint64_t sizeBytes) {
  HIP_REPORT_IF_ERROR(hipHostRegister(ptr, sizeBytes, /*flags=*/0));
}

extern "C" void mgpuMemHostRegisterMemRef(int64_t rank, StridedMemRefType<char, 1> *descriptor,
                                          int64_t elementSizeBytes) {
  int64_t *sizes = descriptor->sizes;
  int64_t *strides = sizes + rank;

  std::vector<int64_t> denseStrides(static_cast<size_t>(rank));
  if (rank > 0) {
    denseStrides[static_cast<size_t>(rank - 1)] = sizes[rank - 1];
    for (int64_t i = rank - 2; i >= 0; --i)
      denseStrides[static_cast<size_t>(i)] = sizes[i] * denseStrides[static_cast<size_t>(i + 1)];
  }
  auto sizeBytes = (rank > 0 ? denseStrides[0] : 1) * elementSizeBytes;

  for (int64_t i = 0; i < rank - 1; ++i)
    denseStrides[static_cast<size_t>(i)] = denseStrides[static_cast<size_t>(i + 1)];
  if (rank > 0)
    denseStrides[static_cast<size_t>(rank - 1)] = 1;

  for (int64_t i = 0; i < rank; ++i)
    assert(strides[i] == denseStrides[static_cast<size_t>(i)]);

  auto ptr = descriptor->data + descriptor->offset * elementSizeBytes;
  mgpuMemHostRegister(ptr, sizeBytes);
}

extern "C" void mgpuMemHostUnregister(void *ptr) { HIP_REPORT_IF_ERROR(hipHostUnregister(ptr)); }

extern "C" void mgpuMemHostUnregisterMemRef(int64_t /*rank*/,
                                            StridedMemRefType<char, 1> *descriptor,
                                            int64_t elementSizeBytes) {
  auto ptr = descriptor->data + descriptor->offset * elementSizeBytes;
  mgpuMemHostUnregister(ptr);
}

template <typename T> static void mgpuMemGetDevicePointer(T *hostPtr, T **devicePtr) {
  HIP_REPORT_IF_ERROR(hipSetDevice(defaultDevice));
  HIP_REPORT_IF_ERROR(hipHostGetDevicePointer((void **)devicePtr, hostPtr, /*flags=*/0));
}

extern "C" StridedMemRefType<float, 1> mgpuMemGetDeviceMemRef1dFloat(float * /*allocated*/,
                                                                     float *aligned, int64_t offset,
                                                                     int64_t size, int64_t stride) {
  float *devicePtr = nullptr;
  mgpuMemGetDevicePointer(aligned, &devicePtr);
  return {devicePtr, devicePtr, offset, {size}, {stride}};
}

extern "C" StridedMemRefType<int32_t, 1> mgpuMemGetDeviceMemRef1dInt32(int32_t * /*allocated*/,
                                                                       int32_t *aligned,
                                                                       int64_t offset, int64_t size,
                                                                       int64_t stride) {
  int32_t *devicePtr = nullptr;
  mgpuMemGetDevicePointer(aligned, &devicePtr);
  return {devicePtr, devicePtr, offset, {size}, {stride}};
}

extern "C" void mgpuSetDefaultDevice(int32_t device) {
  defaultDevice = device;
  HIP_REPORT_IF_ERROR(hipSetDevice(device));
}
