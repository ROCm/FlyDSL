// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors
// RUN: %fly-opt %s --convert-fly-to-rocdl | FileCheck %s

gpu.module @register_value_placement {
  // CHECK-LABEL: gpu.func @file_only_agpr
  // CHECK: rocdl.sched.agpr %{{.*}} : vector<4xi32>
  gpu.func @file_only_agpr(%in: vector<4xf32>, %out: !llvm.ptr<1>) kernel {
    %p = fly.register_value(%in) {
      bitOffset = 0 : i32,
      registerClass = #fly.register_class<"amdgcn", "AGPR_32", 32>
    } : (vector<4xf32>) -> vector<4xf32>
    llvm.store %p, %out : vector<4xf32>, !llvm.ptr<1>
    gpu.return
  }

  // CHECK-LABEL: gpu.func @file_only_wide_vgpr
  // CHECK: rocdl.sched.vgpr %{{.*}} : vector<2xi32>
  // CHECK: rocdl.sched.vgpr %{{.*}} : i32
  gpu.func @file_only_wide_vgpr(%in: vector<3xi32>, %out: !llvm.ptr<1>) kernel {
    %p = fly.register_value(%in) {
      bitOffset = 0 : i32,
      registerClass = #fly.register_class<"amdgcn", "VGPR_32", 32>
    } : (vector<3xi32>) -> vector<3xi32>
    llvm.store %p, %out : vector<3xi32>, !llvm.ptr<1>
    gpu.return
  }

  // CHECK-LABEL: gpu.func @indexed_sgpr
  // CHECK: rocdl.sched.sgpr %{{.*}}, 42 : i32
  gpu.func @indexed_sgpr(%in: i32, %out: !llvm.ptr<1>) kernel {
    %p = fly.register_value(%in) {
      bitOffset = 64 : i32,
      registerClass = #fly.register_class<"amdgcn", "SGPR_32", 32>,
      startIdx = 40 : i32
    } : (i32) -> i32
    llvm.store %p, %out : i32, !llvm.ptr<1>
    gpu.return
  }
}
