// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors
// RUN: %fly-opt %s --pass-pipeline="builtin.module(gpu.module(fly-rocdl-split-f4-wmma))" -split-input-file -verify-diagnostics | FileCheck %s

// gfx1250-strict has no wmma-f4-insts: each 32x16x128 f4 WMMA becomes two 16x16x128
// f8f6f4 WMMAs with FP4 A and B, one per 16-row half of A and C/D. The A scale select
// picks the half's row of the 32-row A scale; the B scale select is kept.

// CHECK-LABEL: gpu.module @strict
// CHECK-LABEL: llvm.func @scale
// CHECK-SAME: (%[[A:.*]]: vector<16xi32>, %[[B:.*]]: vector<8xi32>, %[[C:.*]]: vector<16xf32>, %[[SA:.*]]: i32, %[[SB:.*]]: i32)
// CHECK-DAG: %[[A0:.*]] = llvm.shufflevector %[[A]], %[[A]] [0, 1, 2, 3, 4, 5, 6, 7] : vector<16xi32>
// CHECK-DAG: %[[C0:.*]] = llvm.shufflevector %[[C]], %[[C]] [0, 1, 2, 3, 4, 5, 6, 7] : vector<16xf32>
// CHECK: %[[D0:.*]] = rocdl.wmma.scale.f32.16x16x128.f8f6f4 %[[A0]], %[[B]], %[[C0]], %[[SA]], %[[SB]], fmtA = fp4_e2m1, fmtB = fp4_e2m1, modC = none, scaleAType = row0, fmtScaleA = e8, scaleBType = row1, fmtScaleB = e8 : (vector<8xi32>, vector<8xi32>, vector<8xf32>, i32, i32) -> vector<8xf32>
// CHECK-DAG: %[[A1:.*]] = llvm.shufflevector %[[A]], %[[A]] [8, 9, 10, 11, 12, 13, 14, 15] : vector<16xi32>
// CHECK-DAG: %[[C1:.*]] = llvm.shufflevector %[[C]], %[[C]] [8, 9, 10, 11, 12, 13, 14, 15] : vector<16xf32>
// CHECK: %[[D1:.*]] = rocdl.wmma.scale.f32.16x16x128.f8f6f4 %[[A1]], %[[B]], %[[C1]], %[[SA]], %[[SB]], fmtA = fp4_e2m1, fmtB = fp4_e2m1, modC = none, scaleAType = row1, fmtScaleA = e8, scaleBType = row1, fmtScaleB = e8 : (vector<8xi32>, vector<8xi32>, vector<8xf32>, i32, i32) -> vector<8xf32>
// CHECK-NOT: reuse
// CHECK: %[[D:.*]] = llvm.shufflevector %[[D0]], %[[D1]] [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] : vector<8xf32>
// CHECK: llvm.return %[[D]]
// CHECK-NOT: 32x16x128

// CHECK-LABEL: llvm.func @scale16
// CHECK: rocdl.wmma.scale16.f32.16x16x128.f8f6f4 %{{.*}} fmtA = fp4_e2m1, fmtB = fp4_e2m1, modC = neg, scaleAType = row0, fmtScaleA = e5m3, scaleBType = row0, fmtScaleB = e4m3 : (vector<8xi32>, vector<8xi32>, vector<8xf32>, i64, i64) -> vector<8xf32>
// CHECK: rocdl.wmma.scale16.f32.16x16x128.f8f6f4 %{{.*}} fmtA = fp4_e2m1, fmtB = fp4_e2m1, modC = neg, scaleAType = row1, fmtScaleA = e5m3, scaleBType = row0, fmtScaleB = e4m3 : (vector<8xi32>, vector<8xi32>, vector<8xf32>, i64, i64) -> vector<8xf32>
// CHECK-NOT: 32x16x128
gpu.module @strict [#rocdl.target<chip = "gfx1250-strict">] {
  llvm.func @scale(%a: vector<16xi32>, %b: vector<8xi32>, %c: vector<16xf32>, %sa: i32, %sb: i32) -> vector<16xf32> {
    %d = rocdl.wmma.scale.f32.32x16x128.f4 %a, %b, %c, %sa, %sb,
      modC = none, scaleAType = row0, fmtScaleA = e8, scaleBType = row1, fmtScaleB = e8
      {reuseA = true, reuseB = true} :
      (vector<16xi32>, vector<8xi32>, vector<16xf32>, i32, i32) -> vector<16xf32>
    llvm.return %d : vector<16xf32>
  }
  llvm.func @scale16(%a: vector<16xi32>, %b: vector<8xi32>, %c: vector<16xf32>, %sa: i64, %sb: i64) -> vector<16xf32> {
    %d = rocdl.wmma.scale16.f32.32x16x128.f4 %a, %b, %c, %sa, %sb,
      modC = neg, scaleAType = row0, fmtScaleA = e5m3, scaleBType = row0, fmtScaleB = e4m3 :
      (vector<16xi32>, vector<8xi32>, vector<16xf32>, i64, i64) -> vector<16xf32>
    llvm.return %d : vector<16xf32>
  }
}

// -----

// gfx1250 has wmma-f4-insts: the op stays.
// CHECK-LABEL: gpu.module @native
// CHECK: rocdl.wmma.scale.f32.32x16x128.f4
// CHECK-NOT: 16x16x128
gpu.module @native [#rocdl.target<chip = "gfx1250">] {
  llvm.func @scale(%a: vector<16xi32>, %b: vector<8xi32>, %c: vector<16xf32>, %sa: i32, %sb: i32) -> vector<16xf32> {
    %d = rocdl.wmma.scale.f32.32x16x128.f4 %a, %b, %c, %sa, %sb,
      modC = none, scaleAType = row0, fmtScaleA = e8, scaleBType = row1, fmtScaleB = e8 :
      (vector<16xi32>, vector<8xi32>, vector<16xf32>, i32, i32) -> vector<16xf32>
    llvm.return %d : vector<16xf32>
  }
}

// -----

// No #rocdl.target: nothing to decide on, the op stays.
// CHECK-LABEL: gpu.module @no_target
// CHECK: rocdl.wmma.scale.f32.32x16x128.f4
gpu.module @no_target {
  llvm.func @scale(%a: vector<16xi32>, %b: vector<8xi32>, %c: vector<16xf32>, %sa: i32, %sb: i32) -> vector<16xf32> {
    %d = rocdl.wmma.scale.f32.32x16x128.f4 %a, %b, %c, %sa, %sb,
      modC = none, scaleAType = row0, fmtScaleA = e8, scaleBType = row0, fmtScaleB = e8 :
      (vector<16xi32>, vector<8xi32>, vector<16xf32>, i32, i32) -> vector<16xf32>
    llvm.return %d : vector<16xf32>
  }
}

// -----

// ROW1 on the 32-row A scale has no 16-row equivalent.
gpu.module @strict_row1 [#rocdl.target<chip = "gfx1250-strict">] {
  llvm.func @scale(%a: vector<16xi32>, %b: vector<8xi32>, %c: vector<16xf32>, %sa: i32, %sb: i32) -> vector<16xf32> {
    // expected-error @+1 {{cannot split into 16x16x128 halves with scaleAType = row1}}
    %d = rocdl.wmma.scale.f32.32x16x128.f4 %a, %b, %c, %sa, %sb,
      modC = none, scaleAType = row1, fmtScaleA = e8, scaleBType = row0, fmtScaleB = e8 :
      (vector<16xi32>, vector<8xi32>, vector<16xf32>, i32, i32) -> vector<16xf32>
    llvm.return %d : vector<16xf32>
  }
}
