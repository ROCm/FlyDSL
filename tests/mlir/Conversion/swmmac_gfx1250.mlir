// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors
// RUN: %fly-opt %s --fly-canonicalize --fly-layout-lowering --convert-fly-to-rocdl | FileCheck %s
// RUN: %fly-opt %s | %fly-opt | FileCheck %s --check-prefix=ROUNDTRIP

// GFX1250 2:4 structured-sparse SWMMAC lowering tests (all 13 ops):
//   16x16x64  f16/bf16 -> f32/f16/bf16  (i32 index via rocdl.swmmac.*)
//   16x16x128 fp8/bf8 -> f32/f16, iu8 -> i32  (i64 index via llvm.call_intrinsic)

//===----------------------------------------------------------------------===//
// K=64 (16-bit inputs, 32-bit sparse index) — 4 instructions
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @gfx1250_swmmac_f16_f32
func.func @gfx1250_swmmac_f16_f32(%a: vector<16xf16>, %idx: i32, %b: vector<32xf16>, %c: vector<8xf32>) -> vector<8xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>
  // CHECK: rocdl.swmmac.f32.16x16x64.f16 {{.*}}, {{.*}}, {{.*}}, {{.*}} : (vector<16xf16>, vector<32xf16>, vector<8xf32>, i32) -> vector<8xf32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>, vector<16xf16>, i32, vector<32xf16>, vector<8xf32>) -> vector<8xf32>
  return %res : vector<8xf32>
}

// ROUNDTRIP-LABEL: @gfx1250_swmmac_f16_f16_reuse
// ROUNDTRIP: !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f16, signA = false, signB = false, clamp = false, reuseA = true, reuseB = true>>
// CHECK-LABEL: @gfx1250_swmmac_f16_f16_reuse
func.func @gfx1250_swmmac_f16_f16_reuse(%a: vector<16xf16>, %idx: i32, %b: vector<32xf16>, %c: vector<8xf16>) -> vector<8xf16> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f16, signA = false, signB = false, clamp = false, reuseA = true, reuseB = true>>
  // CHECK: rocdl.swmmac.f16.16x16x64.f16
  // CHECK-SAME: reuseA = true, reuseB = true
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f16, signA = false, signB = false, clamp = false, reuseA = true, reuseB = true>>, vector<16xf16>, i32, vector<32xf16>, vector<8xf16>) -> vector<8xf16>
  return %res : vector<8xf16>
}

// CHECK-LABEL: @gfx1250_swmmac_bf16_f32
func.func @gfx1250_swmmac_bf16_f32(%a: vector<16xbf16>, %idx: i32, %b: vector<32xbf16>, %c: vector<8xf32>) -> vector<8xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (bf16, bf16) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>
  // CHECK: rocdl.swmmac.f32.16x16x64.bf16 {{.*}}, {{.*}}, {{.*}}, {{.*}} : (vector<16xbf16>, vector<32xbf16>, vector<8xf32>, i32) -> vector<8xf32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (bf16, bf16) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>, vector<16xbf16>, i32, vector<32xbf16>, vector<8xf32>) -> vector<8xf32>
  return %res : vector<8xf32>
}

// CHECK-LABEL: @gfx1250_swmmac_bf16_bf16
func.func @gfx1250_swmmac_bf16_bf16(%a: vector<16xbf16>, %idx: i32, %b: vector<32xbf16>, %c: vector<8xbf16>) -> vector<8xbf16> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (bf16, bf16) -> bf16, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>
  // CHECK: rocdl.swmmac.bf16.16x16x64.bf16 {{.*}}, {{.*}}, {{.*}}, {{.*}} : (vector<16xbf16>, vector<32xbf16>, vector<8xbf16>, i32) -> vector<8xbf16>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (bf16, bf16) -> bf16, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>, vector<16xbf16>, i32, vector<32xbf16>, vector<8xbf16>) -> vector<8xbf16>
  return %res : vector<8xbf16>
}

//===----------------------------------------------------------------------===//
// K=128 (8-bit inputs, 64-bit sparse index) — 9 instructions
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @gfx1250_swmmac_fp8_fp8_f32
func.func @gfx1250_swmmac_fp8_fp8_f32(%a: vector<32xf8E4M3FN>, %idx: i64, %b: vector<64xf8E4M3FN>, %c: vector<8xf32>) -> vector<8xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>
  // CHECK: %[[A_BC:.*]] = llvm.bitcast %arg0 : vector<32xi8> to vector<8xi32>
  // CHECK: %[[B_BC:.*]] = llvm.bitcast %arg2 : vector<64xi8> to vector<16xi32>
  // CHECK: %[[RA:.*]] = llvm.mlir.constant(false) : i1
  // CHECK: %[[RB:.*]] = llvm.mlir.constant(false) : i1
  // CHECK: llvm.call_intrinsic "llvm.amdgcn.swmmac.f32.16x16x128.fp8.fp8"(%[[A_BC]], %[[B_BC]], %arg3, %arg1, %[[RA]], %[[RB]]) : (vector<8xi32>, vector<16xi32>, vector<8xf32>, i64, i1, i1) -> vector<8xf32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>, vector<32xf8E4M3FN>, i64, vector<64xf8E4M3FN>, vector<8xf32>) -> vector<8xf32>
  return %res : vector<8xf32>
}

// CHECK-LABEL: @gfx1250_swmmac_fp8_bf8_f32
func.func @gfx1250_swmmac_fp8_bf8_f32(%a: vector<32xf8E4M3FN>, %idx: i64, %b: vector<64xf8E5M2>, %c: vector<8xf32>) -> vector<8xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E4M3FN, f8E5M2) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>
  // CHECK: llvm.call_intrinsic "llvm.amdgcn.swmmac.f32.16x16x128.fp8.bf8"
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E4M3FN, f8E5M2) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>, vector<32xf8E4M3FN>, i64, vector<64xf8E5M2>, vector<8xf32>) -> vector<8xf32>
  return %res : vector<8xf32>
}

// CHECK-LABEL: @gfx1250_swmmac_bf8_fp8_f32
func.func @gfx1250_swmmac_bf8_fp8_f32(%a: vector<32xf8E5M2>, %idx: i64, %b: vector<64xf8E4M3FN>, %c: vector<8xf32>) -> vector<8xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E5M2, f8E4M3FN) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>
  // CHECK: llvm.call_intrinsic "llvm.amdgcn.swmmac.f32.16x16x128.bf8.fp8"
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E5M2, f8E4M3FN) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>, vector<32xf8E5M2>, i64, vector<64xf8E4M3FN>, vector<8xf32>) -> vector<8xf32>
  return %res : vector<8xf32>
}

// CHECK-LABEL: @gfx1250_swmmac_bf8_bf8_f32
func.func @gfx1250_swmmac_bf8_bf8_f32(%a: vector<32xf8E5M2>, %idx: i64, %b: vector<64xf8E5M2>, %c: vector<8xf32>) -> vector<8xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E5M2, f8E5M2) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>
  // CHECK: llvm.call_intrinsic "llvm.amdgcn.swmmac.f32.16x16x128.bf8.bf8"
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E5M2, f8E5M2) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>, vector<32xf8E5M2>, i64, vector<64xf8E5M2>, vector<8xf32>) -> vector<8xf32>
  return %res : vector<8xf32>
}

// CHECK-LABEL: @gfx1250_swmmac_fp8_fp8_f16
func.func @gfx1250_swmmac_fp8_fp8_f16(%a: vector<32xf8E4M3FN>, %idx: i64, %b: vector<64xf8E4M3FN>, %c: vector<8xf16>) -> vector<8xf16> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E4M3FN, f8E4M3FN) -> f16, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>
  // CHECK: llvm.call_intrinsic "llvm.amdgcn.swmmac.f16.16x16x128.fp8.fp8"
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E4M3FN, f8E4M3FN) -> f16, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>, vector<32xf8E4M3FN>, i64, vector<64xf8E4M3FN>, vector<8xf16>) -> vector<8xf16>
  return %res : vector<8xf16>
}

// CHECK-LABEL: @gfx1250_swmmac_fp8_bf8_f16
func.func @gfx1250_swmmac_fp8_bf8_f16(%a: vector<32xf8E4M3FN>, %idx: i64, %b: vector<64xf8E5M2>, %c: vector<8xf16>) -> vector<8xf16> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E4M3FN, f8E5M2) -> f16, signA = false, signB = false, clamp = false, reuseA = true, reuseB = false>>
  // CHECK: %[[A_BC:.*]] = llvm.bitcast %arg0 : vector<32xi8> to vector<8xi32>
  // CHECK: %[[B_BC:.*]] = llvm.bitcast %arg2 : vector<64xi8> to vector<16xi32>
  // CHECK: %[[RA:.*]] = llvm.mlir.constant(true) : i1
  // CHECK: %[[RB:.*]] = llvm.mlir.constant(false) : i1
  // CHECK: llvm.call_intrinsic "llvm.amdgcn.swmmac.f16.16x16x128.fp8.bf8"(%[[A_BC]], %[[B_BC]], %arg3, %arg1, %[[RA]], %[[RB]]) : (vector<8xi32>, vector<16xi32>, vector<8xf16>, i64, i1, i1) -> vector<8xf16>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E4M3FN, f8E5M2) -> f16, signA = false, signB = false, clamp = false, reuseA = true, reuseB = false>>, vector<32xf8E4M3FN>, i64, vector<64xf8E5M2>, vector<8xf16>) -> vector<8xf16>
  return %res : vector<8xf16>
}

// CHECK-LABEL: @gfx1250_swmmac_bf8_fp8_f16
func.func @gfx1250_swmmac_bf8_fp8_f16(%a: vector<32xf8E5M2>, %idx: i64, %b: vector<64xf8E4M3FN>, %c: vector<8xf16>) -> vector<8xf16> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E5M2, f8E4M3FN) -> f16, signA = false, signB = false, clamp = false, reuseA = false, reuseB = true>>
  // CHECK: %[[A_BC:.*]] = llvm.bitcast %arg0 : vector<32xi8> to vector<8xi32>
  // CHECK: %[[B_BC:.*]] = llvm.bitcast %arg2 : vector<64xi8> to vector<16xi32>
  // CHECK: %[[RA:.*]] = llvm.mlir.constant(false) : i1
  // CHECK: %[[RB:.*]] = llvm.mlir.constant(true) : i1
  // CHECK: llvm.call_intrinsic "llvm.amdgcn.swmmac.f16.16x16x128.bf8.fp8"(%[[A_BC]], %[[B_BC]], %arg3, %arg1, %[[RA]], %[[RB]]) : (vector<8xi32>, vector<16xi32>, vector<8xf16>, i64, i1, i1) -> vector<8xf16>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E5M2, f8E4M3FN) -> f16, signA = false, signB = false, clamp = false, reuseA = false, reuseB = true>>, vector<32xf8E5M2>, i64, vector<64xf8E4M3FN>, vector<8xf16>) -> vector<8xf16>
  return %res : vector<8xf16>
}

// CHECK-LABEL: @gfx1250_swmmac_bf8_bf8_f16
func.func @gfx1250_swmmac_bf8_bf8_f16(%a: vector<32xf8E5M2>, %idx: i64, %b: vector<64xf8E5M2>, %c: vector<8xf16>) -> vector<8xf16> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E5M2, f8E5M2) -> f16, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>
  // CHECK: llvm.call_intrinsic "llvm.amdgcn.swmmac.f16.16x16x128.bf8.bf8"
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E5M2, f8E5M2) -> f16, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>, vector<32xf8E5M2>, i64, vector<64xf8E5M2>, vector<8xf16>) -> vector<8xf16>
  return %res : vector<8xf16>
}

// CHECK-LABEL: @gfx1250_swmmac_iu8_signed_clamp
func.func @gfx1250_swmmac_iu8_signed_clamp(%a: vector<32xi8>, %idx: i64, %b: vector<64xi8>, %c: vector<8xi32>) -> vector<8xi32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (i8, i8) -> i32, signA = true, signB = false, clamp = true, reuseA = false, reuseB = true>>
  // CHECK: %[[A_BC:.*]] = llvm.bitcast %arg0 : vector<32xi8> to vector<8xi32>
  // CHECK: %[[B_BC:.*]] = llvm.bitcast %arg2 : vector<64xi8> to vector<16xi32>
  // CHECK: %[[SIGN_A:.*]] = llvm.mlir.constant(true) : i1
  // CHECK: %[[SIGN_B:.*]] = llvm.mlir.constant(false) : i1
  // CHECK: %[[REUSE_A:.*]] = llvm.mlir.constant(false) : i1
  // CHECK: %[[REUSE_B:.*]] = llvm.mlir.constant(true) : i1
  // CHECK: %[[CLAMP:.*]] = llvm.mlir.constant(true) : i1
  // CHECK: llvm.call_intrinsic "llvm.amdgcn.swmmac.i32.16x16x128.iu8"(%[[SIGN_A]], %[[A_BC]], %[[SIGN_B]], %[[B_BC]], %arg3, %arg1, %[[REUSE_A]], %[[REUSE_B]], %[[CLAMP]]) : (i1, vector<8xi32>, i1, vector<16xi32>, vector<8xi32>, i64, i1, i1, i1) -> vector<8xi32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (i8, i8) -> i32, signA = true, signB = false, clamp = true, reuseA = false, reuseB = true>>, vector<32xi8>, i64, vector<64xi8>, vector<8xi32>) -> vector<8xi32>
  return %res : vector<8xi32>
}

//===----------------------------------------------------------------------===//
// Metadata normalization (sparse_elem<8, i8>) and memref atom calls
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @gfx1250_swmmac_k64_meta_v4i8
func.func @gfx1250_swmmac_k64_meta_v4i8(%a: vector<16xf16>, %idx: vector<4xi8>, %b: vector<32xf16>, %c: vector<8xf32>) -> vector<8xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>
  // CHECK: %[[I32:.*]] = llvm.bitcast %arg1 : vector<4xi8> to i32
  // CHECK: rocdl.swmmac.f32.16x16x64.f16 {{.*}}, {{.*}}, {{.*}}, %[[I32]]
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>, vector<16xf16>, vector<4xi8>, vector<32xf16>, vector<8xf32>) -> vector<8xf32>
  return %res : vector<8xf32>
}

// CHECK-LABEL: @gfx1250_swmmac_k128_meta_v8i8
func.func @gfx1250_swmmac_k128_meta_v8i8(%a: vector<32xf8E4M3FN>, %idx: vector<8xi8>, %b: vector<64xf8E4M3FN>, %c: vector<8xf32>) -> vector<8xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>
  // CHECK: %[[I64:.*]] = llvm.bitcast %arg1 : vector<8xi8> to i64
  // CHECK: llvm.call_intrinsic "llvm.amdgcn.swmmac.f32.16x16x128.fp8.fp8"({{.*}}, {{.*}}, {{.*}}, %[[I64]], {{.*}}, {{.*}})
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>, vector<32xf8E4M3FN>, vector<8xi8>, vector<64xf8E4M3FN>, vector<8xf32>) -> vector<8xf32>
  return %res : vector<8xf32>
}

// CHECK-LABEL: @gfx1250_swmmac_atom_call_memref_k128
// CHECK-SAME: (%[[D:.*]]: !llvm.ptr<5>, %[[A:.*]]: !llvm.ptr<5>, %[[IDX:.*]]: !llvm.ptr<5>, %[[B:.*]]: !llvm.ptr<5>, %[[C:.*]]: !llvm.ptr<5>)
func.func @gfx1250_swmmac_atom_call_memref_k128(
    %d: !fly.memref<f32, register, 8:1>,
    %a: !fly.memref<!fly.sparse_elem<2, f8E4M3FN>, register, (32,2):(1,32)>,
    %idx: !fly.memref<!fly.sparse_elem<8, i8>, register, 64:1>,
    %b: !fly.memref<f8E4M3FN, register, (32,2):(1,32)>,
    %c: !fly.memref<f32, register, 8:1>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>
  // CHECK: %[[A_VAL:.*]] = llvm.load %[[A]] : !llvm.ptr<5> -> vector<8xi32>
  // CHECK: %[[IDX_RAW:.*]] = llvm.load %[[IDX]] : !llvm.ptr<5> -> vector<8xi8>
  // CHECK: %[[B_VAL:.*]] = llvm.load %[[B]] : !llvm.ptr<5> -> vector<16xi32>
  // CHECK: %[[C_VAL:.*]] = llvm.load %[[C]] : !llvm.ptr<5> -> vector<8xf32>
  // CHECK: %[[IDX_I64:.*]] = llvm.bitcast %[[IDX_RAW]] : vector<8xi8> to i64
  // CHECK: %[[RES:.*]] = llvm.call_intrinsic "llvm.amdgcn.swmmac.f32.16x16x128.fp8.fp8"(%[[A_VAL]], %[[B_VAL]], %[[C_VAL]], %[[IDX_I64]], {{.*}}, {{.*}})
  // CHECK: llvm.store %[[RES]], %[[D]] : vector<8xf32>, !llvm.ptr<5>
  fly.mma_atom_call(%atom, %d, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>, !fly.memref<f32, register, 8:1>, !fly.memref<!fly.sparse_elem<2, f8E4M3FN>, register, (32,2):(1,32)>, !fly.memref<!fly.sparse_elem<8, i8>, register, 64:1>, !fly.memref<f8E4M3FN, register, (32,2):(1,32)>, !fly.memref<f32, register, 8:1>) -> ()
  return
}

// CHECK-LABEL: @gfx1250_swmmac_partial_ssa_memref_dst
// CHECK-SAME: (%[[D:.*]]: !llvm.ptr<5>, %[[A:.*]]: vector<16xf16>, %[[IDX:.*]]: !llvm.ptr<5>, %[[B:.*]]: vector<32xf16>, %[[C:.*]]: !llvm.ptr<5>)
func.func @gfx1250_swmmac_partial_ssa_memref_dst(
    %d: !fly.memref<f32, register, 8:1>,
    %a: vector<16xf16>,
    %idx: !fly.memref<!fly.sparse_elem<8, i8>, register, 32:1>,
    %b: vector<32xf16>,
    %c: !fly.memref<f32, register, 8:1>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>
  // CHECK: %[[IDX_RAW:.*]] = llvm.load %[[IDX]] : !llvm.ptr<5> -> vector<4xi8>
  // CHECK: %[[C_VAL:.*]] = llvm.load %[[C]] : !llvm.ptr<5> -> vector<8xf32>
  // CHECK: %[[IDX_I32:.*]] = llvm.bitcast %[[IDX_RAW]] : vector<4xi8> to i32
  // CHECK: %[[RES:.*]] = rocdl.swmmac.f32.16x16x64.f16 %[[A]], %[[B]], %[[C_VAL]], %[[IDX_I32]]
  // CHECK: llvm.store %[[RES]], %[[D]] : vector<8xf32>, !llvm.ptr<5>
  fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) dst = %d : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>, !fly.memref<f32, register, 8:1>, vector<16xf16>, !fly.memref<!fly.sparse_elem<8, i8>, register, 32:1>, vector<32xf16>, !fly.memref<f32, register, 8:1>) -> ()
  return
}
