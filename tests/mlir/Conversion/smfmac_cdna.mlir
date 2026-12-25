// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors
// RUN: %fly-opt %s --fly-canonicalize --fly-layout-lowering --convert-fly-to-rocdl | FileCheck %s

// CDNA3 (gfx942) and CDNA4 (gfx950) 2:4 structured-sparse SMFMAC lowering tests (all 28 ops):
//   CDNA3 (M*K*bits == 8192):
//     16x16x32 / 32x32x16 f16/bf16 -> f32  (bf16 uses i16 vectors)
//     16x16x64 / 32x32x32 i8 -> i32, fp8/bf8 -> f32
//   CDNA4 2x-K (M*K*bits == 16384):
//     16x16x64 / 32x32x32 f16/bf16 -> f32  (bf16 uses native bf16 vectors)
//     16x16x128 / 32x32x64 i8 -> i32, OCP fp8/bf8 -> f32

//===----------------------------------------------------------------------===//
// CDNA3 (gfx942 & gfx950) — 14 instructions
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @smfmac_16x16x32_f16
func.func @smfmac_16x16x32_f16(%a: vector<4xf16>, %idx: i32, %b: vector<8xf16>, %c: vector<4xf32>) -> vector<4xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32>>
  // CHECK: rocdl.smfmac.f32.16x16x32.f16 {{.*}}, {{.*}}, {{.*}}, {{.*}}, 0, 0 : (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32>>, vector<4xf16>, i32, vector<8xf16>, vector<4xf32>) -> vector<4xf32>
  return %res : vector<4xf32>
}

// CHECK-LABEL: @smfmac_32x32x16_f16
func.func @smfmac_32x32x16_f16(%a: vector<4xf16>, %idx: i32, %b: vector<8xf16>, %c: vector<16xf32>) -> vector<16xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x32x16, (f16, f16) -> f32>>
  // CHECK: rocdl.smfmac.f32.32x32x16.f16 {{.*}}, {{.*}}, {{.*}}, {{.*}}, 0, 0 : (vector<4xf16>, vector<8xf16>, vector<16xf32>, i32) -> vector<16xf32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x32x16, (f16, f16) -> f32>>, vector<4xf16>, i32, vector<8xf16>, vector<16xf32>) -> vector<16xf32>
  return %res : vector<16xf32>
}

// CHECK-LABEL: @smfmac_16x16x32_bf16
func.func @smfmac_16x16x32_bf16(%a: vector<4xbf16>, %idx: i32, %b: vector<8xbf16>, %c: vector<4xf32>) -> vector<4xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (bf16, bf16) -> f32>>
  // CHECK: llvm.bitcast {{.*}} : vector<4xbf16> to vector<4xi16>
  // CHECK: llvm.bitcast {{.*}} : vector<8xbf16> to vector<8xi16>
  // CHECK: rocdl.smfmac.f32.16x16x32.bf16 {{.*}}, {{.*}}, {{.*}}, {{.*}}, 0, 0 : (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (bf16, bf16) -> f32>>, vector<4xbf16>, i32, vector<8xbf16>, vector<4xf32>) -> vector<4xf32>
  return %res : vector<4xf32>
}

// CHECK-LABEL: @smfmac_32x32x16_bf16
func.func @smfmac_32x32x16_bf16(%a: vector<4xbf16>, %idx: i32, %b: vector<8xbf16>, %c: vector<16xf32>) -> vector<16xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x32x16, (bf16, bf16) -> f32>>
  // CHECK: %[[A:.*]] = llvm.bitcast {{.*}} : vector<4xbf16> to vector<4xi16>
  // CHECK: %[[B:.*]] = llvm.bitcast {{.*}} : vector<8xbf16> to vector<8xi16>
  // CHECK: rocdl.smfmac.f32.32x32x16.bf16 %[[A]], %[[B]], {{.*}}, {{.*}}, 0, 0 : (vector<4xi16>, vector<8xi16>, vector<16xf32>, i32) -> vector<16xf32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x32x16, (bf16, bf16) -> f32>>, vector<4xbf16>, i32, vector<8xbf16>, vector<16xf32>) -> vector<16xf32>
  return %res : vector<16xf32>
}

// CHECK-LABEL: @smfmac_16x16x64_i8
func.func @smfmac_16x16x64_i8(%a: vector<8xi8>, %idx: i32, %b: vector<16xi8>, %c: vector<4xi32>) -> vector<4xi32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x64, (i8, i8) -> i32>>
  // CHECK: %[[A:.*]] = llvm.bitcast {{.*}} : vector<8xi8> to vector<2xi32>
  // CHECK: %[[B:.*]] = llvm.bitcast {{.*}} : vector<16xi8> to vector<4xi32>
  // CHECK: rocdl.smfmac.i32.16x16x64.i8 %[[A]], %[[B]], {{.*}}, {{.*}}, 0, 0 : (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x64, (i8, i8) -> i32>>, vector<8xi8>, i32, vector<16xi8>, vector<4xi32>) -> vector<4xi32>
  return %res : vector<4xi32>
}

// CHECK-LABEL: @smfmac_32x32x32_i8
func.func @smfmac_32x32x32_i8(%a: vector<8xi8>, %idx: i32, %b: vector<16xi8>, %c: vector<16xi32>) -> vector<16xi32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x32x32, (i8, i8) -> i32>>
  // CHECK: %[[A:.*]] = llvm.bitcast {{.*}} : vector<8xi8> to vector<2xi32>
  // CHECK: %[[B:.*]] = llvm.bitcast {{.*}} : vector<16xi8> to vector<4xi32>
  // CHECK: rocdl.smfmac.i32.32x32x32.i8 %[[A]], %[[B]], {{.*}}, {{.*}}, 0, 0 : (vector<2xi32>, vector<4xi32>, vector<16xi32>, i32) -> vector<16xi32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x32x32, (i8, i8) -> i32>>, vector<8xi8>, i32, vector<16xi8>, vector<16xi32>) -> vector<16xi32>
  return %res : vector<16xi32>
}

// CHECK-LABEL: @smfmac_16x16x64_fp8_fp8
func.func @smfmac_16x16x64_fp8_fp8(%a: vector<8xf8E4M3FNUZ>, %idx: i32, %b: vector<16xf8E4M3FNUZ>, %c: vector<4xf32>) -> vector<4xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x64, (f8E4M3FNUZ, f8E4M3FNUZ) -> f32>>
  // CHECK: %[[A:.*]] = llvm.bitcast {{.*}} : vector<8xi8> to vector<2xi32>
  // CHECK: %[[B:.*]] = llvm.bitcast {{.*}} : vector<16xi8> to vector<4xi32>
  // CHECK: rocdl.smfmac.f32.16x16x64.fp8.fp8 %[[A]], %[[B]], {{.*}}, {{.*}}, 0, 0 : (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x64, (f8E4M3FNUZ, f8E4M3FNUZ) -> f32>>, vector<8xf8E4M3FNUZ>, i32, vector<16xf8E4M3FNUZ>, vector<4xf32>) -> vector<4xf32>
  return %res : vector<4xf32>
}

// CHECK-LABEL: @smfmac_16x16x64_fp8_bf8
func.func @smfmac_16x16x64_fp8_bf8(%a: vector<8xf8E4M3FNUZ>, %idx: i32, %b: vector<16xf8E5M2FNUZ>, %c: vector<4xf32>) -> vector<4xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x64, (f8E4M3FNUZ, f8E5M2FNUZ) -> f32>>
  // CHECK: %[[A:.*]] = llvm.bitcast {{.*}} : vector<8xi8> to vector<2xi32>
  // CHECK: %[[B:.*]] = llvm.bitcast {{.*}} : vector<16xi8> to vector<4xi32>
  // CHECK: rocdl.smfmac.f32.16x16x64.fp8.bf8 %[[A]], %[[B]], {{.*}}, {{.*}}, 0, 0 : (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x64, (f8E4M3FNUZ, f8E5M2FNUZ) -> f32>>, vector<8xf8E4M3FNUZ>, i32, vector<16xf8E5M2FNUZ>, vector<4xf32>) -> vector<4xf32>
  return %res : vector<4xf32>
}

// CHECK-LABEL: @smfmac_16x16x64_bf8_fp8
func.func @smfmac_16x16x64_bf8_fp8(%a: vector<8xf8E5M2FNUZ>, %idx: i32, %b: vector<16xf8E4M3FNUZ>, %c: vector<4xf32>) -> vector<4xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x64, (f8E5M2FNUZ, f8E4M3FNUZ) -> f32>>
  // CHECK: %[[A:.*]] = llvm.bitcast {{.*}} : vector<8xi8> to vector<2xi32>
  // CHECK: %[[B:.*]] = llvm.bitcast {{.*}} : vector<16xi8> to vector<4xi32>
  // CHECK: rocdl.smfmac.f32.16x16x64.bf8.fp8 %[[A]], %[[B]], {{.*}}, {{.*}}, 0, 0 : (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x64, (f8E5M2FNUZ, f8E4M3FNUZ) -> f32>>, vector<8xf8E5M2FNUZ>, i32, vector<16xf8E4M3FNUZ>, vector<4xf32>) -> vector<4xf32>
  return %res : vector<4xf32>
}

// CHECK-LABEL: @smfmac_16x16x64_bf8_bf8
func.func @smfmac_16x16x64_bf8_bf8(%a: vector<8xf8E5M2FNUZ>, %idx: i32, %b: vector<16xf8E5M2FNUZ>, %c: vector<4xf32>) -> vector<4xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x64, (f8E5M2FNUZ, f8E5M2FNUZ) -> f32>>
  // CHECK: %[[A:.*]] = llvm.bitcast {{.*}} : vector<8xi8> to vector<2xi32>
  // CHECK: %[[B:.*]] = llvm.bitcast {{.*}} : vector<16xi8> to vector<4xi32>
  // CHECK: rocdl.smfmac.f32.16x16x64.bf8.bf8 %[[A]], %[[B]], {{.*}}, {{.*}}, 0, 0 : (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x64, (f8E5M2FNUZ, f8E5M2FNUZ) -> f32>>, vector<8xf8E5M2FNUZ>, i32, vector<16xf8E5M2FNUZ>, vector<4xf32>) -> vector<4xf32>
  return %res : vector<4xf32>
}

// CHECK-LABEL: @smfmac_32x32x32_fp8_fp8
func.func @smfmac_32x32x32_fp8_fp8(%a: vector<8xf8E4M3FNUZ>, %idx: i32, %b: vector<16xf8E4M3FNUZ>, %c: vector<16xf32>) -> vector<16xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x32x32, (f8E4M3FNUZ, f8E4M3FNUZ) -> f32>>
  // CHECK: %[[A:.*]] = llvm.bitcast {{.*}} : vector<8xi8> to vector<2xi32>
  // CHECK: %[[B:.*]] = llvm.bitcast {{.*}} : vector<16xi8> to vector<4xi32>
  // CHECK: rocdl.smfmac.f32.32x32x32.fp8.fp8 %[[A]], %[[B]], {{.*}}, {{.*}}, 0, 0 : (vector<2xi32>, vector<4xi32>, vector<16xf32>, i32) -> vector<16xf32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x32x32, (f8E4M3FNUZ, f8E4M3FNUZ) -> f32>>, vector<8xf8E4M3FNUZ>, i32, vector<16xf8E4M3FNUZ>, vector<16xf32>) -> vector<16xf32>
  return %res : vector<16xf32>
}

// CHECK-LABEL: @smfmac_32x32x32_fp8_bf8
func.func @smfmac_32x32x32_fp8_bf8(%a: vector<8xf8E4M3FNUZ>, %idx: i32, %b: vector<16xf8E5M2FNUZ>, %c: vector<16xf32>) -> vector<16xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x32x32, (f8E4M3FNUZ, f8E5M2FNUZ) -> f32>>
  // CHECK: %[[A:.*]] = llvm.bitcast {{.*}} : vector<8xi8> to vector<2xi32>
  // CHECK: %[[B:.*]] = llvm.bitcast {{.*}} : vector<16xi8> to vector<4xi32>
  // CHECK: rocdl.smfmac.f32.32x32x32.fp8.bf8 %[[A]], %[[B]], {{.*}}, {{.*}}, 0, 0 : (vector<2xi32>, vector<4xi32>, vector<16xf32>, i32) -> vector<16xf32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x32x32, (f8E4M3FNUZ, f8E5M2FNUZ) -> f32>>, vector<8xf8E4M3FNUZ>, i32, vector<16xf8E5M2FNUZ>, vector<16xf32>) -> vector<16xf32>
  return %res : vector<16xf32>
}

// CHECK-LABEL: @smfmac_32x32x32_bf8_fp8
func.func @smfmac_32x32x32_bf8_fp8(%a: vector<8xf8E5M2FNUZ>, %idx: i32, %b: vector<16xf8E4M3FNUZ>, %c: vector<16xf32>) -> vector<16xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x32x32, (f8E5M2FNUZ, f8E4M3FNUZ) -> f32>>
  // CHECK: %[[A:.*]] = llvm.bitcast {{.*}} : vector<8xi8> to vector<2xi32>
  // CHECK: %[[B:.*]] = llvm.bitcast {{.*}} : vector<16xi8> to vector<4xi32>
  // CHECK: rocdl.smfmac.f32.32x32x32.bf8.fp8 %[[A]], %[[B]], {{.*}}, {{.*}}, 0, 0 : (vector<2xi32>, vector<4xi32>, vector<16xf32>, i32) -> vector<16xf32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x32x32, (f8E5M2FNUZ, f8E4M3FNUZ) -> f32>>, vector<8xf8E5M2FNUZ>, i32, vector<16xf8E4M3FNUZ>, vector<16xf32>) -> vector<16xf32>
  return %res : vector<16xf32>
}

// CHECK-LABEL: @smfmac_32x32x32_bf8_bf8
func.func @smfmac_32x32x32_bf8_bf8(%a: vector<8xf8E5M2FNUZ>, %idx: i32, %b: vector<16xf8E5M2FNUZ>, %c: vector<16xf32>) -> vector<16xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x32x32, (f8E5M2FNUZ, f8E5M2FNUZ) -> f32>>
  // CHECK: %[[A:.*]] = llvm.bitcast {{.*}} : vector<8xi8> to vector<2xi32>
  // CHECK: %[[B:.*]] = llvm.bitcast {{.*}} : vector<16xi8> to vector<4xi32>
  // CHECK: rocdl.smfmac.f32.32x32x32.bf8.bf8 %[[A]], %[[B]], {{.*}}, {{.*}}, 0, 0 : (vector<2xi32>, vector<4xi32>, vector<16xf32>, i32) -> vector<16xf32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x32x32, (f8E5M2FNUZ, f8E5M2FNUZ) -> f32>>, vector<8xf8E5M2FNUZ>, i32, vector<16xf8E5M2FNUZ>, vector<16xf32>) -> vector<16xf32>
  return %res : vector<16xf32>
}

//===----------------------------------------------------------------------===//
// CDNA4 2x-K (gfx950) — 14 instructions
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @smfmac_16x16x64_f16
func.func @smfmac_16x16x64_f16(%a: vector<8xf16>, %idx: i32, %b: vector<16xf16>, %c: vector<4xf32>) -> vector<4xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x64, (f16, f16) -> f32>>
  // CHECK: rocdl.smfmac.f32.16x16x64.f16 {{.*}}, {{.*}}, {{.*}}, {{.*}}, 0, 0 : (vector<8xf16>, vector<16xf16>, vector<4xf32>, i32) -> vector<4xf32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x64, (f16, f16) -> f32>>, vector<8xf16>, i32, vector<16xf16>, vector<4xf32>) -> vector<4xf32>
  return %res : vector<4xf32>
}

// CHECK-LABEL: @smfmac_32x32x32_f16
func.func @smfmac_32x32x32_f16(%a: vector<8xf16>, %idx: i32, %b: vector<16xf16>, %c: vector<16xf32>) -> vector<16xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x32x32, (f16, f16) -> f32>>
  // CHECK: rocdl.smfmac.f32.32x32x32.f16 {{.*}}, {{.*}}, {{.*}}, {{.*}}, 0, 0 : (vector<8xf16>, vector<16xf16>, vector<16xf32>, i32) -> vector<16xf32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x32x32, (f16, f16) -> f32>>, vector<8xf16>, i32, vector<16xf16>, vector<16xf32>) -> vector<16xf32>
  return %res : vector<16xf32>
}

// CHECK-LABEL: @smfmac_16x16x64_bf16
func.func @smfmac_16x16x64_bf16(%a: vector<8xbf16>, %idx: i32, %b: vector<16xbf16>, %c: vector<4xf32>) -> vector<4xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x64, (bf16, bf16) -> f32>>
  // CHECK: rocdl.smfmac.f32.16x16x64.bf16 {{.*}}, {{.*}}, {{.*}}, {{.*}}, 0, 0 : (vector<8xbf16>, vector<16xbf16>, vector<4xf32>, i32) -> vector<4xf32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x64, (bf16, bf16) -> f32>>, vector<8xbf16>, i32, vector<16xbf16>, vector<4xf32>) -> vector<4xf32>
  return %res : vector<4xf32>
}

// CHECK-LABEL: @smfmac_32x32x32_bf16
func.func @smfmac_32x32x32_bf16(%a: vector<8xbf16>, %idx: i32, %b: vector<16xbf16>, %c: vector<16xf32>) -> vector<16xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x32x32, (bf16, bf16) -> f32>>
  // CHECK: rocdl.smfmac.f32.32x32x32.bf16 {{.*}}, {{.*}}, {{.*}}, {{.*}}, 0, 0 : (vector<8xbf16>, vector<16xbf16>, vector<16xf32>, i32) -> vector<16xf32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x32x32, (bf16, bf16) -> f32>>, vector<8xbf16>, i32, vector<16xbf16>, vector<16xf32>) -> vector<16xf32>
  return %res : vector<16xf32>
}

// CHECK-LABEL: @smfmac_16x16x128_i8
func.func @smfmac_16x16x128_i8(%a: vector<16xi8>, %idx: i32, %b: vector<32xi8>, %c: vector<4xi32>) -> vector<4xi32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x128, (i8, i8) -> i32>>
  // CHECK: %[[A:.*]] = llvm.bitcast {{.*}} : vector<16xi8> to vector<4xi32>
  // CHECK: %[[B:.*]] = llvm.bitcast {{.*}} : vector<32xi8> to vector<8xi32>
  // CHECK: rocdl.smfmac.i32.16x16x128.i8 %[[A]], %[[B]], {{.*}}, {{.*}}, 0, 0 : (vector<4xi32>, vector<8xi32>, vector<4xi32>, i32) -> vector<4xi32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x128, (i8, i8) -> i32>>, vector<16xi8>, i32, vector<32xi8>, vector<4xi32>) -> vector<4xi32>
  return %res : vector<4xi32>
}

// CHECK-LABEL: @smfmac_32x32x64_i8
func.func @smfmac_32x32x64_i8(%a: vector<16xi8>, %idx: i32, %b: vector<32xi8>, %c: vector<16xi32>) -> vector<16xi32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x32x64, (i8, i8) -> i32>>
  // CHECK: %[[A:.*]] = llvm.bitcast {{.*}} : vector<16xi8> to vector<4xi32>
  // CHECK: %[[B:.*]] = llvm.bitcast {{.*}} : vector<32xi8> to vector<8xi32>
  // CHECK: rocdl.smfmac.i32.32x32x64.i8 %[[A]], %[[B]], {{.*}}, {{.*}}, 0, 0 : (vector<4xi32>, vector<8xi32>, vector<16xi32>, i32) -> vector<16xi32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x32x64, (i8, i8) -> i32>>, vector<16xi8>, i32, vector<32xi8>, vector<16xi32>) -> vector<16xi32>
  return %res : vector<16xi32>
}

// CHECK-LABEL: @smfmac_16x16x128_fp8_fp8
func.func @smfmac_16x16x128_fp8_fp8(%a: vector<16xf8E4M3FN>, %idx: i32, %b: vector<32xf8E4M3FN>, %c: vector<4xf32>) -> vector<4xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32>>
  // CHECK: %[[A:.*]] = llvm.bitcast {{.*}} : vector<16xi8> to vector<4xi32>
  // CHECK: %[[B:.*]] = llvm.bitcast {{.*}} : vector<32xi8> to vector<8xi32>
  // CHECK: rocdl.smfmac.f32.16x16x128.fp8.fp8 %[[A]], %[[B]], {{.*}}, {{.*}}, 0, 0 : (vector<4xi32>, vector<8xi32>, vector<4xf32>, i32) -> vector<4xf32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32>>, vector<16xf8E4M3FN>, i32, vector<32xf8E4M3FN>, vector<4xf32>) -> vector<4xf32>
  return %res : vector<4xf32>
}

// CHECK-LABEL: @smfmac_16x16x128_fp8_bf8
func.func @smfmac_16x16x128_fp8_bf8(%a: vector<16xf8E4M3FN>, %idx: i32, %b: vector<32xf8E5M2>, %c: vector<4xf32>) -> vector<4xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x128, (f8E4M3FN, f8E5M2) -> f32>>
  // CHECK: %[[A:.*]] = llvm.bitcast {{.*}} : vector<16xi8> to vector<4xi32>
  // CHECK: %[[B:.*]] = llvm.bitcast {{.*}} : vector<32xi8> to vector<8xi32>
  // CHECK: rocdl.smfmac.f32.16x16x128.fp8.bf8 %[[A]], %[[B]], {{.*}}, {{.*}}, 0, 0 : (vector<4xi32>, vector<8xi32>, vector<4xf32>, i32) -> vector<4xf32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x128, (f8E4M3FN, f8E5M2) -> f32>>, vector<16xf8E4M3FN>, i32, vector<32xf8E5M2>, vector<4xf32>) -> vector<4xf32>
  return %res : vector<4xf32>
}

// CHECK-LABEL: @smfmac_16x16x128_bf8_fp8
func.func @smfmac_16x16x128_bf8_fp8(%a: vector<16xf8E5M2>, %idx: i32, %b: vector<32xf8E4M3FN>, %c: vector<4xf32>) -> vector<4xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x128, (f8E5M2, f8E4M3FN) -> f32>>
  // CHECK: %[[A:.*]] = llvm.bitcast {{.*}} : vector<16xi8> to vector<4xi32>
  // CHECK: %[[B:.*]] = llvm.bitcast {{.*}} : vector<32xi8> to vector<8xi32>
  // CHECK: rocdl.smfmac.f32.16x16x128.bf8.fp8 %[[A]], %[[B]], {{.*}}, {{.*}}, 0, 0 : (vector<4xi32>, vector<8xi32>, vector<4xf32>, i32) -> vector<4xf32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x128, (f8E5M2, f8E4M3FN) -> f32>>, vector<16xf8E5M2>, i32, vector<32xf8E4M3FN>, vector<4xf32>) -> vector<4xf32>
  return %res : vector<4xf32>
}

// CHECK-LABEL: @smfmac_16x16x128_bf8_bf8
func.func @smfmac_16x16x128_bf8_bf8(%a: vector<16xf8E5M2>, %idx: i32, %b: vector<32xf8E5M2>, %c: vector<4xf32>) -> vector<4xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x128, (f8E5M2, f8E5M2) -> f32>>
  // CHECK: %[[A:.*]] = llvm.bitcast {{.*}} : vector<16xi8> to vector<4xi32>
  // CHECK: %[[B:.*]] = llvm.bitcast {{.*}} : vector<32xi8> to vector<8xi32>
  // CHECK: rocdl.smfmac.f32.16x16x128.bf8.bf8 %[[A]], %[[B]], {{.*}}, {{.*}}, 0, 0 : (vector<4xi32>, vector<8xi32>, vector<4xf32>, i32) -> vector<4xf32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x128, (f8E5M2, f8E5M2) -> f32>>, vector<16xf8E5M2>, i32, vector<32xf8E5M2>, vector<4xf32>) -> vector<4xf32>
  return %res : vector<4xf32>
}

// CHECK-LABEL: @smfmac_32x32x64_fp8_fp8
func.func @smfmac_32x32x64_fp8_fp8(%a: vector<16xf8E4M3FN>, %idx: i32, %b: vector<32xf8E4M3FN>, %c: vector<16xf32>) -> vector<16xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x32x64, (f8E4M3FN, f8E4M3FN) -> f32>>
  // CHECK: %[[A:.*]] = llvm.bitcast {{.*}} : vector<16xi8> to vector<4xi32>
  // CHECK: %[[B:.*]] = llvm.bitcast {{.*}} : vector<32xi8> to vector<8xi32>
  // CHECK: rocdl.smfmac.f32.32x32x64.fp8.fp8 %[[A]], %[[B]], {{.*}}, {{.*}}, 0, 0 : (vector<4xi32>, vector<8xi32>, vector<16xf32>, i32) -> vector<16xf32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x32x64, (f8E4M3FN, f8E4M3FN) -> f32>>, vector<16xf8E4M3FN>, i32, vector<32xf8E4M3FN>, vector<16xf32>) -> vector<16xf32>
  return %res : vector<16xf32>
}

// CHECK-LABEL: @smfmac_32x32x64_fp8_bf8
func.func @smfmac_32x32x64_fp8_bf8(%a: vector<16xf8E4M3FN>, %idx: i32, %b: vector<32xf8E5M2>, %c: vector<16xf32>) -> vector<16xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x32x64, (f8E4M3FN, f8E5M2) -> f32>>
  // CHECK: %[[A:.*]] = llvm.bitcast {{.*}} : vector<16xi8> to vector<4xi32>
  // CHECK: %[[B:.*]] = llvm.bitcast {{.*}} : vector<32xi8> to vector<8xi32>
  // CHECK: rocdl.smfmac.f32.32x32x64.fp8.bf8 %[[A]], %[[B]], {{.*}}, {{.*}}, 0, 0 : (vector<4xi32>, vector<8xi32>, vector<16xf32>, i32) -> vector<16xf32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x32x64, (f8E4M3FN, f8E5M2) -> f32>>, vector<16xf8E4M3FN>, i32, vector<32xf8E5M2>, vector<16xf32>) -> vector<16xf32>
  return %res : vector<16xf32>
}

// CHECK-LABEL: @smfmac_32x32x64_bf8_fp8
func.func @smfmac_32x32x64_bf8_fp8(%a: vector<16xf8E5M2>, %idx: i32, %b: vector<32xf8E4M3FN>, %c: vector<16xf32>) -> vector<16xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x32x64, (f8E5M2, f8E4M3FN) -> f32>>
  // CHECK: %[[A:.*]] = llvm.bitcast {{.*}} : vector<16xi8> to vector<4xi32>
  // CHECK: %[[B:.*]] = llvm.bitcast {{.*}} : vector<32xi8> to vector<8xi32>
  // CHECK: rocdl.smfmac.f32.32x32x64.bf8.fp8 %[[A]], %[[B]], {{.*}}, {{.*}}, 0, 0 : (vector<4xi32>, vector<8xi32>, vector<16xf32>, i32) -> vector<16xf32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x32x64, (f8E5M2, f8E4M3FN) -> f32>>, vector<16xf8E5M2>, i32, vector<32xf8E4M3FN>, vector<16xf32>) -> vector<16xf32>
  return %res : vector<16xf32>
}

// CHECK-LABEL: @smfmac_32x32x64_bf8_bf8
func.func @smfmac_32x32x64_bf8_bf8(%a: vector<16xf8E5M2>, %idx: i32, %b: vector<32xf8E5M2>, %c: vector<16xf32>) -> vector<16xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x32x64, (f8E5M2, f8E5M2) -> f32>>
  // CHECK: %[[A:.*]] = llvm.bitcast {{.*}} : vector<16xi8> to vector<4xi32>
  // CHECK: %[[B:.*]] = llvm.bitcast {{.*}} : vector<32xi8> to vector<8xi32>
  // CHECK: rocdl.smfmac.f32.32x32x64.bf8.bf8 %[[A]], %[[B]], {{.*}}, {{.*}}, 0, 0 : (vector<4xi32>, vector<8xi32>, vector<16xf32>, i32) -> vector<16xf32>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x32x64, (f8E5M2, f8E5M2) -> f32>>, vector<16xf8E5M2>, i32, vector<32xf8E5M2>, vector<16xf32>) -> vector<16xf32>
  return %res : vector<16xf32>
}

//===----------------------------------------------------------------------===//
// Metadata normalization (sparse_elem<8, i8>), cbsz/abid, and memref atom call
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @smfmac_meta_i8_zext
func.func @smfmac_meta_i8_zext(%a: vector<4xf16>, %idx: i8, %b: vector<8xf16>, %c: vector<4xf32>) -> vector<4xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32>>
  // CHECK: %[[I32:.*]] = llvm.zext %arg1 : i8 to i32
  // CHECK: rocdl.smfmac.f32.16x16x32.f16 {{.*}}, {{.*}}, {{.*}}, %[[I32]], 0, 0
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32>>, vector<4xf16>, i8, vector<8xf16>, vector<4xf32>) -> vector<4xf32>
  return %res : vector<4xf32>
}

// CHECK-LABEL: @smfmac_meta_v2i8_zext
func.func @smfmac_meta_v2i8_zext(%a: vector<8xf16>, %idx: vector<2xi8>, %b: vector<16xf16>, %c: vector<4xf32>) -> vector<4xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x64, (f16, f16) -> f32>>
  // CHECK: %[[I16:.*]] = llvm.bitcast %arg1 : vector<2xi8> to i16
  // CHECK: %[[I32:.*]] = llvm.zext %[[I16]] : i16 to i32
  // CHECK: rocdl.smfmac.f32.16x16x64.f16 {{.*}}, {{.*}}, {{.*}}, %[[I32]], 0, 0
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x64, (f16, f16) -> f32>>, vector<8xf16>, vector<2xi8>, vector<16xf16>, vector<4xf32>) -> vector<4xf32>
  return %res : vector<4xf32>
}

// CHECK-LABEL: @smfmac_meta_v4i8_bitcast
func.func @smfmac_meta_v4i8_bitcast(%a: vector<16xf8E4M3FN>, %idx: vector<4xi8>, %b: vector<32xf8E4M3FN>, %c: vector<4xf32>) -> vector<4xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32>>
  // CHECK: %[[I32:.*]] = llvm.bitcast %arg1 : vector<4xi8> to i32
  // CHECK: rocdl.smfmac.f32.16x16x128.fp8.fp8 {{.*}}, {{.*}}, {{.*}}, %[[I32]], 0, 0
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32>>, vector<16xf8E4M3FN>, vector<4xi8>, vector<32xf8E4M3FN>, vector<4xf32>) -> vector<4xf32>
  return %res : vector<4xf32>
}

// CHECK-LABEL: @smfmac_cbsz_abid
func.func @smfmac_cbsz_abid(%a: vector<4xf16>, %idx: i32, %b: vector<8xf16>, %c: vector<4xf32>) -> vector<4xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32, abid = 2>>
  // CHECK: rocdl.smfmac.f32.16x16x32.f16 {{.*}}, {{.*}}, {{.*}}, {{.*}}, 0, 2
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32, abid = 2>>, vector<4xf16>, i32, vector<8xf16>, vector<4xf32>) -> vector<4xf32>
  return %res : vector<4xf32>
}

// CHECK-LABEL: @smfmac_atom_call_memref_sparse_elem
// CHECK-SAME: (%[[D:.*]]: !llvm.ptr<5>, %[[A:.*]]: !llvm.ptr<5>, %[[IDX:.*]]: !llvm.ptr<5>, %[[B:.*]]: !llvm.ptr<5>, %[[C:.*]]: !llvm.ptr<5>)
func.func @smfmac_atom_call_memref_sparse_elem(
    %d: !fly.memref<f32, register, 4:1>,
    %a: !fly.memref<!fly.sparse_elem<2, f16>, register, 8:1>,
    %idx: !fly.memref<!fly.sparse_elem<8, i8>, register, 8:1>,
    %b: !fly.memref<f16, register, 8:1>,
    %c: !fly.memref<f32, register, 4:1>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32>>
  // CHECK: %[[A_VAL:.*]] = llvm.load %[[A]] : !llvm.ptr<5> -> vector<4xf16>
  // CHECK: %[[IDX_RAW:.*]] = llvm.load %[[IDX]] : !llvm.ptr<5> -> i8
  // CHECK: %[[B_VAL:.*]] = llvm.load %[[B]] : !llvm.ptr<5> -> vector<8xf16>
  // CHECK: %[[C_VAL:.*]] = llvm.load %[[C]] : !llvm.ptr<5> -> vector<4xf32>
  // CHECK: %[[IDX_I32:.*]] = llvm.zext %[[IDX_RAW]] : i8 to i32
  // CHECK: %[[RES:.*]] = rocdl.smfmac.f32.16x16x32.f16 %[[A_VAL]], %[[B_VAL]], %[[C_VAL]], %[[IDX_I32]], 0, 0
  // CHECK: llvm.store %[[RES]], %[[D]] : vector<4xf32>, !llvm.ptr<5>
  fly.mma_atom_call(%atom, %d, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32>>, !fly.memref<f32, register, 4:1>, !fly.memref<!fly.sparse_elem<2, f16>, register, 8:1>, !fly.memref<!fly.sparse_elem<8, i8>, register, 8:1>, !fly.memref<f16, register, 8:1>, !fly.memref<f32, register, 4:1>) -> ()
  return
}

// CHECK-LABEL: @smfmac_partial_ssa_memref_dst
// CHECK-SAME: (%[[D:.*]]: !llvm.ptr<5>, %[[A:.*]]: vector<4xf16>, %[[IDX:.*]]: !llvm.ptr<5>, %[[B:.*]]: vector<8xf16>, %[[C:.*]]: !llvm.ptr<5>)
func.func @smfmac_partial_ssa_memref_dst(
    %d: !fly.memref<f32, register, 4:1>,
    %a: vector<4xf16>,
    %idx: !fly.memref<!fly.sparse_elem<8, i8>, register, 8:1>,
    %b: vector<8xf16>,
    %c: !fly.memref<f32, register, 4:1>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32>>
  // CHECK: %[[IDX_RAW:.*]] = llvm.load %[[IDX]] : !llvm.ptr<5> -> i8
  // CHECK: %[[C_VAL:.*]] = llvm.load %[[C]] : !llvm.ptr<5> -> vector<4xf32>
  // CHECK: %[[IDX_I32:.*]] = llvm.zext %[[IDX_RAW]] : i8 to i32
  // CHECK: %[[RES:.*]] = rocdl.smfmac.f32.16x16x32.f16 %[[A]], %[[B]], %[[C_VAL]], %[[IDX_I32]], 0, 0
  // CHECK: llvm.store %[[RES]], %[[D]] : vector<4xf32>, !llvm.ptr<5>
  fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) dst = %d : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32>>, !fly.memref<f32, register, 4:1>, vector<4xf16>, !fly.memref<!fly.sparse_elem<8, i8>, register, 8:1>, vector<8xf16>, !fly.memref<f32, register, 4:1>) -> ()
  return
}
