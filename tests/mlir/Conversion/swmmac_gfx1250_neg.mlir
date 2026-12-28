// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors
// RUN: { %fly-opt --split-input-file --convert-fly-to-rocdl %s 2>&1 || true; } | FileCheck %s

// Verifier and lowering diagnostics for GFX1250 SWMMAC atom types.

// -----

// CHECK: error: GFX1250 SWMMAC requires M=N=16, got 32x16
func.func @bad_shape_mn(
    %a: !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<32x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>) {
  return
}

// -----

// CHECK: error: GFX1250 SWMMAC f16/bf16 forms require M=N=16, K=64, got 16x16x32
func.func @bad_f16_k32(
    %a: !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>) {
  return
}

// -----

// CHECK: error: GFX1250 SWMMAC fp8/bf8/iu8 forms require M=N=16, K=128, got 16x16x64
func.func @bad_fp8_k64(
    %a: !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f8E4M3FN, f8E4M3FN) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>) {
  return
}

// -----

// CHECK: error: GFX1250 SWMMAC floating-point path does not accept signA/signB/clamp
func.func @bad_fp_sign_clamp(
    %a: !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = true, signB = false, clamp = false, reuseA = false, reuseB = false>>) {
  return
}

// -----

// GFX1250 supports OCP FP8 only (no FNUZ).
// CHECK: error: unsupported GFX1250 SWMMAC configuration: 16x16x128 with A='f8E4M3FNUZ', B='f8E4M3FNUZ', Acc='f32'
func.func @bad_fnuz_fp8(
    %a: !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E4M3FNUZ, f8E4M3FNUZ) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>) {
  return
}

// -----

// Mixed f16 and bf16 inputs are unsupported.
// CHECK: error: unsupported GFX1250 SWMMAC configuration: 16x16x64 with A='f16', B='bf16', Acc='f32'
func.func @bad_mixed_f16_bf16(
    %a: !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, bf16) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>) {
  return
}

// -----

// Integer intrinsics require signless i8 operands and signless i32 accumulator.
// CHECK: error: unsupported GFX1250 SWMMAC configuration: 16x16x128 with A='i8', B='i8', Acc='si32'
func.func @bad_iu8_acc_si32(
    %a: !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (i8, i8) -> si32, signA = true, signB = true, clamp = false, reuseA = false, reuseB = false>>) {
  return
}

// -----

// CHECK: error: GFX1250 SWMMAC expects [a, sparse_index] for A and [b] for B
func.func @bad_missing_sparse_index(
    %a: vector<16xf16>,
    %b: vector<32xf16>,
    %c: vector<8xf32>) -> vector<8xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>
  %res = fly.mma_atom_call_ssa(%atom, %a, %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>, vector<16xf16>, vector<32xf16>, vector<8xf32>) -> vector<8xf32>
  return %res : vector<8xf32>
}

// -----

// K=128 requires a full 64-bit sparse index operand; reject 32-bit i32 to prevent silent truncation.
// CHECK: error: GFX1250 SWMMAC (K=128) expects a 64-bit sparse index operand (signless integer or 1-D vector), got 'i32'
func.func @bad_k128_i32_index(
    %a: vector<32xf8E4M3FN>,
    %idx: i32,
    %b: vector<64xf8E4M3FN>,
    %c: vector<8xf32>) -> vector<8xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>, vector<32xf8E4M3FN>, i32, vector<64xf8E4M3FN>, vector<8xf32>) -> vector<8xf32>
  return %res : vector<8xf32>
}

// -----

// Sparse index vectors must use byte-aligned signless integer elements (not floats or sub-byte ints).
// CHECK: error: GFX1250 SWMMAC (K=64) expects a 32-bit sparse index operand (signless integer or 1-D vector), got 'vector<2xf16>'
func.func @bad_k64_float_vec_index(
    %a: vector<16xf16>,
    %idx: vector<2xf16>,
    %b: vector<32xf16>,
    %c: vector<8xf32>) -> vector<8xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>, vector<16xf16>, vector<2xf16>, vector<32xf16>, vector<8xf32>) -> vector<8xf32>
  return %res : vector<8xf32>
}

// -----

// Reject interleaved (K/4, 2) make_fragment_A metadata layout on GFX1250.
// CHECK: error: GFX1250 SWMMAC metadata fragment has interleaved A layout #fly<layout(16,2):(1,16)>
func.func @bad_interleaved_a_layout_metadata(
    %d: !fly.memref<f32, register, 8:1>,
    %a: !fly.memref<!fly.sparse_elem<2, f16>, register, (16,2):(1,16)>,
    %idx: !fly.memref<!fly.sparse_elem<8, i8>, register, (16,2):(1,16)>,
    %b: !fly.memref<f16, register, (16,2):(1,16)>,
    %c: !fly.memref<f32, register, 8:1>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>
  fly.mma_atom_call(%atom, %d, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>, !fly.memref<f32, register, 8:1>, !fly.memref<!fly.sparse_elem<2, f16>, register, (16,2):(1,16)>, !fly.memref<!fly.sparse_elem<8, i8>, register, (16,2):(1,16)>, !fly.memref<f16, register, (16,2):(1,16)>, !fly.memref<f32, register, 8:1>) -> ()
  return
}

// -----

// Reject non-contiguous stride-holed register memrefs even when cosize % sparsity == 0.
// CHECK: error: GFX1250 SWMMAC sparse index register memref cannot be loaded/stored as a contiguous vector: '!fly.memref<!fly.sparse_elem<8, i8>, register, (8,4):(1,16)>'
func.func @bad_stride_hole_index_memref(
    %d: !fly.memref<f32, register, 8:1>,
    %a: !fly.memref<!fly.sparse_elem<2, f16>, register, 32:1>,
    %idx: !fly.memref<!fly.sparse_elem<8, i8>, register, (8,4):(1,16)>,
    %b: !fly.memref<f16, register, 32:1>,
    %c: !fly.memref<f32, register, 8:1>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>
  fly.mma_atom_call(%atom, %d, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>, !fly.memref<f32, register, 8:1>, !fly.memref<!fly.sparse_elem<2, f16>, register, 32:1>, !fly.memref<!fly.sparse_elem<8, i8>, register, (8,4):(1,16)>, !fly.memref<f16, register, 32:1>, !fly.memref<f32, register, 8:1>) -> ()
  return
}

// -----

// Reject swizzled register memrefs via RegMem2SSAType.
// CHECK: error: GFX1250 SWMMAC C register memref cannot be loaded/stored as a contiguous vector: '!fly.memref<f32, register, 8:1, align<16>, S<1,2,1>>'
func.func @bad_swizzled_register_memref_c(
    %d: !fly.memref<f32, register, 8:1>,
    %a: !fly.memref<!fly.sparse_elem<2, f16>, register, 32:1>,
    %idx: !fly.memref<!fly.sparse_elem<8, i8>, register, 32:1>,
    %b: !fly.memref<f16, register, 32:1>,
    %c: !fly.memref<f32, register, 8:1, align<16>, S<1,2,1>>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>
  fly.mma_atom_call(%atom, %d, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false, reuseA = false, reuseB = false>>, !fly.memref<f32, register, 8:1>, !fly.memref<!fly.sparse_elem<2, f16>, register, 32:1>, !fly.memref<!fly.sparse_elem<8, i8>, register, 32:1>, !fly.memref<f16, register, 32:1>, !fly.memref<f32, register, 8:1, align<16>, S<1,2,1>>) -> ()
  return
}
