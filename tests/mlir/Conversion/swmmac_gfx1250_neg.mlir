// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors
// RUN: { %fly-opt --split-input-file --convert-fly-to-rocdl %s 2>&1 || true; } | FileCheck %s

// Verifier and lowering diagnostics for GFX1250 SWMMAC atom types.

// -----

// CHECK: GFX1250 SWMMAC requires M=N=16, got 32x16
func.func @bad_shape_mn(
    %a: !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<32x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>) {
  return
}

// -----

// CHECK: GFX1250 SWMMAC f16/bf16 forms require M=N=16, K=64, got 16x16x32
func.func @bad_f16_k32(
    %a: !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>) {
  return
}

// -----

// CHECK: GFX1250 SWMMAC fp8/bf8/iu8 forms require M=N=16, K=128, got 16x16x64
func.func @bad_fp8_k64(
    %a: !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f8E4M3FN, f8E4M3FN) -> f32, signA = false, signB = false, clamp = false>>) {
  return
}

// -----

// GFX1250 supports OCP FP8 only (no FNUZ).
// CHECK: unsupported GFX1250 SWMMAC configuration
func.func @bad_fnuz_fp8(
    %a: !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E4M3FNUZ, f8E4M3FNUZ) -> f32, signA = false, signB = false, clamp = false>>) {
  return
}

// -----

// CHECK: GFX1250 SWMMAC floating-point path does not accept signA/signB/clamp
func.func @bad_fp_sign_clamp(
    %a: !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = true, signB = false, clamp = false>>) {
  return
}

// -----

// CHECK: unsupported GFX1250 SWMMAC configuration
func.func @bad_iu8_acc_si32(
    %a: !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (i8, i8) -> si32, signA = true, signB = true, clamp = false>>) {
  return
}

// -----

// CHECK: GFX1250 SWMMAC expects [a, sparse_index] for A and [b] for B
func.func @bad_missing_sparse_index(
    %a: vector<16xf16>,
    %b: vector<32xf16>,
    %c: vector<8xf32>) -> vector<8xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  %res = fly.mma_atom_call_ssa(%atom, %a, %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, vector<16xf16>, vector<32xf16>, vector<8xf32>) -> vector<8xf32>
  return %res : vector<8xf32>
}

// -----

// K=128 requires a full 64-bit sparse index operand; reject 32-bit i32 to prevent silent truncation.
// CHECK: GFX1250 SWMMAC (K=128) expects a 64-bit sparse index operand
func.func @bad_k128_i32_index(
    %a: vector<32xf8E4M3FN>,
    %idx: i32,
    %b: vector<64xf8E4M3FN>,
    %c: vector<8xf32>) -> vector<8xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, signA = false, signB = false, clamp = false>>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, signA = false, signB = false, clamp = false>>, vector<32xf8E4M3FN>, i32, vector<64xf8E4M3FN>, vector<8xf32>) -> vector<8xf32>
  return %res : vector<8xf32>
}

// -----

// Integer operand types must be signless i8 (signedness is controlled by signA/signB).
// CHECK: unsupported GFX1250 SWMMAC configuration
func.func @bad_iu8_ui8(
    %a: !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (ui8, ui8) -> i32, signA = false, signB = false, clamp = false>>) {
  return
}

// -----

// GFX1250 SWMMAC does not have an iu4 instruction.
// CHECK: unsupported GFX1250 SWMMAC configuration
func.func @bad_iu4(
    %a: !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (i4, i4) -> i32, signA = true, signB = true, clamp = false>>) {
  return
}

// -----

// GFX1250 FP8/BF8 SWMMAC accumulates to f32 or f16, not bf16.
// CHECK: unsupported GFX1250 SWMMAC configuration
func.func @bad_fp8_bf16_acc(
    %a: !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E4M3FN, f8E4M3FN) -> bf16, signA = false, signB = false, clamp = false>>) {
  return
}

// -----

// Mixed f16 and bf16 inputs are unsupported.
// CHECK: unsupported GFX1250 SWMMAC configuration
func.func @bad_mixed_f16_bf16(
    %a: !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, bf16) -> f32, signA = false, signB = false, clamp = false>>) {
  return
}

// -----

// K=64 requires exactly 32-bit signless integer sparse index; reject i16, i64, and float vectors.
// CHECK: GFX1250 SWMMAC (K=64) expects a 32-bit sparse index operand
func.func @bad_k64_i16_index(
    %a: vector<16xf16>,
    %idx: i16,
    %b: vector<32xf16>,
    %c: vector<8xf32>) -> vector<8xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, vector<16xf16>, i16, vector<32xf16>, vector<8xf32>) -> vector<8xf32>
  return %res : vector<8xf32>
}

// -----

// CHECK: GFX1250 SWMMAC (K=64) expects a 32-bit sparse index operand
func.func @bad_k64_float_vec_index(
    %a: vector<16xf16>,
    %idx: vector<2xf16>,
    %b: vector<32xf16>,
    %c: vector<8xf32>) -> vector<8xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, vector<16xf16>, vector<2xf16>, vector<32xf16>, vector<8xf32>) -> vector<8xf32>
  return %res : vector<8xf32>
}

// -----

// Reject interleaved (K/4, 2) make_fragment_A metadata layout on GFX1250 (rank 2 and rank 3).
// CHECK: GFX1250 SWMMAC metadata fragment has interleaved A layout
func.func @bad_interleaved_a_layout_metadata(
    %d: !fly.memref<f32, register, 8:1>,
    %a: !fly.memref<!fly.sparse_elem<2, f16>, register, (16,2):(1,16)>,
    %idx: !fly.memref<!fly.sparse_elem<8, i8>, register, (16,2):(1,16)>,
    %b: !fly.memref<f16, register, (16,2):(1,16)>,
    %c: !fly.memref<f32, register, 8:1>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  fly.mma_atom_call(%atom, %d, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, !fly.memref<f32, register, 8:1>, !fly.memref<!fly.sparse_elem<2, f16>, register, (16,2):(1,16)>, !fly.memref<!fly.sparse_elem<8, i8>, register, (16,2):(1,16)>, !fly.memref<f16, register, (16,2):(1,16)>, !fly.memref<f32, register, 8:1>) -> ()
  return
}

// -----

// Reject unsliced rank-3 partition_A + make_fragment_like metadata layout ((16,2),1,1).
// CHECK: GFX1250 SWMMAC metadata fragment has interleaved A layout
func.func @bad_interleaved_a_layout_metadata_rank3(
    %d: !fly.memref<f32, register, 8:1>,
    %a: !fly.memref<!fly.sparse_elem<2, f16>, register, ((16,2),1,1):((1,16),0,0)>,
    %idx: !fly.memref<!fly.sparse_elem<8, i8>, register, ((16,2),1,1):((1,16),0,0)>,
    %b: !fly.memref<f16, register, ((16,2),1,1):((1,16),0,0)>,
    %c: !fly.memref<f32, register, (8,1,1):(1,0,0)>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  fly.mma_atom_call(%atom, %d, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, !fly.memref<f32, register, 8:1>, !fly.memref<!fly.sparse_elem<2, f16>, register, ((16,2),1,1):((1,16),0,0)>, !fly.memref<!fly.sparse_elem<8, i8>, register, ((16,2),1,1):((1,16),0,0)>, !fly.memref<f16, register, ((16,2),1,1):((1,16),0,0)>, !fly.memref<f32, register, (8,1,1):(1,0,0)>) -> ()
  return
}

// -----

// Reject i1 index vectors on K=64 and K=128.
// CHECK: GFX1250 SWMMAC (K=64) expects a 32-bit sparse index operand
func.func @bad_k64_i1_vec_index(
    %a: vector<16xf16>,
    %idx: vector<32xi1>,
    %b: vector<32xf16>,
    %c: vector<8xf32>) -> vector<8xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, vector<16xf16>, vector<32xi1>, vector<32xf16>, vector<8xf32>) -> vector<8xf32>
  return %res : vector<8xf32>
}

// -----

// CHECK: GFX1250 SWMMAC (K=128) expects a 64-bit sparse index operand
func.func @bad_k128_i1_vec_index(
    %a: vector<32xf8E4M3FN>,
    %idx: vector<64xi1>,
    %b: vector<64xf8E4M3FN>,
    %c: vector<8xf32>) -> vector<8xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, signA = false, signB = false, clamp = false>>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, signA = false, signB = false, clamp = false>>, vector<32xf8E4M3FN>, vector<64xi1>, vector<64xf8E4M3FN>, vector<8xf32>) -> vector<8xf32>
  return %res : vector<8xf32>
}

// -----

// Reject non-contiguous stride-holed register memrefs even when cosize % sparsity == 0.
// CHECK: GFX1250 SWMMAC A register memref cannot be loaded/stored as a contiguous vector
func.func @bad_stride_hole_a_memref(
    %d: !fly.memref<f32, register, 8:1>,
    %a: !fly.memref<!fly.sparse_elem<2, f16>, register, (16,2):(1,32)>,
    %idx: !fly.memref<!fly.sparse_elem<8, i8>, register, 32:1>,
    %b: !fly.memref<f16, register, 32:1>,
    %c: !fly.memref<f32, register, 8:1>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  fly.mma_atom_call(%atom, %d, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, !fly.memref<f32, register, 8:1>, !fly.memref<!fly.sparse_elem<2, f16>, register, (16,2):(1,32)>, !fly.memref<!fly.sparse_elem<8, i8>, register, 32:1>, !fly.memref<f16, register, 32:1>, !fly.memref<f32, register, 8:1>) -> ()
  return
}

// -----

// CHECK: GFX1250 SWMMAC B register memref cannot be loaded/stored as a contiguous vector
func.func @bad_stride_hole_b_memref(
    %d: !fly.memref<f32, register, 8:1>,
    %a: !fly.memref<!fly.sparse_elem<2, f16>, register, 32:1>,
    %idx: !fly.memref<!fly.sparse_elem<8, i8>, register, 32:1>,
    %b: !fly.memref<f16, register, (16,2):(1,32)>,
    %c: !fly.memref<f32, register, 8:1>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  fly.mma_atom_call(%atom, %d, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, !fly.memref<f32, register, 8:1>, !fly.memref<!fly.sparse_elem<2, f16>, register, 32:1>, !fly.memref<!fly.sparse_elem<8, i8>, register, 32:1>, !fly.memref<f16, register, (16,2):(1,32)>, !fly.memref<f32, register, 8:1>) -> ()
  return
}

// -----

// cosize((8,4):(1,16)) == 56 (divisible by 8), non-interleaved shape, but layout has stride holes.
// CHECK: GFX1250 SWMMAC sparse index register memref cannot be loaded/stored as a contiguous vector
func.func @bad_stride_hole_index_memref(
    %d: !fly.memref<f32, register, 8:1>,
    %a: !fly.memref<!fly.sparse_elem<2, f16>, register, 32:1>,
    %idx: !fly.memref<!fly.sparse_elem<8, i8>, register, (8,4):(1,16)>,
    %b: !fly.memref<f16, register, 32:1>,
    %c: !fly.memref<f32, register, 8:1>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  fly.mma_atom_call(%atom, %d, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, !fly.memref<f32, register, 8:1>, !fly.memref<!fly.sparse_elem<2, f16>, register, 32:1>, !fly.memref<!fly.sparse_elem<8, i8>, register, (8,4):(1,16)>, !fly.memref<f16, register, 32:1>, !fly.memref<f32, register, 8:1>) -> ()
  return
}

// -----

// Reject undersized contiguous register memrefs on A, C, D, and E.
// CHECK: GFX1250 SWMMAC A register memref {{.*}} has 32 physical bits, expected 256 bits
func.func @bad_undersized_a_memref(
    %d: !fly.memref<f32, register, 8:1>,
    %a: !fly.memref<!fly.sparse_elem<2, f16>, register, 4:1>,
    %idx: !fly.memref<!fly.sparse_elem<8, i8>, register, 32:1>,
    %b: !fly.memref<f16, register, 32:1>,
    %c: !fly.memref<f32, register, 8:1>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  fly.mma_atom_call(%atom, %d, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, !fly.memref<f32, register, 8:1>, !fly.memref<!fly.sparse_elem<2, f16>, register, 4:1>, !fly.memref<!fly.sparse_elem<8, i8>, register, 32:1>, !fly.memref<f16, register, 32:1>, !fly.memref<f32, register, 8:1>) -> ()
  return
}

// -----

// CHECK: GFX1250 SWMMAC C register memref {{.*}} has 128 physical bits, expected 256 bits
func.func @bad_undersized_c_memref(
    %d: !fly.memref<f32, register, 8:1>,
    %a: !fly.memref<!fly.sparse_elem<2, f16>, register, 32:1>,
    %idx: !fly.memref<!fly.sparse_elem<8, i8>, register, 32:1>,
    %b: !fly.memref<f16, register, 32:1>,
    %c: !fly.memref<f32, register, 4:1>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  fly.mma_atom_call(%atom, %d, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, !fly.memref<f32, register, 8:1>, !fly.memref<!fly.sparse_elem<2, f16>, register, 32:1>, !fly.memref<!fly.sparse_elem<8, i8>, register, 32:1>, !fly.memref<f16, register, 32:1>, !fly.memref<f32, register, 4:1>) -> ()
  return
}

// -----

// CHECK: GFX1250 SWMMAC D register memref {{.*}} has 128 physical bits, expected 256 bits
func.func @bad_undersized_d_memref_partial_ssa(
    %d: !fly.memref<f32, register, 4:1>,
    %a: vector<16xf16>,
    %idx: i32,
    %b: vector<32xf16>,
    %c: vector<8xf32>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) dst = %d : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, !fly.memref<f32, register, 4:1>, vector<16xf16>, i32, vector<32xf16>, vector<8xf32>) -> ()
  return
}

// -----

// CHECK: GFX1250 SWMMAC sparse index register memref {{.*}} has 16 physical bits, expected 32 bits
func.func @bad_undersized_index_memref(
    %d: !fly.memref<f32, register, 8:1>,
    %a: !fly.memref<!fly.sparse_elem<2, f16>, register, 32:1>,
    %idx: !fly.memref<!fly.sparse_elem<8, i8>, register, 16:1>,
    %b: !fly.memref<f16, register, 32:1>,
    %c: !fly.memref<f32, register, 8:1>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  fly.mma_atom_call(%atom, %d, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, !fly.memref<f32, register, 8:1>, !fly.memref<!fly.sparse_elem<2, f16>, register, 32:1>, !fly.memref<!fly.sparse_elem<8, i8>, register, 16:1>, !fly.memref<f16, register, 32:1>, !fly.memref<f32, register, 8:1>) -> ()
  return
}

// -----

// CHECK: GFX1250 SWMMAC register memref must not have a swizzle
func.func @bad_swizzled_register_memref_c(
    %d: !fly.memref<f32, register, 8:1>,
    %a: !fly.memref<!fly.sparse_elem<2, f16>, register, 32:1>,
    %idx: !fly.memref<!fly.sparse_elem<8, i8>, register, 32:1>,
    %b: !fly.memref<f16, register, 32:1>,
    %c: !fly.memref<f32, register, 8:1, align<16>, S<1,2,1>>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  fly.mma_atom_call(%atom, %d, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, !fly.memref<f32, register, 8:1>, !fly.memref<!fly.sparse_elem<2, f16>, register, 32:1>, !fly.memref<!fly.sparse_elem<8, i8>, register, 32:1>, !fly.memref<f16, register, 32:1>, !fly.memref<f32, register, 8:1, align<16>, S<1,2,1>>) -> ()
  return
}

// -----

// CHECK: GFX1250 SWMMAC D register memref must not have a swizzle
func.func @bad_swizzled_register_memref_dst_ssa(
    %d: !fly.memref<f32, register, 8:1, align<16>, S<1,2,1>>,
    %a: vector<16xf16>,
    %idx: i32,
    %b: vector<32xf16>,
    %c: vector<8xf32>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) dst = %d : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, !fly.memref<f32, register, 8:1, align<16>, S<1,2,1>>, vector<16xf16>, i32, vector<32xf16>, vector<8xf32>) -> ()
  return
}

// -----

// CHECK: GFX1250 SWMMAC sparse index register memref requires byte-aligned element width (>= 8 bits)
func.func @bad_i4_memref_index(
    %d: !fly.memref<f32, register, 8:1>,
    %a: !fly.memref<!fly.sparse_elem<2, f16>, register, 32:1>,
    %idx: !fly.memref<i4, register, 8:1>,
    %b: !fly.memref<f16, register, 32:1>,
    %c: !fly.memref<f32, register, 8:1>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  fly.mma_atom_call(%atom, %d, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, !fly.memref<f32, register, 8:1>, !fly.memref<!fly.sparse_elem<2, f16>, register, 32:1>, !fly.memref<i4, register, 8:1>, !fly.memref<f16, register, 32:1>, !fly.memref<f32, register, 8:1>) -> ()
  return
}

// -----

// CHECK: GFX1250 SWMMAC (K=64) expects a 32-bit sparse index operand
func.func @bad_i4_vec8_index(
    %a: vector<16xf16>,
    %idx: vector<8xi4>,
    %b: vector<32xf16>,
    %c: vector<8xf32>) -> vector<8xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  %d = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.swmmac<16x16x64, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, vector<16xf16>, vector<8xi4>, vector<32xf16>, vector<8xf32>) -> vector<8xf32>
  return %d : vector<8xf32>
}
