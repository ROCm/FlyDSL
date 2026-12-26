// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors
// RUN: { %fly-opt --split-input-file --convert-fly-to-rocdl %s 2>&1 || true; } | FileCheck %s

// Verifier and lowering diagnostics for the gfx120x (RDNA4) SWMMAC atom type.

// -----

// CHECK: GFX120X SWMMAC requires M=N=16, got 32x16
func.func @bad_shape_mn(
    %a: !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<32x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>) {
  return
}

// -----

// Floating-point RDNA4 SWMMAC forms require K=32 (16x16x16 is dense WMMA, and
// 16x16x64 FP16/BF16 SWMMAC is gfx1250-only).
// CHECK: GFX120X SWMMAC floating-point forms require M=N=16, K=32, got 16x16x16
func.func @bad_fp_k16(
    %a: !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x16, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>) {
  return
}

// -----

// CHECK: GFX120X SWMMAC floating-point forms require M=N=16, K=32, got 16x16x64
func.func @bad_fp_k64(
    %a: !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x64, (bf16, bf16) -> f32, signA = false, signB = false, clamp = false>>) {
  return
}

// -----

// RDNA4 has no mixed F16/BF16 SWMMAC instruction.
// CHECK: unsupported GFX120X SWMMAC configuration: 16x16x32 with A='f16', B='bf16'
func.func @bad_mixed_16bit(
    %a: !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, bf16) -> f32, signA = false, signB = false, clamp = false>>) {
  return
}

// -----

// RDNA4 FP8/BF8 SWMMAC accumulates only to f32 (fp8 -> f16 is gfx1250-only).
// CHECK: unsupported GFX120X SWMMAC configuration: 16x16x32 with A='f8E4M3FN', B='f8E4M3FN', Acc='f16'
func.func @bad_fp8_f16_accumulator(
    %a: !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f8E4M3FN, f8E4M3FN) -> f16, signA = false, signB = false, clamp = false>>) {
  return
}

// -----

// RDNA4 16-bit SWMMAC accumulators must match the input type (no f16 -> bf16 or bf16 -> f16).
// CHECK: unsupported GFX120X SWMMAC configuration: 16x16x32 with A='f16', B='f16', Acc='bf16'
func.func @bad_cross_16bit_accumulator(
    %a: !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> bf16, signA = false, signB = false, clamp = false>>) {
  return
}

// -----

// Floating-point SWMMAC intrinsics take no sign/clamp operands.
// CHECK: GFX120X SWMMAC floating-point path does not accept signA/signB/clamp
func.func @bad_fp_sign_clamp(
    %a: !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (bf16, bf16) -> f32, signA = true, signB = false, clamp = false>>) {
  return
}

// -----

// CHECK: GFX120X SWMMAC IU8 requires K=32, got 16x16x16
func.func @bad_iu8_k16(
    %a: !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x16, (i8, i8) -> i32, signA = false, signB = false, clamp = false>>) {
  return
}

// -----

// CHECK: GFX120X SWMMAC IU8 requires K=32, got 16x16x64
func.func @bad_iu8_k64(
    %a: !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x64, (i8, i8) -> i32, signA = false, signB = false, clamp = false>>) {
  return
}

// -----

// CHECK: GFX120X SWMMAC IU4 requires K=32 or K=64, got 16x16x16
func.func @bad_iu4_k16(
    %a: !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x16, (i4, i4) -> i32, signA = false, signB = false, clamp = false>>) {
  return
}

// -----

// Integer intrinsics require a signless i32 accumulator.
// CHECK: unsupported GFX120X SWMMAC configuration
func.func @bad_iu4_acc_si32(
    %a: !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (i4, i4) -> si32, signA = false, signB = false, clamp = false>>) {
  return
}

// -----

// Integer intrinsics require a signless i32 accumulator.
// CHECK: unsupported GFX120X SWMMAC configuration
func.func @bad_iu4_acc_ui32(
    %a: !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (i4, i4) -> ui32, signA = false, signB = false, clamp = false>>) {
  return
}

// -----

// Missing sparse_index in A operand group must fail lowering cleanly.
// CHECK: GFX120X SWMMAC expects [a, sparse_index] for A and [b] for B
func.func @bad_missing_sparse_index(
    %a: vector<8xf16>,
    %b: vector<16xf16>,
    %c: vector<8xf32>) -> vector<8xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  %res = fly.mma_atom_call_ssa(%atom, %a, %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, vector<8xf16>, vector<16xf16>, vector<8xf32>) -> vector<8xf32>
  return %res : vector<8xf32>
}

// -----

// K=64 requires a full 32-bit selector operand (reject 16-bit vector<2xi8>).
// CHECK: GFX120X SWMMAC (K=64) expects a 32-bit sparse index operand
func.func @bad_k64_short_sparse_index(
    %a: vector<16xi4>,
    %idx: vector<2xi8>,
    %b: vector<32xi4>,
    %c: vector<8xi32>) -> vector<8xi32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x64, (i4, i4) -> i32, signA = true, signB = true, clamp = false>>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x64, (i4, i4) -> i32, signA = true, signB = true, clamp = false>>, vector<16xi4>, vector<2xi8>, vector<32xi4>, vector<8xi32>) -> vector<8xi32>
  return %res : vector<8xi32>
}

// -----

// Reject unsupported selector width (e.g. i8) on K=32.
// CHECK: GFX120X SWMMAC (K=32) expects a 16-bit or 32-bit sparse index operand
func.func @bad_k32_i8_sparse_index(
    %a: vector<8xf16>,
    %idx: i8,
    %b: vector<16xf16>,
    %c: vector<8xf32>) -> vector<8xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, vector<8xf16>, i8, vector<16xf16>, vector<8xf32>) -> vector<8xf32>
  return %res : vector<8xf32>
}

// -----

// Integer operand types must be signless i8/i4 (signedness is controlled by signA/signB).
// CHECK: unsupported GFX120X SWMMAC configuration
func.func @bad_iu8_ui8(
    %a: !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (ui8, ui8) -> i32, signA = false, signB = false, clamp = false>>) {
  return
}

// -----

// CHECK: unsupported GFX120X SWMMAC configuration
func.func @bad_iu4_si4(
    %a: !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x64, (si4, si4) -> i32, signA = true, signB = true, clamp = false>>) {
  return
}

// -----

// Reject floating-point vectors passed as sparse index operands.
// CHECK: GFX120X SWMMAC (K=32) expects a 16-bit or 32-bit sparse index operand
func.func @bad_float_vec_sparse_index(
    %a: vector<8xf16>,
    %idx: vector<2xf16>,
    %b: vector<16xf16>,
    %c: vector<8xf32>) -> vector<8xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, vector<8xf16>, vector<2xf16>, vector<16xf16>, vector<8xf32>) -> vector<8xf32>
  return %res : vector<8xf32>
}

// -----

// Reject multi-dimensional vector sparse index operands.
// CHECK: GFX120X SWMMAC (K=64) expects a 32-bit sparse index operand
func.func @bad_2d_vec_sparse_index(
    %a: vector<16xi4>,
    %idx: vector<2x2xi8>,
    %b: vector<32xi4>,
    %c: vector<8xi32>) -> vector<8xi32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x64, (i4, i4) -> i32, signA = true, signB = true, clamp = false>>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x64, (i4, i4) -> i32, signA = true, signB = true, clamp = false>>, vector<16xi4>, vector<2x2xi8>, vector<32xi4>, vector<8xi32>) -> vector<8xi32>
  return %res : vector<8xi32>
}

// -----

// Reject non-contiguous register memref sparse index in mma_atom_call (including stride-holed
// layouts whose cosize is divisible by sparsity 8 and matches 16/32 bits).
// CHECK: GFX120X SWMMAC sparse index register memref cannot be loaded/stored as a contiguous vector
func.func @bad_stride_hole_index_memref_cosize_div8(
    %d: !fly.memref<f32, register, 8:1>,
    %a: !fly.memref<!fly.sparse_elem<2, f16>, register, (8,2):(1,8)>,
    %idx: !fly.memref<!fly.sparse_elem<8, i8>, register, (8,3):(1,12)>,
    %b: !fly.memref<f16, register, (8,2):(1,8)>,
    %c: !fly.memref<f32, register, 8:1>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  fly.mma_atom_call(%atom, %d, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, !fly.memref<f32, register, 8:1>, !fly.memref<!fly.sparse_elem<2, f16>, register, (8,2):(1,8)>, !fly.memref<!fly.sparse_elem<8, i8>, register, (8,3):(1,12)>, !fly.memref<f16, register, (8,2):(1,8)>, !fly.memref<f32, register, 8:1>) -> ()
  return
}

// -----

// Reject stride-holed A register memref even when cosize=16 is divisible by sparsity 2.
// CHECK: GFX120X SWMMAC A register memref cannot be loaded/stored as a contiguous vector
func.func @bad_stride_hole_a_memref(
    %d: !fly.memref<f32, register, 8:1>,
    %a: !fly.memref<!fly.sparse_elem<2, f16>, register, (4,3):(1,6)>,
    %idx: !fly.memref<!fly.sparse_elem<8, i8>, register, (8,2):(1,8)>,
    %b: !fly.memref<f16, register, (8,2):(1,8)>,
    %c: !fly.memref<f32, register, 8:1>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  fly.mma_atom_call(%atom, %d, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, !fly.memref<f32, register, 8:1>, !fly.memref<!fly.sparse_elem<2, f16>, register, (4,3):(1,6)>, !fly.memref<!fly.sparse_elem<8, i8>, register, (8,2):(1,8)>, !fly.memref<f16, register, (8,2):(1,8)>, !fly.memref<f32, register, 8:1>) -> ()
  return
}

// -----

// Reject stride-holed B register memref.
// CHECK: GFX120X SWMMAC B register memref cannot be loaded/stored as a contiguous vector
func.func @bad_stride_hole_b_memref(
    %d: !fly.memref<f32, register, 8:1>,
    %a: !fly.memref<!fly.sparse_elem<2, f16>, register, (8,2):(1,8)>,
    %idx: !fly.memref<!fly.sparse_elem<8, i8>, register, (8,2):(1,8)>,
    %b: !fly.memref<f16, register, (8,2):(1,16)>,
    %c: !fly.memref<f32, register, 8:1>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  fly.mma_atom_call(%atom, %d, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, !fly.memref<f32, register, 8:1>, !fly.memref<!fly.sparse_elem<2, f16>, register, (8,2):(1,8)>, !fly.memref<!fly.sparse_elem<8, i8>, register, (8,2):(1,8)>, !fly.memref<f16, register, (8,2):(1,16)>, !fly.memref<f32, register, 8:1>) -> ()
  return
}

// -----

// Reject undersized A register memref (32 bits instead of 128 bits).
// CHECK: GFX120X SWMMAC A register memref bit-width mismatch: got 32 bits
func.func @bad_undersized_a_memref(
    %d: !fly.memref<f32, register, 8:1>,
    %a: !fly.memref<!fly.sparse_elem<2, f16>, register, 4:1>,
    %idx: !fly.memref<!fly.sparse_elem<8, i8>, register, (8,2):(1,8)>,
    %b: !fly.memref<f16, register, (8,2):(1,8)>,
    %c: !fly.memref<f32, register, 8:1>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  fly.mma_atom_call(%atom, %d, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, !fly.memref<f32, register, 8:1>, !fly.memref<!fly.sparse_elem<2, f16>, register, 4:1>, !fly.memref<!fly.sparse_elem<8, i8>, register, (8,2):(1,8)>, !fly.memref<f16, register, (8,2):(1,8)>, !fly.memref<f32, register, 8:1>) -> ()
  return
}

// -----

// Reject undersized B register memref (128 bits instead of 256 bits).
// CHECK: GFX120X SWMMAC B register memref bit-width mismatch: got 128 bits
func.func @bad_undersized_b_memref(
    %d: !fly.memref<f32, register, 8:1>,
    %a: !fly.memref<!fly.sparse_elem<2, f16>, register, (8,2):(1,8)>,
    %idx: !fly.memref<!fly.sparse_elem<8, i8>, register, (8,2):(1,8)>,
    %b: !fly.memref<f16, register, 8:1>,
    %c: !fly.memref<f32, register, 8:1>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  fly.mma_atom_call(%atom, %d, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, !fly.memref<f32, register, 8:1>, !fly.memref<!fly.sparse_elem<2, f16>, register, (8,2):(1,8)>, !fly.memref<!fly.sparse_elem<8, i8>, register, (8,2):(1,8)>, !fly.memref<f16, register, 8:1>, !fly.memref<f32, register, 8:1>) -> ()
  return
}

// -----

// Reject undersized C register memref (128 bits instead of 256 bits).
// CHECK: GFX120X SWMMAC C register memref bit-width mismatch: got 128 bits
func.func @bad_undersized_c_memref(
    %d: !fly.memref<f32, register, 8:1>,
    %a: !fly.memref<!fly.sparse_elem<2, f16>, register, (8,2):(1,8)>,
    %idx: !fly.memref<!fly.sparse_elem<8, i8>, register, (8,2):(1,8)>,
    %b: !fly.memref<f16, register, (8,2):(1,8)>,
    %c: !fly.memref<f32, register, 4:1>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  fly.mma_atom_call(%atom, %d, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, !fly.memref<f32, register, 8:1>, !fly.memref<!fly.sparse_elem<2, f16>, register, (8,2):(1,8)>, !fly.memref<!fly.sparse_elem<8, i8>, register, (8,2):(1,8)>, !fly.memref<f16, register, (8,2):(1,8)>, !fly.memref<f32, register, 4:1>) -> ()
  return
}

// -----

// Reject undersized D register memref (including partial-SSA `dst = %d`).
// CHECK: GFX120X SWMMAC D register memref bit-width mismatch: got 128 bits
func.func @bad_undersized_d_memref_partial_ssa(
    %d: !fly.memref<f32, register, 4:1>,
    %a: vector<8xf16>,
    %idx: vector<2xi8>,
    %b: vector<16xf16>,
    %c: vector<8xf32>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) dst = %d : (!fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, !fly.memref<f32, register, 4:1>, vector<8xf16>, vector<2xi8>, vector<16xf16>, vector<8xf32>) -> ()
  return
}

// -----

// Reject undersized E (sparse index) register memref (8 bits instead of 16 or 32 bits on K=32).
// CHECK: GFX120X SWMMAC (K=32) sparse index register memref bit-width mismatch: got 8 bits
func.func @bad_undersized_e_memref(
    %d: !fly.memref<f32, register, 8:1>,
    %a: !fly.memref<!fly.sparse_elem<2, f16>, register, (8,2):(1,8)>,
    %idx: !fly.memref<!fly.sparse_elem<8, i8>, register, 8:1>,
    %b: !fly.memref<f16, register, (8,2):(1,8)>,
    %c: !fly.memref<f32, register, 8:1>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  fly.mma_atom_call(%atom, %d, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, !fly.memref<f32, register, 8:1>, !fly.memref<!fly.sparse_elem<2, f16>, register, (8,2):(1,8)>, !fly.memref<!fly.sparse_elem<8, i8>, register, 8:1>, !fly.memref<f16, register, (8,2):(1,8)>, !fly.memref<f32, register, 8:1>) -> ()
  return
}

// -----

// Reject `i1` index vectors in SSA form (K=32 `vector<16xi1>` and K=64 `vector<32xi1>`) and register memref form.
// CHECK: GFX120X SWMMAC (K=32) expects a 16-bit or 32-bit sparse index operand
func.func @bad_i1_vec_k32_sparse_index(
    %a: vector<8xf16>,
    %idx: vector<16xi1>,
    %b: vector<16xf16>,
    %c: vector<8xf32>) -> vector<8xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, vector<8xf16>, vector<16xi1>, vector<16xf16>, vector<8xf32>) -> vector<8xf32>
  return %res : vector<8xf32>
}

// -----

// CHECK: GFX120X SWMMAC (K=64) expects a 32-bit sparse index operand
func.func @bad_i1_vec_k64_sparse_index(
    %a: vector<16xi4>,
    %idx: vector<32xi1>,
    %b: vector<32xi4>,
    %c: vector<8xi32>) -> vector<8xi32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x64, (i4, i4) -> i32, signA = true, signB = true, clamp = false>>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x64, (i4, i4) -> i32, signA = true, signB = true, clamp = false>>, vector<16xi4>, vector<32xi1>, vector<32xi4>, vector<8xi32>) -> vector<8xi32>
  return %res : vector<8xi32>
}

// -----

// CHECK: GFX120X SWMMAC (K=32) expects a 16-bit or 32-bit sparse index operand
func.func @bad_i1_memref_sparse_index(
    %d: !fly.memref<f32, register, 8:1>,
    %a: !fly.memref<!fly.sparse_elem<2, f16>, register, (8,2):(1,8)>,
    %idx: !fly.memref<i1, register, 16:1>,
    %b: !fly.memref<f16, register, (8,2):(1,8)>,
    %c: !fly.memref<f32, register, 8:1>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>
  fly.mma_atom_call(%atom, %d, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>, !fly.memref<f32, register, 8:1>, !fly.memref<!fly.sparse_elem<2, f16>, register, (8,2):(1,8)>, !fly.memref<i1, register, 16:1>, !fly.memref<f16, register, (8,2):(1,8)>, !fly.memref<f32, register, 8:1>) -> ()
  return
}
