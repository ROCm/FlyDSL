// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors
// RUN: { %fly-opt --split-input-file --convert-fly-to-rocdl %s 2>&1 || true; } | FileCheck %s

// Verifier and lowering diagnostics for the gfx120x (RDNA4) SWMMAC atom type.

// -----

// CHECK-LABEL: error: GFX120X SWMMAC requires M=N=16, got 32x16
func.func @bad_shape_mn(
    %a: !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<32x16x32, (f16, f16) -> f32, signA = false, signB = false, clamp = false>>) {
  return
}

// -----

// Floating-point RDNA4 SWMMAC forms require K=32 (16x16x16 is dense WMMA, and
// 16x16x64 FP16/BF16 SWMMAC is gfx1250-only).
// CHECK-LABEL: error: GFX120X SWMMAC floating-point forms require M=N=16, K=32, got 16x16x64
func.func @bad_fp_k64(
    %a: !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x64, (bf16, bf16) -> f32, signA = false, signB = false, clamp = false>>) {
  return
}

// -----

// RDNA4 has no mixed F16/BF16 SWMMAC instruction.
// CHECK-LABEL: error: unsupported GFX120X SWMMAC configuration: 16x16x32 with A='f16', B='bf16'
func.func @bad_mixed_16bit(
    %a: !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f16, bf16) -> f32, signA = false, signB = false, clamp = false>>) {
  return
}

// -----

// RDNA4 FP8/BF8 SWMMAC accumulates only to f32 (fp8 -> f16 is gfx1250-only).
// CHECK-LABEL: error: unsupported GFX120X SWMMAC configuration: 16x16x32 with A='f8E4M3FN', B='f8E4M3FN', Acc='f16'
func.func @bad_fp8_f16_accumulator(
    %a: !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (f8E4M3FN, f8E4M3FN) -> f16, signA = false, signB = false, clamp = false>>) {
  return
}

// -----

// Floating-point SWMMAC intrinsics take no sign/clamp operands.
// CHECK-LABEL: error: GFX120X SWMMAC floating-point path does not accept signA/signB/clamp
func.func @bad_fp_sign_clamp(
    %a: !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (bf16, bf16) -> f32, signA = true, signB = false, clamp = false>>) {
  return
}

// -----

// CHECK-LABEL: error: GFX120X SWMMAC IU8 requires K=32, got 16x16x16
func.func @bad_iu8_k16(
    %a: !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x16, (i8, i8) -> i32, signA = false, signB = false, clamp = false>>) {
  return
}

// -----

// CHECK-LABEL: error: GFX120X SWMMAC IU4 requires K=32 or K=64, got 16x16x16
func.func @bad_iu4_k16(
    %a: !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x16, (i4, i4) -> i32, signA = false, signB = false, clamp = false>>) {
  return
}

// -----

// Integer intrinsics require a signless i32 accumulator.
// CHECK-LABEL: error: unsupported GFX120X SWMMAC configuration: 16x16x32 with A='i4', B='i4', Acc='si32'
func.func @bad_iu4_acc_si32(
    %a: !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (i4, i4) -> si32, signA = false, signB = false, clamp = false>>) {
  return
}

// -----

// Integer operand types must be signless i8/i4 (signedness is controlled by signA/signB).
// CHECK-LABEL: error: unsupported GFX120X SWMMAC configuration: 16x16x32 with A='ui8', B='ui8', Acc='i32'
func.func @bad_iu8_ui8(
    %a: !fly.mma_atom<!fly_rocdl.gfx120x.swmmac<16x16x32, (ui8, ui8) -> i32, signA = false, signB = false, clamp = false>>) {
  return
}

// -----

// Missing sparse_index in A operand group must fail lowering cleanly.
// CHECK-LABEL: error: GFX120X SWMMAC expects [a, sparse_index] for A and [b] for B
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
// CHECK-LABEL: error: GFX120X SWMMAC (K=64) expects a 32-bit sparse index operand (signless >=8-bit integer or 1-D vector), got 'vector<2xi8>'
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

// Reject floating-point vectors passed as sparse index operands.
// CHECK-LABEL: error: GFX120X SWMMAC (K=32) expects a 16-bit or 32-bit sparse index operand (signless >=8-bit integer or 1-D vector), got 'vector<2xf16>'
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

// Reject stride-holed register memrefs even when cosize is divisible by sparsity.
// CHECK-LABEL: error: GFX120X SWMMAC A register memref cannot be loaded/stored as a contiguous vector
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

// Reject undersized operand register memref (32 bits instead of 128 bits).
// CHECK-LABEL: error: GFX120X SWMMAC A register memref bit-width mismatch: got 32 bits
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
