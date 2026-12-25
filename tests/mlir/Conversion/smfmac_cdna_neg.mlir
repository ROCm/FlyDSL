// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors
// RUN: { %fly-opt --split-input-file --convert-fly-to-rocdl %s 2>&1 || true; } | FileCheck %s

// Verifier and lowering diagnostics for CDNA3/CDNA4 SMFMAC atom types.

// -----

// CHECK: CDNA3/CDNA4 SMFMAC requires M=N=16 or M=N=32, got 32x16
func.func @bad_shape_mn(
    %a: !fly.mma_atom<!fly_rocdl.cdna3.smfmac<32x16x32, (f16, f16) -> f32>>) {
  return
}

// -----

// CHECK: unsupported K=16 for 16x16 SMFMAC with A='f16'
func.func @bad_k_f16(
    %a: !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x16, (f16, f16) -> f32>>) {
  return
}

// -----

// CHECK: unsupported CDNA3/CDNA4 SMFMAC configuration
func.func @bad_mixed_fp8_fnuz_ocp(
    %a: !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x64, (f8E4M3FNUZ, f8E4M3FN) -> f32>>) {
  return
}

// -----

// CHECK: CDNA4 2x-K SMFMAC (16x16x128) requires OCP FP8
func.func @bad_fnuz_on_cdna4_wide(
    %a: !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x128, (f8E4M3FNUZ, f8E4M3FNUZ) -> f32>>) {
  return
}

// -----

// CHECK: unsupported CDNA3/CDNA4 SMFMAC configuration
func.func @bad_acc_f16(
    %a: !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f16>>) {
  return
}

// -----

// CHECK: CDNA3/CDNA4 SMFMAC (16x16x32) requires abid in [0, 3], got abid=4
func.func @bad_abid_range(
    %a: !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32, cbsz = 0, abid = 4>>) {
  return
}

// -----

// CHECK: CDNA3/CDNA4 SMFMAC requires cbsz = 0 (non-zero cbsz disables abid index selection in hardware), got cbsz=1
func.func @bad_nonzero_cbsz(
    %a: !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32, cbsz = 1, abid = 2>>) {
  return
}

// -----

// CHECK: CDNA3/CDNA4 SMFMAC (16x16x64) requires abid in [0, 1], got abid=2
func.func @bad_abid_k_per_lane_16(
    %a: !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x64, (f16, f16) -> f32, abid = 2>>) {
  return
}

// -----

// CHECK: CDNA4 8-bit 2x-K SMFMAC (16x16x128) consumes all 32 index bits and requires cbsz=0, abid=0
func.func @bad_abid_on_wide_8bit(
    %a: !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, cbsz = 0, abid = 1>>) {
  return
}

// -----

// CHECK: CDNA3/CDNA4 SMFMAC expects [a, sparse_index] for A and [b] for B
func.func @bad_missing_sparse_index(
    %a: vector<4xf16>,
    %b: vector<8xf16>,
    %c: vector<4xf32>) -> vector<4xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32>>
  %res = fly.mma_atom_call_ssa(%atom, %a, %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32>>, vector<4xf16>, vector<8xf16>, vector<4xf32>) -> vector<4xf32>
  return %res : vector<4xf32>
}

// -----

// CDNA4 2x-K 8-bit consumes all 32 index bits; reject 16-bit selector.
// CHECK: CDNA3/CDNA4 SMFMAC expects a 32-bit sparse index operand
func.func @bad_short_index_wide_8bit(
    %a: vector<16xf8E4M3FN>,
    %idx: vector<2xi8>,
    %b: vector<32xf8E4M3FN>,
    %c: vector<4xf32>) -> vector<4xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32>>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32>>, vector<16xf8E4M3FN>, vector<2xi8>, vector<32xf8E4M3FN>, vector<4xf32>) -> vector<4xf32>
  return %res : vector<4xf32>
}

// -----

// Non-zero abid selects upper bytes/halves of a 32-bit word; reject 8-bit selector.
// CHECK: CDNA3/CDNA4 SMFMAC expects a 32-bit sparse index operand
func.func @bad_short_index_with_abid(
    %a: vector<4xf16>,
    %idx: i8,
    %b: vector<8xf16>,
    %c: vector<4xf32>) -> vector<4xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32, cbsz = 0, abid = 1>>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32, cbsz = 0, abid = 1>>, vector<4xf16>, i8, vector<8xf16>, vector<4xf32>) -> vector<4xf32>
  return %res : vector<4xf32>
}

// -----

// CHECK: unsupported CDNA3/CDNA4 SMFMAC configuration
func.func @bad_ui8_elem(
    %a: !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x64, (ui8, ui8) -> i32>>) {
  return
}

// -----

// Reject floating-point vector passed as sparse index operand.
// CHECK: CDNA3/CDNA4 SMFMAC expects a 8-bit or 32-bit sparse index operand
func.func @bad_float_vec_sparse_index(
    %a: vector<4xf16>,
    %idx: vector<2xf16>,
    %b: vector<8xf16>,
    %c: vector<4xf32>) -> vector<4xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32>>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32>>, vector<4xf16>, vector<2xf16>, vector<8xf16>, vector<4xf32>) -> vector<4xf32>
  return %res : vector<4xf32>
}

// -----

// Reject i1 vector passed as sparse index operand even when numElements == 8 or 32.
// CHECK: CDNA3/CDNA4 SMFMAC expects a 8-bit or 32-bit sparse index operand (signless i8/i16/i32 integer or 1-D vector), got 'vector<8xi1>'
func.func @bad_i1_vec_sparse_index(
    %a: vector<4xf16>,
    %idx: vector<8xi1>,
    %b: vector<8xf16>,
    %c: vector<4xf32>) -> vector<4xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32>>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32>>, vector<4xf16>, vector<8xi1>, vector<8xf16>, vector<4xf32>) -> vector<4xf32>
  return %res : vector<4xf32>
}

// -----

// Reject true stride-hole index register memref where cosize % 8 == 0 and cosize == 32 bits.
// CHECK: CDNA3/CDNA4 SMFMAC sparse index register memref cannot be loaded/stored as a contiguous vector
func.func @bad_stride_hole_index_memref(
    %d: !fly.memref<f32, register, 4:1>,
    %a: !fly.memref<!fly.sparse_elem<2, f16>, register, 8:1>,
    %idx: !fly.memref<!fly.sparse_elem<8, i8>, register, (8,2):(1,24)>,
    %b: !fly.memref<f16, register, 8:1>,
    %c: !fly.memref<f32, register, 4:1>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32>>
  fly.mma_atom_call(%atom, %d, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32>>, !fly.memref<f32, register, 4:1>, !fly.memref<!fly.sparse_elem<2, f16>, register, 8:1>, !fly.memref<!fly.sparse_elem<8, i8>, register, (8,2):(1,24)>, !fly.memref<f16, register, 8:1>, !fly.memref<f32, register, 4:1>) -> ()
  return
}

// -----

// Reject true stride-hole A register memref where cosize % 2 == 0 and cosize == 8 (64 physical bits).
// CHECK: CDNA3/CDNA4 SMFMAC A register memref cannot be loaded/stored as a contiguous vector
func.func @bad_stride_hole_a_memref(
    %d: !fly.memref<f32, register, 4:1>,
    %a: !fly.memref<!fly.sparse_elem<2, f16>, register, (2,2):(1,6)>,
    %idx: !fly.memref<!fly.sparse_elem<8, i8>, register, 8:1>,
    %b: !fly.memref<f16, register, 8:1>,
    %c: !fly.memref<f32, register, 4:1>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32>>
  fly.mma_atom_call(%atom, %d, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32>>, !fly.memref<f32, register, 4:1>, !fly.memref<!fly.sparse_elem<2, f16>, register, (2,2):(1,6)>, !fly.memref<!fly.sparse_elem<8, i8>, register, 8:1>, !fly.memref<f16, register, 8:1>, !fly.memref<f32, register, 4:1>) -> ()
  return
}

// -----

// Reject undersized contiguous A register memref (32 bits instead of 64 bits).
// CHECK: CDNA3/CDNA4 SMFMAC A register memref physical bit width (32) does not match expected 64-bit operand
func.func @bad_undersized_a_memref(
    %d: !fly.memref<f32, register, 4:1>,
    %a: !fly.memref<!fly.sparse_elem<2, f16>, register, 4:1>,
    %idx: !fly.memref<!fly.sparse_elem<8, i8>, register, 8:1>,
    %b: !fly.memref<f16, register, 8:1>,
    %c: !fly.memref<f32, register, 4:1>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32>>
  fly.mma_atom_call(%atom, %d, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32>>, !fly.memref<f32, register, 4:1>, !fly.memref<!fly.sparse_elem<2, f16>, register, 4:1>, !fly.memref<!fly.sparse_elem<8, i8>, register, 8:1>, !fly.memref<f16, register, 8:1>, !fly.memref<f32, register, 4:1>) -> ()
  return
}

// -----

// Reject undersized contiguous D register memref in partial-SSA mma_atom_call_ssa.
// CHECK: CDNA3/CDNA4 SMFMAC D register memref physical bit width (64) does not match expected 128-bit operand
func.func @bad_undersized_d_memref_partial_ssa(
    %d: !fly.memref<f32, register, 2:1>,
    %a: vector<4xf16>,
    %idx: i8,
    %b: vector<8xf16>,
    %c: vector<4xf32>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32>>
  fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) dst = %d : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32>>, !fly.memref<f32, register, 2:1>, vector<4xf16>, i8, vector<8xf16>, vector<4xf32>) -> ()
  return
}

// -----

// Reject undersized contiguous E register memref (8 bits instead of 16 bits on K=64 f16).
// CHECK: CDNA3/CDNA4 SMFMAC expects a 16-bit or 32-bit sparse index register memref
func.func @bad_undersized_e_memref(
    %d: !fly.memref<f32, register, 4:1>,
    %a: !fly.memref<!fly.sparse_elem<2, f16>, register, 16:1>,
    %idx: !fly.memref<!fly.sparse_elem<8, i8>, register, 8:1>,
    %b: !fly.memref<f16, register, 16:1>,
    %c: !fly.memref<f32, register, 4:1>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x64, (f16, f16) -> f32>>
  fly.mma_atom_call(%atom, %d, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x64, (f16, f16) -> f32>>, !fly.memref<f32, register, 4:1>, !fly.memref<!fly.sparse_elem<2, f16>, register, 16:1>, !fly.memref<!fly.sparse_elem<8, i8>, register, 8:1>, !fly.memref<f16, register, 16:1>, !fly.memref<f32, register, 4:1>) -> ()
  return
}

// -----

// Reject undersized contiguous B register memref (64 bits instead of 128 bits).
// CHECK: CDNA3/CDNA4 SMFMAC B register memref physical bit width (64) does not match expected 128-bit operand
func.func @bad_undersized_b_memref(
    %d: !fly.memref<f32, register, 4:1>,
    %a: !fly.memref<!fly.sparse_elem<2, f16>, register, 8:1>,
    %idx: !fly.memref<!fly.sparse_elem<8, i8>, register, 8:1>,
    %b: !fly.memref<f16, register, 4:1>,
    %c: !fly.memref<f32, register, 4:1>) {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32>>
  fly.mma_atom_call(%atom, %d, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32>>, !fly.memref<f32, register, 4:1>, !fly.memref<!fly.sparse_elem<2, f16>, register, 8:1>, !fly.memref<!fly.sparse_elem<8, i8>, register, 8:1>, !fly.memref<f16, register, 4:1>, !fly.memref<f32, register, 4:1>) -> ()
  return
}

// -----

// Reject stride-hole C register memref in partial-SSA mma_atom_call_ssa.
// CHECK: CDNA3/CDNA4 SMFMAC C register memref cannot be loaded/stored as a contiguous vector
func.func @bad_stride_hole_c_memref_partial_ssa(
    %a: vector<4xf16>,
    %idx: i8,
    %b: vector<8xf16>,
    %c: !fly.memref<f32, register, (2,2):(1,4)>) -> vector<4xf32> {
  %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32>>
  %res = fly.mma_atom_call_ssa(%atom, [%a, %idx], %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.smfmac<16x16x32, (f16, f16) -> f32>>, vector<4xf16>, i8, vector<8xf16>, !fly.memref<f32, register, (2,2):(1,4)>) -> vector<4xf32>
  return %res : vector<4xf32>
}
