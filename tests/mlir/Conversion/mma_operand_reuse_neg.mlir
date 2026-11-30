// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors
// RUN: { %fly-opt --split-input-file %s --convert-fly-to-rocdl 2>&1 || true; } | FileCheck %s

// An atom whose instruction has no operand-reuse hint rejects one on a call
// instead of dropping it.

// -----

// CHECK: operand-reuse hints are not supported by MMA op '!fly_rocdl.cdna3.mfma<16x16x16, (f16, f16) -> f32>'
func.func @mfma_memory_form(
    %atom: !fly.mma_atom<!fly_rocdl.cdna3.mfma<16x16x16, (f16, f16) -> f32>>,
    %d: !fly.memref<f32, register, 4:1>,
    %a: !fly.memref<f16, register, 4:1>,
    %b: !fly.memref<f16, register, 4:1>) {
  fly.mma_atom_call(%atom, %d, %a, %b, %d) {reuseA = true} : (!fly.mma_atom<!fly_rocdl.cdna3.mfma<16x16x16, (f16, f16) -> f32>>, !fly.memref<f32, register, 4:1>, !fly.memref<f16, register, 4:1>, !fly.memref<f16, register, 4:1>, !fly.memref<f32, register, 4:1>) -> ()
  return
}

// -----

// CHECK: operand-reuse hints are not supported by MMA op '!fly_rocdl.gfx120x.wmma<16x16x16, (bf16, bf16) -> f32, signA = false, signB = false, clamp = false>'
func.func @other_wmma_ssa_form(
    %atom: !fly.mma_atom<!fly_rocdl.gfx120x.wmma<16x16x16, (bf16, bf16) -> f32, signA = false, signB = false, clamp = false>>,
    %a: vector<8xbf16>, %b: vector<8xbf16>, %c: vector<8xf32>) -> vector<8xf32> {
  %r = fly.mma_atom_call_ssa(%atom, %a, %b, %c) {reuseB = true} : (!fly.mma_atom<!fly_rocdl.gfx120x.wmma<16x16x16, (bf16, bf16) -> f32, signA = false, signB = false, clamp = false>>, vector<8xbf16>, vector<8xbf16>, vector<8xf32>) -> vector<8xf32>
  return %r : vector<8xf32>
}

// -----

// The iu4 form is the one WMMA form of its atom without the hints.
// CHECK: this WMMA form has no operand-reuse hints
func.func @wmma_iu4(
    %atom: !fly.mma_atom<!fly_rocdl.gfx1250.wmma<16x16x32, (i4, i4) -> i32, signA = false, signB = false, clamp = false>>,
    %a: vector<2xi32>, %b: vector<2xi32>, %c: vector<8xi32>) -> vector<8xi32> {
  %r = fly.mma_atom_call_ssa(%atom, %a, %b, %c) {reuseA = true} : (!fly.mma_atom<!fly_rocdl.gfx1250.wmma<16x16x32, (i4, i4) -> i32, signA = false, signB = false, clamp = false>>, vector<2xi32>, vector<2xi32>, vector<8xi32>) -> vector<8xi32>
  return %r : vector<8xi32>
}
