// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025 FlyDSL Project Contributors
// RUN: %fly-opt %s --fly-canonicalize --fly-layout-lowering --convert-fly-to-rocdl | FileCheck %s

// Alignment carried into llvm.load/llvm.store by ptr.load/ptr.store and UniversalCopy lowering.

// -----

// A trivially swizzled pointer keeps the alignment its type promises.

// CHECK-LABEL: @test_align_no_swizzle
func.func @test_align_no_swizzle(%p: !fly.ptr<f16, shared, align<16>>) -> vector<4xf16> {
  // CHECK: llvm.load %{{.*}} <alignment = 16> : !llvm.ptr<3> -> vector<4xf16>
  %v = fly.ptr.load(%p) : (!fly.ptr<f16, shared, align<16>>) -> vector<4xf16>
  return %v : vector<4xf16>
}

// -----

// A swizzle XORs address bits at and above `base`, so only the low `base` bits
// survive: align<16> under S<_,3,_> may only be reported as 8 bytes.

// CHECK-LABEL: @test_align_swizzle_weakens
func.func @test_align_swizzle_weakens(%p: !fly.ptr<f16, shared, align<16>, S<3,3,3>>) -> vector<4xf16> {
  // CHECK: llvm.load %{{.*}} <alignment = 8> : !llvm.ptr<3> -> vector<4xf16>
  %v = fly.ptr.load(%p) : (!fly.ptr<f16, shared, align<16>, S<3,3,3>>) -> vector<4xf16>
  return %v : vector<4xf16>
}

// -----

// CHECK-LABEL: @test_align_swizzle_weakens_store
func.func @test_align_swizzle_weakens_store(%p: !fly.ptr<f16, shared, align<16>, S<3,3,3>>, %v: vector<4xf16>) {
  // CHECK: llvm.store %{{.*}}, %{{.*}} <alignment = 8> : vector<4xf16>, !llvm.ptr<3>
  fly.ptr.store(%v, %p) : (vector<4xf16>, !fly.ptr<f16, shared, align<16>, S<3,3,3>>) -> ()
  return
}

// -----

// AlignAttr arithmetic can produce a non-power-of-two byte count, which
// llvm::Align rejects; the lowering must weaken it to its greatest
// power-of-two divisor.

// CHECK-LABEL: @test_align_non_power_of_two
func.func @test_align_non_power_of_two(%mem: !fly.memref<f32, global, 32:1, align<12>>) -> f32 {
  %idx = fly.make_int_tuple() : () -> !fly.int_tuple<3>
  // CHECK: llvm.load %{{.*}} <alignment = 4> : !llvm.ptr<1> -> f32
  %val = fly.memref.load(%mem, %idx) : (!fly.memref<f32, global, 32:1, align<12>>, !fly.int_tuple<3>) -> f32
  return %val : f32
}

// -----

// A four-byte copy does not imply four-byte alignment.
!copy32 = !fly.copy_atom<!fly.universal_copy<32>, 8>
!bytes = !fly.memref<i8, shared, 4:1, align<1>>

// CHECK-LABEL: @universal_copy_unaligned
func.func @universal_copy_unaligned(%atom: !copy32, %src: !bytes, %dst: !bytes) {
  // CHECK: %[[V:.*]] = llvm.load %{{.*}} <alignment = 1> : !llvm.ptr<3> -> vector<4xi8>
  // CHECK: llvm.store %[[V]], %{{.*}} <alignment = 1> : vector<4xi8>, !llvm.ptr<3>
  %val = fly.copy_atom_call_ssa(%atom, %src) {operandSegmentSizes = array<i32: 1, 1, 0, 0>}
      : (!copy32, !bytes) -> vector<4xi8>
  fly.copy_atom_call_ssa(%atom, %val, %dst) {operandSegmentSizes = array<i32: 1, 1, 1, 0>}
      : (!copy32, vector<4xi8>, !bytes) -> ()
  return
}

// -----

// A predicated memory-to-memory copy uses i32 but each pointer has its own alignment.
// CHECK-LABEL: @universal_copy_mem_to_mem
func.func @universal_copy_mem_to_mem(%atom: !copy32, %src: !fly.memref<i8, global, 4:1, align<6>>,
                                     %dst: !bytes, %pred: i1) {
  // CHECK: scf.if %{{.*}} {
  // CHECK: %[[WORD:.*]] = llvm.load %{{.*}} <alignment = 2> : !llvm.ptr<1> -> i32
  // CHECK: llvm.store %[[WORD]], %{{.*}} <alignment = 1> : i32, !llvm.ptr<3>
  fly.copy_atom_call_ssa(%atom, %src, %dst, %pred) {operandSegmentSizes = array<i32: 1, 1, 1, 1>}
      : (!copy32, !fly.memref<i8, global, 4:1, align<6>>, !bytes, i1) -> ()
  return
}

// -----

// The swizzle preserves only the low three address bits.
!copy64 = !fly.copy_atom<!fly.universal_copy<64>, 16>
!swizzled = !fly.memref<f16, shared, 4:1, align<16>, S<3,3,3>>

// CHECK-LABEL: @universal_copy_swizzled
func.func @universal_copy_swizzled(%atom: !copy64, %src: !swizzled, %dst: !swizzled) {
  // CHECK: %[[V:.*]] = llvm.load %{{.*}} <alignment = 8> : !llvm.ptr<3> -> vector<4xf16>
  // CHECK: llvm.store %[[V]], %{{.*}} <alignment = 8> : vector<4xf16>, !llvm.ptr<3>
  %val = fly.copy_atom_call_ssa(%atom, %src) {operandSegmentSizes = array<i32: 1, 1, 0, 0>}
      : (!copy64, !swizzled) -> vector<4xf16>
  fly.copy_atom_call_ssa(%atom, %val, %dst) {operandSegmentSizes = array<i32: 1, 1, 1, 0>}
      : (!copy64, vector<4xf16>, !swizzled) -> ()
  return
}

// -----

// Keep the full alignment for a naturally aligned 128-bit copy.
!copy128 = !fly.copy_atom<!fly.universal_copy<128>, 32>
!aligned = !fly.memref<f32, shared, 4:1, align<16>>

// CHECK-LABEL: @universal_copy_aligned
func.func @universal_copy_aligned(%atom: !copy128, %src: !aligned, %dst: !aligned) {
  // CHECK: %[[V:.*]] = llvm.load %{{.*}} <alignment = 16> : !llvm.ptr<3> -> vector<4xf32>
  // CHECK: llvm.store %[[V]], %{{.*}} <alignment = 16> : vector<4xf32>, !llvm.ptr<3>
  %val = fly.copy_atom_call_ssa(%atom, %src) {operandSegmentSizes = array<i32: 1, 1, 0, 0>}
      : (!copy128, !aligned) -> vector<4xf32>
  fly.copy_atom_call_ssa(%atom, %val, %dst) {operandSegmentSizes = array<i32: 1, 1, 1, 0>}
      : (!copy128, vector<4xf32>, !aligned) -> ()
  return
}
