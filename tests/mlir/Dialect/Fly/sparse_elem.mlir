// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors
// RUN: %fly-opt %s | FileCheck %s

// L1a Fly dialect syntax and type-inference round-trip tests for !fly.sparse_elem.

// CHECK-LABEL: func.func @sparse_types_roundtrip
// CHECK-SAME: !fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>>
// CHECK-SAME: !fly.ptr<!fly.sparse_elem<2, bf16>, global, align<16>>
// CHECK-SAME: !fly.ptr<!fly.sparse_elem<2, f8E4M3FN>, global>
// CHECK-SAME: !fly.ptr<!fly.sparse_elem<2, f8E5M2>, global>
// CHECK-SAME: !fly.ptr<!fly.sparse_elem<2, f8E4M3FNUZ>, global>
// CHECK-SAME: !fly.ptr<!fly.sparse_elem<2, f8E5M2FNUZ>, global>
// CHECK-SAME: !fly.ptr<!fly.sparse_elem<2, f6E2M3FN>, global>
// CHECK-SAME: !fly.ptr<!fly.sparse_elem<2, f4E2M1FN>, global>
// CHECK-SAME: !fly.ptr<!fly.sparse_elem<2, f32>, global>
// CHECK-SAME: !fly.ptr<!fly.sparse_elem<2, i8>, global>
// CHECK-SAME: !fly.ptr<!fly.sparse_elem<2, i4>, global>
// CHECK-SAME: !fly.ptr<!fly.sparse_elem<8, i8>, global>
// CHECK-SAME: !fly.copy_atom<!fly.universal_copy<128>, 16, 2>
// CHECK-SAME: !fly.copy_atom<!fly.universal_copy<128>, 16>
func.func @sparse_types_roundtrip(
    %p0: !fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>>,
    %p_bf16: !fly.ptr<!fly.sparse_elem<2, bf16>, global, align<16>>,
    %p_fp8: !fly.ptr<!fly.sparse_elem<2, f8E4M3FN>, global>,
    %p_bf8: !fly.ptr<!fly.sparse_elem<2, f8E5M2>, global>,
    %p_fp8z: !fly.ptr<!fly.sparse_elem<2, f8E4M3FNUZ>, global>,
    %p_bf8z: !fly.ptr<!fly.sparse_elem<2, f8E5M2FNUZ>, global>,
    %p_f6: !fly.ptr<!fly.sparse_elem<2, f6E2M3FN>, global>,
    %p_f4: !fly.ptr<!fly.sparse_elem<2, f4E2M1FN>, global>,
    %p_f32: !fly.ptr<!fly.sparse_elem<2, f32>, global>,
    %p_i8: !fly.ptr<!fly.sparse_elem<2, i8>, global>,
    %p_i4: !fly.ptr<!fly.sparse_elem<2, i4>, global>,
    %p1: !fly.ptr<!fly.sparse_elem<8, i8>, global>,
    %a0: !fly.copy_atom<!fly.universal_copy<128>, 16, 2>,
    %a1: !fly.copy_atom<!fly.universal_copy<128>, 16>) {
  return
}

// CHECK-LABEL: func.func @sparse_dialect_ops
// CHECK: fly.recast_layout
// CHECK-SAME: -> !fly.layout<16:1>
// CHECK: fly.make_copy_atom
// CHECK-SAME: !fly.copy_atom<!fly.universal_copy<128>, 16, 2>
// CHECK: fly.memref.alloca
// CHECK-SAME: !fly.memref<!fly.sparse_elem<2, f16>, register, 16:1>
// CHECK: fly.memref.load_vec
// CHECK-SAME: -> vector<8xf16>
// CHECK: fly.memref.store_vec
// CHECK: fly.memref.load_vec({{.*}}) {{.*}} -> vector<1xf16>
func.func @sparse_dialect_ops(%dense: !fly.layout<8:1>, %m4: !fly.memref<!fly.sparse_elem<4, f16>, global, (2,2):(1,2)>) {
  %sparse = fly.recast_layout(%dense) {new_type_bits = 16 : i32, old_type_bits = 16 : i32,
                                       new_sparsity = 2 : i32, old_sparsity = 1 : i32}
      : (!fly.layout<8:1>) -> !fly.layout<16:1>
  %atom = fly.make_copy_atom {valBits = 16 : i32, sparsity = 2 : i32}
      : !fly.copy_atom<!fly.universal_copy<128>, 16, 2>
  %frag = fly.memref.alloca(%sparse)
      : (!fly.layout<16:1>) -> !fly.memref<!fly.sparse_elem<2, f16>, register, 16:1>
  %vec = fly.memref.load_vec(%frag)
      : (!fly.memref<!fly.sparse_elem<2, f16>, register, 16:1>) -> vector<8xf16>
  fly.memref.store_vec(%vec, %frag)
      : (vector<8xf16>, !fly.memref<!fly.sparse_elem<2, f16>, register, 16:1>) -> ()
  %v4 = fly.memref.load_vec(%m4) : (!fly.memref<!fly.sparse_elem<4, f16>, global, (2,2):(1,2)>) -> vector<1xf16>
  return
}

// Rational non-power-of-two recast_layout: sparse_elem<2, f6E2M3FN> (3 effective bits) ->
// sparse_elem<2, f4E2M1FN> (2 effective bits) scales 12:1 -> 18:1.
// CHECK-LABEL: func.func @sparse_rational_recast_layout
// CHECK: fly.recast_layout
// CHECK-SAME: -> !fly.layout<18:1>
func.func @sparse_rational_recast_layout(%f6_sparse: !fly.layout<12:1>) -> !fly.layout<18:1> {
  %f4_sparse = fly.recast_layout(%f6_sparse) {new_type_bits = 4 : i32, old_type_bits = 6 : i32,
                                              new_sparsity = 2 : i32, old_sparsity = 2 : i32}
      : (!fly.layout<12:1>) -> !fly.layout<18:1>
  return %f4_sparse : !fly.layout<18:1>
}
