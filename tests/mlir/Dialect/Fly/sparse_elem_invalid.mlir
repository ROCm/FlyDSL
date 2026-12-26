// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors
// RUN: %fly-opt %s --split-input-file --verify-diagnostics

// expected-error@+1 {{expected sparsity >= 2, got 1}}
func.func @invalid_sparsity_one(%p: !fly.ptr<!fly.sparse_elem<1, f16>, global>) {
  return
}

// -----

// expected-error@+1 {{expected an integer or float raw element type}}
func.func @nested_sparse_elem(%p: !fly.ptr<!fly.sparse_elem<2, !fly.sparse_elem<2, f16>>, global>) {
  return
}

// -----

// expected-error@+1 {{expected sparsity >= 1, got 0}}
func.func @invalid_copy_atom_sparsity(%a: !fly.copy_atom<!fly.universal_copy<128>, 16, 0>) {
  return
}

// -----

func.func @misaligned_static_offset(%p: !fly.ptr<!fly.sparse_elem<2, f16>, global>) {
  %o = fly.static : !fly.int_tuple<1>
  // expected-error@+2 {{AddOffsetOp: static offset 1 must be a multiple of pointer sparsity 2}}
  // expected-error@+1 {{'fly.add_offset' op failed to infer returned types}}
  %q = fly.add_offset(%p, %o)
      : (!fly.ptr<!fly.sparse_elem<2, f16>, global>, !fly.int_tuple<1>)
      -> !fly.ptr<!fly.sparse_elem<2, f16>, global>
  return
}

// -----

func.func @misaligned_alloca() {
  %l = fly.static : !fly.layout<3:1>
  // expected-error@+1 {{layout cosize 3 must be divisible by sparsity 2}}
  %m = fly.memref.alloca(%l) : (!fly.layout<3:1>) -> !fly.memref<!fly.sparse_elem<2, f16>, register, 3:1>
  return
}

// -----

func.func @scalar_load_rejected(%m: !fly.memref<!fly.sparse_elem<2, f16>, global, 16:1>) {
  %c = fly.static : !fly.int_tuple<0>
  // expected-error@+2 {{MemRefLoadOp: scalar load is not supported for sparse element type}}
  // expected-error@+1 {{'fly.memref.load' op failed to infer returned types}}
  %v = fly.memref.load(%m, %c) : (!fly.memref<!fly.sparse_elem<2, f16>, global, 16:1>, !fly.int_tuple<0>) -> !fly.sparse_elem<2, f16>
  return
}

// -----

func.func @scalar_store_rejected(%m: !fly.memref<!fly.sparse_elem<2, f16>, global, 16:1>, %v: f16) {
  %c = fly.static : !fly.int_tuple<0>
  // expected-error@+1 {{scalar store is not supported for sparse element type}}
  fly.memref.store(%v, %m, %c) : (f16, !fly.memref<!fly.sparse_elem<2, f16>, global, 16:1>, !fly.int_tuple<0>) -> ()
  return
}

// -----

func.func @load_vec_indivisible_size(%m: !fly.memref<!fly.sparse_elem<2, f16>, global, 3:1>) {
  // expected-error@+2 {{MemRefLoadVecOp: layout size 3 is not divisible by sparsity 2}}
  // expected-error@+1 {{'fly.memref.load_vec' op failed to infer returned types}}
  %v = fly.memref.load_vec(%m) : (!fly.memref<!fly.sparse_elem<2, f16>, global, 3:1>) -> vector<1xf16>
  return
}

// -----

func.func @store_vec_wrong_width(%m: !fly.memref<!fly.sparse_elem<2, f16>, global, 16:1>, %v: vector<16xf16>) {
  // expected-error@+1 {{expected 'vector<8xf16>' for sparse memref, got 'vector<16xf16>'}}
  fly.memref.store_vec(%v, %m) : (vector<16xf16>, !fly.memref<!fly.sparse_elem<2, f16>, global, 16:1>) -> ()
  return
}

// -----

func.func @recast_layout_invalid_sparsity(%l: !fly.layout<8:1>) {
  // expected-error@+2 {{RecastLayoutOp: sparsity must be positive}}
  // expected-error@+1 {{'fly.recast_layout' op failed to infer returned types}}
  %r = fly.recast_layout(%l) {new_type_bits = 16 : i32, old_type_bits = 16 : i32,
                              new_sparsity = 0 : i32, old_sparsity = 1 : i32}
      : (!fly.layout<8:1>) -> !fly.layout<8:1>
  return
}

// -----

func.func @make_copy_atom_sparsity_mismatch() {
  // expected-error@+1 {{sparsity attribute (1) does not match result CopyAtomType sparsity (2)}}
  %a = fly.make_copy_atom {valBits = 16 : i32, sparsity = 1 : i32}
      : !fly.copy_atom<!fly.universal_copy<128>, 16, 2>
  return
}

// -----

func.func @decompose_misaligned_swizzle_offset(%m: !fly.memref<!fly.sparse_elem<2, f16>, shared, S<3,4,3> o 1 o 16:1>) {
  // expected-error@+2 {{invalid layout algebra result: !misaligned-sparse-offset}}
  // expected-error@+1 {{'fly.decomposition' op failed to infer returned types}}
  %d = fly.decomposition(%m)
      : (!fly.memref<!fly.sparse_elem<2, f16>, shared, S<3,4,3> o 1 o 16:1>)
      -> !fly.memref<!fly.sparse_elem<2, f16>, shared, 16:1>
  return
}

// -----

func.func @make_fragment_like_indivisible_cosize(%l: !fly.layout<3:1>) {
  // expected-error@+2 {{MakeFragmentLikeOp: layout cosize 3 must be divisible by sparsity 2}}
  // expected-error@+1 {{'fly.make_fragment_like' op failed to infer returned types}}
  %f = "fly.make_fragment_like"(%l) <{dtype = !fly.sparse_elem<2, f16>}>
      : (!fly.layout<3:1>) -> !fly.memref<!fly.sparse_elem<2, f16>, register, 3:1>
  return
}

// -----

func.func @load_vec_indivisible_contig_segment(%m: !fly.memref<!fly.sparse_elem<2, f16>, global, (3,2):(1,4)>) {
  // expected-error@+2 {{MemRefLoadVecOp: sparse contiguous segment width 3 is not divisible by sparsity 2}}
  // expected-error@+1 {{'fly.memref.load_vec' op failed to infer returned types}}
  %v = fly.memref.load_vec(%m)
      : (!fly.memref<!fly.sparse_elem<2, f16>, global, (3,2):(1,4)>) -> vector<3xf16>
  return
}

// -----

func.func @dense_mma_partition_e_rejected(
    %mma: !fly.tiled_mma<!fly.mma_atom<!fly.universal_fma<1x1x1, (f32, f32) -> f32>>, !fly.layout<(1,1,1):(0,0,0)>>,
    %e: !fly.memref<!fly.sparse_elem<8, i8>, global, (16,16):(16,1)>,
    %tid: !fly.int_tuple<0>) {
  // expected-error@+2 {{TiledMmaPartitionOp: MMA atom does not define a sparse metadata E layout}}
  // expected-error@+1 {{'fly.tiled_mma.partition' op failed to infer returned types}}
  %p = fly.tiled_mma.partition(e, %mma, %e, %tid)
      : (!fly.tiled_mma<!fly.mma_atom<!fly.universal_fma<1x1x1, (f32, f32) -> f32>>, !fly.layout<(1,1,1):(0,0,0)>>,
         !fly.memref<!fly.sparse_elem<8, i8>, global, (16,16):(16,1)>,
         !fly.int_tuple<0>)
      -> !fly.memref<!fly.sparse_elem<8, i8>, global, (1,16,16):(0,16,1)>
  return
}

// -----

func.func @dense_mma_partition_shape_e_rejected(
    %mma: !fly.tiled_mma<!fly.mma_atom<!fly.universal_fma<1x1x1, (f32, f32) -> f32>>, !fly.layout<(1,1,1):(0,0,0)>>,
    %shape: !fly.int_tuple<(16,16)>) {
  // expected-error@+2 {{TiledMmaPartitionShapeOp: MMA atom does not define a sparse metadata E layout}}
  // expected-error@+1 {{'fly.tiled_mma.partition_shape' op failed to infer returned types}}
  %s = fly.tiled_mma.partition_shape(%mma, %shape) {operand_id = #fly<mma_operand e>}
      : (!fly.tiled_mma<!fly.mma_atom<!fly.universal_fma<1x1x1, (f32, f32) -> f32>>, !fly.layout<(1,1,1):(0,0,0)>>,
         !fly.int_tuple<(16,16)>)
      -> !fly.int_tuple<(1,16,16)>
  return
}

// -----

func.func @dense_mma_make_fragment_e_rejected(
    %mma: !fly.tiled_mma<!fly.mma_atom<!fly.universal_fma<1x1x1, (f32, f32) -> f32>>, !fly.layout<(1,1,1):(0,0,0)>>,
    %e: !fly.memref<!fly.sparse_elem<8, i8>, global, (16,16):(16,1)>) {
  // expected-error@+2 {{MmaMakeFragmentOp: MMA atom does not define a sparse metadata E operand}}
  // expected-error@+1 {{'fly.mma.make_fragment' op failed to infer returned types}}
  %f = fly.mma.make_fragment(e, %mma, %e)
      : (!fly.tiled_mma<!fly.mma_atom<!fly.universal_fma<1x1x1, (f32, f32) -> f32>>, !fly.layout<(1,1,1):(0,0,0)>>,
         !fly.memref<!fly.sparse_elem<8, i8>, global, (16,16):(16,1)>)
      -> !fly.memref<!fly.sparse_elem<8, i8>, register, (1,16,16):(0,16,1)>
  return
}

// -----

func.func @load_vec_unaligned_static_outer_stride(%m: !fly.memref<!fly.sparse_elem<2, f16>, global, (2,2):(1,3)>) {
  // expected-error@+2 {{MemRefLoadVecOp: sparse non-unit static stride 3 is not divisible by sparsity 2}}
  // expected-error@+1 {{'fly.memref.load_vec' op failed to infer returned types}}
  %v = fly.memref.load_vec(%m)
      : (!fly.memref<!fly.sparse_elem<2, f16>, global, (2,2):(1,3)>) -> vector<2xf16>
  return
}

// -----

func.func @store_vec_unaligned_static_outer_stride(
    %m: !fly.memref<!fly.sparse_elem<2, f16>, register, (16,3):(1,3)>,
    %v: vector<24xf16>) {
  // expected-error@+1 {{sparse non-unit static stride 3 is not divisible by sparsity 2}}
  fly.memref.store_vec(%v, %m)
      : (vector<24xf16>, !fly.memref<!fly.sparse_elem<2, f16>, register, (16,3):(1,3)>) -> ()
  return
}

// -----

func.func @load_vec_unaligned_dynamic_outer_stride(%m: !fly.memref<!fly.sparse_elem<2, f16>, global, (2,2):(1,?)>) {
  // expected-error@+2 {{MemRefLoadVecOp: sparse dynamic non-unit stride divisibility 1 is not divisible by sparsity 2}}
  // expected-error@+1 {{'fly.memref.load_vec' op failed to infer returned types}}
  %v = fly.memref.load_vec(%m)
      : (!fly.memref<!fly.sparse_elem<2, f16>, global, (2,2):(1,?)>) -> vector<2xf16>
  return
}

// -----

func.func @store_vec_composed_layout_rejected(
    %m: !fly.memref<!fly.sparse_elem<2, f16>, shared, S<3,4,3> o 0 o 16:1>,
    %v: vector<16xf16>) {
  // expected-error@+1 {{MemRefType with ComposedLayout is not supported}}
  fly.memref.store_vec(%v, %m)
      : (vector<16xf16>, !fly.memref<!fly.sparse_elem<2, f16>, shared, S<3,4,3> o 0 o 16:1>) -> ()
  return
}

// -----

func.func @make_copy_atom_valbits_mismatch() {
  // expected-error@+1 {{valBits attribute (8) does not match result CopyAtomType valBits (16)}}
  %a = fly.make_copy_atom {valBits = 8 : i32, sparsity = 2 : i32}
      : !fly.copy_atom<!fly.universal_copy<128>, 16, 2>
  return
}

// -----

func.func @recast_layout_nonpositive_type_bits(%l: !fly.layout<8:1>) {
  // expected-error@+2 {{RecastLayoutOp: type bits must be positive}}
  // expected-error@+1 {{'fly.recast_layout' op failed to infer returned types}}
  %r = fly.recast_layout(%l) {new_type_bits = 0 : i32, old_type_bits = 16 : i32,
                              new_sparsity = 2 : i32, old_sparsity = 1 : i32}
      : (!fly.layout<8:1>) -> !fly.layout<8:1>
  return
}

// -----

func.func @recast_layout_nonpositive_old_sparsity(%l: !fly.layout<8:1>) {
  // expected-error@+2 {{RecastLayoutOp: sparsity must be positive}}
  // expected-error@+1 {{'fly.recast_layout' op failed to infer returned types}}
  %r = fly.recast_layout(%l) {new_type_bits = 16 : i32, old_type_bits = 16 : i32,
                              new_sparsity = 2 : i32, old_sparsity = -1 : i32}
      : (!fly.layout<8:1>) -> !fly.layout<8:1>
  return
}
