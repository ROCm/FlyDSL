// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors
// RUN: %fly-opt %s --fly-layout-lowering --fly-convert-atom-call-to-ssa-form --fly-promote-regmem-to-vectorssa --convert-fly-to-rocdl --canonicalize | FileCheck %s

// CuTe-style !fly.sparse_elem<S, T> lowering tests:
//   - Logical pointer arithmetic on global, shared, and buffer_desc spaces
//   - Sub-byte sparse pointer arithmetic (i4 -> byte-scaled GEP on i8)
//   - Rational recast_layout and BufferFatPtr recast_iter
//   - Physical register allocation (cosize / S) and vector SSA promotion
//   - Sparse CopyAtom (UniversalCopy and CDNA3 BufferCopy) with TiledCopy

// CHECK-LABEL: @sparse_f16_static_offset
// CHECK: llvm.getelementptr %arg0[8] : (!llvm.ptr<1>) -> !llvm.ptr<1>, f16
func.func @sparse_f16_static_offset(%p: !fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>>)
    -> !fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>> {
  %o = fly.static : !fly.int_tuple<16>
  %q = fly.add_offset(%p, %o)
      : (!fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>>, !fly.int_tuple<16>)
      -> !fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>>
  return %q : !fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>>
}

// CHECK-LABEL: @sparse_f16_dynamic_offset
// CHECK: %[[OFF:.*]] = llvm.extractvalue %arg1[0]
// CHECK: %[[PHYS:.*]] = arith.divsi %[[OFF]], %c2_i32 : i32
// CHECK: llvm.getelementptr %arg0[%[[PHYS]]] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, f16
func.func @sparse_f16_dynamic_offset(%p: !fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>>,
                                     %o: !fly.int_tuple<?{div=2}>)
    -> !fly.ptr<!fly.sparse_elem<2, f16>, global> {
  %q = fly.add_offset(%p, %o)
      : (!fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>>, !fly.int_tuple<?{div=2}>)
      -> !fly.ptr<!fly.sparse_elem<2, f16>, global>
  return %q : !fly.ptr<!fly.sparse_elem<2, f16>, global>
}

// Sub-byte sparse pointer: 32 logical sparse_elem<2, i4> = 16 physical i4 = 8 bytes.
// CHECK-LABEL: @sparse_i4_static_offset
// CHECK: llvm.getelementptr %arg0[8] : (!llvm.ptr<1>) -> !llvm.ptr<1>, i8
func.func @sparse_i4_static_offset(%p: !fly.ptr<!fly.sparse_elem<2, i4>, global, align<16>>)
    -> !fly.ptr<!fly.sparse_elem<2, i4>, global, align<8>> {
  %o = fly.static : !fly.int_tuple<32>
  %q = fly.add_offset(%p, %o)
      : (!fly.ptr<!fly.sparse_elem<2, i4>, global, align<16>>, !fly.int_tuple<32>)
      -> !fly.ptr<!fly.sparse_elem<2, i4>, global, align<8>>
  return %q : !fly.ptr<!fly.sparse_elem<2, i4>, global, align<8>>
}

// Dynamic sub-byte sparse offset: sparse_elem<2, i4> has 2 effective bits -> bytes = off / 4.
// CHECK-LABEL: @sparse_i4_dynamic_offset
// CHECK: %[[OFF:.*]] = llvm.extractvalue %arg1[0]
// CHECK: %[[BYTES:.*]] = arith.divsi %[[OFF]], %c4_i32 : i32
// CHECK: llvm.getelementptr %arg0[%[[BYTES]]] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, i8
func.func @sparse_i4_dynamic_offset(%p: !fly.ptr<!fly.sparse_elem<2, i4>, global, align<16>>,
                                    %o: !fly.int_tuple<?{div=4}>)
    -> !fly.ptr<!fly.sparse_elem<2, i4>, global> {
  %q = fly.add_offset(%p, %o)
      : (!fly.ptr<!fly.sparse_elem<2, i4>, global, align<16>>, !fly.int_tuple<?{div=4}>)
      -> !fly.ptr<!fly.sparse_elem<2, i4>, global>
  return %q : !fly.ptr<!fly.sparse_elem<2, i4>, global>
}

// Fractional sub-byte dynamic sparse offset (`mul != 1 && div != 1`): sparse_elem<2, f6E2M3FN>
// has 3/8 bytes per logical element, widening i32 -> i64 before `* 3 / 8` to prevent overflow.
// CHECK-LABEL: @sparse_f6_dynamic_offset_i64_widened
// CHECK: %[[OFF:.*]] = llvm.extractvalue %arg1[0]
// CHECK: %[[W:.*]] = arith.extsi %[[OFF]] : i32 to i64
// CHECK: %[[MUL:.*]] = arith.muli %[[W]], %c3_i64 : i64
// CHECK: %[[DIV:.*]] = arith.divsi %[[MUL]], %c8_i64 : i64
// CHECK: llvm.getelementptr %arg0[%[[DIV]]] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, i8
func.func @sparse_f6_dynamic_offset_i64_widened(
    %p: !fly.ptr<!fly.sparse_elem<2, f6E2M3FN>, global, align<16>>,
    %o: !fly.int_tuple<?{div=8}>)
    -> !fly.ptr<!fly.sparse_elem<2, f6E2M3FN>, global> {
  %q = fly.add_offset(%p, %o)
      : (!fly.ptr<!fly.sparse_elem<2, f6E2M3FN>, global, align<16>>, !fly.int_tuple<?{div=8}>)
      -> !fly.ptr<!fly.sparse_elem<2, f6E2M3FN>, global>
  return %q : !fly.ptr<!fly.sparse_elem<2, f6E2M3FN>, global>
}

// 1-bit-per-logical-element metadata: 16 logical sparse_elem<8, i8> = 2 bytes.
// CHECK-LABEL: @sparse_meta_i8_static_offset
// CHECK: llvm.getelementptr %arg0[2] : (!llvm.ptr<1>) -> !llvm.ptr<1>, i8
func.func @sparse_meta_i8_static_offset(%p: !fly.ptr<!fly.sparse_elem<8, i8>, global, align<16>>)
    -> !fly.ptr<!fly.sparse_elem<8, i8>, global, align<2>> {
  %o = fly.static : !fly.int_tuple<16>
  %q = fly.add_offset(%p, %o)
      : (!fly.ptr<!fly.sparse_elem<8, i8>, global, align<16>>, !fly.int_tuple<16>)
      -> !fly.ptr<!fly.sparse_elem<8, i8>, global, align<2>>
  return %q : !fly.ptr<!fly.sparse_elem<8, i8>, global, align<2>>
}

// Other fixed-width scalar dtypes: bf16, fp8 (f8E4M3FN), and sub-byte fp4 (f4E2M1FN).
// CHECK-LABEL: @sparse_bf16_static_offset
// CHECK: llvm.getelementptr %arg0[8] : (!llvm.ptr<1>) -> !llvm.ptr<1>, bf16
func.func @sparse_bf16_static_offset(%p: !fly.ptr<!fly.sparse_elem<2, bf16>, global, align<16>>)
    -> !fly.ptr<!fly.sparse_elem<2, bf16>, global, align<16>> {
  %o = fly.static : !fly.int_tuple<16>
  %q = fly.add_offset(%p, %o)
      : (!fly.ptr<!fly.sparse_elem<2, bf16>, global, align<16>>, !fly.int_tuple<16>)
      -> !fly.ptr<!fly.sparse_elem<2, bf16>, global, align<16>>
  return %q : !fly.ptr<!fly.sparse_elem<2, bf16>, global, align<16>>
}

// CHECK-LABEL: @sparse_fp8_static_offset
// CHECK: llvm.getelementptr %arg0[16] : (!llvm.ptr<1>) -> !llvm.ptr<1>, i8
func.func @sparse_fp8_static_offset(%p: !fly.ptr<!fly.sparse_elem<2, f8E4M3FN>, global, align<16>>)
    -> !fly.ptr<!fly.sparse_elem<2, f8E4M3FN>, global, align<16>> {
  %o = fly.static : !fly.int_tuple<32>
  %q = fly.add_offset(%p, %o)
      : (!fly.ptr<!fly.sparse_elem<2, f8E4M3FN>, global, align<16>>, !fly.int_tuple<32>)
      -> !fly.ptr<!fly.sparse_elem<2, f8E4M3FN>, global, align<16>>
  return %q : !fly.ptr<!fly.sparse_elem<2, f8E4M3FN>, global, align<16>>
}

// 32 logical sparse_elem<2, f4E2M1FN> = 16 physical f4 = 8 bytes (byte-scaled i8 GEP).
// CHECK-LABEL: @sparse_f4_static_offset
// CHECK: llvm.getelementptr %arg0[8] : (!llvm.ptr<1>) -> !llvm.ptr<1>, i8
func.func @sparse_f4_static_offset(%p: !fly.ptr<!fly.sparse_elem<2, f4E2M1FN>, global, align<16>>)
    -> !fly.ptr<!fly.sparse_elem<2, f4E2M1FN>, global, align<8>> {
  %o = fly.static : !fly.int_tuple<32>
  %q = fly.add_offset(%p, %o)
      : (!fly.ptr<!fly.sparse_elem<2, f4E2M1FN>, global, align<16>>, !fly.int_tuple<32>)
      -> !fly.ptr<!fly.sparse_elem<2, f4E2M1FN>, global, align<8>>
  return %q : !fly.ptr<!fly.sparse_elem<2, f4E2M1FN>, global, align<8>>
}

// BufferFatPtr: sparse_elem<2, f16> has effective width 16/2 = 8 bits = 1 byte/logical elem.
// CHECK-LABEL: @buffer_sparse_f16_byte_offset
// CHECK: %[[OFF:.*]] = llvm.extractvalue %arg0[1]
// CHECK-NOT: arith.muli
// CHECK-NOT: arith.divui
// CHECK: return %[[OFF]] : i32
func.func @buffer_sparse_f16_byte_offset(%p: !fly.ptr<!fly.sparse_elem<2, f16>, #fly_rocdl.buffer_desc>) -> i32 {
  %off = fly_rocdl.get_buffer_byte_offset(%p) : !fly.ptr<!fly.sparse_elem<2, f16>, #fly_rocdl.buffer_desc>
  return %off : i32
}

// BufferFatPtr: sparse_elem<2, i4> has effective width 4/2 = 2 bits -> bytes = off / 4.
// CHECK-LABEL: @buffer_sparse_i4_byte_offset
// CHECK: %[[OFF:.*]] = llvm.extractvalue %arg0[1]
// CHECK: %[[BYTES:.*]] = arith.divui %[[OFF]], %c4_i32 : i32
// CHECK: return %[[BYTES]] : i32
func.func @buffer_sparse_i4_byte_offset(%p: !fly.ptr<!fly.sparse_elem<2, i4>, #fly_rocdl.buffer_desc>) -> i32 {
  %off = fly_rocdl.get_buffer_byte_offset(%p) : !fly.ptr<!fly.sparse_elem<2, i4>, #fly_rocdl.buffer_desc>
  return %off : i32
}

// BufferFatPtr recast_iter: sparse_elem<2, f16> -> dense f16 divides logical offset by 2.
// CHECK-LABEL: @buffer_recast_sparse_to_dense_f16
// CHECK: %[[OFF:.*]] = llvm.extractvalue %arg0[1]
// CHECK: %[[SCALED:.*]] = arith.divui %[[OFF]], %c2_i32 : i32
// CHECK: llvm.insertvalue %[[SCALED]], %{{.*}}[1]
func.func @buffer_recast_sparse_to_dense_f16(%p: !fly.ptr<!fly.sparse_elem<2, f16>, #fly_rocdl.buffer_desc>)
    -> !fly.ptr<f16, #fly_rocdl.buffer_desc> {
  %q = fly.recast_iter(%p)
      : (!fly.ptr<!fly.sparse_elem<2, f16>, #fly_rocdl.buffer_desc>) -> !fly.ptr<f16, #fly_rocdl.buffer_desc>
  return %q : !fly.ptr<f16, #fly_rocdl.buffer_desc>
}

// Rational recast_layout: dense f16 (8:1) -> sparse_elem<2, f16> (16:1).
// Dynamic stride proves the recast layout algebra preserves and scales dynamic values.
// CHECK-LABEL: @recast_layout_dense_to_sparse
// CHECK: %[[S:.*]] = llvm.extractvalue %arg0[0, 0]
// CHECK: %[[DOUBLE:.*]] = arith.muli %[[S]], %c2_i32 : i32
// CHECK: llvm.insertvalue %[[DOUBLE]], %{{.*}}[0]
func.func @recast_layout_dense_to_sparse(%l: !fly.layout<(8,4):(1,?)>)
    -> !fly.layout<(16,4):(1,?{div=2})> {
  %r = fly.recast_layout(%l) {new_type_bits = 16 : i32, old_type_bits = 16 : i32,
                              new_sparsity = 2 : i32, old_sparsity = 1 : i32}
      : (!fly.layout<(8,4):(1,?)>) -> !fly.layout<(16,4):(1,?{div=2})>
  return %r : !fly.layout<(16,4):(1,?{div=2})>
}

// End-to-end sparse register allocation, tiled copy, vector SSA promotion, and vector load/store.
gpu.module @sparse_kernel_mod {
  // CHECK-LABEL: gpu.func @sparse_alloca_and_tiled_copy
  // CHECK-NOT: llvm.alloca
  // CHECK: %[[LD:.*]] = llvm.load %arg0 : !llvm.ptr<1> -> vector<8xf16>
  // CHECK: llvm.store %[[LD]], %arg1 {{.*}} : vector<8xf16>, !llvm.ptr<1>
  gpu.func @sparse_alloca_and_tiled_copy(
      %src_ptr: !fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>>,
      %dst_ptr: !fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>>) kernel {
    %frag_layout = fly.static : !fly.layout<16:1>
    %frag = fly.memref.alloca(%frag_layout)
        : (!fly.layout<16:1>) -> !fly.memref<!fly.sparse_elem<2, f16>, register, 16:1>
    %src_view = fly.make_view(%src_ptr, %frag_layout)
        : (!fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>>, !fly.layout<16:1>)
        -> !fly.memref<!fly.sparse_elem<2, f16>, global, 16:1, align<16>>
    %dst_view = fly.make_view(%dst_ptr, %frag_layout)
        : (!fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>>, !fly.layout<16:1>)
        -> !fly.memref<!fly.sparse_elem<2, f16>, global, 16:1, align<16>>
    %copy_atom = fly.make_copy_atom {valBits = 16 : i32, sparsity = 2 : i32}
        : !fly.copy_atom<!fly.universal_copy<128>, 16, 2>
    fly.copy(%copy_atom, %src_view, %frag)
        : (!fly.copy_atom<!fly.universal_copy<128>, 16, 2>,
           !fly.memref<!fly.sparse_elem<2, f16>, global, 16:1, align<16>>,
           !fly.memref<!fly.sparse_elem<2, f16>, register, 16:1>) -> ()
    %vec = fly.memref.load_vec(%frag)
        : (!fly.memref<!fly.sparse_elem<2, f16>, register, 16:1>) -> vector<8xf16>
    fly.memref.store_vec(%vec, %dst_view)
        : (vector<8xf16>, !fly.memref<!fly.sparse_elem<2, f16>, global, 16:1, align<16>>) -> ()
    gpu.return
  }

  // Multi-slice sparse register fragment: logical (16, 2):(1, 16) allocates 16 physical f16s,
  // slice 1 advances by logical 16 = 8 physical f16s = 128 bits.
  // CHECK-LABEL: gpu.func @sparse_multislice_regmem_promotion
  // CHECK-NOT: llvm.alloca
  // CHECK: %[[V0:.*]] = llvm.load %arg0 : !llvm.ptr<1> -> vector<8xf16>
  // CHECK: %[[P1:.*]] = llvm.getelementptr %arg0[8] : (!llvm.ptr<1>) -> !llvm.ptr<1>, f16
  // CHECK: %[[V1:.*]] = llvm.load %[[P1]] : !llvm.ptr<1> -> vector<8xf16>
  // CHECK: llvm.store %[[V0]], %arg1 : vector<8xf16>, !llvm.ptr<1>
  // CHECK: %[[D1:.*]] = llvm.getelementptr %arg1[8] : (!llvm.ptr<1>) -> !llvm.ptr<1>, f16
  // CHECK: llvm.store %[[V1]], %[[D1]] : vector<8xf16>, !llvm.ptr<1>
  gpu.func @sparse_multislice_regmem_promotion(
      %src_ptr: !fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>>,
      %dst_ptr: !fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>>) kernel {
    %layout = fly.static : !fly.layout<(16,2):(1,16)>
    %frag = fly.memref.alloca(%layout)
        : (!fly.layout<(16,2):(1,16)>) -> !fly.memref<!fly.sparse_elem<2, f16>, register, (16,2):(1,16)>
    %src_view = fly.make_view(%src_ptr, %layout)
        : (!fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>>, !fly.layout<(16,2):(1,16)>)
        -> !fly.memref<!fly.sparse_elem<2, f16>, global, (16,2):(1,16), align<16>>
    %dst_view = fly.make_view(%dst_ptr, %layout)
        : (!fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>>, !fly.layout<(16,2):(1,16)>)
        -> !fly.memref<!fly.sparse_elem<2, f16>, global, (16,2):(1,16), align<16>>
    %copy_atom = fly.make_copy_atom {valBits = 16 : i32, sparsity = 2 : i32}
        : !fly.copy_atom<!fly.universal_copy<128>, 16, 2>
    fly.copy(%copy_atom, %src_view, %frag)
        : (!fly.copy_atom<!fly.universal_copy<128>, 16, 2>,
           !fly.memref<!fly.sparse_elem<2, f16>, global, (16,2):(1,16), align<16>>,
           !fly.memref<!fly.sparse_elem<2, f16>, register, (16,2):(1,16)>) -> ()
    fly.copy(%copy_atom, %frag, %dst_view)
        : (!fly.copy_atom<!fly.universal_copy<128>, 16, 2>,
           !fly.memref<!fly.sparse_elem<2, f16>, register, (16,2):(1,16)>,
           !fly.memref<!fly.sparse_elem<2, f16>, global, (16,2):(1,16), align<16>>) -> ()
    gpu.return
  }

  // BufferCopy with sparse_elem<2, f16>: soffset scaling is 16 / (8 * 2) = 1.
  // CHECK-LABEL: gpu.func @sparse_buffer_copy_soffset
  // CHECK: rocdl.raw.ptr.buffer.load %{{.*}}, %{{.*}}, %arg2, 0 : i128
  gpu.func @sparse_buffer_copy_soffset(
      %src_ptr: !fly.ptr<!fly.sparse_elem<2, f16>, #fly_rocdl.buffer_desc, align<16>>,
      %dst_ptr: !fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>>,
      %soffset: i32) kernel {
    %layout = fly.static : !fly.layout<16:1>
    %frag = fly.memref.alloca(%layout)
        : (!fly.layout<16:1>) -> !fly.memref<!fly.sparse_elem<2, f16>, register, 16:1>
    %src_view = fly.make_view(%src_ptr, %layout)
        : (!fly.ptr<!fly.sparse_elem<2, f16>, #fly_rocdl.buffer_desc, align<16>>, !fly.layout<16:1>)
        -> !fly.memref<!fly.sparse_elem<2, f16>, #fly_rocdl.buffer_desc, 16:1, align<16>>
    %dst_view = fly.make_view(%dst_ptr, %layout)
        : (!fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>>, !fly.layout<16:1>)
        -> !fly.memref<!fly.sparse_elem<2, f16>, global, 16:1, align<16>>
    %atom0 = fly.make_copy_atom {valBits = 16 : i32, sparsity = 2 : i32}
        : !fly.copy_atom<!fly_rocdl.cdna3.buffer_copy<128>, 16, 2>
    %atom = fly.atom.set_value(%atom0, "soffset", %soffset)
        : (!fly.copy_atom<!fly_rocdl.cdna3.buffer_copy<128>, 16, 2>, i32)
        -> !fly.copy_atom<!fly_rocdl.cdna3.buffer_copy<128>, 16, 2>
    fly.copy(%atom, %src_view, %frag)
        : (!fly.copy_atom<!fly_rocdl.cdna3.buffer_copy<128>, 16, 2>,
           !fly.memref<!fly.sparse_elem<2, f16>, #fly_rocdl.buffer_desc, 16:1, align<16>>,
           !fly.memref<!fly.sparse_elem<2, f16>, register, 16:1>) -> ()
    %vec = fly.memref.load_vec(%frag)
        : (!fly.memref<!fly.sparse_elem<2, f16>, register, 16:1>) -> vector<8xf16>
    fly.memref.store_vec(%vec, %dst_view)
        : (vector<8xf16>, !fly.memref<!fly.sparse_elem<2, f16>, global, 16:1, align<16>>) -> ()
    gpu.return
  }

  // Multi-chunk 2D sparse memref.load_vec / store_vec: logical (16, 2):(1, 32) loads two
  // physical vector<8xf16> chunks at physical offsets 0 and 16 f16s.
  // CHECK-LABEL: gpu.func @sparse_multichunk_load_store_vec
  // CHECK: llvm.load %arg0 {{.*}} : !llvm.ptr<1> -> vector<8xf16>
  // CHECK: %[[S1:.*]] = llvm.getelementptr %arg0[16] : (!llvm.ptr<1>) -> !llvm.ptr<1>, f16
  // CHECK: llvm.load %[[S1]] {{.*}} : !llvm.ptr<1> -> vector<8xf16>
  // CHECK: llvm.store %{{.*}}, %arg1 {{.*}} : vector<8xf16>, !llvm.ptr<1>
  // CHECK: %[[D1:.*]] = llvm.getelementptr %arg1[16] : (!llvm.ptr<1>) -> !llvm.ptr<1>, f16
  // CHECK: llvm.store %{{.*}}, %[[D1]] {{.*}} : vector<8xf16>, !llvm.ptr<1>
  gpu.func @sparse_multichunk_load_store_vec(
      %src_ptr: !fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>>,
      %dst_ptr: !fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>>) kernel {
    %layout = fly.static : !fly.layout<(16,2):(1,32)>
    %src_view = fly.make_view(%src_ptr, %layout)
        : (!fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>>, !fly.layout<(16,2):(1,32)>)
        -> !fly.memref<!fly.sparse_elem<2, f16>, global, (16,2):(1,32), align<16>>
    %dst_view = fly.make_view(%dst_ptr, %layout)
        : (!fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>>, !fly.layout<(16,2):(1,32)>)
        -> !fly.memref<!fly.sparse_elem<2, f16>, global, (16,2):(1,32), align<16>>
    %vec = fly.memref.load_vec(%src_view)
        : (!fly.memref<!fly.sparse_elem<2, f16>, global, (16,2):(1,32), align<16>>) -> vector<16xf16>
    fly.memref.store_vec(%vec, %dst_view)
        : (vector<16xf16>, !fly.memref<!fly.sparse_elem<2, f16>, global, (16,2):(1,32), align<16>>) -> ()
    gpu.return
  }

  // 1-element sub-byte vector access (vector<1xi4> = 4 bits < 1 byte) on swizzled shared memory
  // must not divide by zero in fitsSwizzleGranule, and must emit exact Swizzle<3,4,3> bit math + store.
  // CHECK-LABEL: gpu.func @sparse_subbyte_swizzled_1elem_load
  // CHECK: llvm.ptrtoint %arg0 : !llvm.ptr<3> to i64
  // CHECK: arith.andi %{{.*}}, %c896_i64 : i64
  // CHECK: arith.shrui %{{.*}}, %c3_i64 : i64
  // CHECK: arith.xori %{{.*}}, %{{.*}} : i64
  // CHECK: %[[SPTR:.*]] = llvm.inttoptr %{{.*}} : i64 to !llvm.ptr<3>
  // CHECK: %[[V:.*]] = llvm.load %[[SPTR]] <alignment = 1> : !llvm.ptr<3> -> vector<1xi4>
  // CHECK: llvm.store %[[V]], %arg1 <alignment = 1> : vector<1xi4>, !llvm.ptr<1>
  gpu.func @sparse_subbyte_swizzled_1elem_load(
      %smem_view: !fly.memref<!fly.sparse_elem<2, i4>, shared, 2:1, S<3,4,3>>,
      %dst_view: !fly.memref<!fly.sparse_elem<2, i4>, global, 2:1>) kernel {
    %vec = fly.memref.load_vec(%smem_view)
        : (!fly.memref<!fly.sparse_elem<2, i4>, shared, 2:1, S<3,4,3>>) -> vector<1xi4>
    fly.memref.store_vec(%vec, %dst_view)
        : (vector<1xi4>, !fly.memref<!fly.sparse_elem<2, i4>, global, 2:1>) -> ()
    gpu.return
  }

  // Non-zero contigIdx (`contigIdx == 1` on row-major `(2, 8):(16, 1)`) exercises
  // permuteLoadedVec (`load_vec` -> col-major store) and permuteForStore (`in_vec` -> row-major `store_vec`).
  // CHECK-LABEL: gpu.func @sparse_multichunk_rowmajor_permute
  // CHECK: llvm.load %arg0 {{.*}} : !llvm.ptr<1> -> vector<4xf16>
  // CHECK: %[[RS1:.*]] = llvm.getelementptr %arg0[8] : (!llvm.ptr<1>) -> !llvm.ptr<1>, f16
  // CHECK: llvm.load %[[RS1]] {{.*}} : !llvm.ptr<1> -> vector<4xf16>
  // CHECK: vector.transpose %{{.*}}, [1, 0] : vector<2x4xf16> to vector<4x2xf16>
  // CHECK: llvm.store %{{.*}}, %arg1 {{.*}} : vector<8xf16>, !llvm.ptr<1>
  // CHECK: vector.transpose %{{.*}}, [1, 0] : vector<4x2xf16> to vector<2x4xf16>
  // CHECK: llvm.store %{{.*}}, %arg2 {{.*}} : vector<4xf16>, !llvm.ptr<1>
  // CHECK: %[[RD1:.*]] = llvm.getelementptr %arg2[8] : (!llvm.ptr<1>) -> !llvm.ptr<1>, f16
  // CHECK: llvm.store %{{.*}}, %[[RD1]] {{.*}} : vector<4xf16>, !llvm.ptr<1>
  gpu.func @sparse_multichunk_rowmajor_permute(
      %src_ptr: !fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>>,
      %col_dst_ptr: !fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>>,
      %row_dst_ptr: !fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>>,
      %in_vec: vector<8xf16>) kernel {
    %row_layout = fly.static : !fly.layout<(2,8):(16,1)>
    %col_layout = fly.static : !fly.layout<16:1>
    %src_view = fly.make_view(%src_ptr, %row_layout)
        : (!fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>>, !fly.layout<(2,8):(16,1)>)
        -> !fly.memref<!fly.sparse_elem<2, f16>, global, (2,8):(16,1), align<16>>
    %col_dst_view = fly.make_view(%col_dst_ptr, %col_layout)
        : (!fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>>, !fly.layout<16:1>)
        -> !fly.memref<!fly.sparse_elem<2, f16>, global, 16:1, align<16>>
    %row_dst_view = fly.make_view(%row_dst_ptr, %row_layout)
        : (!fly.ptr<!fly.sparse_elem<2, f16>, global, align<16>>, !fly.layout<(2,8):(16,1)>)
        -> !fly.memref<!fly.sparse_elem<2, f16>, global, (2,8):(16,1), align<16>>
    %vec = fly.memref.load_vec(%src_view)
        : (!fly.memref<!fly.sparse_elem<2, f16>, global, (2,8):(16,1), align<16>>) -> vector<8xf16>
    fly.memref.store_vec(%vec, %col_dst_view)
        : (vector<8xf16>, !fly.memref<!fly.sparse_elem<2, f16>, global, 16:1, align<16>>) -> ()
    fly.memref.store_vec(%in_vec, %row_dst_view)
        : (vector<8xf16>, !fly.memref<!fly.sparse_elem<2, f16>, global, (2,8):(16,1), align<16>>) -> ()
    gpu.return
  }

  // Non-identity BufferCopy soffset scaling across 2x (f32), 1/2x (i8), 1/4x (i4), 1/8x (meta8),
  // and 3/8x i64-widened (f6E2M3FN), plus BufferCopyLDS, BufferAtomic, and BufferLoadAsyncLDS.
  // CHECK-LABEL: gpu.func @sparse_buffer_soffset_non_identity_scales
  // CHECK: %[[F32_SOFF:.*]] = arith.muli %arg7, %c2_i32 : i32
  // CHECK: rocdl.raw.ptr.buffer.load %{{.*}}, %{{.*}}, %[[F32_SOFF]], 0 : i64
  // CHECK: %[[I8_SOFF:.*]] = arith.divui %arg7, %c2_i32 : i32
  // CHECK: rocdl.raw.ptr.buffer.load.lds %{{.*}}, %{{.*}}, %c4_i32, %{{.*}}, %[[I8_SOFF]], %c0_i32, 0
  // CHECK: %[[I4_SOFF:.*]] = arith.divui %arg7, %c4_i32 : i32
  // CHECK: rocdl.raw.ptr.buffer.load.async.lds %{{.*}}, %{{.*}}, %c4_i32, %{{.*}}, %[[I4_SOFF]], %c0_i32, 0
  // CHECK: %[[META_SOFF:.*]] = arith.divui %arg7, %c8_i32 : i32
  // CHECK: rocdl.raw.ptr.buffer.load %{{.*}}, %{{.*}}, %[[META_SOFF]], 0 : i32
  // CHECK: %[[F6_W:.*]] = arith.extui %arg7 : i32 to i64
  // CHECK: %[[F6_M:.*]] = arith.muli %[[F6_W]], %c3_i64 : i64
  // CHECK: %[[F6_D:.*]] = arith.divui %[[F6_M]], %c8_i64 : i64
  // CHECK: %[[F6_SOFF:.*]] = arith.trunci %[[F6_D]] : i64 to i32
  // CHECK: rocdl.raw.ptr.buffer.load %{{.*}}, %{{.*}}, %[[F6_SOFF]], 0 : i96
  // CHECK: %[[ATOM_SOFF:.*]] = arith.muli %arg7, %c2_i32 : i32
  // CHECK: rocdl.raw.ptr.buffer.atomic.fadd %{{.*}}, %{{.*}}, %{{.*}}, %[[ATOM_SOFF]], 0 : f32
  gpu.func @sparse_buffer_soffset_non_identity_scales(
      %p_f32: !fly.ptr<!fly.sparse_elem<2, f32>, #fly_rocdl.buffer_desc, align<16>>,
      %p_i8: !fly.ptr<!fly.sparse_elem<2, i8>, #fly_rocdl.buffer_desc, align<16>>,
      %p_i4: !fly.ptr<!fly.sparse_elem<2, i4>, #fly_rocdl.buffer_desc, align<16>>,
      %p_meta: !fly.ptr<!fly.sparse_elem<8, i8>, #fly_rocdl.buffer_desc, align<16>>,
      %p_f6: !fly.ptr<!fly.sparse_elem<2, f6E2M3FN>, #fly_rocdl.buffer_desc, align<16>>,
      %lds_i8: !fly.memref<!fly.sparse_elem<2, i8>, shared, 8:1>,
      %lds_i4: !fly.memref<!fly.sparse_elem<2, i4>, shared, 16:1>,
      %soffset: i32,
      %sink_f32: !fly.ptr<f32, global, align<16>>,
      %sink_i32: !fly.ptr<i32, global, align<16>>) kernel {
    %l4 = fly.static : !fly.layout<4:1>
    %l8 = fly.static : !fly.layout<8:1>
    %l16 = fly.static : !fly.layout<16:1>
    %l32 = fly.static : !fly.layout<32:1>

    // 1. sparse_elem<2, f32> -> 32 / (8 * 2) = 2x soffset
    %v_f32 = fly.make_view(%p_f32, %l4)
        : (!fly.ptr<!fly.sparse_elem<2, f32>, #fly_rocdl.buffer_desc, align<16>>, !fly.layout<4:1>)
        -> !fly.memref<!fly.sparse_elem<2, f32>, #fly_rocdl.buffer_desc, 4:1, align<16>>
    %r_f32 = fly.memref.alloca(%l4)
        : (!fly.layout<4:1>) -> !fly.memref<!fly.sparse_elem<2, f32>, register, 4:1>
    %a_f32_0 = fly.make_copy_atom {valBits = 32 : i32, sparsity = 2 : i32}
        : !fly.copy_atom<!fly_rocdl.cdna3.buffer_copy<64>, 32, 2>
    %a_f32 = fly.atom.set_value(%a_f32_0, "soffset", %soffset)
        : (!fly.copy_atom<!fly_rocdl.cdna3.buffer_copy<64>, 32, 2>, i32)
        -> !fly.copy_atom<!fly_rocdl.cdna3.buffer_copy<64>, 32, 2>
    fly.copy(%a_f32, %v_f32, %r_f32)
        : (!fly.copy_atom<!fly_rocdl.cdna3.buffer_copy<64>, 32, 2>,
           !fly.memref<!fly.sparse_elem<2, f32>, #fly_rocdl.buffer_desc, 4:1, align<16>>,
           !fly.memref<!fly.sparse_elem<2, f32>, register, 4:1>) -> ()
    %vec_f32 = fly.memref.load_vec(%r_f32)
        : (!fly.memref<!fly.sparse_elem<2, f32>, register, 4:1>) -> vector<2xf32>
    fly.ptr.store(%vec_f32, %sink_f32) : (vector<2xf32>, !fly.ptr<f32, global, align<16>>) -> ()

    // 2. CDNA3BufferCopyLDS on sparse_elem<2, i8> -> 8 / (8 * 2) = 1/2x soffset
    %v_i8 = fly.make_view(%p_i8, %l8)
        : (!fly.ptr<!fly.sparse_elem<2, i8>, #fly_rocdl.buffer_desc, align<16>>, !fly.layout<8:1>)
        -> !fly.memref<!fly.sparse_elem<2, i8>, #fly_rocdl.buffer_desc, 8:1, align<16>>
    %a_lds_0 = fly.make_copy_atom {valBits = 8 : i32, sparsity = 2 : i32}
        : !fly.copy_atom<!fly_rocdl.cdna3.buffer_copy_lds<32>, 8, 2>
    %a_lds = fly.atom.set_value(%a_lds_0, "soffset", %soffset)
        : (!fly.copy_atom<!fly_rocdl.cdna3.buffer_copy_lds<32>, 8, 2>, i32)
        -> !fly.copy_atom<!fly_rocdl.cdna3.buffer_copy_lds<32>, 8, 2>
    fly.copy_atom_call(%a_lds, %v_i8, %lds_i8)
        : (!fly.copy_atom<!fly_rocdl.cdna3.buffer_copy_lds<32>, 8, 2>,
           !fly.memref<!fly.sparse_elem<2, i8>, #fly_rocdl.buffer_desc, 8:1, align<16>>,
           !fly.memref<!fly.sparse_elem<2, i8>, shared, 8:1>) -> ()

    // 3. CDNA4BufferLoadAsyncLDS on sparse_elem<2, i4> -> 4 / (8 * 2) = 1/4x soffset
    %v_i4 = fly.make_view(%p_i4, %l16)
        : (!fly.ptr<!fly.sparse_elem<2, i4>, #fly_rocdl.buffer_desc, align<16>>, !fly.layout<16:1>)
        -> !fly.memref<!fly.sparse_elem<2, i4>, #fly_rocdl.buffer_desc, 16:1, align<16>>
    %a_async_0 = fly.make_copy_atom {valBits = 4 : i32, sparsity = 2 : i32}
        : !fly.copy_atom<!fly_rocdl.cdna4.buffer_load_async_lds<32>, 4, 2>
    %a_async = fly.atom.set_value(%a_async_0, "soffset", %soffset)
        : (!fly.copy_atom<!fly_rocdl.cdna4.buffer_load_async_lds<32>, 4, 2>, i32)
        -> !fly.copy_atom<!fly_rocdl.cdna4.buffer_load_async_lds<32>, 4, 2>
    fly.copy_atom_call(%a_async, %v_i4, %lds_i4)
        : (!fly.copy_atom<!fly_rocdl.cdna4.buffer_load_async_lds<32>, 4, 2>,
           !fly.memref<!fly.sparse_elem<2, i4>, #fly_rocdl.buffer_desc, 16:1, align<16>>,
           !fly.memref<!fly.sparse_elem<2, i4>, shared, 16:1>) -> ()

    // 4. sparse_elem<8, i8> metadata -> 8 / (8 * 8) = 1/8x soffset
    %v_meta = fly.make_view(%p_meta, %l32)
        : (!fly.ptr<!fly.sparse_elem<8, i8>, #fly_rocdl.buffer_desc, align<16>>, !fly.layout<32:1>)
        -> !fly.memref<!fly.sparse_elem<8, i8>, #fly_rocdl.buffer_desc, 32:1, align<16>>
    %r_meta = fly.memref.alloca(%l32)
        : (!fly.layout<32:1>) -> !fly.memref<!fly.sparse_elem<8, i8>, register, 32:1>
    %a_meta_0 = fly.make_copy_atom {valBits = 8 : i32, sparsity = 8 : i32}
        : !fly.copy_atom<!fly_rocdl.cdna3.buffer_copy<32>, 8, 8>
    %a_meta = fly.atom.set_value(%a_meta_0, "soffset", %soffset)
        : (!fly.copy_atom<!fly_rocdl.cdna3.buffer_copy<32>, 8, 8>, i32)
        -> !fly.copy_atom<!fly_rocdl.cdna3.buffer_copy<32>, 8, 8>
    fly.copy(%a_meta, %v_meta, %r_meta)
        : (!fly.copy_atom<!fly_rocdl.cdna3.buffer_copy<32>, 8, 8>,
           !fly.memref<!fly.sparse_elem<8, i8>, #fly_rocdl.buffer_desc, 32:1, align<16>>,
           !fly.memref<!fly.sparse_elem<8, i8>, register, 32:1>) -> ()
    %vec_meta = fly.memref.load_vec(%r_meta)
        : (!fly.memref<!fly.sparse_elem<8, i8>, register, 32:1>) -> vector<4xi8>
    %meta_i32 = vector.bitcast %vec_meta : vector<4xi8> to vector<1xi32>
    fly.ptr.store(%meta_i32, %sink_i32) : (vector<1xi32>, !fly.ptr<i32, global, align<16>>) -> ()

    // 5. sparse_elem<2, f6E2M3FN> -> 6 / (8 * 2) = 3/8x widened i64 soffset
    %v_f6 = fly.make_view(%p_f6, %l32)
        : (!fly.ptr<!fly.sparse_elem<2, f6E2M3FN>, #fly_rocdl.buffer_desc, align<16>>, !fly.layout<32:1>)
        -> !fly.memref<!fly.sparse_elem<2, f6E2M3FN>, #fly_rocdl.buffer_desc, 32:1, align<16>>
    %r_f6 = fly.memref.alloca(%l32)
        : (!fly.layout<32:1>) -> !fly.memref<!fly.sparse_elem<2, f6E2M3FN>, register, 32:1>
    %a_f6_0 = fly.make_copy_atom {valBits = 6 : i32, sparsity = 2 : i32}
        : !fly.copy_atom<!fly_rocdl.cdna3.buffer_copy<96>, 6, 2>
    %a_f6 = fly.atom.set_value(%a_f6_0, "soffset", %soffset)
        : (!fly.copy_atom<!fly_rocdl.cdna3.buffer_copy<96>, 6, 2>, i32)
        -> !fly.copy_atom<!fly_rocdl.cdna3.buffer_copy<96>, 6, 2>
    fly.copy(%a_f6, %v_f6, %r_f6)
        : (!fly.copy_atom<!fly_rocdl.cdna3.buffer_copy<96>, 6, 2>,
           !fly.memref<!fly.sparse_elem<2, f6E2M3FN>, #fly_rocdl.buffer_desc, 32:1, align<16>>,
           !fly.memref<!fly.sparse_elem<2, f6E2M3FN>, register, 32:1>) -> ()
    %vec_f6 = fly.memref.load_vec(%r_f6)
        : (!fly.memref<!fly.sparse_elem<2, f6E2M3FN>, register, 32:1>) -> vector<16xf6E2M3FN>
    %f6_i32 = vector.bitcast %vec_f6 : vector<16xf6E2M3FN> to vector<3xi32>
    fly.ptr.store(%f6_i32, %sink_i32) : (vector<3xi32>, !fly.ptr<i32, global, align<16>>) -> ()

    // 6. CDNA3BufferAtomic on sparse_elem<2, f32> (1 physical f32 = 2 logical elems)
    %l2 = fly.static : !fly.layout<2:1>
    %v_f32_2 = fly.make_view(%p_f32, %l2)
        : (!fly.ptr<!fly.sparse_elem<2, f32>, #fly_rocdl.buffer_desc, align<16>>, !fly.layout<2:1>)
        -> !fly.memref<!fly.sparse_elem<2, f32>, #fly_rocdl.buffer_desc, 2:1, align<16>>
    %a_atom_0 = fly.make_copy_atom {valBits = 32 : i32, sparsity = 2 : i32}
        : !fly.copy_atom<!fly_rocdl.cdna3.buffer_atomic<#fly<atomic_op add>, f32>, 32, 2>
    %a_atom = fly.atom.set_value(%a_atom_0, "soffset", %soffset)
        : (!fly.copy_atom<!fly_rocdl.cdna3.buffer_atomic<#fly<atomic_op add>, f32>, 32, 2>, i32)
        -> !fly.copy_atom<!fly_rocdl.cdna3.buffer_atomic<#fly<atomic_op add>, f32>, 32, 2>
    %cst_f32 = arith.constant 1.000000e+00 : f32
    fly.copy_atom_call_ssa(%a_atom, %cst_f32, %v_f32_2)
        {operandSegmentSizes = array<i32: 1, 1, 1, 0>}
        : (!fly.copy_atom<!fly_rocdl.cdna3.buffer_atomic<#fly<atomic_op add>, f32>, 32, 2>,
           f32,
           !fly.memref<!fly.sparse_elem<2, f32>, #fly_rocdl.buffer_desc, 2:1, align<16>>) -> ()
    gpu.return
  }
}
