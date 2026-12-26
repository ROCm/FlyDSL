// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors
// RUN: %fly-opt %s --split-input-file --verify-diagnostics

func.func @buffer_offset_from_global(%ptr: !fly.ptr<f32, global>) {
  // expected-error @+1 {{expected a buffer_desc address space pointer}}
  %off = fly_rocdl.get_buffer_byte_offset(%ptr) : !fly.ptr<f32, global>
  return
}

// -----

// An error in the Core result of an operation is reported on the operation.
func.func @non_injective_complement(%layout: !fly.layout<(3,2):(1,2)>, %codomain: !fly.int_tuple<12>) {
  // expected-error @+2 {{invalid layout algebra result: !non-injective-layout (in complement)}}
  // expected-error @+1 {{failed to infer returned types}}
  %0 = fly.complement(%layout, %codomain) : (!fly.layout<(3,2):(1,2)>, !fly.int_tuple<12>) -> !fly.layout<1:0>
  return
}

// -----

// A fragment covers whole tiles of the tiled MMA (32x16x16 here): an extent that is not a multiple
// of the tile would make it, and the copies through it, reach past the view. Two atoms along M
// make the M tile 32, so each check is against its own mode's tile.

func.func @k_tail(
    %tiled_mma: !fly.tiled_mma<!fly.mma_atom<!fly_rocdl.cdna3.mfma<16x16x16, (f16, f16) -> f32>>, <(2,1,1):(1,0,0)>>,
    %ptr: !fly.ptr<f16, shared>) {
  %layout = fly.static : !fly.layout<(16,24):(1,16)>
  %input = fly.make_view(%ptr, %layout) : (!fly.ptr<f16, shared>, !fly.layout<(16,24):(1,16)>) -> !fly.memref<f16, shared, (16,24):(1,16)>
  // expected-error @+2 {{MmaMakeFragmentOp: the K extent 24 is not a multiple of the tiled MMA's K tile 16}}
  // expected-error @+1 {{failed to infer returned types}}
  %frag = fly.mma.make_fragment(b, %tiled_mma, %input) : (!fly.tiled_mma<!fly.mma_atom<!fly_rocdl.cdna3.mfma<16x16x16, (f16, f16) -> f32>>, <(2,1,1):(1,0,0)>>, !fly.memref<f16, shared, (16,24):(1,16)>) -> !fly.memref<f16, register, (4,1,2):(1,0,4)>
  return
}

// -----

func.func @m_tail(
    %tiled_mma: !fly.tiled_mma<!fly.mma_atom<!fly_rocdl.cdna3.mfma<16x16x16, (f16, f16) -> f32>>, <(2,1,1):(1,0,0)>>,
    %ptr: !fly.ptr<f16, shared>) {
  %layout = fly.static : !fly.layout<(48,16):(1,48)>
  %input = fly.make_view(%ptr, %layout) : (!fly.ptr<f16, shared>, !fly.layout<(48,16):(1,48)>) -> !fly.memref<f16, shared, (48,16):(1,48)>
  // expected-error @+2 {{MmaMakeFragmentOp: the M extent 48 is not a multiple of the tiled MMA's M tile 32}}
  // expected-error @+1 {{failed to infer returned types}}
  %frag = fly.mma.make_fragment(a, %tiled_mma, %input) : (!fly.tiled_mma<!fly.mma_atom<!fly_rocdl.cdna3.mfma<16x16x16, (f16, f16) -> f32>>, <(2,1,1):(1,0,0)>>, !fly.memref<f16, shared, (48,16):(1,48)>) -> !fly.memref<f16, register, (4,2,1):(1,4,0)>
  return
}

// -----

func.func @n_tail(
    %tiled_mma: !fly.tiled_mma<!fly.mma_atom<!fly_rocdl.cdna3.mfma<16x16x16, (f16, f16) -> f32>>, <(2,1,1):(1,0,0)>>,
    %ptr: !fly.ptr<f32, shared>) {
  %layout = fly.static : !fly.layout<(32,8):(1,32)>
  %input = fly.make_view(%ptr, %layout) : (!fly.ptr<f32, shared>, !fly.layout<(32,8):(1,32)>) -> !fly.memref<f32, shared, (32,8):(1,32)>
  // expected-error @+2 {{MmaMakeFragmentOp: the N extent 8 is not a multiple of the tiled MMA's N tile 16}}
  // expected-error @+1 {{failed to infer returned types}}
  %frag = fly.mma.make_fragment(c, %tiled_mma, %input) : (!fly.tiled_mma<!fly.mma_atom<!fly_rocdl.cdna3.mfma<16x16x16, (f16, f16) -> f32>>, <(2,1,1):(1,0,0)>>, !fly.memref<f32, shared, (32,8):(1,32)>) -> !fly.memref<f32, register, (4,1,1):(1,0,0)>
  return
}

// -----

// A permutation sets the tile: M 64 here, so 32 rows are a partial tile.
func.func @permuted_m_tail(
    %tiled_mma: !fly.tiled_mma<!fly.mma_atom<!fly_rocdl.cdna3.mfma<16x16x16, (f16, f16) -> f32>>, <(1,1,1):(0,1,2)>, !fly.tile<[64|16|16]>>,
    %ptr: !fly.ptr<f16, shared>) {
  %layout = fly.static : !fly.layout<(32,16):(1,32)>
  %input = fly.make_view(%ptr, %layout) : (!fly.ptr<f16, shared>, !fly.layout<(32,16):(1,32)>) -> !fly.memref<f16, shared, (32,16):(1,32)>
  // expected-error @+2 {{MmaMakeFragmentOp: the M extent 32 is not a multiple of the tiled MMA's M tile 64}}
  // expected-error @+1 {{failed to infer returned types}}
  %frag = fly.mma.make_fragment(a, %tiled_mma, %input) : (!fly.tiled_mma<!fly.mma_atom<!fly_rocdl.cdna3.mfma<16x16x16, (f16, f16) -> f32>>, <(1,1,1):(0,1,2)>, !fly.tile<[64|16|16]>>, !fly.memref<f16, shared, (32,16):(1,32)>) -> !fly.memref<f16, register, (4,2,1):(1,4,0)>
  return
}

// -----

func.func @mma_ssa_neither(
    %a: !fly.mma_atom<!fly.universal_fma<1x1x1, (f32, f32) -> f32>>,
    %f: f32) {
  // expected-error@+1 {{must specify either a single SSA result or a 'dst' operand, not neither}}
  fly.mma_atom_call_ssa(%a, %f, %f, %f)
      : (!fly.mma_atom<!fly.universal_fma<1x1x1, (f32, f32) -> f32>>, f32, f32, f32) -> ()
  return
}

// -----

func.func @mma_ssa_both(
    %a: !fly.mma_atom<!fly.universal_fma<1x1x1, (f32, f32) -> f32>>,
    %f: f32,
    %d: !fly.memref<f32, register, 1:1>) {
  // expected-error@+1 {{must specify either a single SSA result or a 'dst' operand, not both}}
  %r = fly.mma_atom_call_ssa(%a, %f, %f, %f) dst = %d
      : (!fly.mma_atom<!fly.universal_fma<1x1x1, (f32, f32) -> f32>>,
         !fly.memref<f32, register, 1:1>, f32, f32, f32) -> f32
  return
}
