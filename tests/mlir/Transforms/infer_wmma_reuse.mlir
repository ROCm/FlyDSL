// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors
// RUN: %fly-opt %s --split-input-file --fly-rocdl-infer-wmma-reuse | FileCheck %s

// The hint says "the WMMA before me reads this same operand". The pass sets it on a call
// that leaves it absent, from the preceding MMA call of the same block, and leaves a call
// that carries the attribute as written.

!atom = !fly.mma_atom<!fly_rocdl.gfx1250.wmma_scale<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, opselA = 0, opselB = 0, modC = 0, blockSize = 32>>
!ab = vector<16xi32>
!acc = vector<8xf32>

// A run sharing one A: the first call never carries the hint, the rest do. B changes every
// call, so reuseB stays false throughout.
// CHECK-LABEL: @run_sharing_a
// CHECK:      fly.mma_atom_call_ssa(%[[ATOM:[^,]*]], %[[A:[^,]*]], %{{[^)]*}}) :
// CHECK:      fly.mma_atom_call_ssa(%[[ATOM]], %[[A]], %{{[^)]*}}) {reuseA = true}
// CHECK:      fly.mma_atom_call_ssa(%[[ATOM]], %[[A]], %{{[^)]*}}) {reuseA = true}
func.func @run_sharing_a(%atom: !atom, %a: !ab, %b0: !ab, %b1: !ab, %b2: !ab, %c: !acc) -> !acc {
  %r0 = fly.mma_atom_call_ssa(%atom, %a, %b0, %c) : (!atom, !ab, !ab, !acc) -> !acc
  %r1 = fly.mma_atom_call_ssa(%atom, %a, %b1, %r0) : (!atom, !ab, !ab, !acc) -> !acc
  %r2 = fly.mma_atom_call_ssa(%atom, %a, %b2, %r1) : (!atom, !ab, !ab, !acc) -> !acc
  return %r2 : !acc
}

// -----

// Two runs back to back: the first call of the second run reads a different A, so it starts
// over at false even though it is not the first call of the block.
// CHECK-LABEL: @two_runs
// CHECK:      fly.mma_atom_call_ssa({{.*}}) :
// CHECK-NEXT: fly.mma_atom_call_ssa({{.*}}) {reuseA = true}
// CHECK-NEXT: fly.mma_atom_call_ssa({{.*}}) :
// CHECK-NEXT: fly.mma_atom_call_ssa({{.*}}) {reuseA = true}
func.func @two_runs(%atom: !fly.mma_atom<!fly_rocdl.gfx1250.wmma_scale<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, opselA = 0, opselB = 0, modC = 0, blockSize = 32>>,
                    %a0: vector<16xi32>, %a1: vector<16xi32>, %b0: vector<16xi32>, %b1: vector<16xi32>, %c: vector<8xf32>) -> vector<8xf32> {
  %r0 = fly.mma_atom_call_ssa(%atom, %a0, %b0, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.wmma_scale<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, opselA = 0, opselB = 0, modC = 0, blockSize = 32>>, vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
  %r1 = fly.mma_atom_call_ssa(%atom, %a0, %b1, %r0) : (!fly.mma_atom<!fly_rocdl.gfx1250.wmma_scale<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, opselA = 0, opselB = 0, modC = 0, blockSize = 32>>, vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
  %r2 = fly.mma_atom_call_ssa(%atom, %a1, %b0, %r1) : (!fly.mma_atom<!fly_rocdl.gfx1250.wmma_scale<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, opselA = 0, opselB = 0, modC = 0, blockSize = 32>>, vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
  %r3 = fly.mma_atom_call_ssa(%atom, %a1, %b1, %r2) : (!fly.mma_atom<!fly_rocdl.gfx1250.wmma_scale<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, opselA = 0, opselB = 0, modC = 0, blockSize = 32>>, vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
  return %r3 : vector<8xf32>
}

// -----

// A call that carries the attribute keeps it: the kernel knows something the pass does not.
// CHECK-LABEL: @written_wins
// CHECK:      fly.mma_atom_call_ssa({{.*}}) :
// CHECK-NEXT: fly.mma_atom_call_ssa({{.*}}) {reuseA = false, reuseB = true}
func.func @written_wins(%atom: !fly.mma_atom<!fly_rocdl.gfx1250.wmma_scale<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, opselA = 0, opselB = 0, modC = 0, blockSize = 32>>,
                        %a: vector<16xi32>, %b: vector<16xi32>, %c: vector<8xf32>) -> vector<8xf32> {
  %r0 = fly.mma_atom_call_ssa(%atom, %a, %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.wmma_scale<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, opselA = 0, opselB = 0, modC = 0, blockSize = 32>>, vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
  %r1 = fly.mma_atom_call_ssa(%atom, %a, %b, %r0) {reuseA = false, reuseB = true} : (!fly.mma_atom<!fly_rocdl.gfx1250.wmma_scale<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, opselA = 0, opselB = 0, modC = 0, blockSize = 32>>, vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
  return %r1 : vector<8xf32>
}

// -----

// An atom whose instruction has no such hint is left alone entirely, so lowering keeps
// reporting a call that asks for one rather than seeing an inferred false.
// CHECK-LABEL: @other_atom_untouched
// CHECK-NOT: reuse
func.func @other_atom_untouched(%atom: !fly.mma_atom<!fly_rocdl.cdna3.mfma<16x16x16, (f16, f16) -> f32>>,
                                %a: vector<4xf16>, %b: vector<4xf16>, %c: vector<4xf32>) -> vector<4xf32> {
  %r0 = fly.mma_atom_call_ssa(%atom, %a, %b, %c) : (!fly.mma_atom<!fly_rocdl.cdna3.mfma<16x16x16, (f16, f16) -> f32>>, vector<4xf16>, vector<4xf16>, vector<4xf32>) -> vector<4xf32>
  %r1 = fly.mma_atom_call_ssa(%atom, %a, %b, %r0) : (!fly.mma_atom<!fly_rocdl.cdna3.mfma<16x16x16, (f16, f16) -> f32>>, vector<4xf16>, vector<4xf16>, vector<4xf32>) -> vector<4xf32>
  return %r1 : vector<4xf32>
}

// -----

// A memref operand names an address, not a value: what it holds can be written between the
// two calls, so the memory form gets no inferred hint.
// CHECK-LABEL: @memref_form_left_alone
// CHECK-NOT: reuse
func.func @memref_form_left_alone(%atom: !fly.mma_atom<!fly_rocdl.gfx1250.wmma_scale<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, opselA = 0, opselB = 0, modC = 0, blockSize = 32>>,
                                  %d: !fly.memref<f32, register, 8:1>, %a: !fly.memref<f8E4M3FN, register, 64:1>,
                                  %b: !fly.memref<f8E4M3FN, register, 64:1>) {
  fly.mma_atom_call(%atom, %d, %a, %b, %d) : (!fly.mma_atom<!fly_rocdl.gfx1250.wmma_scale<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, opselA = 0, opselB = 0, modC = 0, blockSize = 32>>, !fly.memref<f32, register, 8:1>, !fly.memref<f8E4M3FN, register, 64:1>, !fly.memref<f8E4M3FN, register, 64:1>, !fly.memref<f32, register, 8:1>) -> ()
  fly.mma_atom_call(%atom, %d, %a, %b, %d) : (!fly.mma_atom<!fly_rocdl.gfx1250.wmma_scale<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, opselA = 0, opselB = 0, modC = 0, blockSize = 32>>, !fly.memref<f32, register, 8:1>, !fly.memref<f8E4M3FN, register, 64:1>, !fly.memref<f8E4M3FN, register, 64:1>, !fly.memref<f32, register, 8:1>) -> ()
  return
}

// -----

// An op with regions can run WMMAs the walk does not see here, so the call after it starts
// over rather than pairing with the call before it.
// CHECK-LABEL: @region_breaks_adjacency
// CHECK:      fly.mma_atom_call_ssa({{.*}}) :
// CHECK:      scf.if
// CHECK:      fly.mma_atom_call_ssa({{.*}}) :
// CHECK-NOT:  reuse
func.func @region_breaks_adjacency(%atom: !fly.mma_atom<!fly_rocdl.gfx1250.wmma_scale<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, opselA = 0, opselB = 0, modC = 0, blockSize = 32>>,
                                   %a: vector<16xi32>, %b: vector<16xi32>, %c: vector<8xf32>, %p: i1) -> vector<8xf32> {
  %r0 = fly.mma_atom_call_ssa(%atom, %a, %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.wmma_scale<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, opselA = 0, opselB = 0, modC = 0, blockSize = 32>>, vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
  scf.if %p {
    scf.yield
  }
  %r1 = fly.mma_atom_call_ssa(%atom, %a, %b, %r0) : (!fly.mma_atom<!fly_rocdl.gfx1250.wmma_scale<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, opselA = 0, opselB = 0, modC = 0, blockSize = 32>>, vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
  return %r1 : vector<8xf32>
}

// -----

// A scaled form can take its scale beside the matrix. The hint is named for the matrix,
// but the scale rides with it, so the last call, whose A scale changed, loses its reuseA
// while keeping the reuseB its unchanged B group earns.
// CHECK-LABEL: @scale_beside_the_matrix
// CHECK:      fly.mma_atom_call_ssa({{.*}}) :
// CHECK-NEXT: fly.mma_atom_call_ssa({{.*}}) {reuseA = true, reuseB = true}
// CHECK-NEXT: fly.mma_atom_call_ssa({{.*}}) {reuseB = true}
func.func @scale_beside_the_matrix(%atom: !fly.mma_atom<!fly_rocdl.gfx1250.wmma_scale<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, opselA = 0, opselB = 0, modC = 0, blockSize = 32>>,
                                   %a: vector<16xi32>, %s0: i32, %s1: i32, %b: vector<16xi32>, %sb: i32, %c: vector<8xf32>) -> vector<8xf32> {
  %r0 = fly.mma_atom_call_ssa(%atom, [%a, %s0], [%b, %sb], %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.wmma_scale<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, opselA = 0, opselB = 0, modC = 0, blockSize = 32>>, vector<16xi32>, i32, vector<16xi32>, i32, vector<8xf32>) -> vector<8xf32>
  %r1 = fly.mma_atom_call_ssa(%atom, [%a, %s0], [%b, %sb], %r0) : (!fly.mma_atom<!fly_rocdl.gfx1250.wmma_scale<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, opselA = 0, opselB = 0, modC = 0, blockSize = 32>>, vector<16xi32>, i32, vector<16xi32>, i32, vector<8xf32>) -> vector<8xf32>
  %r2 = fly.mma_atom_call_ssa(%atom, [%a, %s1], [%b, %sb], %r1) : (!fly.mma_atom<!fly_rocdl.gfx1250.wmma_scale<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, opselA = 0, opselB = 0, modC = 0, blockSize = 32>>, vector<16xi32>, i32, vector<16xi32>, i32, vector<8xf32>) -> vector<8xf32>
  return %r2 : vector<8xf32>
}

// -----

// Two atoms of the same type are not the same atom: where the scale is not passed beside
// the matrix it rides in the atom's state, so a second atom may well carry another one.
// CHECK-LABEL: @two_atoms_of_one_type
// CHECK-NOT: reuse
func.func @two_atoms_of_one_type(%atom0: !fly.mma_atom<!fly_rocdl.gfx1250.wmma_scale<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, opselA = 0, opselB = 0, modC = 0, blockSize = 32>>,
                                 %atom1: !fly.mma_atom<!fly_rocdl.gfx1250.wmma_scale<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, opselA = 0, opselB = 0, modC = 0, blockSize = 32>>,
                                 %a: vector<16xi32>, %b: vector<16xi32>, %c: vector<8xf32>) -> vector<8xf32> {
  %r0 = fly.mma_atom_call_ssa(%atom0, %a, %b, %c) : (!fly.mma_atom<!fly_rocdl.gfx1250.wmma_scale<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, opselA = 0, opselB = 0, modC = 0, blockSize = 32>>, vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
  %r1 = fly.mma_atom_call_ssa(%atom1, %a, %b, %r0) : (!fly.mma_atom<!fly_rocdl.gfx1250.wmma_scale<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, opselA = 0, opselB = 0, modC = 0, blockSize = 32>>, vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
  return %r1 : vector<8xf32>
}
