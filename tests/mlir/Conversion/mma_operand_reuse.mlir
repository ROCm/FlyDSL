// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors
// RUN: %fly-opt %s --fly-layout-lowering | FileCheck %s --check-prefix=EXPAND
// RUN: %fly-opt %s --fly-layout-lowering --fly-convert-atom-call-to-ssa-form | FileCheck %s --check-prefix=SSA
// RUN: %fly-opt %s --fly-canonicalize --fly-layout-lowering --convert-fly-to-rocdl | FileCheck %s --check-prefix=ROCDL
// RUN: %fly-opt %s --fly-canonicalize --fly-layout-lowering --fly-convert-atom-call-to-ssa-form --fly-promote-regmem-to-vectorssa --convert-fly-to-rocdl | FileCheck %s --check-prefix=ROCDL

// Operand-reuse hints are attributes of each call, so calls that share one atom
// differ in them. They travel fly.gemm -> fly.mma_atom_call ->
// fly.mma_atom_call_ssa -> the rocdl op, in the memory form and the SSA form.

// EXPAND-LABEL: @one_atom_two_calls
// EXPAND-SAME: (%[[ATOM:.*]]: !fly.mma_atom
// EXPAND:      fly.mma_atom_call(%[[ATOM]], %{{[^)]*}}) {reuseB = true} :
// EXPAND:      fly.mma_atom_call(%[[ATOM]], %{{[^)]*}}) :

// SSA-LABEL: @one_atom_two_calls
// SSA-SAME: (%[[ATOM:.*]]: !fly.mma_atom
// SSA:      fly.mma_atom_call_ssa(%[[ATOM]], %{{[^)]*}}) {reuseB = true} :
// SSA:      fly.mma_atom_call_ssa(%[[ATOM]], %{{[^)]*}}) :

// ROCDL-LABEL: @one_atom_two_calls
// ROCDL:      rocdl.wmma.scale.f32.16x16x128.f8f6f4
// ROCDL-NOT:  reuseA
// ROCDL-SAME: reuseB = true
// ROCDL:      rocdl.wmma.scale.f32.16x16x128.f8f6f4
// ROCDL-NOT:  reuse
// ROCDL:      return
func.func @one_atom_two_calls(
    %atom: !fly.mma_atom<!fly_rocdl.gfx1250.wmma_scale<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, opselA = 0, opselB = 0, modC = 0, blockSize = 32>>) {
  %lay_ab = fly.static : !fly.layout<64:1>
  %lay_cd = fly.static : !fly.layout<8:1>
  %d0 = fly.memref.alloca(%lay_cd) : (!fly.layout<8:1>) -> !fly.memref<f32, register, 8:1>
  %d1 = fly.memref.alloca(%lay_cd) : (!fly.layout<8:1>) -> !fly.memref<f32, register, 8:1>
  %a0 = fly.memref.alloca(%lay_ab) : (!fly.layout<64:1>) -> !fly.memref<f8E4M3FN, register, 64:1>
  %a1 = fly.memref.alloca(%lay_ab) : (!fly.layout<64:1>) -> !fly.memref<f8E4M3FN, register, 64:1>
  %b = fly.memref.alloca(%lay_ab) : (!fly.layout<64:1>) -> !fly.memref<f8E4M3FN, register, 64:1>
  fly.gemm(%atom, %d0, %a0, %b, %d0) {reuseB = true} : (!fly.mma_atom<!fly_rocdl.gfx1250.wmma_scale<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, opselA = 0, opselB = 0, modC = 0, blockSize = 32>>, !fly.memref<f32, register, 8:1>, !fly.memref<f8E4M3FN, register, 64:1>, !fly.memref<f8E4M3FN, register, 64:1>, !fly.memref<f32, register, 8:1>) -> ()
  fly.gemm(%atom, %d1, %a1, %b, %d1) : (!fly.mma_atom<!fly_rocdl.gfx1250.wmma_scale<16x16x128, (f8E4M3FN, f8E4M3FN) -> f32, opselA = 0, opselB = 0, modC = 0, blockSize = 32>>, !fly.memref<f32, register, 8:1>, !fly.memref<f8E4M3FN, register, 64:1>, !fly.memref<f8E4M3FN, register, 64:1>, !fly.memref<f32, register, 8:1>) -> ()
  return
}

// The plain WMMA forms take the hints the same way.

// EXPAND-LABEL: @plain_wmma
// EXPAND:      fly.mma_atom_call(%{{[^)]*}}) {reuseA = true} :

// SSA-LABEL: @plain_wmma
// SSA:      fly.mma_atom_call_ssa(%{{[^)]*}}) {reuseA = true} :

// ROCDL-LABEL: @plain_wmma
// ROCDL:      rocdl.wmma.f32.16x16x64.fp8_fp8
// ROCDL-SAME: reuseA = true
// ROCDL-NOT:  reuseB
// ROCDL:      return
func.func @plain_wmma(
    %atom: !fly.mma_atom<!fly_rocdl.gfx1250.wmma<16x16x64, (f8E4M3FN, f8E4M3FN) -> f32, signA = false, signB = false, clamp = false>>) {
  %lay_ab = fly.static : !fly.layout<32:1>
  %lay_cd = fly.static : !fly.layout<8:1>
  %d = fly.memref.alloca(%lay_cd) : (!fly.layout<8:1>) -> !fly.memref<f32, register, 8:1>
  %a = fly.memref.alloca(%lay_ab) : (!fly.layout<32:1>) -> !fly.memref<f8E4M3FN, register, 32:1>
  %b = fly.memref.alloca(%lay_ab) : (!fly.layout<32:1>) -> !fly.memref<f8E4M3FN, register, 32:1>
  fly.gemm(%atom, %d, %a, %b, %d) {reuseA = true} : (!fly.mma_atom<!fly_rocdl.gfx1250.wmma<16x16x64, (f8E4M3FN, f8E4M3FN) -> f32, signA = false, signB = false, clamp = false>>, !fly.memref<f32, register, 8:1>, !fly.memref<f8E4M3FN, register, 32:1>, !fly.memref<f8E4M3FN, register, 32:1>, !fly.memref<f32, register, 8:1>) -> ()
  return
}
