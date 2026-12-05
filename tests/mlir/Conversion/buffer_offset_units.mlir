// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors
// RUN: %fly-opt %s --fly-layout-lowering --convert-fly-to-rocdl | FileCheck %s

// A buffer pointer to whole-byte elements wider than a byte carries a byte offset: a step is scaled
// where it is added, so an address formed once (in a loop, say) reaches every access unscaled.
// Sub-byte elements carry an element offset (subbyte_offset.mlir); a recast rescales between the two.

// CHECK-LABEL: @bf16_step_scaled_at_the_add
// CHECK: %[[TWO:.*]] = arith.constant 2 : i32
// CHECK: %[[STEP:.*]] = arith.muli %arg1, %[[TWO]] : i32
// CHECK: arith.addi %{{.*}}, %[[STEP]] : i32
// CHECK: %[[OFF:.*]] = llvm.extractvalue %{{.*}}[1]
// CHECK-NOT: arith.muli
// CHECK: rocdl.raw.ptr.buffer.load %{{.*}}, %[[OFF]], %{{.*}}, 0 : bf16
func.func @bf16_step_scaled_at_the_add(%p: !fly.ptr<bf16, #fly_rocdl.buffer_desc>, %x: i32) -> bf16 {
  %d = fly.make_int_tuple(%x) : (i32) -> !fly.int_tuple<?>
  %q = fly.add_offset(%p, %d) : (!fly.ptr<bf16, #fly_rocdl.buffer_desc>, !fly.int_tuple<?>) -> !fly.ptr<bf16, #fly_rocdl.buffer_desc>
  %a = fly.ptr.load(%q) : (!fly.ptr<bf16, #fly_rocdl.buffer_desc>) -> bf16
  return %a : bf16
}

// Bytes to bytes: the recast keeps the offset.
// CHECK-LABEL: @recast_bf16_to_i8
// CHECK: arith.addi
// CHECK: %[[OFF:.*]] = llvm.extractvalue %{{.*}}[1]
// CHECK-NOT: arith.muli
// CHECK: rocdl.raw.ptr.buffer.load %{{.*}}, %[[OFF]], %{{.*}}, 0 : i8
func.func @recast_bf16_to_i8(%p: !fly.ptr<bf16, #fly_rocdl.buffer_desc>, %x: i32) -> i8 {
  %d = fly.make_int_tuple(%x) : (i32) -> !fly.int_tuple<?>
  %q = fly.add_offset(%p, %d) : (!fly.ptr<bf16, #fly_rocdl.buffer_desc>, !fly.int_tuple<?>) -> !fly.ptr<bf16, #fly_rocdl.buffer_desc>
  %r = fly.recast_iter(%q) : (!fly.ptr<bf16, #fly_rocdl.buffer_desc>) -> !fly.ptr<i8, #fly_rocdl.buffer_desc>
  %a = fly.ptr.load(%r) : (!fly.ptr<i8, #fly_rocdl.buffer_desc>) -> i8
  return %a : i8
}

// Bytes to 4-bit elements: two per byte, then the access turns them back into bytes.
// CHECK-LABEL: @recast_bf16_to_i4
// CHECK: arith.addi
// CHECK: %[[B:.*]] = llvm.extractvalue %{{.*}}[1]
// CHECK: %[[TWO:.*]] = arith.constant 2 : i32
// CHECK: %[[N:.*]] = arith.muli %[[B]], %[[TWO]] : i32
// CHECK: %[[OFF:.*]] = llvm.extractvalue %{{.*}}[1]
// CHECK: %[[FOUR:.*]] = arith.constant 4 : i32
// CHECK: %[[BITS:.*]] = arith.muli %[[OFF]], %[[FOUR]] : i32
// CHECK: %[[EIGHT:.*]] = arith.constant 8 : i32
// CHECK: %[[BYTES:.*]] = arith.divui %[[BITS]], %[[EIGHT]] : i32
// CHECK: rocdl.raw.ptr.buffer.store %arg2, %{{.*}}, %[[BYTES]], %{{.*}}, 0 : vector<2xi4>
func.func @recast_bf16_to_i4(%p: !fly.ptr<bf16, #fly_rocdl.buffer_desc>, %x: i32, %v: vector<2xi4>) {
  %d = fly.make_int_tuple(%x) : (i32) -> !fly.int_tuple<?>
  %q = fly.add_offset(%p, %d) : (!fly.ptr<bf16, #fly_rocdl.buffer_desc>, !fly.int_tuple<?>) -> !fly.ptr<bf16, #fly_rocdl.buffer_desc>
  %r = fly.recast_iter(%q) : (!fly.ptr<bf16, #fly_rocdl.buffer_desc>) -> !fly.ptr<i4, #fly_rocdl.buffer_desc>
  fly.ptr.store(%v, %r) : (vector<2xi4>, !fly.ptr<i4, #fly_rocdl.buffer_desc>) -> ()
  return
}

// Bytes to a wider element: the byte address is kept, also where it is not a multiple of the element.
// CHECK-LABEL: @recast_i8_to_f32_keeps_the_byte
// CHECK: %[[SUM:.*]] = arith.addi %{{.*}}, %arg1 : i32
// CHECK-NOT: arith.muli
// CHECK-NOT: arith.divui
// CHECK: %[[OFF:.*]] = llvm.extractvalue %{{.*}}[1]
// CHECK-NOT: arith.muli
// CHECK: rocdl.raw.ptr.buffer.load %{{.*}}, %[[OFF]], %{{.*}}, 0 : f32
func.func @recast_i8_to_f32_keeps_the_byte(%p: !fly.ptr<i8, #fly_rocdl.buffer_desc>, %x: i32) -> f32 {
  %d = fly.make_int_tuple(%x) : (i32) -> !fly.int_tuple<?>
  %q = fly.add_offset(%p, %d) : (!fly.ptr<i8, #fly_rocdl.buffer_desc>, !fly.int_tuple<?>) -> !fly.ptr<i8, #fly_rocdl.buffer_desc>
  %r = fly.recast_iter(%q) : (!fly.ptr<i8, #fly_rocdl.buffer_desc>) -> !fly.ptr<f32, #fly_rocdl.buffer_desc>
  %a = fly.ptr.load(%r) : (!fly.ptr<f32, #fly_rocdl.buffer_desc>) -> f32
  return %a : f32
}

// A static step is scaled at the add as well; its byte form wraps in the 32-bit field.
// CHECK-LABEL: @static_step_scaled_at_the_add
// CHECK: %[[C:.*]] = arith.constant 1073741825 : i32
// CHECK: %[[FOUR:.*]] = arith.constant 4 : i32
// CHECK: %[[STEP:.*]] = arith.muli %[[C]], %[[FOUR]] : i32
// CHECK: arith.addi %{{.*}}, %[[STEP]] : i32
// CHECK-NOT: arith.muli
// CHECK: rocdl.raw.ptr.buffer.load {{.*}} : f32
func.func @static_step_scaled_at_the_add(%p: !fly.ptr<f32, #fly_rocdl.buffer_desc>) -> f32 {
  %c = fly.static : !fly.int_tuple<1073741825>
  %r = fly.add_offset(%p, %c) : (!fly.ptr<f32, #fly_rocdl.buffer_desc>, !fly.int_tuple<1073741825>) -> !fly.ptr<f32, #fly_rocdl.buffer_desc>
  %a = fly.ptr.load(%r) : (!fly.ptr<f32, #fly_rocdl.buffer_desc>) -> f32
  return %a : f32
}

// A step added behind a recast is scaled by the element it is added to.
// CHECK-LABEL: @recast_f32_to_bf16_then_add
// CHECK: %[[FOUR:.*]] = arith.constant 4 : i32
// CHECK: %[[S0:.*]] = arith.muli %arg1, %[[FOUR]] : i32
// CHECK: arith.addi %{{.*}}, %[[S0]] : i32
// CHECK: %[[TWO:.*]] = arith.constant 2 : i32
// CHECK: %[[S1:.*]] = arith.muli %arg1, %[[TWO]] : i32
// CHECK: arith.addi %{{.*}}, %[[S1]] : i32
// CHECK-NOT: arith.muli
// CHECK: rocdl.raw.ptr.buffer.load {{.*}} : bf16
func.func @recast_f32_to_bf16_then_add(%p: !fly.ptr<f32, #fly_rocdl.buffer_desc>, %x: i32) -> bf16 {
  %d = fly.make_int_tuple(%x) : (i32) -> !fly.int_tuple<?>
  %q = fly.add_offset(%p, %d) : (!fly.ptr<f32, #fly_rocdl.buffer_desc>, !fly.int_tuple<?>) -> !fly.ptr<f32, #fly_rocdl.buffer_desc>
  %r = fly.recast_iter(%q) : (!fly.ptr<f32, #fly_rocdl.buffer_desc>) -> !fly.ptr<bf16, #fly_rocdl.buffer_desc>
  %s = fly.add_offset(%r, %d) : (!fly.ptr<bf16, #fly_rocdl.buffer_desc>, !fly.int_tuple<?>) -> !fly.ptr<bf16, #fly_rocdl.buffer_desc>
  %a = fly.ptr.load(%s) : (!fly.ptr<bf16, #fly_rocdl.buffer_desc>) -> bf16
  return %a : bf16
}

// 4-bit elements to bytes: the recast turns the element offset into bytes once.
// CHECK-LABEL: @recast_i4_to_bf16
// CHECK: arith.addi %{{.*}}, %arg1 : i32
// CHECK: %[[N:.*]] = llvm.extractvalue %{{.*}}[1]
// CHECK: %[[FOUR:.*]] = arith.constant 4 : i32
// CHECK: %[[BITS:.*]] = arith.muli %[[N]], %[[FOUR]] : i32
// CHECK: %[[EIGHT:.*]] = arith.constant 8 : i32
// CHECK: arith.divui %[[BITS]], %[[EIGHT]] : i32
// CHECK-NOT: arith.muli
// CHECK: rocdl.raw.ptr.buffer.load {{.*}} : bf16
func.func @recast_i4_to_bf16(%p: !fly.ptr<i4, #fly_rocdl.buffer_desc>, %x: i32) -> bf16 {
  %d = fly.make_int_tuple(%x) : (i32) -> !fly.int_tuple<?>
  %q = fly.add_offset(%p, %d) : (!fly.ptr<i4, #fly_rocdl.buffer_desc>, !fly.int_tuple<?>) -> !fly.ptr<i4, #fly_rocdl.buffer_desc>
  %r = fly.recast_iter(%q) : (!fly.ptr<i4, #fly_rocdl.buffer_desc>) -> !fly.ptr<bf16, #fly_rocdl.buffer_desc>
  %a = fly.ptr.load(%r) : (!fly.ptr<bf16, #fly_rocdl.buffer_desc>) -> bf16
  return %a : bf16
}

// A swizzle works on the byte offset the field already holds.
// CHECK-LABEL: @swizzled_f16
// CHECK: %[[TWO:.*]] = arith.constant 2 : i32
// CHECK: %[[STEP:.*]] = arith.muli %arg1, %[[TWO]] : i32
// CHECK: arith.addi %{{.*}}, %[[STEP]] : i32
// CHECK: %[[OFF:.*]] = llvm.extractvalue %{{.*}}[1]
// CHECK-NOT: arith.muli
// CHECK: %[[M:.*]] = arith.andi %[[OFF]], %{{.*}} : i32
// CHECK: %[[SH:.*]] = arith.shrui %[[M]], %{{.*}} : i32
// CHECK: %[[X:.*]] = arith.xori %[[OFF]], %[[SH]] : i32
// CHECK: rocdl.raw.ptr.buffer.load %{{.*}}, %[[X]], %{{.*}}, 0 : f16
func.func @swizzled_f16(%p: !fly.ptr<f16, #fly_rocdl.buffer_desc, S<3,3,3>>, %x: i32) -> f16 {
  %d = fly.make_int_tuple(%x) : (i32) -> !fly.int_tuple<?>
  %q = fly.add_offset(%p, %d) : (!fly.ptr<f16, #fly_rocdl.buffer_desc, S<3,3,3>>, !fly.int_tuple<?>) -> !fly.ptr<f16, #fly_rocdl.buffer_desc, S<3,3,3>>
  %a = fly.ptr.load(%q) : (!fly.ptr<f16, #fly_rocdl.buffer_desc, S<3,3,3>>) -> f16
  return %a : f16
}
