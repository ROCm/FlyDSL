// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors
// RUN: %fly-opt %s --fly-promote-regmem-to-vectorssa | FileCheck %s

// fly.register_tag makes an allocation a member of a register group. Promotion
// consumes the declaration and gives the tag to every value written to or read
// from the allocation, after the placement of a placed one. An allocation in
// two groups carries both tags; an untagged allocation carries none.

// CHECK-LABEL: gpu.func @tagged
// CHECK-NOT: fly.register_tag(
// CHECK: %[[IN:.*]] = fly.ptr.load(%{{.*}}) : (!fly.ptr<i32, global>) -> i32
// CHECK: %[[STORED:.*]] = fly.register_tag_value(%[[IN]]) {tag = 805310464 : i32} : (i32) -> i32
// CHECK: %[[READ:.*]] = fly.register_tag_value(%{{.*}}) {tag = 805310464 : i32} : (i32) -> i32
// CHECK: fly.ptr.store(%[[READ]], %{{.*}}) : (i32, !fly.ptr<i32, global>) -> ()
gpu.module @register_tag {
  gpu.func @tagged(%in: !fly.ptr<i32, global>, %out: !fly.ptr<i32, global>) kernel {
    %reg = fly.make_ptr() {dictAttrs = {allocSize = 1 : i64}} : () -> !fly.ptr<i32, register>
    fly.register_tag(%reg) {tag = 805310464 : i32} : (!fly.ptr<i32, register>) -> ()
    %v = fly.ptr.load(%in) : (!fly.ptr<i32, global>) -> i32
    fly.ptr.store(%v, %reg) : (i32, !fly.ptr<i32, register>) -> ()
    %r = fly.ptr.load(%reg) : (!fly.ptr<i32, register>) -> i32
    fly.ptr.store(%r, %out) : (i32, !fly.ptr<i32, global>) -> ()
    gpu.return
  }

// CHECK-LABEL: gpu.func @placed_and_in_two_groups
// CHECK-NOT: fly.register_tag(
// CHECK: %[[PLACED:.*]] = fly.register_value(%{{.*}})
// CHECK: %[[FIRST:.*]] = fly.register_tag_value(%[[PLACED]]) {tag = 805310465 : i32} : (i32) -> i32
// CHECK: fly.register_tag_value(%[[FIRST]]) {tag = 536879104 : i32} : (i32) -> i32
  gpu.func @placed_and_in_two_groups(%in: !fly.ptr<i32, global>, %out: !fly.ptr<i32, global>) kernel {
    %reg = fly.make_ptr() {dictAttrs = {allocSize = 1 : i64}} : () -> !fly.ptr<i32, register>
    fly.register_place(%reg) {registerClass = #fly.register_class<"amdgcn", "VGPR_32", 32>, startIdx = 40 : i32} : (!fly.ptr<i32, register>) -> ()
    fly.register_tag(%reg) {tag = 805310465 : i32} : (!fly.ptr<i32, register>) -> ()
    fly.register_tag(%reg) {tag = 536879104 : i32} : (!fly.ptr<i32, register>) -> ()
    %v = fly.ptr.load(%in) : (!fly.ptr<i32, global>) -> i32
    fly.ptr.store(%v, %reg) : (i32, !fly.ptr<i32, register>) -> ()
    %r = fly.ptr.load(%reg) : (!fly.ptr<i32, register>) -> i32
    fly.ptr.store(%r, %out) : (i32, !fly.ptr<i32, global>) -> ()
    gpu.return
  }

// The control: without a declaration nothing is tagged.
// CHECK-LABEL: gpu.func @untagged
// CHECK-NOT: fly.register_tag
// CHECK: gpu.return
  gpu.func @untagged(%in: !fly.ptr<i32, global>, %out: !fly.ptr<i32, global>) kernel {
    %reg = fly.make_ptr() {dictAttrs = {allocSize = 1 : i64}} : () -> !fly.ptr<i32, register>
    %v = fly.ptr.load(%in) : (!fly.ptr<i32, global>) -> i32
    fly.ptr.store(%v, %reg) : (i32, !fly.ptr<i32, register>) -> ()
    %r = fly.ptr.load(%reg) : (!fly.ptr<i32, register>) -> i32
    fly.ptr.store(%r, %out) : (i32, !fly.ptr<i32, global>) -> ()
    gpu.return
  }
}
