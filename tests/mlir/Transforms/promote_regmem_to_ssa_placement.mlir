// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors
// RUN: %fly-opt %s --fly-promote-regmem-to-vectorssa | FileCheck %s

// CHECK-LABEL: gpu.func @read_subregister
// CHECK: %[[SLICE:.*]] = vector.extract_strided_slice {{.*}} offsets = [2]
// CHECK: %[[PAIR:.*]] = fly.register_value(%[[SLICE]]) {{.*}} -> vector<2xi32>
// CHECK: fly.register_value(%[[SLICE]]) {{.*}} -> vector<2xi32>
// CHECK: cf.br ^bb1
// CHECK: ^bb1:
// CHECK: %[[UPDATED:.*]] = vector.insert {{.*}} [2]
// CHECK: %[[LO:.*]] = vector.extract %[[UPDATED]][2]
// CHECK: fly.register_value(%[[LO]]) {bitOffset = 64 : i32
// CHECK: %[[HI:.*]] = vector.extract %[[PAIR]][1]
// CHECK: fly.register_value(%[[HI]]) {bitOffset = 96 : i32
gpu.module @placement {
  gpu.func @read_subregister(%in: vector<4xi32>, %out: !fly.ptr<i32, global>) kernel {
    %p = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<i32, register>
    %layout = fly.static : !fly.layout<4:1>
    %data = fly.make_view(%p, %layout) : (!fly.ptr<i32, register>, !fly.layout<4:1>) -> !fly.memref<i32, register, 4:1>
    fly.register_place(%data) {registerClass = #fly.register_class<"amdgcn", "VGPR_32", 32>, startIdx = 44 : i32} : (!fly.memref<i32, register, 4:1>) -> ()
    fly.ptr.store(%in, %p) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    %two = fly.static : !fly.int_tuple<2>
    %q = fly.add_offset(%p, %two) : (!fly.ptr<i32, register>, !fly.int_tuple<2>) -> !fly.ptr<i32, register>
    %first = fly.ptr.load(%q) : (!fly.ptr<i32, register>) -> vector<2xi32>
    %second = fly.ptr.load(%q) : (!fly.ptr<i32, register>) -> vector<2xi32>
    %sum = arith.addi %first, %second : vector<2xi32>
    cf.br ^update
  ^update:
    %replacement = vector.extract %sum[0] : i32 from vector<2xi32>
    fly.ptr.store(%replacement, %q) : (i32, !fly.ptr<i32, register>) -> ()
    %one = fly.static : !fly.int_tuple<1>
    %next = fly.add_offset(%q, %one) : (!fly.ptr<i32, register>, !fly.int_tuple<1>) -> !fly.ptr<i32, register>
    %lo = fly.ptr.load(%q) : (!fly.ptr<i32, register>) -> i32
    %hi = fly.ptr.load(%next) : (!fly.ptr<i32, register>) -> i32
    %result = arith.addi %lo, %hi : i32
    fly.ptr.store(%result, %out) : (i32, !fly.ptr<i32, global>) -> ()
    gpu.return
  }

  // CHECK-LABEL: gpu.func @readonly_loop
  // CHECK: scf.for {{.*}} iter_args({{.*}}, %[[REG:.*]] = %{{.*}}) -> (i32, vector<2xi32>)
  // CHECK: fly.register_value({{.*}}) {{.*}} -> vector<2xi32>
  // CHECK: scf.yield %{{.*}}, %[[REG]] : i32, vector<2xi32>
  gpu.func @readonly_loop(%n: index, %in: vector<2xi32>, %out: !fly.ptr<i32, global>) kernel {
    %p = fly.make_ptr() {dictAttrs = {allocSize = 2 : i64}} : () -> !fly.ptr<i32, register>
    fly.register_place(%p) {registerClass = #fly.register_class<"amdgcn", "VGPR_32", 32>, startIdx = 44 : i32} : (!fly.ptr<i32, register>) -> ()
    fly.ptr.store(%in, %p) : (vector<2xi32>, !fly.ptr<i32, register>) -> ()
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %zero = arith.constant 0 : i32
    %sum = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> i32 {
      %pair = fly.ptr.load(%p) : (!fly.ptr<i32, register>) -> vector<2xi32>
      %x = vector.extract %pair[1] : i32 from vector<2xi32>
      %next = arith.addi %acc, %x : i32
      scf.yield %next : i32
    }
    fly.ptr.store(%sum, %out) : (i32, !fly.ptr<i32, global>) -> ()
    gpu.return
  }

  // CHECK-LABEL: gpu.func @file_only_placement
  // CHECK: fly.register_value(%{{.*}}) {bitOffset = 0 : i32, registerClass = #fly.register_class<"amdgcn", "AGPR_32", 32>} : (vector<4xf32>) -> vector<4xf32>
  gpu.func @file_only_placement(%in: vector<4xf32>, %out: !fly.ptr<f32, global>) kernel {
    %p = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<f32, register>
    fly.register_place(%p) {registerClass = #fly.register_class<"amdgcn", "AGPR_32", 32>} : (!fly.ptr<f32, register>) -> ()
    fly.ptr.store(%in, %p) : (vector<4xf32>, !fly.ptr<f32, register>) -> ()
    %v = fly.ptr.load(%p) : (!fly.ptr<f32, register>) -> vector<4xf32>
    fly.ptr.store(%v, %out) : (vector<4xf32>, !fly.ptr<f32, global>) -> ()
    gpu.return
  }
}
