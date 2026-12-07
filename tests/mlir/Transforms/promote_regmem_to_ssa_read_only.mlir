// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors
// RUN: %fly-opt %s --fly-promote-regmem-to-vectorssa | FileCheck %s

// Register memory that an scf.if, scf.for or scf.while only reads keeps, behind
// the op, the value it had in front of it. An allocation the op stores to
// takes the value the op carries out.

// CHECK-LABEL: gpu.func @region_op_reads_one_stores_other
// A region op that reads %reg and stores to %tmp: behind it %tmp has the
// value the op carries out, and %reg the one it had in front of the op.
// CHECK:      %[[REG:.*]] = vector.insert_strided_slice %{{.*}}, %{{.*}}
// CHECK-NEXT: %[[TMP:.*]] = vector.insert_strided_slice %{{.*}}, %{{.*}}
// CHECK-NEXT: %[[IF:.*]]:2 = scf.if
// CHECK:      scf.yield %[[REG]], %[[TMP]]
// CHECK-NEXT: }
// CHECK-NEXT: %[[T:.*]] = vector.extract_strided_slice %[[IF]]#1
// CHECK-NEXT: fly.ptr.store(%[[T]], %{{.*}}) : (vector<4xi32>, !fly.ptr<i32, global>)
// CHECK-NEXT: %[[V:.*]] = vector.extract_strided_slice %[[REG]]
// CHECK-NEXT: fly.ptr.store(%[[V]], %{{.*}}) : (vector<4xi32>, !fly.ptr<i32, global>)
// CHECK-NOT:  !fly.ptr<i32, register>
gpu.module @region_op_reads_one_stores_other {
  gpu.func @region_op_reads_one_stores_other(%out: !fly.ptr<i32, global>, %x: vector<4xi32>, %y: vector<4xi32>, %c: i1) kernel {
    %reg = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<i32, register>
    %tmp = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<i32, register>
    fly.ptr.store(%x, %reg) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    fly.ptr.store(%y, %tmp) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    scf.if %c {
      %a = fly.ptr.load(%reg) : (!fly.ptr<i32, register>) -> vector<4xi32>
      %s = arith.addi %a, %a : vector<4xi32>
      fly.ptr.store(%s, %tmp) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    }
    %t = fly.ptr.load(%tmp) : (!fly.ptr<i32, register>) -> vector<4xi32>
    fly.ptr.store(%t, %out) : (vector<4xi32>, !fly.ptr<i32, global>) -> ()
    %v = fly.ptr.load(%reg) : (!fly.ptr<i32, register>) -> vector<4xi32>
    fly.ptr.store(%v, %out) : (vector<4xi32>, !fly.ptr<i32, global>) -> ()
    gpu.return
  }
}

// CHECK-LABEL: gpu.func @loop_ops_only_read
// The same for an scf.for and an scf.while that only read %reg: the second
// loop and the read behind both take the value from in front of the first.
// CHECK:      %[[REG:.*]] = vector.insert_strided_slice %{{.*}}, %{{.*}}
// CHECK-NEXT: scf.for %{{.*}} iter_args(%{{.*}} = %[[REG]])
// CHECK:      scf.while (%{{.*}} = %[[REG]])
// CHECK:      %[[V:.*]] = vector.extract_strided_slice %[[REG]]
// CHECK-NEXT: fly.ptr.store(%[[V]], %{{.*}}) : (vector<4xi32>, !fly.ptr<i32, global>)
// CHECK-NEXT: gpu.return
// CHECK-NOT:  !fly.ptr<i32, register>
gpu.module @loop_ops_only_read {
  gpu.func @loop_ops_only_read(%out: !fly.ptr<i32, global>, %x: vector<4xi32>, %d: i1, %n: index) kernel {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %reg = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<i32, register>
    fly.ptr.store(%x, %reg) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    scf.for %i = %c0 to %n step %c1 {
      %a = fly.ptr.load(%reg) : (!fly.ptr<i32, register>) -> vector<4xi32>
      fly.ptr.store(%a, %out) : (vector<4xi32>, !fly.ptr<i32, global>) -> ()
    }
    scf.while : () -> () {
      %b = fly.ptr.load(%reg) : (!fly.ptr<i32, register>) -> vector<4xi32>
      fly.ptr.store(%b, %out) : (vector<4xi32>, !fly.ptr<i32, global>) -> ()
      scf.condition(%d)
    } do {
      scf.yield
    }
    %v = fly.ptr.load(%reg) : (!fly.ptr<i32, register>) -> vector<4xi32>
    fly.ptr.store(%v, %out) : (vector<4xi32>, !fly.ptr<i32, global>) -> ()
    gpu.return
  }
}
