// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors
// RUN: %fly-opt %s --fly-promote-regmem-to-vectorssa | FileCheck %s

// CHECK-LABEL: gpu.func @carry
// CHECK: %[[INIT:.*]] = vector.insert
// CHECK: cf.br ^bb1(%{{.*}}, %[[INIT]] : i32, vector<1xi32>)
// CHECK: ^bb1(%[[I:.*]]: i32, %[[ACC:.*]]: vector<1xi32>):
// CHECK: %[[X:.*]] = vector.extract %[[ACC]][0]
// CHECK: cf.cond_br %{{.*}}, ^bb3, ^bb2(%[[ACC]] : vector<1xi32>)
// CHECK: ^bb2(%[[FINAL:.*]]: vector<1xi32>):
// CHECK: %[[RESULT:.*]] = vector.extract %[[FINAL]][0]
// CHECK: fly.ptr.store(%[[RESULT]],
// CHECK: ^bb3:
// CHECK: %[[INC:.*]] = arith.addi %[[X]],
// CHECK: %[[UPDATE:.*]] = vector.insert %[[INC]], %[[ACC]]
// CHECK: cf.cond_br %{{.*}}, ^bb1(%{{.*}}, %[[UPDATE]] : i32, vector<1xi32>), ^bb2(%[[UPDATE]] : vector<1xi32>)
gpu.module @cfg {
  gpu.func @carry(%out: !fly.ptr<i32, global>, %n: i32) kernel {
    %r = fly.make_ptr() {dictAttrs = {allocSize = 1 : i64}} : () -> !fly.ptr<i32, register>
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    fly.ptr.store(%zero, %r) : (i32, !fly.ptr<i32, register>) -> ()
    cf.br ^test(%n : i32)
  ^test(%i: i32):
    %x = fly.ptr.load(%r) : (!fly.ptr<i32, register>) -> i32
    %go = arith.cmpi sgt, %i, %zero : i32
    cf.cond_br %go, ^body, ^done
  ^done:
    %result = fly.ptr.load(%r) : (!fly.ptr<i32, register>) -> i32
    fly.ptr.store(%result, %out) : (i32, !fly.ptr<i32, global>) -> ()
    gpu.return
  ^body:
    %inc = arith.addi %x, %one : i32
    fly.ptr.store(%inc, %r) : (i32, !fly.ptr<i32, register>) -> ()
    %next = arith.subi %i, %one : i32
    %more = arith.cmpi slt, %inc, %n : i32
    cf.cond_br %more, ^test(%next : i32), ^done
  }
}
