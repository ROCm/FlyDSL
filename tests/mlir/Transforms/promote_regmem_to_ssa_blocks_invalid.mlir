// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors
// RUN: %fly-opt %s --fly-promote-regmem-to-vectorssa --split-input-file --verify-diagnostics

// Register memory that has two values where blocks meet: an access that
// needs its value there is an error.

gpu.module @read_after_join {
  gpu.func @read_after_join(%out: !fly.ptr<i32, global>, %x: vector<4xi32>, %c: i1) kernel {
    %reg = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<i32, register>
    fly.ptr.store(%x, %reg) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    cf.cond_br %c, ^arm, ^join
  ^arm:
    %s = arith.addi %x, %x : vector<4xi32>
    fly.ptr.store(%s, %reg) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    cf.br ^join
  ^join:
    // expected-error@+1 {{register memory is read, or written in part, where paths that left different values in it meet (a none region with an exit and a place make such paths). fix: write the whole register memory after the place and before this access, or write it only before the none region}}
    %v = fly.ptr.load(%reg) : (!fly.ptr<i32, register>) -> vector<4xi32>
    fly.ptr.store(%v, %out) : (vector<4xi32>, !fly.ptr<i32, global>) -> ()
    gpu.return
  }
}

// -----

gpu.module @part_store_after_join {
  gpu.func @part_store_after_join(%x: vector<4xi32>, %y: i32, %c: i1) kernel {
    %c2 = fly.static : !fly.int_tuple<2>
    %reg = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<i32, register>
    fly.ptr.store(%x, %reg) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    cf.cond_br %c, ^arm, ^join
  ^arm:
    %s = arith.addi %x, %x : vector<4xi32>
    fly.ptr.store(%s, %reg) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    cf.br ^join
  ^join:
    %slot = fly.add_offset(%reg, %c2) : (!fly.ptr<i32, register>, !fly.int_tuple<2>) -> !fly.ptr<i32, register>
    // expected-error@+1 {{register memory is read, or written in part, where paths that left different values in it meet}}
    fly.ptr.store(%y, %slot) : (i32, !fly.ptr<i32, register>) -> ()
    gpu.return
  }
}

// -----

// The value from before the loop and the one a pass of the loop stores meet
// at the top of the loop.
gpu.module @carried_around_loop {
  gpu.func @carried_around_loop(%out: !fly.ptr<i32, global>, %x: vector<4xi32>, %c: i1) kernel {
    %reg = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<i32, register>
    fly.ptr.store(%x, %reg) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    cf.br ^head
  ^head:
    // expected-error@+1 {{register memory is read, or written in part, where paths that left different values in it meet}}
    %a = fly.ptr.load(%reg) : (!fly.ptr<i32, register>) -> vector<4xi32>
    %b = arith.addi %a, %a : vector<4xi32>
    fly.ptr.store(%b, %reg) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    cf.cond_br %c, ^head, ^exit
  ^exit:
    fly.ptr.store(%b, %out) : (vector<4xi32>, !fly.ptr<i32, global>) -> ()
    gpu.return
  }
}

// -----

// A region op carries the allocation it touches in and out as a value.
gpu.module @region_op_after_join {
  gpu.func @region_op_after_join(%out: !fly.ptr<i32, global>, %x: vector<4xi32>, %c: i1) kernel {
    %reg = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<i32, register>
    fly.ptr.store(%x, %reg) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    cf.cond_br %c, ^arm, ^join
  ^arm:
    %s = arith.addi %x, %x : vector<4xi32>
    fly.ptr.store(%s, %reg) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    cf.br ^join
  ^join:
    // expected-error@+1 {{register memory is read, or written in part, where paths that left different values in it meet}}
    scf.if %c {
      %v = fly.ptr.load(%reg) : (!fly.ptr<i32, register>) -> vector<4xi32>
      fly.ptr.store(%v, %out) : (vector<4xi32>, !fly.ptr<i32, global>) -> ()
    }
    gpu.return
  }
}

// -----

// A loop inside a loop, with a store in a middle block of the inner loop: the
// outer loop's value and the inner loop's meet at the top of the inner loop.
gpu.module @carried_around_inner_loop {
  gpu.func @carried_around_inner_loop(%x: vector<4xi32>, %c: i1, %d: i1) kernel {
    %reg = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<i32, register>
    cf.br ^outer
  ^outer:
    fly.ptr.store(%x, %reg) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    cf.br ^inner
  ^inner:
    // expected-error@+1 {{register memory is read, or written in part, where paths that left different values in it meet}}
    %v = fly.ptr.load(%reg) : (!fly.ptr<i32, register>) -> vector<4xi32>
    cf.br ^body
  ^body:
    %s = arith.addi %v, %v : vector<4xi32>
    fly.ptr.store(%s, %reg) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    cf.br ^tail
  ^tail:
    cf.cond_br %c, ^inner, ^latch
  ^latch:
    cf.cond_br %d, ^outer, ^exit
  ^exit:
    gpu.return
  }
}

// -----

// A region op that stores to the allocation in one arm leaves another value
// than the path around the arm.
gpu.module @region_op_stores_in_arm {
  gpu.func @region_op_stores_in_arm(%out: !fly.ptr<i32, global>, %x: vector<4xi32>, %c: i1, %d: i1) kernel {
    %reg = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<i32, register>
    fly.ptr.store(%x, %reg) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    cf.cond_br %c, ^arm, ^join
  ^arm:
    scf.if %d {
      %a = fly.ptr.load(%reg) : (!fly.ptr<i32, register>) -> vector<4xi32>
      %s = arith.addi %a, %a : vector<4xi32>
      fly.ptr.store(%s, %reg) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    }
    cf.br ^join
  ^join:
    // expected-error@+1 {{register memory is read, or written in part, where paths that left different values in it meet}}
    %v = fly.ptr.load(%reg) : (!fly.ptr<i32, register>) -> vector<4xi32>
    fly.ptr.store(%v, %out) : (vector<4xi32>, !fly.ptr<i32, global>) -> ()
    gpu.return
  }
}

// -----

// A loop with two ways in: ^b is entered from ^a and from ^side, which leaves
// another value.
gpu.module @second_way_into_loop {
  gpu.func @second_way_into_loop(%out: !fly.ptr<i32, global>, %x: vector<4xi32>, %c: i1) kernel {
    %reg = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<i32, register>
    fly.ptr.store(%x, %reg) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    cf.cond_br %c, ^a, ^side
  ^a:
    %v = fly.ptr.load(%reg) : (!fly.ptr<i32, register>) -> vector<4xi32>
    fly.ptr.store(%v, %out) : (vector<4xi32>, !fly.ptr<i32, global>) -> ()
    cf.br ^b
  ^b:
    // expected-error@+1 {{register memory cannot be followed through this branch back into a loop that has more than one way in. fix: enter the loop at one place only}}
    cf.cond_br %c, ^a, ^exit
  ^side:
    %s = arith.addi %x, %x : vector<4xi32>
    fly.ptr.store(%s, %reg) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    cf.br ^b
  ^exit:
    gpu.return
  }
}
