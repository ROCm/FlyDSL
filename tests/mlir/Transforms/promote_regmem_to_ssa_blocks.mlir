// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors
// RUN: %fly-opt %s --fly-promote-regmem-to-vectorssa | FileCheck %s

// Register memory in a function with more than one block. A block takes the
// value of an allocation from its predecessors where they all leave the same
// one; no block argument is added.

// CHECK-LABEL: gpu.func @after_branch
// A value of the entry block is used in a later block, which makes and
// accesses the allocation.
// CHECK:      %[[CST:.*]] = arith.constant dense<1> : vector<4xi32>
// CHECK-NEXT: cf.cond_br %{{.*}}, ^[[WORK:.*]], ^[[DONE:.*]]
// CHECK-NEXT: ^[[WORK]]:
// CHECK-NEXT: %[[NONE:.*]] = ub.poison : vector<4xi32>
// CHECK-NEXT: %[[REG:.*]] = vector.insert_strided_slice %[[CST]], %[[NONE]]
// CHECK-NEXT: %[[V:.*]] = vector.extract_strided_slice %[[REG]]
// CHECK-NEXT: fly.ptr.store(%[[V]], %{{.*}}) : (vector<4xi32>, !fly.ptr<i32, global>)
// CHECK-NEXT: cf.br ^[[DONE]]
// CHECK-NEXT: ^[[DONE]]:
// CHECK-NEXT: gpu.return
// CHECK-NOT:  !fly.ptr<i32, register>
gpu.module @after_branch {
  gpu.func @after_branch(%out: !fly.ptr<i32, global>, %c: i1) kernel {
    %cst = arith.constant dense<1> : vector<4xi32>
    cf.cond_br %c, ^work, ^done
  ^work:
    %reg = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<i32, register>
    fly.ptr.store(%cst, %reg) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    %v = fly.ptr.load(%reg) : (!fly.ptr<i32, register>) -> vector<4xi32>
    fly.ptr.store(%v, %out) : (vector<4xi32>, !fly.ptr<i32, global>) -> ()
    cf.br ^done
  ^done:
    gpu.return
  }
}

// CHECK-LABEL: gpu.func @one_predecessor
// Written in the entry block, read in its only successor.
// CHECK:      %[[REG:.*]] = vector.insert_strided_slice %{{.*}}, %{{.*}}
// CHECK-NEXT: cf.br ^[[NEXT:.*]]
// CHECK-NEXT: ^[[NEXT]]:
// CHECK-NEXT: %[[V:.*]] = vector.extract_strided_slice %[[REG]]
// CHECK-NEXT: fly.ptr.store(%[[V]], %{{.*}}) : (vector<4xi32>, !fly.ptr<i32, global>)
// CHECK-NEXT: gpu.return
// CHECK-NOT:  !fly.ptr<i32, register>
gpu.module @one_predecessor {
  gpu.func @one_predecessor(%out: !fly.ptr<i32, global>, %x: vector<4xi32>) kernel {
    %reg = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<i32, register>
    fly.ptr.store(%x, %reg) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    cf.br ^next
  ^next:
    %v = fly.ptr.load(%reg) : (!fly.ptr<i32, register>) -> vector<4xi32>
    fly.ptr.store(%v, %out) : (vector<4xi32>, !fly.ptr<i32, global>) -> ()
    gpu.return
  }
}

// CHECK-LABEL: gpu.func @same_value_at_join
// One arm writes another allocation and leaves %reg alone: the join reads the
// value of the entry block. The other allocation has two values at the join
// and is not accessed there.
// CHECK:      %[[REG:.*]] = vector.insert_strided_slice %{{.*}}, %{{.*}}
// CHECK-NEXT: cf.cond_br %{{.*}}, ^[[ARM:.*]], ^[[JOIN:.*]]
// CHECK-NEXT: ^[[ARM]]:
// CHECK:      cf.br ^[[JOIN]]
// CHECK-NEXT: ^[[JOIN]]:
// CHECK-NEXT: %[[V:.*]] = vector.extract_strided_slice %[[REG]]
// CHECK-NEXT: fly.ptr.store(%[[V]], %{{.*}}) : (vector<4xi32>, !fly.ptr<i32, global>)
// CHECK-NEXT: gpu.return
// CHECK-NOT:  !fly.ptr<i32, register>
gpu.module @same_value_at_join {
  gpu.func @same_value_at_join(%out: !fly.ptr<i32, global>, %x: vector<4xi32>, %c: i1) kernel {
    %reg = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<i32, register>
    %tmp = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<i32, register>
    fly.ptr.store(%x, %reg) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    fly.ptr.store(%x, %tmp) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    cf.cond_br %c, ^arm, ^join
  ^arm:
    %a = fly.ptr.load(%reg) : (!fly.ptr<i32, register>) -> vector<4xi32>
    %b = arith.addi %a, %a : vector<4xi32>
    fly.ptr.store(%b, %tmp) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    %t = fly.ptr.load(%tmp) : (!fly.ptr<i32, register>) -> vector<4xi32>
    fly.ptr.store(%t, %out) : (vector<4xi32>, !fly.ptr<i32, global>) -> ()
    cf.br ^join
  ^join:
    %v = fly.ptr.load(%reg) : (!fly.ptr<i32, register>) -> vector<4xi32>
    fly.ptr.store(%v, %out) : (vector<4xi32>, !fly.ptr<i32, global>) -> ()
    gpu.return
  }
}

// CHECK-LABEL: gpu.func @written_whole_after_join
// The arms leave different values; a store of the whole allocation behind
// the join gives it one again, and the part store and the load after it are
// accepted.
// CHECK:      cf.cond_br %{{.*}}, ^[[ARM:.*]], ^[[JOIN:.*]]
// CHECK:      ^[[JOIN]]:
// CHECK-NEXT: %[[NONE:.*]] = ub.poison : vector<4xi32>
// CHECK-NEXT: %[[WHOLE:.*]] = vector.insert_strided_slice %{{.*}}, %[[NONE]]
// CHECK-NEXT: %[[PART:.*]] = vector.insert %{{.*}}, %[[WHOLE]] [2]
// CHECK-NEXT: %[[V:.*]] = vector.extract_strided_slice %[[PART]]
// CHECK-NEXT: fly.ptr.store(%[[V]], %{{.*}}) : (vector<4xi32>, !fly.ptr<i32, global>)
// CHECK-NOT:  !fly.ptr<i32, register>
gpu.module @written_whole_after_join {
  gpu.func @written_whole_after_join(%out: !fly.ptr<i32, global>, %x: vector<4xi32>, %y: i32, %c: i1) kernel {
    %c2 = fly.static : !fly.int_tuple<2>
    %reg = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<i32, register>
    fly.ptr.store(%x, %reg) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    cf.cond_br %c, ^arm, ^join
  ^arm:
    %s = arith.addi %x, %x : vector<4xi32>
    fly.ptr.store(%s, %reg) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    cf.br ^join
  ^join:
    fly.ptr.store(%x, %reg) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    %slot = fly.add_offset(%reg, %c2) : (!fly.ptr<i32, register>, !fly.int_tuple<2>) -> !fly.ptr<i32, register>
    fly.ptr.store(%y, %slot) : (i32, !fly.ptr<i32, register>) -> ()
    %v = fly.ptr.load(%reg) : (!fly.ptr<i32, register>) -> vector<4xi32>
    fly.ptr.store(%v, %out) : (vector<4xi32>, !fly.ptr<i32, global>) -> ()
    gpu.return
  }
}

// CHECK-LABEL: gpu.func @loop_of_blocks
// A loop made of blocks. %reg is written in front of it and only read inside:
// one value. %tmp is written whole in every pass before it is read.
// CHECK:      %[[NONE:.*]] = ub.poison : vector<4xi32>
// CHECK-NEXT: %[[REG:.*]] = vector.insert_strided_slice %{{.*}}, %[[NONE]]
// CHECK-NEXT: cf.br ^[[HEAD:.*]]
// CHECK-NEXT: ^[[HEAD]]:
// CHECK-NEXT: %[[A:.*]] = vector.extract_strided_slice %[[REG]]
// CHECK-NEXT: %[[B:.*]] = arith.addi %[[A]], %[[A]]
// CHECK-NEXT: %[[TMP:.*]] = vector.insert_strided_slice %[[B]], %[[NONE]]
// CHECK-NEXT: cf.br ^[[BODY:.*]]
// CHECK-NEXT: ^[[BODY]]:
// CHECK-NEXT: %[[T:.*]] = vector.extract_strided_slice %[[TMP]]
// CHECK-NEXT: fly.ptr.store(%[[T]], %{{.*}}) : (vector<4xi32>, !fly.ptr<i32, global>)
// CHECK-NEXT: cf.cond_br %{{.*}}, ^[[HEAD]], ^[[EXIT:.*]]
// CHECK-NOT:  !fly.ptr<i32, register>
gpu.module @loop_of_blocks {
  gpu.func @loop_of_blocks(%out: !fly.ptr<i32, global>, %x: vector<4xi32>, %c: i1) kernel {
    %reg = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<i32, register>
    %tmp = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<i32, register>
    fly.ptr.store(%x, %reg) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    fly.ptr.store(%x, %tmp) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    cf.br ^head
  ^head:
    %a = fly.ptr.load(%reg) : (!fly.ptr<i32, register>) -> vector<4xi32>
    %b = arith.addi %a, %a : vector<4xi32>
    fly.ptr.store(%b, %tmp) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    cf.br ^body
  ^body:
    %t = fly.ptr.load(%tmp) : (!fly.ptr<i32, register>) -> vector<4xi32>
    fly.ptr.store(%t, %out) : (vector<4xi32>, !fly.ptr<i32, global>) -> ()
    cf.cond_br %c, ^head, ^exit
  ^exit:
    gpu.return
  }
}

// CHECK-LABEL: gpu.func @region_op_reads_in_arm
// The region op in the arm only reads %reg: the arm leaves the value of the
// entry block, and the join reads it.
// CHECK:      %[[REG:.*]] = vector.insert_strided_slice %{{.*}}, %{{.*}}
// CHECK-NEXT: cf.cond_br %{{.*}}, ^[[ARM:.*]], ^[[JOIN:.*]]
// CHECK-NEXT: ^[[ARM]]:
// CHECK-NEXT: scf.if
// CHECK-NEXT: %[[A:.*]] = vector.extract_strided_slice %[[REG]]
// CHECK:      cf.br ^[[JOIN]]
// CHECK-NEXT: ^[[JOIN]]:
// CHECK-NEXT: %[[V:.*]] = vector.extract_strided_slice %[[REG]]
// CHECK-NEXT: fly.ptr.store(%[[V]], %{{.*}}) : (vector<4xi32>, !fly.ptr<i32, global>)
// CHECK-NEXT: gpu.return
// CHECK-NOT:  !fly.ptr<i32, register>
gpu.module @region_op_reads_in_arm {
  gpu.func @region_op_reads_in_arm(%out: !fly.ptr<i32, global>, %x: vector<4xi32>, %c: i1, %d: i1) kernel {
    %reg = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<i32, register>
    fly.ptr.store(%x, %reg) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    cf.cond_br %c, ^arm, ^join
  ^arm:
    scf.if %d {
      %a = fly.ptr.load(%reg) : (!fly.ptr<i32, register>) -> vector<4xi32>
      fly.ptr.store(%a, %out) : (vector<4xi32>, !fly.ptr<i32, global>) -> ()
    }
    cf.br ^join
  ^join:
    %v = fly.ptr.load(%reg) : (!fly.ptr<i32, register>) -> vector<4xi32>
    fly.ptr.store(%v, %out) : (vector<4xi32>, !fly.ptr<i32, global>) -> ()
    gpu.return
  }
}

// CHECK-LABEL: gpu.func @loop_ops_read_in_arm
// The same for an scf.for and an scf.while that only read %reg.
// CHECK:      %[[REG:.*]] = vector.insert_strided_slice %{{.*}}, %{{.*}}
// CHECK-NEXT: cf.cond_br %{{.*}}, ^[[ARM:.*]], ^[[JOIN:.*]]
// CHECK-NEXT: ^[[ARM]]:
// CHECK-NEXT: scf.for %{{.*}} iter_args(%{{.*}} = %[[REG]])
// CHECK:      scf.while (%{{.*}} = %[[REG]])
// CHECK:      cf.br ^[[JOIN]]
// CHECK-NEXT: ^[[JOIN]]:
// CHECK-NEXT: %[[V:.*]] = vector.extract_strided_slice %[[REG]]
// CHECK-NEXT: fly.ptr.store(%[[V]], %{{.*}}) : (vector<4xi32>, !fly.ptr<i32, global>)
// CHECK-NEXT: gpu.return
// CHECK-NOT:  !fly.ptr<i32, register>
gpu.module @loop_ops_read_in_arm {
  gpu.func @loop_ops_read_in_arm(%out: !fly.ptr<i32, global>, %x: vector<4xi32>, %c: i1, %d: i1, %n: index) kernel {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %reg = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<i32, register>
    fly.ptr.store(%x, %reg) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    cf.cond_br %c, ^arm, ^join
  ^arm:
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
    cf.br ^join
  ^join:
    %v = fly.ptr.load(%reg) : (!fly.ptr<i32, register>) -> vector<4xi32>
    fly.ptr.store(%v, %out) : (vector<4xi32>, !fly.ptr<i32, global>) -> ()
    gpu.return
  }
}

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

// CHECK-LABEL: gpu.func @read_in_one_block_loop
// A loop of one block that only reads %reg: one value.
// CHECK:      %[[REG:.*]] = vector.insert_strided_slice %{{.*}}, %{{.*}}
// CHECK-NEXT: cf.br ^[[HEAD:.*]]
// CHECK-NEXT: ^[[HEAD]]:
// CHECK-NEXT: %[[A:.*]] = vector.extract_strided_slice %[[REG]]
// CHECK-NEXT: fly.ptr.store(%[[A]], %{{.*}}) : (vector<4xi32>, !fly.ptr<i32, global>)
// CHECK-NEXT: cf.cond_br %{{.*}}, ^[[HEAD]], ^[[DONE:.*]]
// CHECK-NOT:  !fly.ptr<i32, register>
gpu.module @read_in_one_block_loop {
  gpu.func @read_in_one_block_loop(%out: !fly.ptr<i32, global>, %x: vector<4xi32>, %c: i1) kernel {
    %reg = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<i32, register>
    fly.ptr.store(%x, %reg) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    cf.br ^head
  ^head:
    %a = fly.ptr.load(%reg) : (!fly.ptr<i32, register>) -> vector<4xi32>
    fly.ptr.store(%a, %out) : (vector<4xi32>, !fly.ptr<i32, global>) -> ()
    cf.cond_br %c, ^head, ^done
  ^done:
    gpu.return
  }
}

// CHECK-LABEL: gpu.func @region_op_reads_in_one_block_loop
// The same with the read inside a region op: the block that closes the loop
// leaves the value the loop was entered with.
// CHECK:      %[[REG:.*]] = vector.insert_strided_slice %{{.*}}, %{{.*}}
// CHECK-NEXT: cf.br ^[[HEAD:.*]]
// CHECK-NEXT: ^[[HEAD]]:
// CHECK-NEXT: scf.if
// CHECK-NEXT: %[[A:.*]] = vector.extract_strided_slice %[[REG]]
// CHECK-NEXT: fly.ptr.store(%[[A]], %{{.*}}) : (vector<4xi32>, !fly.ptr<i32, global>)
// CHECK:      cf.cond_br %{{.*}}, ^[[HEAD]], ^[[DONE:.*]]
// CHECK-NOT:  !fly.ptr<i32, register>
gpu.module @region_op_reads_in_one_block_loop {
  gpu.func @region_op_reads_in_one_block_loop(%out: !fly.ptr<i32, global>, %x: vector<4xi32>, %c: i1, %d: i1) kernel {
    %reg = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<i32, register>
    fly.ptr.store(%x, %reg) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    cf.br ^head
  ^head:
    scf.if %d {
      %a = fly.ptr.load(%reg) : (!fly.ptr<i32, register>) -> vector<4xi32>
      fly.ptr.store(%a, %out) : (vector<4xi32>, !fly.ptr<i32, global>) -> ()
    }
    cf.cond_br %c, ^head, ^done
  ^done:
    gpu.return
  }
}

// CHECK-LABEL: gpu.func @loop_in_loop
// The outer loop writes %reg whole in every pass and the inner loop only
// reads it: one value at the top of the inner loop, the outer loop's store.
// CHECK:      cf.br ^[[OUTER:.*]]
// CHECK-NEXT: ^[[OUTER]]:
// CHECK-NEXT: %[[NONE:.*]] = ub.poison : vector<4xi32>
// CHECK-NEXT: %[[REG:.*]] = vector.insert_strided_slice %{{.*}}, %[[NONE]]
// CHECK-NEXT: cf.br ^[[INNER:.*]]
// CHECK-NEXT: ^[[INNER]]:
// CHECK-NEXT: %[[V:.*]] = vector.extract_strided_slice %[[REG]]
// CHECK-NEXT: fly.ptr.store(%[[V]], %{{.*}}) : (vector<4xi32>, !fly.ptr<i32, global>)
// CHECK-NEXT: cf.cond_br %{{.*}}, ^[[INNER]], ^[[LATCH:.*]]
// CHECK-NEXT: ^[[LATCH]]:
// CHECK-NEXT: cf.cond_br %{{.*}}, ^[[OUTER]], ^[[DONE:.*]]
// CHECK-NOT:  !fly.ptr<i32, register>
gpu.module @loop_in_loop {
  gpu.func @loop_in_loop(%out: !fly.ptr<i32, global>, %x: vector<4xi32>, %c: i1, %d: i1) kernel {
    %reg = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<i32, register>
    cf.br ^outer
  ^outer:
    fly.ptr.store(%x, %reg) : (vector<4xi32>, !fly.ptr<i32, register>) -> ()
    cf.br ^inner
  ^inner:
    %v = fly.ptr.load(%reg) : (!fly.ptr<i32, register>) -> vector<4xi32>
    fly.ptr.store(%v, %out) : (vector<4xi32>, !fly.ptr<i32, global>) -> ()
    cf.cond_br %c, ^inner, ^latch
  ^latch:
    cf.cond_br %d, ^outer, ^done
  ^done:
    gpu.return
  }
}
