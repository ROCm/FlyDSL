// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025 FlyDSL Project Contributors
// RUN: %fly-opt %s --fly-int-swizzle-simplify | FileCheck %s

// SwizzleType(M=3, B=3, S=3): mask = 0b111000000 = 448, shift = 3,
// period P = 2^(3+3+3) = 512.

// -----------------------------------------------------------------------------
// (1) Plain swizzle sequence whose input has no peelable structure: untouched.
// -----------------------------------------------------------------------------
// CHECK-LABEL: gpu.func @no_peel
// CHECK:       %[[M:.+]] = arith.constant 448 : i32
// CHECK:       %[[S:.+]] = arith.constant 3   : i32
// CHECK:       %[[A:.+]] = arith.andi %arg0, %[[M]]
// CHECK:       %[[H:.+]] = arith.shrui %[[A]], %[[S]]
// CHECK:       arith.xori %arg0, %[[H]]
// CHECK-NOT:   arith.addi
gpu.module @t1 {
  gpu.func @no_peel(%x: i32) {
    %m = arith.constant 448 : i32
    %s = arith.constant 3   : i32
    %a = arith.andi %x, %m : i32
    %h = arith.shrui %a, %s : i32
    %r = arith.xori %x, %h : i32
    %t = fly.make_int_tuple(%r) : (i32) -> !fly.int_tuple<?>
    gpu.return
  }
}

// -----------------------------------------------------------------------------
// (2) Period-aligned constant addend is peeled out:
//     swizzle(x + 512)  →  swizzle(x) + 512.
// -----------------------------------------------------------------------------
// CHECK-LABEL: gpu.func @peel_const_addend
// CHECK:       %[[D:.+]]   = arith.constant 512 : i32
// CHECK:       %[[M:.+]]   = arith.constant 448 : i32
// CHECK:       %[[S:.+]]   = arith.constant 3   : i32
// CHECK:       %[[AND:.+]] = arith.andi %arg0, %[[M]]
// CHECK:       %[[SHR:.+]] = arith.shrui %[[AND]], %[[S]]
// CHECK:       %[[SW:.+]]  = arith.xori %arg0, %[[SHR]]
// CHECK:       arith.addi %[[SW]], %[[D]]
gpu.module @t2 {
  gpu.func @peel_const_addend(%x: i32) {
    %d = arith.constant 512 : i32
    %y = arith.addi %x, %d : i32
    %m = arith.constant 448 : i32
    %s = arith.constant 3   : i32
    %a = arith.andi %y, %m : i32
    %h = arith.shrui %a, %s : i32
    %r = arith.xori %y, %h : i32
    %t = fly.make_int_tuple(%r) : (i32) -> !fly.int_tuple<?>
    gpu.return
  }
}

// -----------------------------------------------------------------------------
// (3) Whole input divisible by period: swizzle(d) → 0; result is 0 + d = d.
// -----------------------------------------------------------------------------
// CHECK-LABEL: gpu.func @peel_to_zero
// CHECK:       %[[D:.+]]    = arith.constant 1024 : i32
// CHECK:       %[[ZERO:.+]] = arith.constant 0    : i32
// CHECK:       arith.addi %[[ZERO]], %[[D]]
// CHECK-NOT:   arith.xori
gpu.module @t3 {
  gpu.func @peel_to_zero(%x: i32) {
    %d = arith.constant 1024 : i32
    %m = arith.constant 448  : i32
    %s = arith.constant 3    : i32
    %a = arith.andi %d, %m : i32
    %h = arith.shrui %a, %s : i32
    %r = arith.xori %d, %h : i32
    %t = fly.make_int_tuple(%r) : (i32) -> !fly.int_tuple<?>
    gpu.return
  }
}

// -----------------------------------------------------------------------------
// (4) Non-period-aligned addend stays in place (no rewrite).
// -----------------------------------------------------------------------------
// CHECK-LABEL: gpu.func @no_peel_misaligned
// CHECK:       %[[D:.+]] = arith.constant 7 : i32
// CHECK:       arith.addi %arg0, %[[D]]
// CHECK:       arith.xori
// CHECK-NOT:   arith.addi
gpu.module @t4 {
  gpu.func @no_peel_misaligned(%x: i32) {
    %d = arith.constant 7   : i32
    %y = arith.addi %x, %d  : i32
    %m = arith.constant 448 : i32
    %s = arith.constant 3   : i32
    %a = arith.andi %y, %m : i32
    %h = arith.shrui %a, %s : i32
    %r = arith.xori %y, %h : i32
    %t = fly.make_int_tuple(%r) : (i32) -> !fly.int_tuple<?>
    gpu.return
  }
}

// -----------------------------------------------------------------------------
// (5) i64 type works the same.
// -----------------------------------------------------------------------------
// CHECK-LABEL: gpu.func @peel_i64
// CHECK:       %[[D:.+]]   = arith.constant 512 : i64
// CHECK:       %[[M:.+]]   = arith.constant 448 : i64
// CHECK:       %[[S:.+]]   = arith.constant 3   : i64
// CHECK:       %[[AND:.+]] = arith.andi %arg0, %[[M]]
// CHECK:       %[[SHR:.+]] = arith.shrui %[[AND]], %[[S]]
// CHECK:       %[[SW:.+]]  = arith.xori %arg0, %[[SHR]]
// CHECK:       arith.addi %[[SW]], %[[D]]
gpu.module @t5 {
  gpu.func @peel_i64(%x: i64) {
    %d = arith.constant 512 : i64
    %y = arith.addi %x, %d : i64
    %m = arith.constant 448 : i64
    %s = arith.constant 3   : i64
    %a = arith.andi %y, %m : i64
    %h = arith.shrui %a, %s : i64
    %r = arith.xori %y, %h : i64
    %t = fly.make_int_tuple(%r) : (i64) -> !fly.int_tuple<?>
    gpu.return
  }
}

// -----------------------------------------------------------------------------
// (6) i32 mask -65536 (0xFFFF0000), shift 16: must not rewrite. Interpreting
//     the signed constant as a 64-bit mask disagrees with the 32-bit pattern.
// -----------------------------------------------------------------------------
// CHECK-LABEL: gpu.func @no_rewrite_i32_high_mask
// CHECK:       %[[M:.+]] = arith.constant -65536 : i32
// CHECK:       %[[S:.+]] = arith.constant 16 : i32
// CHECK:       %[[A:.+]] = arith.andi %arg0, %[[M]] : i32
// CHECK:       %[[H:.+]] = arith.shrui %[[A]], %[[S]] : i32
// CHECK:       arith.xori %arg0, %[[H]] : i32
// CHECK-NOT:   arith.addi
gpu.module @t6 {
  gpu.func @no_rewrite_i32_high_mask(%x: i32) {
    %m = arith.constant -65536 : i32
    %s = arith.constant 16 : i32
    %a = arith.andi %x, %m : i32
    %h = arith.shrui %a, %s : i32
    %r = arith.xori %x, %h : i32
    %t = fly.make_int_tuple(%r) : (i32) -> !fly.int_tuple<?>
    gpu.return
  }
}

// -----------------------------------------------------------------------------
// (7) i64 mask 4294901760 (0xFFFF0000), shift 16: period 2^32 does not fit in
//     signed int32, so the matcher must leave the xor unchanged.
// -----------------------------------------------------------------------------
// CHECK-LABEL: gpu.func @no_rewrite_i64_high_mask
// CHECK:       %[[M:.+]] = arith.constant 4294901760 : i64
// CHECK:       %[[S:.+]] = arith.constant 16 : i64
// CHECK:       %[[A:.+]] = arith.andi %arg0, %[[M]] : i64
// CHECK:       %[[H:.+]] = arith.shrui %[[A]], %[[S]] : i64
// CHECK:       arith.xori %arg0, %[[H]] : i64
// CHECK-NOT:   arith.addi
gpu.module @t7 {
  gpu.func @no_rewrite_i64_high_mask(%x: i64) {
    %m = arith.constant 4294901760 : i64
    %s = arith.constant 16 : i64
    %a = arith.andi %x, %m : i64
    %h = arith.shrui %a, %s : i64
    %r = arith.xori %x, %h : i64
    %t = fly.make_int_tuple(%r) : (i64) -> !fly.int_tuple<?>
    gpu.return
  }
}

// -----------------------------------------------------------------------------
// (8) i64 mask 7<<32 (30064771072), shift 3, addend 8: true period is 2^35,
//     so 8 is not period-aligned and must stay inside the xor.
// -----------------------------------------------------------------------------
// CHECK-LABEL: gpu.func @no_peel_i64_wide_period
// CHECK:       %[[D:.+]] = arith.constant 8 : i64
// CHECK:       %[[Y:.+]] = arith.addi %arg0, %[[D]] : i64
// CHECK:       %[[M:.+]] = arith.constant 30064771072 : i64
// CHECK:       %[[S:.+]] = arith.constant 3 : i64
// CHECK:       %[[A:.+]] = arith.andi %[[Y]], %[[M]] : i64
// CHECK:       %[[H:.+]] = arith.shrui %[[A]], %[[S]] : i64
// CHECK:       arith.xori %[[Y]], %[[H]] : i64
// CHECK-NOT:   arith.addi
gpu.module @t8 {
  gpu.func @no_peel_i64_wide_period(%x: i64) {
    %d = arith.constant 8 : i64
    %y = arith.addi %x, %d : i64
    %m = arith.constant 30064771072 : i64
    %s = arith.constant 3 : i64
    %a = arith.andi %y, %m : i64
    %h = arith.shrui %a, %s : i64
    %r = arith.xori %y, %h : i64
    %t = fly.make_int_tuple(%r) : (i64) -> !fly.int_tuple<?>
    gpu.return
  }
}

// -----------------------------------------------------------------------------
// (9) Vector splat xor is not a scalar i32/i64 swizzle. dense<512> looks
//     period-aligned for mask 448 / shift 3; an unguarded matcher peels the
//     constant input and then builds arith.constant 0 of vector type, which
//     crashes. The pass must leave the vector sequence unchanged.
// -----------------------------------------------------------------------------
// CHECK-LABEL: gpu.func @no_peel_vector
// CHECK:       %[[D:.+]] = arith.constant dense<512> : vector<4xi32>
// CHECK:       %[[M:.+]] = arith.constant dense<448> : vector<4xi32>
// CHECK:       %[[S:.+]] = arith.constant dense<3> : vector<4xi32>
// CHECK:       %[[A:.+]] = arith.andi %[[D]], %[[M]] : vector<4xi32>
// CHECK:       %[[H:.+]] = arith.shrui %[[A]], %[[S]] : vector<4xi32>
// CHECK:       arith.xori %[[D]], %[[H]] : vector<4xi32>
// CHECK-NOT:   arith.addi
gpu.module @t9 {
  gpu.func @no_peel_vector() -> vector<4xi32> {
    %d = arith.constant dense<512> : vector<4xi32>
    %m = arith.constant dense<448> : vector<4xi32>
    %s = arith.constant dense<3> : vector<4xi32>
    %a = arith.andi %d, %m : vector<4xi32>
    %h = arith.shrui %a, %s : vector<4xi32>
    %r = arith.xori %d, %h : vector<4xi32>
    gpu.return %r : vector<4xi32>
  }
}

// -----------------------------------------------------------------------------
// (10) i128 xor is not a scalar i32/i64 swizzle. The same 1024/448/3 constants
//      that peel to zero on i32 must stay as the original xor; constant
//      extraction on i128 can also assert in APInt::getSExtValue.
// -----------------------------------------------------------------------------
// CHECK-LABEL: gpu.func @no_peel_i128
// CHECK:       %[[D:.+]] = arith.constant 1024 : i128
// CHECK:       %[[M:.+]] = arith.constant 448 : i128
// CHECK:       %[[S:.+]] = arith.constant 3 : i128
// CHECK:       %[[A:.+]] = arith.andi %[[D]], %[[M]] : i128
// CHECK:       %[[H:.+]] = arith.shrui %[[A]], %[[S]] : i128
// CHECK:       arith.xori %[[D]], %[[H]] : i128
// CHECK-NOT:   arith.addi
gpu.module @t10 {
  gpu.func @no_peel_i128() -> i128 {
    %d = arith.constant 1024 : i128
    %m = arith.constant 448 : i128
    %s = arith.constant 3 : i128
    %a = arith.andi %d, %m : i128
    %h = arith.shrui %a, %s : i128
    %r = arith.xori %d, %h : i128
    gpu.return %r : i128
  }
}

// -----------------------------------------------------------------------------
// (11) Negative shift amount is rejected even when the addend is period-aligned
//      for the otherwise matching mask 448 / shift 3 pattern.
// -----------------------------------------------------------------------------
// CHECK-LABEL: gpu.func @no_peel_neg_shift
// CHECK:       %[[D:.+]] = arith.constant 512 : i32
// CHECK:       %[[Y:.+]] = arith.addi %arg0, %[[D]] : i32
// CHECK:       %[[M:.+]] = arith.constant 448 : i32
// CHECK:       %[[S:.+]] = arith.constant -1 : i32
// CHECK:       %[[A:.+]] = arith.andi %[[Y]], %[[M]] : i32
// CHECK:       %[[H:.+]] = arith.shrui %[[A]], %[[S]] : i32
// CHECK:       arith.xori %[[Y]], %[[H]] : i32
// CHECK-NOT:   arith.addi
gpu.module @t11 {
  gpu.func @no_peel_neg_shift(%x: i32) {
    %d = arith.constant 512 : i32
    %y = arith.addi %x, %d : i32
    %m = arith.constant 448 : i32
    %s = arith.constant -1 : i32
    %a = arith.andi %y, %m : i32
    %h = arith.shrui %a, %s : i32
    %r = arith.xori %y, %h : i32
    %t = fly.make_int_tuple(%r) : (i32) -> !fly.int_tuple<?>
    gpu.return
  }
}

// -----------------------------------------------------------------------------
// (12) Boundary peel just below the M+K >= 31 limit: i32 mask 1<<29
//      (536870912), shift 29 gives M+K = 30 (period 2^30 = 1073741824), which
//      still fits in signed int32 and must peel.
// -----------------------------------------------------------------------------
// CHECK-LABEL: gpu.func @peel_max_period_boundary
// CHECK:       %[[D:.+]]   = arith.constant 1073741824 : i32
// CHECK:       %[[M:.+]]   = arith.constant 536870912 : i32
// CHECK:       %[[S:.+]]   = arith.constant 29 : i32
// CHECK:       %[[AND:.+]] = arith.andi %arg0, %[[M]] : i32
// CHECK:       %[[SHR:.+]] = arith.shrui %[[AND]], %[[S]] : i32
// CHECK:       %[[SW:.+]]  = arith.xori %arg0, %[[SHR]] : i32
// CHECK:       %[[OUT:.+]] = arith.addi %[[SW]], %[[D]] : i32
// CHECK:       fly.make_int_tuple(%[[OUT]])
gpu.module @t12 {
  gpu.func @peel_max_period_boundary(%x: i32) {
    %d = arith.constant 1073741824 : i32
    %y = arith.addi %x, %d : i32
    %m = arith.constant 536870912 : i32
    %s = arith.constant 29 : i32
    %a = arith.andi %y, %m : i32
    %h = arith.shrui %a, %s : i32
    %r = arith.xori %y, %h : i32
    %t = fly.make_int_tuple(%r) : (i32) -> !fly.int_tuple<?>
    gpu.return
  }
}
