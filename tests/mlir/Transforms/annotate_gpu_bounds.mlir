// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors

// RUN: %fly-opt %s --split-input-file --pass-pipeline="builtin.module(gpu.module(fly-annotate-gpu-bounds{annotate-grid=true}))" | FileCheck %s
// RUN: %fly-opt %s --split-input-file --pass-pipeline="builtin.module(gpu.module(fly-annotate-gpu-bounds{annotate-grid=true}),fly-layout-lowering)" | FileCheck %s --check-prefix=LAYOUT
// RUN: %fly-opt %s --split-input-file --pass-pipeline="builtin.module(gpu.module(fly-annotate-gpu-bounds{annotate-grid=true},convert-gpu-to-rocdl{chipset=gfx942 index-bitwidth=32 runtime=HIP}))" | FileCheck %s --check-prefix=ROCDL
// RUN: %fly-opt %s --split-input-file --pass-pipeline="builtin.module(gpu.module(fly-annotate-gpu-bounds))" | FileCheck %s --check-prefix=DEFAULT

// Grid bounds are opt-in; by default only thread IDs and block dimensions are annotated.
// DEFAULT-LABEL: gpu.func @target_limits
// DEFAULT: gpu.thread_id  x upper_bound 1024
// DEFAULT: gpu.block_dim  x upper_bound 1024
// DEFAULT-LABEL: gpu.func @known_block
// DEFAULT-NOT: upper_bound
// DEFAULT-LABEL: gpu.func @existing

// Without a known block size, only the block limit tightens the implicit bounds.
module attributes {gpu.container_module} {
  gpu.module @target_limits [#rocdl.target<chip = "gfx942">] {
    // CHECK-LABEL: gpu.func @target_limits
    // CHECK: gpu.thread_id  x upper_bound 1024
    // CHECK: gpu.thread_id  z upper_bound 1024
    // CHECK: gpu.block_dim  x upper_bound 1024
    // CHECK: gpu.block_id  x{{$}}
    // CHECK: gpu.grid_dim  x{{$}}
    // LAYOUT-LABEL: gpu.func @target_limits
    // LAYOUT: %[[GRID:.*]] = gpu.grid_dim x
    // LAYOUT: %[[NARROW:.*]] = arith.index_cast %[[GRID]] : index to i32
    // LAYOUT: arith.index_cast %[[NARROW]] : i32 to index
    gpu.func @target_limits(%out: memref<?xindex>) kernel {
      %c0 = arith.constant 0 : index
      %tx = gpu.thread_id x
      %tz = gpu.thread_id z
      %bx = gpu.block_dim x
      %gx = gpu.block_id x
      %gdx = gpu.grid_dim x
      %narrow = arith.index_cast %gdx : index to i32
      %wide = arith.index_cast %narrow : i32 to index
      %s0 = arith.addi %tx, %tz : index
      %s1 = arith.addi %s0, %bx : index
      %s2 = arith.addi %s1, %gx : index
      %s3 = arith.addi %s2, %wide : index
      memref.store %s3, %out[%c0] : memref<?xindex>
      gpu.return
    }

    // CHECK-LABEL: func.func @without_gpu_func
    // CHECK: gpu.block_dim  x upper_bound 1024
    func.func @without_gpu_func() -> index {
      %size = gpu.block_dim x
      return %size : index
    }
  }
}

// -----

// HSA bounds the grid by ceil(UINT32_MAX / blockSize) along each axis.
// For Y, the last block ID fits in signed i32 but the grid size may not.
module attributes {gpu.container_module} {
  gpu.module @known_block [#rocdl.target<chip = "gfx942">] {
    // CHECK-LABEL: gpu.func @known_block
    // CHECK: gpu.thread_id  x{{$}}
    // CHECK: gpu.block_dim  x{{$}}
    // CHECK: gpu.block_id  x upper_bound 16777216
    // CHECK: gpu.block_id  y upper_bound 2147483648
    // CHECK: gpu.block_id  z{{$}}
    // CHECK: gpu.grid_dim  x upper_bound 16777216
    // CHECK: gpu.grid_dim  y upper_bound 2147483648
    // CHECK: gpu.grid_dim  z{{$}}

    // LAYOUT-LABEL: gpu.func @known_block
    // LAYOUT: %[[ID:.*]] = gpu.block_id y
    // LAYOUT-NOT: arith.index_cast %[[ID]]
    // LAYOUT: %[[DIM:.*]] = gpu.grid_dim y
    // LAYOUT: %[[N:.*]] = arith.index_cast %[[DIM]] : index to i32
    // LAYOUT: arith.index_cast %[[N]] : i32 to index
    // LAYOUT: arith.addi {{.*}}, %[[ID]] : index

    // ROCDL-LABEL: llvm.func @known_block
    // ROCDL: rocdl.workgroup.id.x range <i32, 0, 16777216> : i32
    // ROCDL: llvm.call @__ockl_get_num_groups({{.*}}) : (i32) -> (i64 {llvm.range = #llvm.constant_range<i64, 1, 16777217>})
    gpu.func @known_block(%out: memref<?xindex>) kernel
        attributes {known_block_size = array<i32: 256, 2, 1>} {
      %c0 = arith.constant 0 : index
      %tx = gpu.thread_id x
      %bx = gpu.block_dim x
      %gx = gpu.block_id x
      %gy = gpu.block_id y
      %id32 = arith.index_cast %gy : index to i32
      %id = arith.index_cast %id32 : i32 to index
      %gz = gpu.block_id z
      %gdx = gpu.grid_dim x
      %gdy = gpu.grid_dim y
      %dim32 = arith.index_cast %gdy : index to i32
      %dim = arith.index_cast %dim32 : i32 to index
      %gdz = gpu.grid_dim z
      %s0 = arith.addi %tx, %bx : index
      %s1 = arith.addi %s0, %gx : index
      %s2 = arith.addi %s1, %id : index
      %s3 = arith.addi %s2, %gz : index
      %s4 = arith.addi %s3, %gdx : index
      %s5 = arith.addi %s4, %dim : index
      %s6 = arith.addi %s5, %gdz : index
      memref.store %s6, %out[%c0] : memref<?xindex>
      gpu.return
    }

    // CHECK-LABEL: gpu.func @discardable_block_size
    // CHECK: gpu.block_id  x upper_bound 1431655765
    gpu.func @discardable_block_size() kernel
        attributes {gpu.known_block_size = array<i32: 3, 1, 1>} {
      %id = gpu.block_id x
      gpu.return
    }
  }
}

// -----

// A known grid size is left to upstream for grid dimensions.
module attributes {gpu.container_module} {
  gpu.module @known_grid [#rocdl.target<chip = "gfx942">] {
    // CHECK-LABEL: gpu.func @known_grid
    // CHECK: gpu.block_id  x{{$}}
    // CHECK: gpu.grid_dim  x{{$}}
    gpu.func @known_grid(%out: memref<?xindex>) kernel
        attributes {known_block_size = array<i32: 256, 1, 1>, known_grid_size = array<i32: 16, 1, 1>} {
      %c0 = arith.constant 0 : index
      %gx = gpu.block_id x
      %gdx = gpu.grid_dim x
      %s = arith.addi %gx, %gdx : index
      memref.store %s, %out[%c0] : memref<?xindex>
      gpu.return
    }
  }
}

// -----

// An existing upper_bound is only replaced by a tighter one.
module attributes {gpu.container_module} {
  gpu.module @existing [#rocdl.target<chip = "gfx942">] {
    // CHECK-LABEL: gpu.func @existing
    // CHECK: gpu.thread_id  x upper_bound 64
    // CHECK: gpu.thread_id  y upper_bound 1024
    gpu.func @existing(%out: memref<?xindex>) kernel {
      %c0 = arith.constant 0 : index
      %tx = gpu.thread_id x upper_bound 64
      %ty = gpu.thread_id y upper_bound 2048
      %s = arith.addi %tx, %ty : index
      memref.store %s, %out[%c0] : memref<?xindex>
      gpu.return
    }
  }
}

// -----

// A chip LLVM does not know reports no limits, so a module that also targets it gets none.
module attributes {gpu.container_module} {
  gpu.module @unknown_chip [#rocdl.target<chip = "gfx942">, #rocdl.target<chip = "gfx9999">] {
    // CHECK-LABEL: gpu.func @unknown_chip
    // CHECK: gpu.thread_id  x{{$}}
    gpu.func @unknown_chip(%out: memref<?xindex>) kernel {
      %c0 = arith.constant 0 : index
      %tx = gpu.thread_id x
      memref.store %tx, %out[%c0] : memref<?xindex>
      gpu.return
    }
    // CHECK-LABEL: gpu.func @unknown_grid_limit
    // CHECK: gpu.grid_dim  x{{$}}
    gpu.func @unknown_grid_limit() kernel attributes {known_block_size = array<i32: 256, 1, 1>} {
      %gd = gpu.grid_dim x
      gpu.return
    }
  }
}

// -----

// A nested module has its own targets.
module attributes {gpu.container_module} {
  gpu.module @outer [#rocdl.target<chip = "gfx942">] {
    gpu.module @inner [#nvvm.target<chip = "sm_90">] {
      // CHECK-LABEL: gpu.func @nested
      // CHECK: gpu.block_id  x{{$}}
      gpu.func @nested(%out: memref<?xindex>) kernel
          attributes {known_block_size = array<i32: 256, 1, 1>} {
        %c0 = arith.constant 0 : index
        %id = gpu.block_id x
        memref.store %id, %out[%c0] : memref<?xindex>
        gpu.return
      }
    }
  }
}

// -----

// AMDGCN block limits still apply without the HSA dispatch packet.
module attributes {gpu.container_module} {
  gpu.module @pal [#rocdl.target<triple = "amdgcn-amd-amdpal", chip = "gfx1100">] {
    // CHECK-LABEL: gpu.func @pal_block
    // CHECK: gpu.thread_id  x upper_bound 1024
    gpu.func @pal_block() kernel {
      %tid = gpu.thread_id x
      gpu.return
    }
    // CHECK-LABEL: gpu.func @pal_grid
    // CHECK: gpu.grid_dim  x{{$}}
    gpu.func @pal_grid() kernel attributes {known_block_size = array<i32: 256, 1, 1>} {
      %size = gpu.grid_dim x
      gpu.return
    }
  }
}
