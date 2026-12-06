// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 FlyDSL Project Contributors
//
// An object the pass assembles and links keeps the assembly text it was made
// from in its `isa` property and its own SHA-256 in `isa_object_sha256`, next
// to the properties it already had, so the text of the code that runs is read
// from the object and not generated a second time.  Only a fly-opt built with
// in-process LLD assembles the object itself (it contains the in-process error
// string); another build leaves the work to upstream, which keeps no text, and
// has nothing to check here.
// RUN: bash -c 'set -o pipefail; F="%fly-opt"; S="%s"; if grep -aql "in-process lld failed" "$F"; then "$F" "$S" --fly-emit-gpu-binary | %FileCheck "$S"; fi'

// CHECK-LABEL: gpu.binary @kernels
// CHECK-SAME: properties = {isa = "{{[^"]*}}empty_kernel:\0A\09s_endpgm\0A{{[^"]*}}.amdhsa_kernel empty_kernel\0A{{[^"]*}}", isa_object_sha256 = "{{[0-9a-f]+}}"}
// CHECK-SAME: bin = "\7FELF
// CHECK-LABEL: gpu.binary @given
// CHECK-SAME: properties = {isa = "\09.amdgcn_target \22amdgcn-amd-amdhsa-unknown-gfx942\22\0A\09.text\0Agiven:\0A\09s_endpgm\0A", isa_object_sha256 = "{{[0-9a-f]+}}", note = "kept"}
// CHECK-SAME: bin = "\7FELF
// CHECK-NOT: assembly = "
module attributes {gpu.container_module} {
  gpu.module @kernels [#rocdl.target<chip = "gfx942">] {
    llvm.func @empty_kernel() attributes {rocdl.kernel} {
      llvm.return
    }
  }
  gpu.binary @given [#gpu.object<#rocdl.target<chip = "gfx942">, properties = {note = "kept"}, assembly = "\09.amdgcn_target \22amdgcn-amd-amdhsa-unknown-gfx942\22\0A\09.text\0Agiven:\0A\09s_endpgm\0A">]
}
