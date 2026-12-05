// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025 FlyDSL Project Contributors

#ifndef FLYROCDL_ATOM
#define FLYROCDL_ATOM

include "flydsl/Dialect/FlyROCDL/IR/Dialect.td"

def FlyROCDL_AtomStateField : I32EnumAttr<"AtomStateField", "", [
  I32EnumAttrCase<"Soffset",            0, "soffset">,
  I32EnumAttrCase<"ImmOffset",          1, "imm_offset">,
  I32EnumAttrCase<"ScaleA",             2, "scale_a">,
  I32EnumAttrCase<"ScaleB",             3, "scale_b">,
  // Introduced in CDNA5.TensorLoad/Store.
  I32EnumAttrCase<"WorkgroupMask",      4, "workgroup_mask">,
  I32EnumAttrCase<"AtomicBarrierAddr",  5, "atomic_barrier_addr">,
  I32EnumAttrCase<"EarlyTimeout",       6, "early_timeout">,
  // The LDS address an instruction of the kernel wrote to M0 for a load into LDS.
  I32EnumAttrCase<"M0",                 7, "m0">
]> {
  let genSpecializedAttr = 0;
  let cppNamespace = FlyROCDL_Dialect.cppNamespace;
}

include "flydsl/Dialect/FlyROCDL/IR/CopyAtom.td"
include "flydsl/Dialect/FlyROCDL/IR/MmaAtom.td"

#endif // FLYROCDL_ATOM
