// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025 FlyDSL Project Contributors

#ifndef KTRACE_DIALECT
#define KTRACE_DIALECT

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/OpBase.td"

def Ktrace_Dialect : Dialect {
  let name = "ktrace";
  let cppNamespace = "::mlir::ktrace";

  let summary = "In-kernel wave tracing annotations, before they are expanded.";
  let description = [{
    Holds one op per `fx.ktrace` entry point so a trace event survives
    as a single operation until `convert-ktrace-to-rocdl` expands it into the slot claim,
    leader guard, timestamp read and record stores.

    The ops carry the event *name*; the 24-bit id the device writes is assigned
    host-side, so nothing here depends on the name table.
  }];

  let dependentDialects = [
    "LLVM::LLVMDialect",
    "scf::SCFDialect"
  ];

  let useDefaultTypePrinterParser = 1;

  // The pinned LLVM defaults this to 1, which rejects assembly formats that
  // leave inherent attributes unbound. Keep the historical format.
  let useStrictPropertiesInAssemblyFormat = 0;
}

#endif
