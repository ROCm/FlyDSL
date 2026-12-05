#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""Compile a harness case file and launch its kernel eagerly a few times (for rocprofv3 thread trace).

    trace_drive.py <case file> [launches]

Prints which flydsl build and device the traced process used and the sha256 of the code object and of the
output, so that a capture can be tied to the timed binary.
"""

import hashlib
import importlib.util
import os
import sys
from pathlib import Path

import torch

import flydsl
import flydsl.compiler as flyc
from flydsl.compiler.kernel_function import CompilationContext

if {"-h", "--help"} & set(sys.argv[1:]):  # no argument parser: --help would be read as a path
    print("usage: trace_drive.py <case file> [launches]")
    print("Compiles a harness case file and launches its kernel a few times (6 by default) for rocprofv3 thread trace.")
    sys.exit(0)
print("trace_drive: flydsl", flydsl.__file__)
print("trace_drive: FLY_BUILD_DIR", os.environ.get("FLY_BUILD_DIR"))
print(
    "trace_drive: ROCR_VISIBLE_DEVICES",
    os.environ.get("ROCR_VISIBLE_DEVICES"),
    "HIP_VISIBLE_DEVICES",
    os.environ.get("HIP_VISIBLE_DEVICES"),
    "device",
    torch.cuda.get_device_name(0),
)
print("trace_drive: FLYDSL_RUNTIME_CACHE_DIR", os.environ.get("FLYDSL_RUNTIME_CACHE_DIR"))

case_file = Path(sys.argv[1]).resolve()
launches = int(sys.argv[2]) if len(sys.argv) > 2 else 6
spec = importlib.util.spec_from_file_location(case_file.stem, case_file)
case = importlib.util.module_from_spec(spec)
sys.modules[case_file.stem] = case
spec.loader.exec_module(case)

inputs = case.make_inputs(0)
args = inputs["args"]
with CompilationContext.compile_hints(inputs.get("hints") or {}):  # as run_arm.py compiles it
    compiled = flyc.compile(case.JIT, *args)  # compiles and launches once
torch.cuda.synchronize()
for name, blob in compiled.binaries().items():
    print("trace_drive: code object", name, hashlib.sha256(blob).hexdigest())
for _ in range(launches):
    compiled(*args)
    torch.cuda.synchronize()
out = case.output(inputs)
print("trace_drive: output sha256", hashlib.sha256(out.detach().cpu().contiguous().numpy().tobytes()).hexdigest())
print("trace_drive: done", launches + 1, "launches")
