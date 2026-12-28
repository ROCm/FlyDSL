# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

import torch

FLOAT_INPUT_TYPES = {"bf16": torch.bfloat16, "f16": torch.float16, "fp16": torch.float16}
INT_INPUT_TYPES = {"int8": torch.int8, "uint8": torch.uint8}
FLOAT_OUTPUT_TYPES = {"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32}
INT_OUTPUT_TYPES = {**FLOAT_OUTPUT_TYPES, "i32": torch.int32}


def check_gemm_dtypes(
    A: torch.Tensor,
    B_T: torch.Tensor,
    C: torch.Tensor,
    in_dtype: str,
    out_dtype: str,
    input_types: dict[str, torch.dtype],
    output_types: dict[str, torch.dtype],
) -> None:
    """Check the storage types before the launcher cache lookup."""
    expected_in = input_types.get(in_dtype)
    expected_out = output_types.get(out_dtype)
    if A.dtype != expected_in:
        raise ValueError(f"A.dtype={A.dtype} does not match in_dtype={in_dtype!r}")
    if B_T.dtype != expected_in:
        raise ValueError(f"B_T.dtype={B_T.dtype} does not match in_dtype={in_dtype!r}")
    if C.dtype != expected_out:
        raise ValueError(f"C.dtype={C.dtype} does not match out_dtype={out_dtype!r}")
