# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""tools/asm2raw.py: arguments the runtime fills (``hidden_*``) are named in a warning of the lift.

The rebuilt kernel lays the argument segment out as parameters, and its metadata gives them no ``hidden_*`` kind,
so the runtime leaves those bytes to the caller. The tool says which parameters they are; it changes nothing else.
"""

import pytest
import test_asm2raw as base

tool = base.tool
llvm = base.llvm  # the fixture of test_asm2raw.py, once more for this module


def _text(args, params):
    return (
        f"the runtime fills {args}; the rebuilt kernel has them as the parameters {params}, which the caller fills "
        "and the runtime does not (its metadata lists them as plain arguments). fix: pass each of these parameters, "
        "in the launch, the value the runtime gives it"
    )


HIDDEN = [
    {".name": "out", ".offset": 0, ".size": 8, ".value_kind": "global_buffer"},
    {".name": "n", ".offset": 8, ".size": 4, ".value_kind": "by_value"},
    {".offset": 16, ".size": 4, ".value_kind": "hidden_block_count_x"},
    {".offset": 24, ".size": 2, ".value_kind": "hidden_group_size_x"},
]


def _function(args, size, properties=base.KERNARG_PTR):
    metadata = {".args": args, ".kernarg_segment_size": size}
    return base._function(base._descriptor(properties=properties), metadata=metadata)


@pytest.mark.l0_backend_agnostic
def test_the_parameters_that_hold_runtime_filled_arguments_are_named():
    func = _function(HIDDEN, 32)
    assert [name for name, _ in tool.parameters(func)] == [
        "out",
        "n",
        "pad_12",
        "arg2",
        "pad_20",
        "arg3_24",
        "arg3_25",
        "pad_26",
        "pad_27",
        "pad_28",
    ]
    assert tool.runtime_filled(func) == (
        "hidden_block_count_x (offset 16), hidden_group_size_x (offset 24)",
        "arg2, arg3_24, arg3_25",
    )


@pytest.mark.l0_backend_agnostic
def test_no_warning_without_runtime_filled_arguments_or_without_parameters():
    assert tool.runtime_filled(_function(HIDDEN[:2], 16)) is None
    assert tool.runtime_filled(_function(HIDDEN, 32, properties=0)) is None  # no segment address: no parameter
    assert tool.runtime_filled(_function(HIDDEN, 32)) is not None


@pytest.mark.l0_backend_agnostic
def test_the_lift_warns_and_lays_the_parameters_out_as_before():
    lifted = base._small_kernel(metadata={".args": HIDDEN, ".kernarg_segment_size": 32})
    want = _text("hidden_block_count_x (offset 16), hidden_group_size_x (offset 24)", "arg2, arg3_24, arg3_25")
    assert lifted.warnings == [want]
    assert f"warning: {want}" in tool.report_text(lifted, None).splitlines()
    # Warning only: the parameters of the rebuilt kernel are what they were.
    define = [line for line in tool.write_ll(lifted, "gfx942").splitlines() if line.startswith("define")]
    assert define == [
        "define amdgpu_kernel void @k(i64 %out, i32 %n, i32 %pad_12, i32 %arg2, i32 %pad_20, i8 %arg3_24, "
        "i8 %arg3_25, i8 %pad_26, i8 %pad_27, i32 %pad_28) #0 {"
    ]
    assert base._small_kernel().warnings == []


HIDDEN_LINE = "      - {{ .offset: 12, .size: 4, .value_kind: hidden_block_count_x }}\n"


@base.end_to_end
def test_a_code_object_with_a_runtime_filled_argument_is_lifted_with_the_warning(llvm, tmp_path):
    source = base.KERNEL.format(wait="", user_sgprs=2, preload="")
    n_line = "      - { .name: n, .offset: 8, .size: 4, .value_kind: by_value }\n"
    assert source.count(n_line) == 1
    original = base._assemble(llvm, tmp_path / "hidden.co", source.replace(n_line, n_line + HIDDEN_LINE.format()))
    rc, report = base._lift(llvm, original, tmp_path / "out", "--check")
    lines = report.splitlines()
    assert lines[1:3] == ["instruction identity: same", "launch state: same"], report
    assert f"warning: {_text('hidden_block_count_x (offset 12)', 'arg2')}" in lines, report
    assert rc == 0
