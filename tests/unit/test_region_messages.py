# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Every user-visible region message ends with what the user does about it.

The sources of the region modes are parsed with ``ast`` (nothing is imported), and every site that builds an
error or a warning (a ``raise``, an exception or warning constructor, ``warnings.warn`` and the region's own
``_warn``, an append to a ``findings`` list) must carry a sentence that starts ``fix:`` (what to write, move or
drop) or ``accept:`` (the switch that turns the check off). A site without one is listed in ``ALLOWLIST``; the
list only shrinks: a site that gets its cure has to leave it, and an entry that matches no site is stale. The
table of the cures of the report's kinds is checked the same way. What the test cannot check: that the cure is
the right one or that what it says compiles, that it fits the user's case, the texts LLVM writes, a message
that is joined from pieces elsewhere (only its constant parts are seen), and modules that are not listed.
"""

import ast
import re
from collections import defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

REGION = "python/flydsl/expr/region.py"
REPORT = "python/flydsl/compiler/region_report.py"
MIR = "python/flydsl/expr/rocdl/mir.py"
REGISTER = "python/flydsl/experimental/register_allocation/register.py"
ROCM = "python/flydsl/compiler/backends/rocm.py"
JIT = "python/flydsl/compiler/jit_function.py"
REWRITER = "python/flydsl/compiler/ast_rewriter.py"
TYPING = "python/flydsl/expr/typing.py"

# file -> the functions whose sites are checked; None is every function of the file. The files that mix region
# code with other code name the functions: a site elsewhere in them is not about regions.
SCOPE = {
    REGION: None,
    REPORT: None,
    MIR: None,
    REGISTER: None,
    ROCM: {
        "lower_compile_hints",
        "_none_level_kernel",
        "_check_none_regions",
        "_lower_none_kernel",
        "_region_caps",
        "_declare_static_lds",
        "_fp_mode_hints",
        "_none_kernel_hints",
    },
    JIT: {
        "_pipeline_fragments_for_mode",
        "_say_locks_skipped",
        "_enforce_region_reports",
        "_run_pass_manager",
        "_llvm_failure",
        "_run_region_pass_manager",
        "_run_external_codegen",
    },
    REWRITER: {"bad"},
    TYPING: {"address_space_from_attr"},
}

KINDS = (
    "moved out",
    "reordered",
    "duplicated",
    "created",
    "removed",
    "unassigned",
    "past-budget",
    "unchecked",
    "bad-start",
    "not one instruction",
)

_WARN_CALLS = {"warn", "_warn"}
# Helpers that build the error from messages written at their own sites: the call has no text to check.
_FORWARDING = {"_source_error", "_llvm_failure", "raw_refusal"}
# Helpers whose message is the call's arguments followed by the f-strings of the helper's body.
_TEMPLATED = {"retired"}
_FINDINGS = {"findings"}
# Where the lines of a message are collected in a list before they are joined into one: (file, function) -> the
# names of the lists. The pieces are sites of their own, as the joined text has no constant part to read.
APPENDS = {
    (REPORT, "_violation_lines"): {"out"},
    (REPORT, "_region_problems"): {"out"},
    (REPORT, "check_written"): {"lines"},
    (REPORT, "_added_lines"): {"lines"},
    (REPORT, "_needed_lines"): {"lines"},
    (REPORT, "check_placement_copies"): {"lines"},
    (REPORT, "diff_listing"): {"out"},
    (REPORT, "diff_section"): {"out"},
    (REPORT, "_padding_changes"): {"lines"},
    (REPORT, "check_locks"): {"notes", "errors", "added"},
}

# A sentence that starts with the cure: at the start, after a full stop, or on a new line.
CURE = re.compile(r"(?:^|(?<=[.!?])[ \t]+|(?<=\n)[ \t]*)(?:fix|accept):")
CURE_START = re.compile(r"(?:fix|accept):")
KEY_LENGTH = 40

# (file, function, first 40 constant characters of the message), sorted by file and function. A ``{}`` stands
# for a value that is not a constant. A site is listed once for each time it needs the entry.
ALLOWLIST = [
    ("python/flydsl/compiler/backends/rocm.py", "_check_none_regions", "kernel {}: {}: for a kernel that is one "),
    ("python/flydsl/compiler/backends/rocm.py", "_declare_static_lds", "static_lds_size declares the LDS of a ke"),
    ("python/flydsl/compiler/backends/rocm.py", "_fp_mode_hints", "{} is the descriptor's denorm mode, 0, 1"),
    ("python/flydsl/compiler/backends/rocm.py", "_fp_mode_hints", "{} must be True or False, got {}"),
    ("python/flydsl/compiler/backends/rocm.py", "_lower_none_kernel", "kernel {}: keep_hidden_args adds code in"),
    ("python/flydsl/compiler/backends/rocm.py", "_none_kernel_hints", "launch_ids has the keys {}, got {}"),
    ("python/flydsl/compiler/backends/rocm.py", "_none_kernel_hints", "launch_ids is a dict with the keys {}, g"),
    ("python/flydsl/compiler/backends/rocm.py", "_none_kernel_hints", 'launch_ids["{}"] is a string of axis let'),
    ("python/flydsl/compiler/backends/rocm.py", "_none_kernel_hints", 'launch_ids["{}"] is one of {}, got {}'),
    ("python/flydsl/compiler/backends/rocm.py", "_none_kernel_hints", 'launch_ids["{}"] must be True or False, '),
    ("python/flydsl/compiler/backends/rocm.py", "_none_kernel_hints", "{} is the number of registers the kernel"),
    ("python/flydsl/compiler/backends/rocm.py", "_none_kernel_hints", "{} is the number of registers the kernel"),
    ("python/flydsl/compiler/backends/rocm.py", "_none_level_kernel", 'kernel {}: region "{}" is compiler="none'),
    ("python/flydsl/compiler/backends/rocm.py", "_region_caps", 'register cap on region "{}", but the ker'),
    ("python/flydsl/compiler/backends/rocm.py", "lower_compile_hints", "maxnreg is not supported. It only ever r"),
    ("python/flydsl/compiler/backends/rocm.py", "lower_compile_hints", "static_lds_size must be a number of byte"),
    ("python/flydsl/compiler/backends/rocm.py", "lower_compile_hints", "{}: for a kernel that is one region writ"),
    ("python/flydsl/compiler/jit_function.py", "_enforce_region_reports", "no region report for kernel {}: the code"),
    ("python/flydsl/compiler/jit_function.py", "_llvm_failure", "LLVM rejected a machine-instruction op"),
    ("python/flydsl/compiler/jit_function.py", "_llvm_failure", "the code generator reported an error and"),
    ("python/flydsl/compiler/jit_function.py", "_llvm_failure", "{}"),
    (
        "python/flydsl/compiler/jit_function.py",
        "_pipeline_fragments_for_mode",
        "FLYDSL_REGION_LOCK=update with a switch ",
    ),
    ("python/flydsl/compiler/jit_function.py", "_run_pass_manager", "LLVM rejected a machine-instruction op"),
    ("python/flydsl/compiler/jit_function.py", "_run_pass_manager", "{}"),
    ("python/flydsl/compiler/jit_function.py", "_run_pass_manager", "{}"),
    ("python/flydsl/compiler/jit_function.py", "_say_locks_skipped", 'region "{}": lock not compared: {} makes'),
    ("python/flydsl/compiler/region_report.py", "_added_lines", "{}; write {} to own it\n{}{}"),
    ("python/flydsl/compiler/region_report.py", "_needed_lines", "  the compiler {} '{}' {}; write {}\n{}\n{"),
    ("python/flydsl/compiler/region_report.py", "_needed_lines", "{}"),
    ("python/flydsl/compiler/region_report.py", "_needed_lines", "{}; write {}\n{}\n{} to own it\n{}{}"),
    ("python/flydsl/compiler/region_report.py", "_padding_changes", "{} {}{}\n"),
    ("python/flydsl/compiler/region_report.py", "_read_comments", "cannot read the region lock {}: {}"),
    ("python/flydsl/compiler/region_report.py", "_read_lock", "cannot read the region lock {}: {}"),
    ("python/flydsl/compiler/region_report.py", "_read_lock", "malformed region lock {}: {} is outside "),
    ("python/flydsl/compiler/region_report.py", "_region_problems", "order: {}"),
    ("python/flydsl/compiler/region_report.py", "_region_problems", "order: {}: {}"),
    ("python/flydsl/compiler/region_report.py", "_violation_lines", "{}"),
    ("python/flydsl/compiler/region_report.py", "_violation_lines", "{}: {}: {}\n"),
    ("python/flydsl/compiler/region_report.py", "_warn", "{}"),
    ("python/flydsl/compiler/region_report.py", "check_complete", 'region "{}" (id {}) was declared compile'),
    ("python/flydsl/compiler/region_report.py", "check_complete", 'region "{}" (id {}) was declared, but th'),
    ("python/flydsl/compiler/region_report.py", "check_complete", 'region "{}" is compiler="check" and has '),
    ("python/flydsl/compiler/region_report.py", "check_complete", 'region "{}" was declared {}, the region '),
    ("python/flydsl/compiler/region_report.py", "check_complete", 'the region report of {} has a compiler="'),
    ("python/flydsl/compiler/region_report.py", "check_complete", "the region report of {} says kernel mode"),
    ("python/flydsl/compiler/region_report.py", "check_locks", "If the change is intended, rewrite the l"),
    ("python/flydsl/compiler/region_report.py", "check_locks", "[{}] has no entry in {}; write it with F"),
    ("python/flydsl/compiler/region_report.py", "check_locks", "[{}] no longer matches {}:\n{}\n{}"),
    ("python/flydsl/compiler/region_report.py", "check_locks", "[{}] rewritten in {}: {} differences fro"),
    ("python/flydsl/compiler/region_report.py", "check_locks", "[{}] the registers of the kernel now all"),
    ("python/flydsl/compiler/region_report.py", "check_locks", "[{}] what the compiler added changed ({}"),
    ("python/flydsl/compiler/region_report.py", "check_locks", 'region "{}" (id {}) is locked, but the r'),
    ("python/flydsl/compiler/region_report.py", "check_locks", 'region "{}" is locked, but no kernel fil'),
    ("python/flydsl/compiler/region_report.py", "check_locks", "region lock check failed\n{}"),
    ("python/flydsl/compiler/region_report.py", "check_locks", "region lock: what the compiler added cha"),
    ("python/flydsl/compiler/region_report.py", "check_locks", "region lock: {}"),
    ("python/flydsl/compiler/region_report.py", "check_locks", "{} was a region lock of format {}; rewri"),
    ("python/flydsl/compiler/region_report.py", "check_padding", "{}"),
    ("python/flydsl/compiler/region_report.py", "check_padding", "{}"),
    ("python/flydsl/compiler/region_report.py", "check_placement_copies", "  check: '{}' at pos {} is a copy the re"),
    ("python/flydsl/compiler/region_report.py", "check_placement_copies", "region check failed: {}\n{}"),
    ("python/flydsl/compiler/region_report.py", "check_placement_copies", "{} ({}, {}):"),
    ("python/flydsl/compiler/region_report.py", "check_report", "{}"),
    ("python/flydsl/compiler/region_report.py", "check_written", "region check failed: {}\n{}"),
    ("python/flydsl/compiler/region_report.py", "diff_listing", "moved: '{}' from position {} to position"),
    ("python/flydsl/compiler/region_report.py", "diff_listing", "position {}: '{}' is where it was, betwe"),
    ("python/flydsl/compiler/region_report.py", "diff_listing", "position {}{}: operands changed: locked "),
    ("python/flydsl/compiler/region_report.py", "diff_listing", "removed: position {} '{}' is locked but "),
    ("python/flydsl/compiler/region_report.py", "diff_listing", "swapped: positions {} and {}: '{}' and '"),
    ("python/flydsl/compiler/region_report.py", "diff_section", "part {}: \nis locked ({} lines) but the r"),
    ("python/flydsl/compiler/region_report.py", "diff_section", "part {}: \nis new: the lock has no such p"),
    ("python/flydsl/compiler/region_report.py", "diff_section", "the lock was written for {}, the region "),
    ("python/flydsl/compiler/region_report.py", "enforce", "{}"),
    ("python/flydsl/compiler/region_report.py", "enforce", "{}"),
    ("python/flydsl/compiler/region_report.py", "load_report", "cannot read the region report {}: {}"),
    ("python/flydsl/compiler/region_report.py", "load_report", "malformed region report {}: 'findings' o"),
    ("python/flydsl/compiler/region_report.py", "load_report", "malformed region report {}: a region ent"),
    ("python/flydsl/compiler/region_report.py", "load_report", "malformed region report {}: a region ent"),
    ("python/flydsl/compiler/region_report.py", "load_report", "malformed region report {}: expected one"),
    ("python/flydsl/compiler/region_report.py", "raw_refusal", "LLVM refused a region written on registe"),
    ("python/flydsl/compiler/region_report.py", "read_lock", "{} is a region lock of format {}: it was"),
    ("python/flydsl/compiler/region_report.py", "read_lock", "{} is a region lock of format {}; rewrit"),
    ("python/flydsl/compiler/region_report.py", "warnings_last", "{}"),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "__call__",
        "{}[{}:{}] holds {} bits, but the value h",
    ),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "__getitem__",
        "a register range takes a start and a sto",
    ),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "__init__",
        "RegisterAllocator requires byte-addressa",
    ),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "__init__",
        "register_class must be a RegisterClass d",
    ),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "__init__",
        "start_idx must be a nonnegative signed r",
    ),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "__post_init__",
        "register class target and name must be n",
    ),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "_enclosing_kernel",
        "reg.cap is declared inside a @flyc.kerne",
    ),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "_pin_words",
        'an anchor in a compiler="check" region t',
    ),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "_tag_group",
        "a kernel has at most {} register groups",
    ),
    ("python/flydsl/experimental/register_allocation/register.py", "_tag_group", "reg.{} takes at least two members"),
    ("python/flydsl/experimental/register_allocation/register.py", "_tag_group", "reg.{} takes at most {} members"),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "_tag_group",
        "reg.{} takes register memory or SSA valu",
    ),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "_tag_group",
        "reg.{} takes values of whole 32-bit regi",
    ),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "_tag_group",
        "the name of a {} group is a nonempty str",
    ),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "allocate",
        "Storable size must be a nonnegative inte",
    ),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "allocate",
        "alignment must be a positive power of tw",
    ),
    ("python/flydsl/experimental/register_allocation/register.py", "allocate", "allocation size must be positive"),
    ("python/flydsl/experimental/register_allocation/register.py", "allocate", "allocation size must not be bool"),
    ("python/flydsl/experimental/register_allocation/register.py", "anchor", "anchor of an empty list"),
    ("python/flydsl/experimental/register_allocation/register.py", "anchor", "anchor takes rocdl.VGPR32, got {}"),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "base_ptr",
        "RegisterAllocator creates an independent",
    ),
    ("python/flydsl/experimental/register_allocation/register.py", "cap", "a cap bounds vgprs, agprs or both"),
    ("python/flydsl/experimental/register_allocation/register.py", "cap", "region {} already has a cap"),
    ("python/flydsl/experimental/register_allocation/register.py", "cap", "the region of a cap is a nonempty region"),
    ("python/flydsl/experimental/register_allocation/register.py", "cap", "{} is a positive number of registers"),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "describe_tag",
        "tag {} is not in this register plan",
    ),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "register_place",
        "register_class must be a RegisterClass d",
    ),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "register_place",
        "register_place requires a register-memor",
    ),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "register_place",
        "start_idx must be a nonnegative int32 re",
    ),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "register_plan",
        "register groups and caps are declared in",
    ),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "register_value",
        "register_value requires an SSA value or ",
    ),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "register_value",
        "start_idx must be a nonnegative int32 re",
    ),
    ("python/flydsl/experimental/register_allocation/register.py", "ring", "the name of a ring is a nonempty string"),
    ("python/flydsl/expr/region.py", "__enter__", 'region "{}" is "auto" inside the "manual'),
    ("python/flydsl/expr/region.py", "__enter__", 'region "{}" is inside the compiler="chec'),
    ("python/flydsl/expr/region.py", "__enter__", 'region "{}" is inside the compiler="{}" '),
    ("python/flydsl/expr/region.py", "__enter__", 'region "{}": compiler="{}" inside the "{'),
    ("python/flydsl/expr/region.py", "__enter__", '{}\n: region "{}" is compiled as "auto" f'),
    ("python/flydsl/expr/region.py", "__enter__", '{}: region "{}" is compiler="{}", and no'),
    ("python/flydsl/expr/region.py", "__exit__", 'region "{}" ends in another block than i'),
    ("python/flydsl/expr/region.py", "__exit__", 'region "{}" is compiler="check" and hold'),
    ("python/flydsl/expr/region.py", "__exit__", 'region "{}" is compiler="check" and must'),
    ("python/flydsl/expr/region.py", "__exit__", 'region "{}" is compiler="check": the val'),
    ("python/flydsl/expr/region.py", "__exit__", 'region "{}" is compiler="check": the val'),
    ("python/flydsl/expr/region.py", "__init__", 'fx.place("{}") is a statement at the top'),
    ("python/flydsl/expr/region.py", "__init__", 'fx.place("{}") is a statement at the top'),
    ("python/flydsl/expr/region.py", "__init__", 'fx.place("{}"): the kernel has a place "'),
    ("python/flydsl/expr/region.py", "__init__", "fx.place: a place is named as a label, a"),
    ("python/flydsl/expr/region.py", "__init__", 'fx.region(mode="exact"){}: {} is gone {}'),
    ("python/flydsl/expr/region.py", "__init__", "fx.region(padding=...){}: {} is gone {} "),
    ("python/flydsl/expr/region.py", "__init__", 'region "{}": compiler= goes with a writt'),
    ("python/flydsl/expr/region.py", "__init__", 'region "{}": compiler=None is not a leve'),
    ("python/flydsl/expr/region.py", "__init__", 'region "{}": hazards= goes with a writte'),
    ("python/flydsl/expr/region.py", "__init__", 'region "{}": hazards={} on a compiler="{'),
    ("python/flydsl/expr/region.py", "__init__", 'region "{}": hoist=True is written only '),
    ("python/flydsl/expr/region.py", "__init__", 'region "{}": lock={} on a compiler="{}" '),
    ("python/flydsl/expr/region.py", "__init__", 'region "{}": lock={} on a region written'),
    ("python/flydsl/expr/region.py", "__init__", 'region "{}": mode=None is not a mode: le'),
    ("python/flydsl/expr/region.py", "__init__", 'region "{}": preserves= goes with compil'),
    ("python/flydsl/expr/region.py", "__init__", "region compiler must be one of {}, got {"),
    ("python/flydsl/expr/region.py", "__init__", "region hazards must be one of {}, got {}"),
    ("python/flydsl/expr/region.py", "__init__", "region hoist must be True or False, got "),
    ("python/flydsl/expr/region.py", "__init__", 'region lock must be False, True or "lite'),
    ("python/flydsl/expr/region.py", "__init__", "region mode must be one of {}, got {}"),
    ("python/flydsl/expr/region.py", "__init__", "region name must match {}, got {}"),
    ("python/flydsl/expr/region.py", "_bound_value", '{} of region "{}": the value is an index'),
    ("python/flydsl/expr/region.py", "_bound_value", '{} of region "{}": the value is the Pyth'),
    ("python/flydsl/expr/region.py", "_bound_value", '{} of region "{}": the value is {}, a {}'),
    ("python/flydsl/expr/region.py", "_bound_value", '{} of region "{}": {} does not fit the {'),
    ("python/flydsl/expr/region.py", "_emit_none", "mir: operand {} of {} is {}, which is ne"),
    ("python/flydsl/expr/region.py", "_enclosing_kernel", "fx.region must be used inside a @flyc.ke"),
    ("python/flydsl/expr/region.py", "_instruction", 'mir: {}: this exit to "{}" is an exit of'),
    ("python/flydsl/expr/region.py", "_none", "{} is for a region written on registers:"),
    ("python/flydsl/expr/region.py", "_none", "{} is written inside the with block of r"),
    ("python/flydsl/expr/region.py", "_nothing_else", 'region "{}" is compiler="{}" and holds m'),
    ("python/flydsl/expr/region.py", "_order", "{} stands behind an instruction or a lab"),
    ("python/flydsl/expr/region.py", "_order", '{} stands behind r.read("{}", ...) of re'),
    ("python/flydsl/expr/region.py", "_parse_modes", 'the switch value "exact"{}{}: {} is gone'),
    ("python/flydsl/expr/region.py", "_parse_modes", '{}: a kernel\'s mode must be "auto" or "m'),
    ("python/flydsl/expr/region.py", "_parse_modes", '{}: expected a string such as "manual" o'),
    ("python/flydsl/expr/region.py", "_parse_modes", "{}: expected name=mode, got {}"),
    ("python/flydsl/expr/region.py", "_parse_modes", '{}: the mode of region {} must be "auto"'),
    ("python/flydsl/expr/region.py", "_parse_modes", "{}: {} is a compiler level, which is wri"),
    ("python/flydsl/expr/region.py", "_preserves", 'region "{}": preserves= takes the names '),
    ("python/flydsl/expr/region.py", "_preserves", 'region "{}": preserves={} is not a tuple'),
    ("python/flydsl/expr/region.py", "_read_type", '{} of {} "{}": the second argument is th'),
    ("python/flydsl/expr/region.py", "_value_register", '{}: the register is a name such as "v100'),
    ("python/flydsl/expr/region.py", "_value_register", "{}: {} is not a register a value passes "),
    ("python/flydsl/expr/region.py", "bind", 'r.bind("{}", ...): {} is bound twice in '),
    ("python/flydsl/expr/region.py", "check_switch_names", "{}: no region is named {}; the regions o"),
    ("python/flydsl/expr/region.py", "check_switch_names", "{}: no region is named {}; the regions o"),
    ("python/flydsl/expr/region.py", "complete_places", 'read("{}", ...) of place "{}": compiled '),
    ("python/flydsl/expr/region.py", "complete_places", 'read("{}", ...) of place "{}": no region'),
    ("python/flydsl/expr/region.py", "complete_places", 'region "{}" branches to the place "{}", '),
    ("python/flydsl/expr/region.py", "complete_places", 'this statement falls into place "{}"'),
    ("python/flydsl/expr/region.py", "complete_places", "this statement is never reached: region "),
    ("python/flydsl/expr/region.py", "exit", "exit: an exit names a place, a name that"),
    ("python/flydsl/expr/region.py", "exit", 'r.exit("{}"): region "{}" stands under a'),
    ("python/flydsl/expr/region.py", "label", "label: a label is a name that matches {}"),
    ("python/flydsl/expr/region.py", "label", 'label: {} is defined twice in region "{}'),
    ("python/flydsl/expr/region.py", "none_kernel", 'region "{}" is compiler="{}" in a kernel'),
    ("python/flydsl/expr/region.py", "read", 'r.read("{}", ...): region "{}" has an ex'),
    ("python/flydsl/expr/region.py", "read", 'r.read("{}", ...): {} is read twice in r'),
    ("python/flydsl/expr/region.py", "read", 'read("{}", ...) of place "{}" stands beh'),
    ("python/flydsl/expr/region.py", "read", 'read("{}", ...): {} is read twice at pla'),
    ("python/flydsl/expr/region.py", "resolve_modes", "the compile hint region_modes{}: {} is g"),
    ("python/flydsl/expr/rocdl/mir.py", "_ods", "ROCDL op not found: {} (needs the local "),
    ("python/flydsl/expr/rocdl/mir.py", "_on_registers", "mir: operand {} of {} does not fit 64 bi"),
    ("python/flydsl/expr/rocdl/mir.py", "_on_registers", "mir: operand {} of {} is a {}: in the co"),
    ("python/flydsl/expr/rocdl/mir.py", "_on_registers", "mir: {}= is written for {} in the compil"),
    ("python/flydsl/expr/rocdl/mir.py", "_operand", "mir: {} is the string {}: an operand is "),
    ("python/flydsl/expr/rocdl/mir.py", "_result_type", "mir: type must be a DSL type or an ir.Ty"),
    ("python/flydsl/expr/rocdl/mir.py", "mir", "mir: alias= is for an instruction that r"),
    ("python/flydsl/expr/rocdl/mir.py", "mir", "mir: alias= takes a pair (scopes, noalia"),
    ("python/flydsl/expr/rocdl/mir.py", "mir", "mir: an instruction has at most two resu"),
    ("python/flydsl/expr/rocdl/mir.py", "mir", "mir: an instruction without a result has"),
    ("python/flydsl/expr/rocdl/mir.py", "mir", "mir: keep=True needs side_effects=True"),
    ("python/flydsl/expr/rocdl/mir.py", "mir", "mir: opcode must be an instruction name "),
    ("python/flydsl/expr/rocdl/mir.py", "mir", "mir: out names {} register(s) for {} res"),
    ("python/flydsl/expr/rocdl/mir.py", "mir", "mir: out= takes a register placement, No"),
    ("python/flydsl/expr/rocdl/mir.py", "mir", "mir: {} is written keep=False inside a c"),
]


class Site:
    """One place a message is built: where, what builds it, and the constant text it is built from."""

    def __init__(self, file, line, func, what, text, forward=False):
        self.file = file
        self.line = line
        self.func = func
        self.what = what
        self.text = text
        self.forward = forward
        match = CURE.search(text)
        self.cured = match is not None
        # The key is taken in front of the cure, so that a site that gets its cure is still the entry's.
        self.key = (file, func, (text[: match.start()] if match else text)[:KEY_LENGTH])

    def where(self):
        return f"{self.file}:{self.line}"


def _call_name(node):
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _is_exception_call(node):
    name = _call_name(node)
    return name is not None and name.endswith(("Error", "Warning", "Exception"))


def _names(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


class _Parser(ast.NodeVisitor):
    def __init__(self, file, tree, scope):
        self.file = file
        self.scope = scope
        self.sites = []
        self.stack = []
        self.defs = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.defs.setdefault(node.name, node)
        self.visit(tree)

    # -- the constant text of an expression --------------------------------------------------------------

    def text(self, node, depth=0):
        """The constant text of a message expression, a ``{}`` for each part that is not constant."""
        if depth > 6:
            return "{}"
        if isinstance(node, ast.Constant):
            return node.value if isinstance(node.value, str) else "{}"
        if isinstance(node, ast.JoinedStr):
            return "".join(self._piece(part, depth) for part in node.values)
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Add):
                return self.text(node.left, depth + 1) + self.text(node.right, depth + 1)
            if isinstance(node.op, ast.Mod):
                return self.text(node.left, depth + 1)
        if isinstance(node, ast.IfExp):
            return self.text(node.body, depth + 1) + "\n" + self.text(node.orelse, depth + 1)
        if isinstance(node, ast.Tuple) and node.elts:
            # ``(message, places)`` or ``(flag, False, message)``: the message is the part that has text.
            parts = [self.text(elt, depth + 1) for elt in node.elts]
            return "".join(part for part in parts if part != "{}") or "{}"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            owner = node.func.value
            if node.func.attr == "format" and isinstance(owner, ast.Constant) and isinstance(owner.value, str):
                return owner.value
            if node.func.attr == "join" and isinstance(owner, ast.Constant) and node.args:
                items = node.args[0]
                if isinstance(items, (ast.List, ast.Tuple)):
                    return owner.value.join(
                        "{}" if isinstance(item, ast.Starred) else self.text(item, depth + 1) for item in items.elts
                    )
        if isinstance(node, ast.Name):
            values = self._assigned(node.id)
            if values:
                return "\n".join(self.text(value, depth + 1) for value in values)
        return "{}"

    def _piece(self, part, depth):
        """One part of an f-string: a constant, or a plain value that is a text written in the function."""
        if isinstance(part, ast.Constant):
            return part.value
        if isinstance(part, ast.FormattedValue) and part.conversion == -1 and part.format_spec is None:
            return self.text(part.value, depth + 1)
        return "{}"

    def _assigned(self, name):
        """The values a local variable is given in its function, when it is only ever given values by ``=``.

        More than one value is the branches of an ``if``: the text is the texts of all of them.
        """
        if not self.stack:
            return None
        values = []
        for node in ast.walk(self.stack[-1]):
            if isinstance(node, ast.Assign):
                if any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
                    values.append(node.value)
                elif any(name in _names(t) for t in node.targets):
                    values.append(None)
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign, ast.For, ast.NamedExpr)):
                if name in _names(node.target):
                    values.append(None)
        return values if None not in values else None

    def call_text(self, call):
        """The text of an error or warning call: its positional arguments, and the template of a helper."""
        pieces = [self.text(arg) for arg in call.args if not isinstance(arg, ast.Starred)]
        name = _call_name(call)
        if name in _TEMPLATED and name in self.defs:
            pieces.append(self._template(self.defs[name]))
        return "".join(pieces)

    def _template(self, definition):
        self.stack.append(definition)
        try:
            return " ".join(self.text(node) for node in ast.walk(definition) if isinstance(node, ast.JoinedStr))
        finally:
            self.stack.pop()

    # -- the sites ---------------------------------------------------------------------------------------

    @property
    def func(self):
        return self.stack[-1].name if self.stack else "<module>"

    def _add(self, node, what, text, forward=False):
        if self.scope is None or self.func in self.scope:
            self.sites.append(Site(self.file, node.lineno, self.func, what, text, forward))

    def visit_FunctionDef(self, node):
        self.stack.append(node)
        self.generic_visit(node)
        self.stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Raise(self, node):
        if isinstance(node.exc, ast.Call):
            self._call_site(node.exc, node)
        else:
            self.generic_visit(node)

    def visit_Call(self, node):
        name = _call_name(node)
        if name in _WARN_CALLS:
            first = node.args[0] if node.args else None
            if isinstance(first, ast.Call) and _is_exception_call(first):
                text = self.call_text(first)
            else:
                text = self.text(first) if first is not None else "{}"
            self._add(node, "warnings.warn" if name == "warn" else name, text)
        elif _is_exception_call(node):
            self._call_site(node, node)
        elif name == "append" and isinstance(node.func, ast.Attribute) and node.args:
            owner = node.func.value
            lists = _FINDINGS | APPENDS.get((self.file, self.func), set())
            if isinstance(owner, ast.Name) and owner.id in lists:
                self._add(node, f"{owner.id}.append", self.text(node.args[0]))
            else:
                self.generic_visit(node)
        else:
            self.generic_visit(node)

    def visit_AugAssign(self, node):
        target, value = node.target, node.value
        if isinstance(target, ast.Name) and target.id in _FINDINGS and isinstance(node.op, ast.Add):
            if isinstance(value, ast.ListComp):
                self._add(node, f"{target.id} +=", self.text(value.elt))
                return
            if isinstance(value, ast.List) and value.elts:
                self._add(node, f"{target.id} +=", self.text(value.elts[0]))
                return
        self.generic_visit(node)

    def _call_site(self, call, node):
        name = _call_name(call)
        if name in _FORWARDING:
            # A text written in the call, ``_source_error([(f"...", places)], ...)``, is a site of its own;
            # one passed in was checked where it was made.
            first = call.args[0] if call.args else None
            texts = [
                item.elts[0]
                for item in (first.elts if isinstance(first, ast.List) else [])
                if isinstance(item, ast.Tuple) and item.elts and isinstance(item.elts[0], (ast.Constant, ast.JoinedStr))
            ]
            for text in texts:
                self._add(node, name, self.text(text))
            if not texts:
                self._add(node, name, "", forward=True)
        elif isinstance(call.func, ast.Call):
            self._add(node, "_refused()", self.call_text(call))
        else:
            self._add(node, name or "call", self.call_text(call))


def collect_sites(root=ROOT):
    """Every message site of the listed modules, parsed from the sources under ``root``, in file order."""
    sites = []
    for file, scope in SCOPE.items():
        tree = ast.parse((Path(root) / file).read_text(), filename=file)
        sites.extend(sorted(_Parser(file, tree, scope).sites, key=lambda site: site.line))
    return sites


def missing_functions(root=ROOT):
    """``(file, name)`` of each function the scope names that its file does not define."""
    out = []
    for file, scope in SCOPE.items():
        if scope is None:
            continue
        tree = ast.parse((Path(root) / file).read_text(), filename=file)
        defined = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        out.extend((file, name) for name in sorted(scope - defined))
    return out


def judge(sites, allowlist):
    """``(uncured, cured_but_listed, stale)``: the three ways the sites and the allowlist can disagree."""
    listed = defaultdict(int)
    for entry in allowlist:
        listed[tuple(entry)] += 1
    open_sites, done_sites = defaultdict(list), defaultdict(list)
    for site in sites:
        if not site.forward:
            (done_sites if site.cured else open_sites)[site.key].append(site)
    uncured, cured_listed, stale = [], [], []
    for key in sorted(set(listed) | set(open_sites)):
        wanted, found = listed.get(key, 0), open_sites.get(key, [])
        if len(found) > wanted:
            uncured.extend(found)
        elif len(found) < wanted:
            if done_sites.get(key):
                cured_listed.extend(done_sites[key])
            else:
                stale.append(key)
    return uncured, cured_listed, stale


@pytest.fixture(scope="module")
def sites():
    return collect_sites()


def test_parser_finds_every_module(sites):
    # A parser that stopped seeing a module would let every rule below pass.
    found = {site.file for site in sites if not site.forward}
    assert found == set(SCOPE), f"no message site found in {sorted(set(SCOPE) - found)}"
    assert not missing_functions(), f"the scope names functions that are gone: {missing_functions()}"


def test_every_message_has_a_cure(sites):
    uncured, _, _ = judge(sites, ALLOWLIST)
    lines = [
        f"{site.where()}: {site.func}: {site.what} has no sentence that starts 'fix:' or 'accept:': "
        f"{site.text[:70]!r}. End the message with one, or list {site.key!r} in ALLOWLIST"
        for site in uncured
    ]
    assert not lines, "\n" + "\n".join(lines)


def test_allowlist_holds_no_cured_site(sites):
    _, cured_listed, _ = judge(sites, ALLOWLIST)
    lines = [
        f"{site.where()}: {site.func}: has its cure now, and its entry {site.key!r} is still in ALLOWLIST: "
        f"remove the entry"
        for site in cured_listed
    ]
    assert not lines, "\n" + "\n".join(lines)


def test_allowlist_has_no_stale_entry(sites):
    _, _, stale = judge(sites, ALLOWLIST)
    lines = [
        f"ALLOWLIST entry {key!r} matches no site: remove it, or follow the site's new name or text" for key in stale
    ]
    assert not lines, "\n" + "\n".join(lines)


def test_allowlist_is_sorted():
    keys = [(file, func) for file, func, _ in ALLOWLIST]
    assert keys == sorted(keys), "ALLOWLIST is kept sorted by file, then function"


def _kind_cures(root=ROOT):
    """The ``_KIND_CURES`` table of the report as ``{kind: text}``, or ``None`` when the module has none."""
    tree = ast.parse((Path(root) / REPORT).read_text(), filename=REPORT)
    parser = _Parser(REPORT, tree, None)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        if any(isinstance(t, ast.Name) and t.id == "_KIND_CURES" for t in targets) and isinstance(node.value, ast.Dict):
            return {
                (key.value if isinstance(key, ast.Constant) else None): parser.text(value)
                for key, value in zip(node.value.keys, node.value.values)
            }
    return None


def test_every_kind_has_a_cure():
    table = _kind_cures()
    assert table is not None, f"{REPORT} defines no module-level dict _KIND_CURES"
    missing = [kind for kind in KINDS if kind not in table]
    assert not missing, f"_KIND_CURES has no entry for the kinds {missing}"
    extra = sorted(str(kind) for kind in table if kind not in KINDS)
    assert not extra, f"_KIND_CURES has entries for no kind: {extra}"
    bad = [kind for kind in KINDS if not CURE_START.match(table[kind])]
    assert not bad, f"the cure of {bad} in _KIND_CURES does not start with 'fix:' or 'accept:'"


# ---------------------------------------------------------------------------------------------------------------
# The cures of single messages, each applied once: the message names it, and the kernel written that way compiles.


def _compiler():
    """``(flydsl, flyc, fx, reg, torch)``, or a skip where the build cannot compile a region."""
    torch = pytest.importorskip("torch")
    import flydsl
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl._mlir._mlir_libs import _mlirDialectsFly
    from flydsl.compiler.backends.rocm import REGION_MODES_LLVM_SWITCH
    from flydsl.experimental import register_allocation as reg

    try:
        previous = _mlirDialectsFly.set_llvm_option_bool(REGION_MODES_LLVM_SWITCH, False)
        _mlirDialectsFly.set_llvm_option_bool(REGION_MODES_LLVM_SWITCH, previous)
    except RuntimeError:
        pytest.skip("LLVM built without the fly-region-modes extension")
    return flydsl, flyc, fx, reg, torch


def _compile(kernel):
    """Compiles ``kernel(A, C)`` on one block of 64 threads, without a device."""
    _, flyc, fx, _, torch = _compiler()

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(256, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    return flyc.compile(launch, ptr, ptr, compile_only=True)


def _carry(fx, flyc, traced):
    """A loop whose carried dict gains a key: only a loop run while the kernel is traced can do that."""

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        view = {"a": C[tid]}
        if fx.const_expr(traced):
            for m in fx.range_constexpr(4):
                view = {"a": view["a"], "b": C[tid + m]}
        else:
            for m in range(4):
                view = {"a": view["a"], "b": C[tid + m]}
        C[tid] = view["a"]

    return kernel


@pytest.mark.l1b_target_dialect
@pytest.mark.rocm_lower
def test_a_traced_loop_that_changes_a_carried_value_names_range_constexpr():
    _, flyc, fx, _, _ = _compiler()
    cure = r"\. fix: to run the loop while the kernel is traced, write `for i in fx\.range_constexpr\(n\):`"
    with pytest.raises(TypeError, match=cure):
        _compile(_carry(fx, flyc, False))
    _compile(_carry(fx, flyc, True))


@pytest.mark.l1b_target_dialect
@pytest.mark.rocm_lower
def test_placing_a_raw_buffer_resource_names_the_pointer_to_place():
    _, flyc, fx, reg, _ = _compiler()

    def kernel(place_pointer):
        @flyc.kernel
        def k(A: fx.Pointer, C: fx.Pointer):
            tid = fx.thread_idx.x
            address = tid * 4
            if fx.const_expr(place_pointer):
                rsrc = fx.rocdl.get_buffer_rsrc(reg.rocdl.SGPR32[8:12](fx.rocdl.make_buffer_ptr(A)))
            else:
                rsrc = reg.rocdl.SGPR32[8:12](fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(A)))
            with fx.region("loads", mode="manual", compiler="check"):
                load = ("BUFFER_LOAD_DWORD_OFFEN", address, rsrc, 0, 0, 0, False)
                x = fx.rocdl.mir(*load, type=fx.Int32, side_effects=True, out=reg.rocdl.VGPR32[20])
                fx.rocdl.s_waitcnt(vmcnt=0)
            C[tid] = x

        return k

    with pytest.raises(ValueError, match=r"integer 8; .*\. fix: place the pointer before taking the resource: "):
        _compile(kernel(False))
    _compile(kernel(True))


@pytest.mark.l1b_target_dialect
@pytest.mark.rocm_lower
def test_a_pin_of_a_fused_load_names_the_anchor_that_keeps_it_apart():
    flydsl, flyc, fx, reg, _ = _compiler()

    def kernel(anchored):
        @flyc.kernel
        def k(A: fx.Pointer, C: fx.Pointer):
            tid = fx.thread_idx.x
            if fx.const_expr(anchored):
                a = reg.rocdl.VGPR32[88](reg.anchor(A[tid * 2], reg.rocdl.VGPR32))
            else:
                a = reg.rocdl.VGPR32[88](A[tid * 2])
            b = A[tid * 2 + 1]
            with fx.region("frag", mode="manual", compiler="check"):
                fx.rocdl.s_waitcnt(vmcnt=0)
                x = fx.rocdl.mir("V_ADD_U32_e64", a, b, type=fx.Int32, out=reg.rocdl.VGPR32[20])
            C[tid] = x

        return k

    with pytest.raises(flydsl.RegionError) as failed:
        _compile(kernel(False))
    (line,) = [line for line in str(failed.value).splitlines() if "unchecked" in line]
    assert re.search(r"wants v88: unchecked: .*; the value is word 0 of %\d+, a 64-bit value made by fusing", line)
    assert ", which got v88-v89. fix: place the access through an anchor" in line
    plan = list(_compile(kernel(True)).region_reports().values())[0]["plan"]
    assert {item["want"]: item["result"] for item in plan}["v88"] == "honoured"


def _two_loads(fx, flyc, reg, hazards, first_wait):
    """A check region whose third instruction reads the second load: it needs a wait nobody wrote. With
    ``first_wait`` the region begins with the wait the code in front of it needs."""

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        rsrc = fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(A))
        address = tid * 4
        y0 = C[tid + 8]
        with fx.region("loads", mode="manual", compiler="check", hazards=hazards):
            if fx.const_expr(first_wait):
                fx.rocdl.s_waitcnt(vmcnt=0)
            load = ("BUFFER_LOAD_DWORD_OFFEN", address, rsrc, 0)
            x = fx.rocdl.mir(*load, 0, 0, False, type=fx.Int32, side_effects=True, out=reg.rocdl.VGPR32[20])
            y = fx.rocdl.mir(*load, 64, 0, False, type=fx.Int32, side_effects=True, out=reg.rocdl.VGPR32[21])
            z = fx.rocdl.mir("V_ADD_U32_e64", y, y0, type=fx.Int32, out=reg.rocdl.VGPR32[22])
        C[tid] = x + z

    return kernel


def _region_warnings(kernel):
    flydsl = _compiler()[0]
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _compile(kernel)
    return [str(w.message) for w in caught if issubclass(w.category, flydsl.RegionWarning)]


@pytest.mark.l1b_target_dialect
@pytest.mark.rocm_lower
def test_a_wait_line_names_the_wait_call_and_the_switch():
    _, flyc, fx, reg, _ = _compiler()
    (text,) = _region_warnings(_two_loads(fx, flyc, reg, "warn", True))
    assert re.search(
        r"'s_waitcnt vmcnt\(0\)' for pos \d+ .*, not added; write fx\.rocdl\.wait\(vmcnt=0\) to own it$", text, re.M
    )
    assert '; or accept: write hazards="fix" on the region, and the compiler adds them.' in text
    # The switch the line names turns the finding off.
    assert _region_warnings(_two_loads(fx, flyc, reg, "fix", True)) == []


@pytest.mark.l1b_target_dialect
@pytest.mark.rocm_lower
def test_a_wait_in_front_of_the_region_names_the_call_to_write_first_in_it():
    _, flyc, fx, reg, _ = _compiler()

    def kernel(first_wait):
        @flyc.kernel
        def k(A: fx.Pointer, C: fx.Pointer):
            tid = fx.thread_idx.x
            a = A[tid]
            with fx.region("frag", mode="manual", compiler="check"):
                if fx.const_expr(first_wait):
                    fx.rocdl.s_waitcnt(vmcnt=0)
                x = fx.rocdl.mir("V_ADD_U32_e64", a, tid, type=fx.Int32, out=reg.rocdl.VGPR32[20])
            C[tid] = x

        return k

    (text,) = _region_warnings(kernel(False))
    assert (
        "in front of the region, for the code before the region; write fx.rocdl.wait(vmcnt=0) first in the region to own it"
        in text
    )
    assert _region_warnings(kernel(True)) == []


@pytest.mark.l1b_target_dialect
@pytest.mark.rocm_lower
def test_a_compiled_kernel_prints_its_region_report():
    from flydsl.compiler import region_report as rr

    _, flyc, fx, _, _ = _compiler()

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        a = A[tid]
        with fx.region("hot", mode="manual"):
            b = a + a
        C[tid] = b

    compiled = _compile(kernel)
    (report,) = compiled.region_reports().values()
    assert compiled.region_report_text() == rr.format_report(report)
    text = compiled.region_report_text(listing=True, plan=True)
    assert text == rr.format_report(report, listing=True, plan=True) and 'region "hot": listing' in text
