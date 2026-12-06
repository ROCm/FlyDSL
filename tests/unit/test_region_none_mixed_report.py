# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""The report and the refusals of ``compiler="none"`` regions inside a kernel with other code.

Most tests compile nothing: their reports, region tables and diagnostics are
written by hand, in the layout the code generator writes (``"raw_regions"``)
and with the texts it refuses such a region with. The tests at the end
compile a kernel, without a device, and need an LLVM with the two raw-region
ops.
"""

import json
import re
import warnings
from pathlib import Path

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler import jit_function
from flydsl.compiler import region_report as rr
from flydsl.compiler.diagnostics import DiagRecord, SourceFrame

by_hand = pytest.mark.l0_backend_agnostic


def _has_region_ops() -> bool:
    # Looked up here and not imported at the top: the tests written by hand run without the ROCDL bindings.
    try:
        from flydsl._mlir.dialects import rocdl
    except ImportError:
        return False
    return hasattr(rocdl, "fly_mir_raw_region")


def compiled(test):
    """Marks a test that compiles a kernel with a none region inside other code."""
    needs_region_ops = pytest.mark.skipif(not _has_region_ops(), reason="LLVM without the raw-region ops")
    return needs_region_ops(pytest.mark.rocm_lower(pytest.mark.l1b_target_dialect(test)))


#: Where a region is written that binds two values, has two instructions, a label and a third instruction, and
#: reads two values: what the front end keeps of it in the region table.
TABLE = {
    "files": ["kernel.py", "helper.py"],
    "items": [[0, 22], [0, 23], [0, 24], [1, 7]],
    "labels": [2],
    "region": [0, 19],
    "bound": [{"reg": "s80", "line": [0, 20]}, {"reg": "v100", "line": [0, 21]}],
    "read": [{"reg": "v101", "line": [0, 26]}, {"reg": "s[82:83]", "line": [1, 9]}],
    "preserves": ["mode"],
}
#: The same region of another file, without values.
PLAIN = {"files": ["other.py"], "items": [[0, 5], [0, 6]], "labels": [], "region": [0, 4]}
WAIT = {
    "pass": "si-insert-waitcnts",
    "kind": "wait",
    "pos": 1,
    "asm": "v_add_u32_e32 v101, s80, v100",
    "would_add": "s_waitcnt vmcnt(0)",
}
#: What the code generator adds at the two ends of a region that writes EXEC, in the order of the code.
EDGE = [
    {"pass": "amdgpu-fly-mir-raw", "kind": "save", "where": "front", "asm": "s_mov_b64 s[90:91], exec"},
    {"pass": "amdgpu-fly-mir-raw", "kind": "restore", "where": "behind", "asm": "s_mov_b64 exec, s[90:91]"},
]


def _values(*registers):
    return [{"reg": register, "value": number} for number, register in enumerate(registers)]


def _object(rid=4, **more):
    """One object of ``"raw_regions"`` as the code generator writes it for the region of ``TABLE``."""
    return {
        "id": rid,
        "instructions": 3,
        "bytes": 12,
        "bound": _values("s80", "v100"),
        "read": _values("v101", "s[82:83]"),
        "saved": ["exec"],
        "edge": [dict(record) for record in EDGE],
        "written": ["v101", "s[82:83]", "exec"],
        "highest_vgpr": 101,
        "highest_agpr": -1,
        "highest_sgpr": 91,
        "findings": [dict(WAIT)],
        "not_applied": ["si-pre-emit-peephole"],
        **more,
    }


def _bare(rid=6):
    """An object of a code generator that writes neither values nor what it saves and adds at the ends."""
    return {
        "id": rid,
        "instructions": 2,
        "bytes": 8,
        "written": ["s84"],
        "highest_vgpr": -1,
        "highest_agpr": -1,
        "highest_sgpr": 84,
        "findings": [],
        "not_applied": [],
    }


def _ordinary(rid=3, mode="manual"):
    """An entry of ``"regions"``: a region the compiler compiles."""
    return {"id": rid, "mode": mode, "block": "bb.2", "status": "ok", "instructions": 2}


def _report(*objects, regions=()):
    """The report of a kernel with other code: its none regions are a list under ``"raw_regions"``."""
    return {
        "kernel": "mix_0",
        "arch": "gfx942",
        "llvm": "e2ce52c885+fly",
        "kernel_mode": "auto",
        "vgpr_budget": 256,
        "status": "ok",
        "regions": list(regions),
        "raw_regions": list(objects),
    }


def _write(tmp_path, report, name="report.json"):
    path = tmp_path / name
    path.write_text(json.dumps(report))
    return path


def _none(name, table=None):
    return rr.RegionInfo(name, compiler="none", raw=table)


# --------------------------------------------------------------------------- #
# Reading and naming
# --------------------------------------------------------------------------- #


@by_hand
def test_the_regions_of_a_kernel_with_other_code_are_read_by_the_one_accessor(tmp_path):
    several = _report(_object(4), _bare(6))
    assert rr.raw_regions(several) == {4: several["raw_regions"][0], 6: several["raw_regions"][1]}
    # The object of a kernel that is one such region has the same shape, under its own key.
    whole = {**_report(), "raw": _object(1)}
    del whole["raw_regions"]
    assert rr.raw_regions(whole) == {1: whole["raw"]}
    for nothing in (None, [], "k", [None, "k", {"instructions": 3}], {"instructions": 3}):
        assert rr.raw_regions({"raw_regions": nothing}) == {}

    # What the reader adds is the same for both.
    for written, ids in ((several, (4, 6)), (whole, (1,))):
        read = rr.raw_regions(rr.load_report(_write(tmp_path, written)))
        assert tuple(read) == ids
        for raw in read.values():
            assert (raw["mode"], raw["compiler"]) == ("manual", "none")
            assert raw["finding_count"] == len(raw["findings"])
        assert read[ids[0]]["finding_counts"] == {"wait": 1}
    with pytest.raises(rr.RegionError, match="'findings' of a none region is not a list of objects"):
        rr.load_report(_write(tmp_path, _report(_object(4, findings=["wait"]))))


@by_hand
def test_each_region_gets_its_name_and_the_lines_of_its_findings_binds_and_reads(tmp_path):
    report = rr.load_report(_write(tmp_path, _report(_object(4), _bare(6))))
    rr.name_report(report, {4: _none("tail", TABLE), 6: _none("head", PLAIN)})
    tail, head = report["raw_regions"]
    assert (tail["id"], tail["name"], head["id"], head["name"]) == (4, "tail", 6, "head")
    assert tail["findings"] == [{**WAIT, "src": "kernel.py:23"}]
    # A value of the report is the bind or the read of the table with that number.
    assert tail["bound"] == [
        {"reg": "s80", "value": 0, "src": "kernel.py:20"},
        {"reg": "v100", "value": 1, "src": "kernel.py:21"},
    ]
    assert tail["read"] == [
        {"reg": "v101", "value": 0, "src": "kernel.py:26"},
        {"reg": "s[82:83]", "value": 1, "src": "helper.py:9"},
    ]
    # Nothing else is added, renamed or removed.
    added = {"name", "mode", "compiler", "finding_count", "finding_counts"}
    assert set(tail) == set(_object()) | added and set(head) == set(_bare()) | added
    assert tail["edge"] == EDGE and tail["saved"] == ["exec"] and tail["written"] == _object()["written"]


@by_hand
def test_a_key_that_is_missing_or_unknown_is_no_error(tmp_path):
    odd = _object(
        4,
        bound=[*_values("s80", "v100"), {"reg": "s85", "value": 7}, {"reg": "s86"}],
        shape="new",
        stretch=[{"pos": 2, "colour": "blue"}, {"colour": "red"}],
    )
    del odd["read"], odd["saved"], odd["edge"]
    report = rr.load_report(_write(tmp_path, _report(odd, _bare(6))))
    rr.name_report(report, {4: _none("tail", TABLE), 6: _none("head", PLAIN)})
    tail, head = report["raw_regions"]
    assert not {"read", "saved", "edge"} & set(tail) and not {"bound", "read", "saved", "edge"} & set(head)
    # A value the table does not have gets no line; a record with a pos does, whatever its key.
    assert [record.get("src") for record in tail["bound"]] == ["kernel.py:20", "kernel.py:21", None, None]
    assert tail["shape"] == "new"
    assert tail["stretch"] == [{"pos": 2, "colour": "blue", "src": "helper.py:7"}, {"colour": "red"}]
    assert "    s85 <- value 7" in rr.format_report(report, listing=True).splitlines()

    # The table of a region that binds and reads nothing has no values, and a region may have no table and no
    # name: its object stays as LLVM wrote it.
    unnamed = rr.load_report(_write(tmp_path, _report(_object(4), _object(8))))
    rr.name_report(unnamed, {4: _none("tail", PLAIN), 8: _none("eight")})
    tail, other = unnamed["raw_regions"]
    assert tail["name"] == "tail" and tail["bound"] == _values("s80", "v100") and tail["read"] == _object()["read"]
    assert other["name"] == "eight" and other["findings"] == [WAIT] and other["bound"] == tail["bound"]
    bare = rr.name_report(rr.load_report(_write(tmp_path, _report(_object(8)))))
    assert "name" not in bare["raw_regions"][0]
    assert rr.format_report(bare, listing=True).splitlines()[2:5] == [
        "region #8: none, 3 instructions, 12 bytes, emitted as written",
        "  registers a value is bound to: s80 v100",
        "    s80 <- value 0",
    ]


# --------------------------------------------------------------------------- #
# Completeness
# --------------------------------------------------------------------------- #


@by_hand
def test_every_declared_none_region_has_its_object_and_every_object_was_declared():
    report = _report(_object(4), _bare(6))
    declared = {4: _none("tail"), 6: _none("head")}
    rr.check_complete(report, declared, "auto")
    with pytest.raises(rr.RegionError) as missing:
        rr.check_complete(_report(_object(4)), declared, "auto")
    assert str(missing.value) == (
        'region "head" (id 6) was declared compiler="none", but the region report of mix_0 has no such region '
        "under 'raw_regions'. "
        "fix: compile with the LLVM build that goes with this FlyDSL (the region pass of another build writes a "
        "report for other code), and keep the report with FLYDSL_REGION_REPORT=<folder> to see what it holds"
    )
    # An object nobody declared was written for other code.
    with pytest.raises(rr.RegionError) as undeclared:
        rr.check_complete(report, {4: _none("tail")}, "auto")
    assert str(undeclared.value) == (
        "the region report of mix_0 has a compiler=\"none\" region (id 6) under 'raw_regions', but no such region "
        "was declared. "
        "fix: compile with the LLVM build that goes with this FlyDSL (the region pass of another build writes a "
        "report for other code), and keep the report with FLYDSL_REGION_REPORT=<folder> to see what it holds"
    )
    assert undeclared.value.report is report
    # The same for the object of a kernel that is one such region.
    with pytest.raises(rr.RegionError, match=r"region \(id 1\) under 'raw', but no such region was declared"):
        rr.check_complete({"kernel": "mix_0", "regions": [], "raw": _object(1)}, {}, None)


@by_hand
def test_a_kernel_with_both_kinds_of_region_is_checked_for_both():
    report = _report(_object(4), regions=[_ordinary(3)])
    declared = {3: rr.RegionInfo("mma"), 4: _none("tail")}
    rr.check_complete(report, declared, "auto")
    with pytest.raises(rr.RegionError, match="has no such region under 'raw_regions'"):
        rr.check_complete(_report(regions=[_ordinary(3)]), declared, "auto")
    with pytest.raises(rr.RegionError, match=r'region "mma" \(id 3\) was declared, but the region report'):
        rr.check_complete(_report(_object(4)), declared, "auto")
    with pytest.raises(rr.RegionError, match="region \"mma\" was declared 'check', the region report of mix_0 says"):
        rr.check_complete(report, {**declared, 3: rr.RegionInfo("mma", compiler="check")}, "auto")
    # A region is of one kind: an object for a region declared at another level is not that region.
    with pytest.raises(rr.RegionError, match=r'region "tail" \(id 4\) was declared, but the region report'):
        rr.check_complete(report, {**declared, 4: rr.RegionInfo("tail")}, "auto")


@by_hand
def test_the_findings_of_the_none_regions_of_a_compile_are_neither_a_warning_nor_an_error(tmp_path, monkeypatch):
    monkeypatch.delenv("FLYDSL_REGION_LOCK", raising=False)
    monkeypatch.delenv("FLYDSL_REGION_REPORT", raising=False)
    path = _write(tmp_path, _report(_object(4), _bare(6), regions=[_ordinary(3)]))
    regions = {3: rr.RegionInfo("mma"), 4: _none("tail", TABLE), 6: _none("head", PLAIN)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = rr.enforce(path, regions, kernel_mode="auto")
    assert [raw["name"] for raw in report["raw_regions"]] == ["tail", "head"]
    assert report["regions"][0]["name"] == "mma" and report["raw_regions"][0]["bound"][1]["src"] == "kernel.py:21"
    with pytest.raises(rr.RegionError, match="under 'raw_regions', but no such region was declared"):
        rr.enforce(path, {3: regions[3], 4: regions[4]}, kernel_mode="auto")


# --------------------------------------------------------------------------- #
# The printed report
# --------------------------------------------------------------------------- #

_TAIL = [
    'region "tail": none, 3 instructions, 12 bytes, emitted as written',
    "  registers a value is bound to: s80 v100",
    "  registers a value is read from: v101 s[82:83]",
    "  registers written: v101 s[82:83] exec",
    "  highest register: VGPR 101, AGPR -, SGPR 91",
    "  not applied: si-pre-emit-peephole",
    "  findings, what the compiler would have added and did not: 1 (wait 1)",
    "  saved in front of the region and restored behind it: exec",
    "  added by the compiler in front of the region: s_mov_b64 s[90:91], exec [save, amdgpu-fly-mir-raw]",
    "  added by the compiler behind the region: s_mov_b64 exec, s[90:91] [restore, amdgpu-fly-mir-raw]",
]
_HEAD = [
    'region "head": none, 2 instructions, 8 bytes, emitted as written',
    "  registers written: s84",
    "  highest register: VGPR -, AGPR -, SGPR 84",
    "  not applied: none",
    "  findings, what the compiler would have added and did not: 0",
]


def _named(tmp_path, *objects, regions=()):
    report = rr.load_report(_write(tmp_path, _report(*objects, regions=regions)))
    return rr.name_report(report, {3: rr.RegionInfo("mma"), 4: _none("tail", TABLE), 6: _none("head", PLAIN)})


@by_hand
def test_the_printed_report_has_a_block_for_each_none_region(tmp_path):
    # Behind the table of the regions the compiler compiles. What describes the kernel (launch registers,
    # descriptor, occupancy) is not in a region's object and not in its block.
    lines = rr.format_report(_named(tmp_path, _object(4), _bare(6), regions=[_ordinary(3)])).splitlines()
    assert lines[2].split() == "region level block status insts waits nops copies vgprs agprs relocated order".split()
    assert lines[3].split()[:5] == ["region", '"mma"', "manual", "bb.2", "ok"]
    assert lines[4:] == ["", *_TAIL, "", *_HEAD]
    # Without such a region: the blocks alone, as for a kernel that is one none region.
    assert rr.format_report(_named(tmp_path, _object(4), _bare(6))).splitlines()[1:] == ["", *_TAIL, "", *_HEAD]


@by_hand
def test_the_listing_shows_each_value_and_each_finding_of_a_region(tmp_path):
    listed = rr.format_report(_named(tmp_path, _object(4)), listing=True).splitlines()[2:]
    wait = "would add 's_waitcnt vmcnt(0)' [wait, si-insert-waitcnts]"
    assert listed == [
        *_TAIL[:2],
        "    s80 <- value 0 (kernel.py:20)",
        "    v100 <- value 1 (kernel.py:21)",
        _TAIL[2],
        "    v101 -> value 0 (kernel.py:26)",
        "    s[82:83] -> value 1 (helper.py:9)",
        *_TAIL[3:7],
        f"    pos 1: v_add_u32_e32 v101, s80, v100 (kernel.py:23): {wait}",
        *_TAIL[7:],
    ]


@by_hand
def test_each_instruction_the_compiler_added_at_an_end_of_a_region_is_a_line_in_the_order_of_the_code(tmp_path):
    # A region that writes EXEC and a field of the mode register: the field is saved first and restored last.
    mode = "hwreg(HW_REG_MODE, 0, 2)"
    edge = [
        {**EDGE[0], "asm": f"s_getreg_b32 s92, {mode}"},
        EDGE[0],
        EDGE[1],
        {**EDGE[1], "asm": f"s_setreg_b32 {mode}, s92"},
    ]
    both = _named(tmp_path, _object(4, saved=["exec", "mode"], edge=edge, written=["v101", "exec", "mode"]))
    assert both["raw_regions"][0]["edge"] == edge and both["raw_regions"][0]["written"] == ["v101", "exec", "mode"]
    printed = rr.format_report(both).splitlines()
    assert printed[5] == "  registers written: v101 exec mode"
    assert printed[-5:] == [
        "  saved in front of the region and restored behind it: exec mode",
        f"  added by the compiler in front of the region: s_getreg_b32 s92, {mode} [save, amdgpu-fly-mir-raw]",
        _TAIL[8],
        _TAIL[9],
        f"  added by the compiler behind the region: s_setreg_b32 {mode}, s92 [restore, amdgpu-fly-mir-raw]",
    ]


#: What else the code generator adds at an end of a region, by kind: the copy of a bound value into its register
#: and of a read value out of it, a wait and a nop the code around the region needs, and a wait a fixup needs.
_ADDED = [
    ("amdgpu-fly-mir-raw", "copy", "front", "s_mov_b32 s80, s2"),
    ("amdgpu-fly-mir-raw", "copy", "front", "v_mov_b32_e32 v100, v1"),
    ("si-insert-waitcnts", "wait", "front", "s_waitcnt vmcnt(0)"),
    ("gcn-hazard-recognizer", "nop", "front", "s_nop 0"),
    ("gcn-hazard-recognizer", "fixup", "front", "s_waitcnt_depctr depctr_va_vdst(0)"),
    ("amdgpu-fly-mir-raw", "copy", "behind", "v_mov_b32_e32 v1, s83"),
    ("gcn-hazard-recognizer", "nop", "behind", "s_nop 0"),
]


@by_hand
def test_an_instruction_of_any_kind_and_pass_at_an_end_of_a_region_is_read_and_printed(tmp_path):
    edge = [dict(zip(("pass", "kind", "where", "asm"), added)) for added in _ADDED]
    report = _named(tmp_path, _object(4, saved=[], edge=edge))
    assert report["raw_regions"][0]["edge"] == edge
    ends = {"front": "in front of", "behind": "behind"}
    assert rr.format_report(report).splitlines()[-len(_ADDED) :] == [
        f"  added by the compiler {ends[where]} the region: {asm} [{kind}, {name}]" for name, kind, where, asm in _ADDED
    ]
    # Neither the kinds nor the passes nor the ends are a closed list: what the reader has no word for is printed.
    later = [{"pass": "a-later-pass", "kind": "later", "where": "side", "asm": "s_nop 0"}, "s_nop 0"]
    assert rr.format_report(_named(tmp_path, _object(4, edge=later))).splitlines()[-2:] == [
        _TAIL[7],
        "  added by the compiler at the side of the region: s_nop 0 [later, a-later-pass]",
    ]


@by_hand
def test_a_line_of_the_block_is_printed_only_for_what_the_object_has(tmp_path):
    # Present and empty is as good as absent.
    empty = _object(4, bound=[], read=[], saved=[], edge=[])
    assert rr.format_report(_named(tmp_path, empty)).splitlines()[2:] == [_TAIL[0], *_TAIL[3:7]]
    # The object of a kernel that is one such region has the lines of the kernel, and these when it has the keys.
    whole = _report()
    del whole["raw_regions"]
    whole["raw"] = _object(4, launch_registers=["s82"], undefined_reads=[], occupancy=8)
    report = rr.name_report(rr.load_report(_write(tmp_path, whole)), {4: _none("tail", TABLE)})
    assert rr.format_report(report).splitlines()[2:] == [
        _TAIL[0],
        "  launch registers: s82",
        "  undefined reads: none",
        *_TAIL[1:5],
        "  occupancy: 8 waves per SIMD",
        *_TAIL[5:],
    ]


# --------------------------------------------------------------------------- #
# What LLVM refuses: its text, the name of the region, the line of what it names
# --------------------------------------------------------------------------- #

#: The region table of a compile, as the backend hands it over: a kernel with a region the compiler compiles and
#: two none regions, and a kernel with one none region.
KERNELS = {
    "mix_0": {
        "regions": [
            {"id": 3, "name": "mma"},
            {"id": 4, "name": "tail", "raw": TABLE},
            {"id": 6, "name": "head", "raw": PLAIN},
        ]
    },
    "one_0": {"regions": [{"id": 2, "name": "only", "raw": TABLE}]},
}
_MIX = "in function mix_0 void (ptr addrspace(1), i32): fly.mir.raw: "
_ONE = "in function one_0 void (i32): fly.mir.raw: "
_WITH, _BIND_0, _BIND_1 = ("kernel.py", 19), ("kernel.py", 20), ("kernel.py", 21)
_READ_0, _READ_1 = ("kernel.py", 26), ("helper.py", 9)
_NOT_BEHIND = (
    "does not stand behind the raw region: it follows the call of the raw region in its block, with only other "
    "reads of the raw region between the two"
)

#: Each text of the code generator about region 4 of the kernel, behind "raw region 4: ", and what it names.
_REFUSED = {
    # An instruction: an item counts the label in front of the third instruction, a pos does not.
    "item 0: unknown machine instruction 'S_NO_SUCH'": ("kernel.py", 22),
    "item 3: unknown machine instruction 'S_NO_SUCH'": ("helper.py", 7),
    "reads s81 before the raw region writes it (first at pos 1 ('S_ADD_U32')), and no value is bound to it": (
        "kernel.py",
        23,
    ),
    "reads v[102:103] before the raw region writes them (first at pos 2 ('V_ADD_U32_e32')), and no value is bound "
    "to them": ("helper.py", 7),
    "pos 1 ('S_SET_GPR_IDX_ON'): the indexed-register mode is not supported in a raw region inside other code "
    "yet": ("kernel.py", 23),
    "reads scc before the raw region writes it (first at pos 0 ('S_CSELECT_B32')): a flag cannot be passed into a "
    "raw region": ("kernel.py", 22),
    "reads vcc before the raw region writes it (first at pos 1 ('V_CNDMASK_B32_e32')): a flag cannot be passed "
    "into a raw region": ("kernel.py", 23),
    "reads m0 before the raw region writes it (first at pos 2 ('S_ADD_U32')): a flag cannot be passed into a raw "
    "region": ("helper.py", 7),
    "pos 1 ('S_ENDPGM'): a raw region inside other code cannot end the program or branch through a "
    "register": ("kernel.py", 23),
    "pos 2 ('S_SETPC_B64'): a raw region inside other code cannot end the program or branch through a "
    "register": ("helper.py", 7),
    # A bound value: the bind that passes it.
    "value 0 goes into a vector, scalar or accumulation register, got 'scc'": _BIND_0,
    "the register of value 1 is a name (a metadata string)": _BIND_1,
    "value 1 is bound to s80, and value 0 is bound to s80: a register is bound once": _BIND_1,
    "value 0: the type i64 has 64 bits and the register s80 has 32": _BIND_0,
    "value 1: the type i1 has 1 bit and the register v100 has 32": _BIND_1,
    "value 0: a value of type { i32, i32 } is not passed in registers as it is": _BIND_0,
    "value 1: a value of type { i32, i32 } is not passed in the register v100 as it is": _BIND_1,
    "value 0 is a value per lane and cannot be passed in the scalar register s80": _BIND_0,
    "value 1 is not in a register": _BIND_1,
    "value 0 is bound to s32, which this function reserves as its stack pointer: no value can be bound to it in a "
    "raw region inside other code": _BIND_0,
    'value 1 is bound to v60, which is above the function\'s limit of 48 VGPRs ("amdgpu-num-vgpr"): no value can be '
    "bound to it in a raw region inside other code": _BIND_1,
    # A read: the read of that register.
    f"the read of v101 {_NOT_BEHIND}": _READ_0,
    "the read of s[82:83]: the type i32 has 32 bits and the register s[82:83] has 64": _READ_1,
    "the read of v101: a value of type { i32, i32 } is not passed in the register v101 as it is": _READ_0,
    "v101 is read twice: a register is read once per raw region": _READ_0,
    "the value read from s[82:83] is neither written by the raw region on every path nor bound": _READ_1,
    "the copy of the value read from v101 is not behind the instruction of the raw region": _READ_0,
    # Neither: the region. A count of values is no value, and a register the table does not have is no read.
    "the call passes 2 values and names 1 register": _WITH,
    "the call passes 1 value and names 3 registers": _WITH,
    "the instruction has 1 values and the raw region binds 2": _WITH,
    "a value is read from a vector, scalar or accumulation register, got 'scc'": _WITH,
    "value 2: the type i64 has 64 bits and the register s85 has 32": _WITH,
    "the read of s85: the type i64 has 64 bits and the register s85 has 32": _WITH,
    "the function has 2 calls of it: a raw region is emitted once, where it is written, and has a number of its "
    "own": _WITH,
    'a raw region inside a function whose mode is "manual" is not supported yet': _WITH,
    # What the region preserves is written on the with statement.
    'the raw region preserves "exec" or "mode", got \'lanes\'': _WITH,
    '"mode" is named twice in what the raw region preserves': _WITH,
}


def _refusals(*texts):
    """Diagnostics of LLVM, each at the place of the op the region is."""
    return [DiagRecord(text, [SourceFrame("op.py", 1)]) for text in texts]


def _places(error):
    return [(record.chain[0].filename, record.chain[0].line) for record in error.diagnostics]


def _relayed(text):
    """LLVM's text as the error relays it: a region of compiler="none" is a none region."""
    return re.sub(r"\braw (regions?)\b", r"none \1", text)


@by_hand
@pytest.mark.parametrize("text", list(_REFUSED))
def test_a_refusal_about_a_region_names_it_and_cites_the_line_of_what_the_text_names(text):
    message = f"{_MIX}raw region 4: {text}"
    error = rr.raw_refusal(_refusals(message), KERNELS)
    (record,) = error.diagnostics
    assert type(error) is rr.RegionError and record.message == _relayed(message)
    assert record.chain == [SourceFrame(*_REFUSED[text])]
    assert record.notes == ['none region 4 is the region "tail"']
    assert str(error).splitlines()[:2] == [_relayed(message), '  note: none region 4 is the region "tail"']


@by_hand
def test_the_number_of_the_region_selects_its_table():
    texts = {
        f"{_MIX}raw region 6: item 1: unknown machine instruction 'S_NO_SUCH'": ("other.py", 6),
        # A region without values: a text about a value or a read of it has the line of the region.
        f"{_MIX}raw region 6: value 0 is not in a register": ("other.py", 4),
        f"{_MIX}raw region 6: the read of v101 {_NOT_BEHIND}": ("other.py", 4),
        f"{_ONE}raw region 2: value 1 is not in a register": _BIND_1,
        # The texts that have the number of the region inside.
        f"{_MIX}a value is read from s[82:83] of raw region 4, and the function has no raw region 4": _READ_1,
        f"{_ONE}a value is read from v101 of raw region 2, and the function has no raw region 2": _READ_0,
    }
    error = rr.raw_refusal(_refusals(*texts), KERNELS)
    assert _places(error) == list(texts.values())
    assert [record.notes for record in error.diagnostics] == [
        ['none region 6 is the region "head"'],
        ['none region 6 is the region "head"'],
        ['none region 6 is the region "head"'],
        ['none region 2 is the region "only"'],
        ['none region 4 is the region "tail"'],
        ['none region 2 is the region "only"'],
    ]


@by_hand
def test_a_text_without_the_number_of_a_region_is_about_the_only_none_region_of_the_kernel():
    node = (
        "the argument of a read of a register of a raw region is a node of the number of the raw region and the "
        "name of the register"
    )
    first = (
        "the first argument is a node of the number of the raw region, the node of its labels and instructions "
        "and, if values are bound, the node of their registers"
    )
    error = rr.raw_refusal(_refusals(f"{_ONE}{node}", f"{_ONE}{first}", f"{_MIX}{node}", f"{_MIX}{first}"), KERNELS)
    # With two none regions nothing says which: the place the diagnostic came with stays.
    assert _places(error) == [_WITH, _WITH, ("op.py", 1), ("op.py", 1)]
    assert [record.notes for record in error.diagnostics] == [[], [], [], []]
    # A number the kernel does not have, also in a text about a read.
    unknown = rr.raw_refusal(
        _refusals(
            f"{_MIX}raw region 9: value 0 is not in a register",
            f"{_MIX}a value is read from v101 of raw region 9, and the function has no raw region 9",
        ),
        KERNELS,
    )
    assert _places(unknown) == [("op.py", 1)] * 2 and [record.notes for record in unknown.diagnostics] == [[], []]


@by_hand
def test_a_text_that_names_no_position_has_the_line_of_the_region_and_the_names_of_all_it_names():
    beside = (
        f"{_MIX}raw region 4: a raw region beside the region 3, which reports hazards instead of fixing them, is "
        'not supported yet: use hazards="fix" for the region 3'
    )
    inside = f"{_MIX}raw region 6: a raw region inside the region 3 is not supported yet"
    used = f"{_MIX}raw region 4: the region number 4 is already used by a region of the function"
    error = rr.raw_refusal(_refusals(beside, inside, used), KERNELS, lambda text: "the hint" if used == text else None)
    assert type(error) is rr.RegionError and _places(error) == [_WITH, ("other.py", 4), _WITH]
    # A note for each number, once, in front of a hint of the backend.
    assert [record.notes for record in error.diagnostics] == [
        ['none region 4 is the region "tail"', 'region 3 is the region "mma"'],
        ['none region 6 is the region "head"', 'region 3 is the region "mma"'],
        ['none region 4 is the region "tail"', "the hint"],
    ]
    # LLVM's text is the text of the error.
    assert all(_relayed(text) in str(error) for text in (beside, inside, used))
    # The same records again: no note twice.
    again = rr.raw_refusal(error.diagnostics, KERNELS, lambda text: "the hint" if used == text else None)
    assert [len(record.notes) for record in again.diagnostics] == [2, 2, 2]


@by_hand
def test_the_number_of_a_value_in_a_text_is_converted_in_one_place(monkeypatch):
    text = f"{_MIX}raw region 4: value 1 is a value per lane and cannot be passed in the scalar register s80"
    # The texts count the values as the report does, from 0.
    assert _places(rr.raw_refusal(_refusals(text), KERNELS)) == [_BIND_1]
    assert _places(rr.raw_refusal(_refusals(text.replace("value 1", "value 0")), KERNELS)) == [_BIND_0]
    assert _places(rr.raw_refusal(_refusals(text.replace("value 1", "value 2")), KERNELS)) == [_WITH]
    # A code generator whose texts count them from 1.
    monkeypatch.setattr(rr, "_RAW_VALUE_BASE", 1)
    assert _places(rr.raw_refusal(_refusals(text), KERNELS)) == [_BIND_0]
    assert _places(rr.raw_refusal(_refusals(text.replace("value 1", "value 2")), KERNELS)) == [_BIND_1]
    assert _places(rr.raw_refusal(_refusals(text.replace("value 1", "value 0")), KERNELS)) == [_WITH]


@by_hand
def test_the_table_of_a_region_reaches_the_reader_and_the_refusal_as_the_front_end_wrote_it():
    entry = {"lock": False, "file": "kernel.py", "mode": "manual", "compiler": "none", "hazards": "warn"}
    kernel = {"mode": "auto", "spec": "0", "regions": [{"id": 4, "name": "tail", **entry, "raw": TABLE}]}
    assert jit_function._region_infos(kernel)[4].raw is TABLE
    config = jit_function.PipelineConfig([], None, None, None, False, region_kernels={"mix_0": kernel})
    text = f"{_MIX}raw region 4: the read of s[82:83] {_NOT_BEHIND}"
    error = jit_function._llvm_failure(config, _refusals(text))
    assert type(error) is rr.RegionError and _places(error) == [_READ_1]
    assert error.diagnostics[0].notes == ['none region 4 is the region "tail"']


_PIN = "pin-not-met: v101 was asked for, v1 was given, at 'renamable $vgpr1 = V_SCHEDULE_VGPR_B32 killed $vgpr1'"
#: The texts of the code generator about other code that a none region is in the way of, the one place that
#: spells them. An instruction written on values that is refused reaches the compile as a diagnostic; a
#: register of the register plan that is not given is the reason of an item of the plan in the report.
_IN_THE_WAY = {
    "refused": [
        "in function mix_0 void (ptr addrspace(1), i32): fly.mir: 'S_ADDC_U32' is kept as written, but the value "
        "of SCC needs an instruction in front of it that is not written: raw region 4 writes SCC between the "
        "instruction that computes the value and the one that reads it",
    ],
    "not placed": [
        f"{_PIN}; raw region 4 writes v101, where a placed value is live across it",
        f"{_PIN}; v101 is in use at this point: it holds what raw region 4 wrote; place that value elsewhere first "
        "and use only the placed one",
    ],
}
_OTHER = ("raw region 9", "'S_AND_B32'")


@by_hand
@pytest.mark.parametrize("text", _IN_THE_WAY["refused"])
def test_a_refusal_about_other_code_that_names_a_none_region_gets_its_name_and_its_line(text):
    config = jit_function.PipelineConfig([], None, None, None, False, region_kernels=KERNELS)
    error = jit_function._llvm_failure(config, [DiagRecord(text)])
    (record,) = error.diagnostics
    # The error is the one of that text without the region: only the note and the line are new.
    plain = jit_function._llvm_failure(config, [DiagRecord("other")])
    assert type(error) is type(plain) is jit_function.DSLCompileError
    assert record.message == _relayed(text) and record.notes == ['none region 4 is the region "tail"']
    assert record.chain == [SourceFrame(*_WITH)]
    assert str(error).splitlines()[:2] == [_relayed(text), '  note: none region 4 is the region "tail"']
    # The place a diagnostic came with stays; a region the kernel does not have, and other code, get nothing.
    placed = jit_function._llvm_failure(config, _refusals(text)).diagnostics[0]
    assert placed.chain == [SourceFrame("op.py", 1)] and placed.notes == record.notes
    for other in _OTHER:
        untouched = jit_function._llvm_failure(config, [DiagRecord(text.replace("raw region 4", other))])
        assert untouched.diagnostics[0].chain == [] and untouched.diagnostics[0].notes == []


#: Texts of LLVM that end without a cure, each with the message it is relayed as.
_WITHOUT_A_CURE = [
    (
        "in function f void (): fly.mir: 'S_MOV_B32' takes no alias scopes: they are for an instruction that reads "
        "or writes LDS",
        "in function f void (): fly.mir: 'S_MOV_B32' takes no alias scopes: they are for an instruction that reads "
        "or writes LDS. fix: leave alias= out of this call",
    ),
    (
        "in function f void (): fly.mir: 'BUFFER_LOAD_DWORD_LDS_OFFEN' needs the alias scope of the LDS it writes, "
        "not only the scopes it does not alias",
        "in function f void (): fly.mir: 'BUFFER_LOAD_DWORD_LDS_OFFEN' needs the alias scope of the LDS it writes, "
        "not only the scopes it does not alias. fix: name the scope of the LDS it writes in the first list of "
        "alias=(scopes, noalias), or leave alias= out",
    ),
    (
        "in function f void (): fly.mir: 'S_MOV_B32' is kept as written, but no result of it is used and the "
        "instruction would be removed",
        "in function f void (): fly.mir: 'S_MOV_B32' is kept as written, but no result of it is used and the "
        "instruction would be removed. fix: use a result of it, or drop the call",
    ),
    (
        "in function f void (): fly.mir: 'V_CMP_LT_I32_e32' is kept as written but is not in the emitted code: "
        "nothing uses a result of it, so it was removed",
        "in function f void (): fly.mir: 'V_CMP_LT_I32_e32' is kept as written but is not in the emitted code: "
        "nothing uses a result of it, so it was removed. fix: use a result of it, or drop the call",
    ),
    (
        "in function f void (): fly.mir.raw: raw region 10: reads m0 as the raw regions in front of it left it, and "
        "'SI_CALL' in this function, outside the raw regions, writes m0 (an instruction selection made, a call, or "
        "inline assembly that names m0): write m0 in the raw region that reads it, or take that code out of the "
        "kernel",
        "in function f void (): fly.mir.raw: none region 10: reads m0 as the none regions in front of it left it, "
        "and 'SI_CALL' in this function, outside the none regions, writes m0 (an instruction selection made, a "
        "call, or inline assembly that names m0). fix: write m0 in the none region that reads it, or take the "
        "instruction in quotes out of the kernel",
    ),
]


@by_hand
@pytest.mark.parametrize(
    "text, relayed",
    _WITHOUT_A_CURE,
    ids=["alias scopes on no LDS", "no scope of the LDS", "would be removed", "was removed", "m0"],
)
def test_a_text_of_llvm_without_a_cure_is_relayed_with_one(text, relayed):
    config = jit_function.PipelineConfig([], None, None, None, False, region_kernels=KERNELS)
    error = jit_function._llvm_failure(config, [DiagRecord(text)])
    (record,) = error.diagnostics
    assert record.message == relayed and record.notes == []
    # A text relayed once is relayed as it is.
    rr.name_refusals(error.diagnostics, KERNELS)
    assert record.message == relayed and record.notes == []


@by_hand
@pytest.mark.parametrize("why", _IN_THE_WAY["not placed"], ids=["live across", "holds what it wrote"])
def test_a_plan_item_that_names_a_none_region_is_followed_by_the_name_of_the_region(tmp_path, why):
    item = {"kind": "pin", "tag": 7, "want": "v101", "got": "v1", "result": "violated", "why": why}
    written = {**_report(_object(4), _bare(6), regions=[_ordinary(3)]), "status": "violated", "plan": [item]}
    path = _write(tmp_path, written)
    cure = (
        ". fix: place the value that holds the register (this line names it) somewhere else and use only the "
        "placed one, or ask for another register."
    )
    problem = f"  plan: pin #7 wants v101, got v1: {_relayed(why)}{cure}"
    named = '    none region 4 is the region "tail"'

    def failed(report):
        with pytest.raises(rr.RegionError) as no:
            rr.check_report(report)
        assert type(no.value) is rr.RegionError and no.value.report is report and not no.value.diagnostics
        return str(no.value).splitlines()[1:]

    # LLVM's text as it is, and one more line under it.
    assert failed(rr.name_report(rr.load_report(path), {4: _none("tail"), 6: _none("head")})) == [
        "kernel:",
        problem,
        named,
    ]
    # The same for an item of a region, and in the error of a compile.
    inside = rr.load_report(path)
    inside["regions"][0].update(status="violated", plan=inside.pop("plan"))
    inside["status"] = "ok"
    assert failed(rr.name_report(inside, {3: rr.RegionInfo("mma"), 4: _none("tail"), 6: _none("head")})) == [
        'region "mma" (manual, bb.2):',
        problem,
        named,
    ]
    with pytest.raises(rr.RegionError) as no:
        rr.enforce(path, {3: rr.RegionInfo("mma"), 4: _none("tail"), 6: _none("head")}, kernel_mode="auto")
    assert str(no.value).splitlines()[1:4] == ["kernel:", problem, named]
    # A report that is not named, a region the kernel does not have, and other code: the text alone.
    assert failed(rr.load_report(path)) == ["kernel:", problem]
    for other in _OTHER:
        changed_why = why.replace("raw region 4", other)
        changed = {**written, "plan": [{**item, "why": changed_why}]}
        report = rr.name_report(rr.load_report(_write(tmp_path, changed)), {4: _none("tail"), 6: _none("head")})
        assert failed(report) == ["kernel:", f"  plan: pin #7 wants v101, got v1: {_relayed(changed_why)}{cure}"]


# --------------------------------------------------------------------------- #
# Compiled: a kernel with none regions inside other code
# --------------------------------------------------------------------------- #

NONE = {"mode": "manual", "compiler": "none"}


def _line(mark: str) -> int:
    """The number of the one line of this file that ends in the comment ``# line: <mark>``."""
    lines = Path(__file__).read_text().splitlines()
    (number,) = [n for n, text in enumerate(lines, 1) if f"  # line: {mark}" in text]
    return number


def _launcher(body):
    @flyc.kernel
    def kernel(a: fx.Int64, n: fx.Int32):
        body(a, n)

    @flyc.jit
    def launch(a: fx.Int64, n: fx.Int32, stream: fx.Stream = fx.Stream(None)):
        kernel(a, n).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return launch


def _environment(monkeypatch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    for name in ("FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT", "FLYDSL_REGION_MODE", "FLYDSL_DUMP_IR"):
        monkeypatch.delenv(name, raising=False)


def _compile(monkeypatch, body):
    """Compile, without launching, a kernel whose body is ``body(a, n)``; also the region table of the compile."""
    _environment(monkeypatch)
    tables = {}
    enforce = jit_function._enforce_region_reports

    def seen(report_dir, kernels, *rest):
        tables.update(kernels)
        return enforce(report_dir, kernels, *rest)

    monkeypatch.setattr(jit_function, "_enforce_region_reports", seen)
    return flyc.compile(_launcher(body), 0, 5, compile_only=True), tables


def _both_kinds(a, n):
    """A region the compiler compiles, then a value into a none region, out of it and into the next."""
    with fx.region("wait", mode="manual"):
        fx.rocdl.s_waitcnt(vmcnt=0)
    with fx.region("step", **NONE) as r:
        r.bind("s80", n)  # line: bind s80
        fx.rocdl.mir("S_ADD_U32", "s81", "s80", 1)
        more = r.read("s81", fx.Int32)  # line: read s81
    with fx.region("last", **NONE) as r:
        r.bind("s82", more)  # line: bind s82
        fx.rocdl.mir("S_ADD_U32", "s83", "s82", 2)


@compiled
def test_the_report_of_a_compiled_kernel_names_its_none_regions_and_cites_their_binds_and_reads(monkeypatch):
    result, tables = _compile(monkeypatch, _both_kinds)
    (report,) = result.region_reports().values()
    (kernel,) = tables.values()
    assert "raw" not in report and [region["name"] for region in report["regions"]] == ["wait"]
    step, last = report["raw_regions"]
    assert [(raw["id"], raw["name"], raw["mode"], raw["compiler"]) for raw in (step, last)] == [
        (2, "step", "manual", "none"),
        (3, "last", "manual", "none"),
    ]
    assert step["bound"] == [{"reg": "s80", "value": 0, "src": f"{__file__}:{_line('bind s80')}"}]
    assert step["read"] == [{"reg": "s81", "value": 0, "src": f"{__file__}:{_line('read s81')}"}]
    assert last["bound"] == [{"reg": "s82", "value": 0, "src": f"{__file__}:{_line('bind s82')}"}]
    assert last["read"] == [] and step["finding_count"] == len(step["findings"])
    printed = rr.format_report(report, listing=True).splitlines()
    assert f"    s81 -> value 0 ({__file__}:{_line('read s81')})" in printed
    last_line = (
        r'region "last" \(test_region_none_mixed_report\.py:\d+\): none, 1 instructions, 4 bytes, emitted as written'
    )
    assert any(re.fullmatch(last_line, line) for line in printed)

    # The compile checked that the report has the declared regions and no other; the same check on less.
    infos = jit_function._region_infos(kernel)
    rr.check_complete(report, infos, "auto")
    with pytest.raises(rr.RegionError, match=r"region \(id 3\) under 'raw_regions', but no such region was declared"):
        rr.check_complete(report, {rid: info for rid, info in infos.items() if rid != 3}, "auto")
    with pytest.raises(rr.RegionError, match=r'region "last" \(id 3\) was declared compiler="none"'):
        rr.check_complete({**report, "raw_regions": [step]}, infos, "auto")


@compiled
def test_the_report_of_a_compiled_kernel_has_the_wait_and_the_copy_the_compiler_added_in_front(monkeypatch):
    result, _ = _compile(monkeypatch, _both_kinds)
    (report,) = result.region_reports().values()
    step, last = report["raw_regions"]
    # The argument the first region binds is loaded from memory; the second binds what was read from the first.
    wait = {"pass": "si-insert-waitcnts", "kind": "wait", "where": "front", "asm": "s_waitcnt lgkmcnt(0)"}
    copy = {"pass": "amdgpu-fly-mir-raw", "kind": "copy", "where": "front", "asm": "s_mov_b32 s82, s81"}
    assert wait in step["edge"] and last["edge"] == [copy]
    printed = rr.format_report(report).splitlines()
    front = "  added by the compiler in front of the region: "
    assert f"{front}s_waitcnt lgkmcnt(0) [wait, si-insert-waitcnts]" in printed
    assert printed[-1] == f"{front}s_mov_b32 s82, s81 [copy, amdgpu-fly-mir-raw]"


@compiled
def test_a_cache_hit_has_the_same_report_of_the_none_regions(monkeypatch, tmp_path):
    _environment(monkeypatch)
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "1")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    real = jit_function.MlirCompiler.compile.__func__
    compiles = []

    def counting(cls, *args, **kwargs):
        compiles.append(1)
        return real(cls, *args, **kwargs)

    monkeypatch.setattr(jit_function.MlirCompiler, "compile", classmethod(counting))
    launch = _launcher(_both_kinds)
    first = flyc.compile(launch, 0, 5, compile_only=True)
    launch._mem_cache.clear()  # only the disk cache may answer
    second = flyc.compile(launch, 0, 5, compile_only=True)
    # A stored report that failed the check of what is declared would not be a hit: the kernel compiles again.
    assert len(compiles) == 1
    (report,) = second.region_reports().values()
    assert report == next(iter(first.region_reports().values()))
    assert [raw["name"] for raw in report["raw_regions"]] == ["step", "last"]
    assert report["raw_regions"][0]["bound"][0]["src"] == f"{__file__}:{_line('bind s80')}"


def _writes_exec(**written):
    """A none region between other code that writes EXEC and does not put it back."""

    def body(a, n):
        fx.rocdl.s_waitcnt(vmcnt=0)
        with fx.region("masks", **written, **NONE):
            fx.rocdl.mir("S_MOV_B64", "exec", -1)
        fx.rocdl.s_waitcnt(vmcnt=0)

    return body


@compiled
def test_the_report_of_a_compiled_region_that_writes_exec_says_what_the_compiler_saved_and_added(monkeypatch):
    result, _ = _compile(monkeypatch, _writes_exec())
    (report,) = result.region_reports().values()
    (masks,) = report["raw_regions"]
    assert (masks["name"], masks["saved"], masks["written"]) == ("masks", ["exec"], ["exec"])
    save, restore = masks["edge"]
    assert [(added["kind"], added["where"], added["pass"]) for added in (save, restore)] == [
        ("save", "front", "amdgpu-fly-mir-raw"),
        ("restore", "behind", "amdgpu-fly-mir-raw"),
    ]
    assert rr.format_report(report).splitlines()[-3:] == [
        "  saved in front of the region and restored behind it: exec",
        f"  added by the compiler in front of the region: {save['asm']} [save, amdgpu-fly-mir-raw]",
        f"  added by the compiler behind the region: {restore['asm']} [restore, amdgpu-fly-mir-raw]",
    ]

    # A region that promises to leave EXEC as it found it: nothing is saved, nothing added, and no line says so.
    result, _ = _compile(monkeypatch, _writes_exec(preserves=("exec",)))
    (report,) = result.region_reports().values()
    (masks,) = report["raw_regions"]
    assert (masks["name"], masks["saved"], masks["edge"], masks["written"]) == ("masks", [], [], ["exec"])
    assert rr.format_report(report).splitlines()[-1].startswith("  findings, what the compiler would have added")


def _first():
    """A none region nothing is wrong with: the region of the kernels below is the second of its kernel."""
    with fx.region("first", **NONE):
        fx.rocdl.mir("S_MOV_B32", "s84", 5)


def _binds_64_bits(a, n):
    _first()
    with fx.region("step", **NONE) as r:
        r.bind("s80", n)
        r.bind("s82", a)  # line: the second bind
        fx.rocdl.mir("S_ADD_U32", "s81", "s80", 1)


def _reads_unbound(a, n):
    _first()
    with fx.region("step", **NONE) as r:
        r.bind("s80", n)
        fx.rocdl.mir("S_ADD_U32", "s81", "s80", 1)
        fx.rocdl.mir("S_ADD_U32", "s83", "s86", 1)  # line: the second instruction


def _reads_unwritten(a, n):
    _first()
    with fx.region("step", **NONE) as r:
        r.bind("s80", n)
        fx.rocdl.mir("S_ADD_U32", "s81", "s80", 1)
        r.read("s81", fx.Int32)
        r.read("s85", fx.Int32)  # line: the second read


@compiled
@pytest.mark.parametrize(
    "body, mark, text",
    [
        (_binds_64_bits, "the second bind", "value 1: the type i64 has 64 bits and the register s82 has 32"),
        (
            _reads_unbound,
            "the second instruction",
            "reads s86 before the none region writes it (first at pos 1 ('S_ADD_U32'))",
        ),
        (
            _reads_unwritten,
            "the second read",
            "the value read from s85 is neither written by the none region on every path nor bound",
        ),
    ],
    ids=["bind", "instruction", "read"],
)
def test_what_llvm_refuses_of_a_compiled_region_names_it_and_cites_the_bind_the_instruction_or_the_read(
    monkeypatch, body, mark, text
):
    with pytest.raises(rr.RegionError) as no:
        _compile(monkeypatch, body)
    (record,) = no.value.diagnostics
    assert f"fly.mir.raw: none region 2: {text}" in record.message
    assert [(frame.filename, frame.line) for frame in record.chain] == [(__file__, _line(mark))]
    assert record.notes == ['none region 2 is the region "step"']


def _placed_across(a, n):
    """A value placed in a register, a none region that writes that register, and a use of the value behind it."""
    from flydsl.experimental import register_allocation as reg

    kept = reg.register_value(n * 7, reg.rocdl.SGPR32, start_idx=85)
    with fx.region("step", **NONE):
        fx.rocdl.mir("S_MOV_B32", "s85", 5)
    with fx.region("last", **NONE) as r:
        r.bind("s80", kept)
        fx.rocdl.mir("S_ADD_U32", "s81", "s80", 1)


@compiled
def test_a_placed_value_a_compiled_none_region_is_in_the_way_of_is_reported_with_the_name_of_the_region(monkeypatch):
    with pytest.raises(rr.RegionError) as no:
        _compile(monkeypatch, _placed_across)
    assert type(no.value) is rr.RegionError and not no.value.diagnostics
    lines = str(no.value).splitlines()
    assert lines[0].startswith("region check failed: ") and lines[1] == "kernel:"
    assert lines[2].startswith("  plan: pin of ") and " wants s85, got s" in lines[2]
    assert lines[2].endswith(
        "; none region 1 writes s85, where a placed value is live across it. fix: place the value that holds the "
        "register (this line names it) somewhere else and use only the placed one, or ask for another register."
    )
    assert lines[3] == '    none region 1 is the region "step"'


def _beside_a_checked_region(**hazards):
    def body(a, n):
        with fx.region("checked", mode="manual", compiler="check", **hazards):
            fx.rocdl.s_waitcnt(vmcnt=0)
        with fx.region("step", **NONE):
            fx.rocdl.mir("S_MOV_B32", "s80", 5)

    return body


@compiled
@pytest.mark.parametrize("hazards", [{}, {"hazards": "error"}, {"hazards": "fix"}], ids=["default", "error", "fix"])
def test_a_compiled_none_region_beside_a_region_that_reports_hazards_has_both_regions_in_the_report(
    monkeypatch, hazards
):
    # The region "checked" reports what it needs instead of getting it, but for hazards="fix".
    result, _ = _compile(monkeypatch, _beside_a_checked_region(**hazards))
    (report,) = result.region_reports().values()
    assert [region["name"] for region in (*report["regions"], *report["raw_regions"])] == ["checked", "step"]
