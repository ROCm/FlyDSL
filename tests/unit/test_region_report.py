# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Region report reader, RegionError, region lock and tools/region_report.py.

The LLVM checker that writes the report is not part of these tests: every
report here is synthetic and follows the layout documented in
flydsl/compiler/region_report.py.
"""

import copy
import importlib.util
import json
import re
import warnings
from pathlib import Path

import pytest

import flydsl
from flydsl.compiler import region_report as rr
from flydsl.compiler.diagnostics import DiagRecord, DSLCompileError, SourceFrame

pytestmark = pytest.mark.l0_backend_agnostic

REPO_ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("region_report_tool", REPO_ROOT / "tools" / "region_report.py")
tool = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(tool)

# The accumulators v64-v79 are placed by the plan of the report; nothing else is.
LISTING = [
    "ds_read_b128 v[30:33], v2",
    "v_mfma_f32_16x16x16_f16 v[64:67], v[30:31], v[40:41], v[64:67]",
    "v_mfma_f32_16x16x16_f16 v[68:71], v[32:33], v[40:41], v[68:71]",
    "ds_read_b128 v[34:37], v2 offset:2048",
    "v_add_u32_e32 v20, s4, v12",
]
# The same code as a lock holds it: a register nobody planned is a value.
VALUES = [
    "ds_read_b128 v%[1:4], v%0",
    "v_mfma_f32_16x16x16_f16 v[64:67], v%[1:2], v%[5:6], v[64:67]",
    "v_mfma_f32_16x16x16_f16 v[68:71], v%[3:4], v%[5:6], v[68:71]",
    "ds_read_b128 v%[7:10], v%0 offset:2048",
    "v_add_u32_e32 v%12, s%0, v%11",
]
KEY = "gemm_kernel_0/mma@gfx942"


def _listing(lines, first=0):
    """Listing records; an instruction of these tests writes its first operand, unless it is a store or a barrier."""
    return [
        {
            "pos": first + i,
            "k": first + i,
            "asm": asm,
            "defs": [] if asm.startswith(("global_store", "s_barrier")) else [asm.split(None, 1)[1].split(",")[0]],
            "src": f"gemm.py:{91 + i}",
        }
        for i, asm in enumerate(lines)
    ]


def _report(listing=LISTING, padding=((0, "s_waitcnt lgkmcnt(0)"), (2, "s_nop 1"))):
    """A clean report: one manual region with a pin, in a kernel whose default mode is auto."""
    return {
        "kernel": "gemm_kernel_0",
        "arch": "gfx942",
        "llvm": "e2ce52c885+fly",
        "kernel_mode": "auto",
        "vgpr_budget": 256,
        "fenced_loops": ["bb.5"],
        "regions": [
            {
                "id": 3,
                "mode": "manual",
                "block": "bb.5",
                "status": "ok",
                "order": {"result": "ok", "anchors": 4, "removed": [], "moved_out": [], "reordered": []},
                "plan": [{"kind": "pin", "tag": 11, "want": "v64-v79", "got": "v64-v79", "result": "honoured"}],
                "instructions": len(listing) + len(padding),
                "tier1": 4,
                "tier2": 1,
                "waits": sum(1 for _pos, asm in padding if asm.startswith("s_waitcnt")),
                "nops": sum(1 for _pos, asm in padding if asm.startswith("s_nop")),
                "vgpr_footprint": 72,
                "agpr_footprint": 0,
                "listing": _listing(listing),
                "added_lines": [{"after_pos": pos, "asm": asm} for pos, asm in padding],
            }
        ],
    }


def _write(tmp_path, report, name="report.json"):
    path = tmp_path / name
    path.write_text(json.dumps(report))
    return path


@pytest.fixture
def kernel_file(tmp_path, monkeypatch):
    monkeypatch.delenv("FLYDSL_REGION_LOCK", raising=False)
    monkeypatch.delenv("FLYDSL_REGION_REPORT", raising=False)
    path = tmp_path / "my_kernel.py"
    path.write_text("# kernel\n")
    return path


def _regions(kernel_file, lock=True, **more):
    return {3: rr.RegionInfo("mma", lock=lock, kernel_file=str(kernel_file), **more)}


# --------------------------------------------------------------------------- #
# Report reader and RegionError
# --------------------------------------------------------------------------- #


def test_region_error_is_the_public_compile_error():
    assert flydsl.RegionError is rr.RegionError
    assert issubclass(rr.RegionError, DSLCompileError)


def test_llvms_word_for_a_region_is_mapped_where_the_report_is_read(tmp_path):
    """LLVM has one word per region; a report the front end read has ``mode`` and ``compiler``."""
    raw = _branch_report()
    words = {3: "manual", 4: "exact"}
    for entry in raw["regions"]:
        entry["mode"] = words[entry["id"]]
        entry.pop("compiler", None)
    raw["regions"].append(_entry(5, "0", "bb.4", ["s_nop_like v0"], mode="auto"))
    report = rr.load_report(_write(tmp_path, raw))
    levels = {(e["id"], e["mode"], e["compiler"]) for e in report["regions"]}
    assert levels == {(3, "manual", "assist"), (4, "manual", "check"), (5, "auto", "assist")}
    declared = {3: rr.RegionInfo("epi"), 4: rr.RegionInfo("sum", compiler="check"), 5: rr.RegionInfo("a", mode="auto")}
    rr.check_complete(rr.name_report(report, declared), declared, "auto")
    # Every consumer sees the mapped form: the table, a kept report, and a kept report that is read again.
    assert re.search(r'^region "sum" +check +bb\.3 ', rr.format_report(report), re.M)
    assert "exact" not in rr.format_report(report)
    kept = rr.save_report(report, tmp_path / "kept")
    assert '"exact"' not in kept.read_text() and rr.load_report(kept) == report

    # A word the mapping does not know is refused, not passed on.
    raw["regions"][0]["mode"] = "strict"
    with pytest.raises(rr.RegionError, match=r"malformed region report .*'strict'"):
        rr.load_report(_write(tmp_path, raw))
    # And only the reader knows LLVM's word: a part that still says "exact" is no check region to the checks.
    unmapped = _branch_report()
    unmapped["regions"][4].update(mode="exact")
    del unmapped["regions"][4]["compiler"]
    with pytest.raises(rr.RegionError, match=r'region "sum" was declared'):
        rr.check_complete(unmapped, {4: rr.RegionInfo("sum", compiler="check")}, "auto")


def test_clean_report_passes(tmp_path):
    report = rr.load_report(_write(tmp_path, _report()))
    rr.check_report(report)
    assert rr.enforce(_write(tmp_path, _report())) == rr.name_report(report)


def test_violation_names_the_region_and_every_failed_item():
    report = _report()
    region = report["regions"][0]
    region["status"] = "violation"
    region["plan"] += [
        {"kind": "pin", "tag": 12, "want": "v250-v265", "result": "violated", "why": "past the VGPR budget of 256"},
        {"kind": "separate", "tags": [21, 22], "got": ["v30-v31", "v30-v31"], "result": "violated"},
        {
            "kind": "cap",
            "vgprs": 128,
            "peak": 131,
            "result": "violated",
            "at": [{"pos": 17, "asm": "v_mov_b32 v130, v12"}],
        },
    ]
    rr.name_report(report, {3: rr.RegionInfo("mma")}, {11: "acc0", 12: "acc1", 21: "b0", 22: "b1"})
    with pytest.raises(rr.RegionError) as exc:
        rr.check_report(report)
    text = str(exc.value)
    assert 'region "mma" (manual, bb.5)' in text
    assert "kernel gemm_kernel_0" in text and "VGPR budget 256" in text
    assert "plan: pin acc1 wants v250-v265: past the VGPR budget of 256" in text
    assert "plan: separate [b0, b1], got v30-v31, v30-v31: violated" in text
    assert "plan: cap vgprs=128, got peak 131: violated" in text
    assert "at pos 17: v_mov_b32 v130, v12" in text
    assert "acc0" not in text, "an honoured pin is not part of the error"
    assert exc.value.report is report


@pytest.mark.parametrize(
    "kind, verb",
    [
        ("moved_out", "moved out of the region"),
        ("reordered", "reordered"),
        ("duplicated", "duplicated"),
        ("created", "created"),
    ],
)
def test_order_violation_names_the_instruction(kind, verb):
    report = _report()
    region = report["regions"][0]
    region["status"] = "violation"
    region["order"]["result"] = "violation"
    region["order"][kind] = [{"pos": 17, "k": 5, "asm": "v_mov_b32  v40, v12", "by": "allocation"}]
    with pytest.raises(rr.RegionError, match=rf"order: {verb}: pos 17 \(k 5\): v_mov_b32 v40, v12 \[by allocation\]"):
        rr.check_report(report)


def test_the_order_column_says_what_it_is_a_result_of():
    """An "order ok" row covers the instruction-level ops, not the arithmetic between them."""
    report = _report()
    assert report["regions"][0]["order"]["result"] == "ok"
    scope = "order: of the instruction-level ops only; arithmetic between them is not checked"
    assert scope in rr.format_report(report)
    del report["regions"][0]["order"]
    assert scope not in rr.format_report(report)


def test_hoisted_instructions_are_listed_and_are_not_violations():
    """A region written hoist=True: what left its loop is in ``order.hoisted``, asked for, never a violation."""
    report = _report()
    without = rr.format_report(report)
    assert "hoisted" not in without  # a report of a compile without the switch prints as before
    order = report["regions"][0]["order"]
    order["hoisted"] = []  # the switch was on, nothing left the loop
    text = rr.format_report(report)
    header = next(line for line in text.splitlines() if line.startswith("region"))
    assert header.split()[-3:] == ["relocated", "hoisted", "order"]
    hoisted = {"pos": -1, "k": 7, "asm": "s_mov_b32 s12, 0x4000", "by": "now in bb.3", "ir": "mul", "src": "k.py:9"}
    order["hoisted"] = [hoisted]
    rr.check_report(report)
    text = rr.format_report(report)
    row = next(line for line in text.splitlines() if line.startswith("region #3"))
    assert row.split()[-2:] == ["1", "ok"]
    assert "hoisted  s_mov_b32 s12, 0x4000 (k 7) (k.py:9) now in bb.3" in text
    # A failed region lists its violations and not what was hoisted, nor its copy in a manual kernel.
    order["created"] = [dict(hoisted, by="hoisted")]
    report["regions"][0]["status"] = "violation"
    order["result"] = "violated"
    order["reordered"] = [{"pos": 3, "asm": "ds_read_b128 v[0:3], v8"}]
    with pytest.raises(rr.RegionError) as failed:
        rr.check_report(report)
    assert "order: reordered: pos 3: ds_read_b128" in str(failed.value)
    assert "s_mov_b32" not in str(failed.value)
    # Positive control: the same copy made by anything else is a violation.
    order["created"] = [dict(hoisted, by="allocation")]
    with pytest.raises(rr.RegionError, match="order: created: .*s_mov_b32"):
        rr.check_report(report)


def test_an_address_emitted_away_from_where_it_was_written_is_named():
    """Of the arithmetic emitted outside the part it was written in, what forms an address says so, with the
    instruction and the block it was emitted in; the rest is listed as plain arithmetic."""
    report = _report()
    report["relocated"] = [
        "'v_lshrrev_b32_e32 v0, 3, v3' in bb.0 (lshr) was written in region 3 and is outside it",
        "'v_lshlrev_b32_e32 v68, 1, v0' in bb.0 (getelementptr) was written in region 3 and is outside it",
        # A block that holds a region is named by it.
        "'v_add_u32_e32 v9, 64, v68' in bb.6, the block of region 2 (getelementptr, k.py:12) was written in region 3 "
        "and is outside it",
        "an instruction (getelementptr, k.py:14) was written in region 3 and is outside it",
        "'s_mul_i32 s4, s2, 3' in bb.4, the block of part 1 of region 3 (getelementptr) was written outside region 3 "
        "and is inside it",
        "'s_add_i32 s5, s2, 1' in bb.4, the block of part 1 of region 3 (add) was written outside region 3 and is "
        "inside it",
    ]
    rr.name_report(report, {3: rr.RegionInfo("mma")})
    lines = rr.format_report(report).splitlines()
    # In the block of what is allowed; the region the compiler names by its id is named by its name.
    named = [text.replace("region 3", 'region "mma"') for text in report["relocated"]]
    at = lines.index('  region "mma": arithmetic written here and emitted outside it; 3 of the 4 form an address:')
    assert lines[at + 1 : at + 5] == [f"    {named[0]}", *(f"    address: {text}" for text in named[1:4])]
    at = lines.index("  arithmetic emitted in another place than it was written; 1 of the 2 form an address:")
    assert lines[at + 1 : at + 3] == [f"    address: {named[4]}", f"    {named[5]}"]
    assert lines[lines.index("allowed, no action:") - 1] == "" and "region 3" not in "\n".join(lines)
    row = next(line for line in lines if line.startswith('region "mma"  manual'))
    assert row.split()[-2:] == ["4", "ok"], "the moved column counts them all"
    # Without an address no line is marked.
    report["relocated"] = [report["relocated"][0]]
    rr.name_report(report, {3: rr.RegionInfo("mma")})
    text = rr.format_report(report)
    assert '  region "mma": arithmetic written here and emitted outside it:\n    ' in text
    assert "address" not in text


def test_a_written_machine_instruction_deleted_as_dead_code_is_a_removed_line_with_its_cure():
    # An unused result: the instruction and the load only it read are gone after instruction selection.
    report = _report()
    mir = {"pos": -1, "k": 32, "asm": "", "ir": "llvm.amdgcn.fly.mir.se.f32"}
    report["regions"][0]["order"]["removed"] = [mir, {"pos": -1, "k": 6, "asm": "", "ir": "shufflevector"}]
    rr.name_report(report, {3: rr.RegionInfo("body")})
    lines = rr.format_report(report).splitlines()
    assert (
        'region "body": removed: the fx.rocdl.mir at pos -1 (k 32) (llvm.amdgcn.fly.mir.se.f32) is in no emitted '
        "instruction: nothing that is kept read its result, so it was deleted as dead code, with what only it read. "
        "fix: use its result in code that is kept, such as a store"
    ) in lines
    assert '  region "body": 1 instructions folded or merged away: shufflevector 1' in lines
    assert report["regions"][0]["status"] == "ok", "the status is LLVM's; check_removed_mirs decides what it becomes"


def _removed_mir_report(level):
    report = _report()
    report["regions"][0]["compiler"] = level
    report["regions"][0]["order"]["removed"] = [{"pos": -1, "k": 32, "asm": "", "ir": "llvm.amdgcn.fly.mir.se.f32"}]
    return rr.name_report(report, {3: rr.RegionInfo("body", compiler=level)})


def test_a_removed_machine_instruction_warns_in_an_assist_region_and_fails_a_check_region():
    line = 'region "body": removed: the fx.rocdl.mir at pos -1 (k 32) (llvm.amdgcn.fly.mir.se.f32) is in no emitted'
    with pytest.warns(rr.RegionWarning, match="a fx.rocdl.mir written in a manual region is in no emitted") as got:
        rr.check_removed_mirs(_removed_mir_report("assist"))
    assert f"\n  {line}" in str(got[0].message) and str(got[0].message).endswith("such as a store")
    with pytest.raises(rr.RegionError, match="region check failed") as failed:
        rr.check_removed_mirs(_removed_mir_report("check"))
    assert f"\n  {line}" in str(failed.value)
    # An auto region is the compiler's, and what hoist=True merged out of a loop is allowed: no finding.
    auto = _removed_mir_report("assist")
    auto["regions"][0]["mode"] = "auto"
    hoisted = _removed_mir_report("check")
    hoisted["regions"][0]["order"]["removed"][0]["by"] = "hoisted"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rr.check_removed_mirs(auto)
        rr.check_removed_mirs(hoisted)


def test_a_pure_machine_instruction_llvm_never_got_is_recorded_in_its_region():
    def at(line):
        return f'loc("/src/k.py":{line}:0)'

    written = [(3, "V_ADD_U32_e64", at(12)), (3, "V_SUB_U32_e64", at(13)), (3, "V_SUB_U32_e64", at(14))]
    report = _report()
    rr._add_lost_mirs(report, written, [(0, "V_SUB_U32_e64", at(13))])
    gone = [item for item in report["regions"][0]["order"]["removed"]]
    assert gone == [
        {"pos": -1, "asm": "V_ADD_U32_e64", "ir": "rocdl.fly.mir", "src": "k.py:12"},
        {"pos": -1, "asm": "V_SUB_U32_e64", "ir": "rocdl.fly.mir", "src": "k.py:14"},
    ]
    rr.name_report(report, {3: rr.RegionInfo("body")})
    assert (
        'region "body": removed: the fx.rocdl.mir("V_ADD_U32_e64") at k.py:12 is in no emitted instruction: '
        "nothing read its result, so the compiler deleted it before code generation, or it was identical to one "
        "written before it and became that one. fix: use its result in code that is kept, such as a store; "
        "write two identical ones once and use the value twice"
    ) in rr.format_report(report).splitlines()
    # A pass that rewrote a location: the count of the opcode bounds what is named.
    report = _report()
    rr._add_lost_mirs(report, written[1:], [(0, "V_SUB_U32_e64", "loc(fused[...])")])
    assert len(report["regions"][0]["order"]["removed"]) == 1
    # Nothing gone, an auto region, or a count that was not taken: no record.
    for given, mode in ((written, "manual"), ([], "auto"), (None, "manual")):
        report = _report()
        report["regions"][0]["mode"] = mode
        rr._add_lost_mirs(report, written, given)
        assert report["regions"][0]["order"]["removed"] == [], (given, mode)


def test_the_hoist_is_named_as_the_cause_of_what_it_took_out_and_was_merged():
    """A removed item ``by`` ``"hoisted"`` left the loop under hoist=True and was merged or deleted there: it is
    counted as hoisted and said apart from what was folded."""
    report = _report()
    order = report["regions"][0]["order"]
    folded = [{"pos": -1, "k": k, "asm": "", "ir": ir} for k, ir in ((1, "bitcast"), (2, "bitcast"))]
    merged = [
        {"pos": -1, "k": k, "asm": "", "ir": ir, "by": "hoisted"} for k, ir in ((5, "mul"), (6, "mul"), (7, "add"))
    ]
    listed = {"pos": -1, "k": 9, "asm": "s_mov_b32 s12, 0x4000", "by": "now in bb.3", "ir": "mul"}
    order.update(removed=folded + merged, hoisted=[listed])
    rr.check_report(report)  # asked for, never a violation
    lines = rr.format_report(report).splitlines()
    assert '  region "mma": 2 instructions folded or merged away: bitcast 2' not in lines  # unnamed region
    assert "  region #3: 2 instructions folded or merged away: bitcast 2" in lines
    assert (
        "  region #3: 3 instructions taken out of the loop by hoist=True, then merged with an identical one or deleted "
        "there: mul 2, add 1"
    ) in lines
    header = next(line for line in lines if line.startswith("region "))
    row = next(line for line in lines if line.startswith("region #3"))
    assert header.split()[-2:] == ["hoisted", "order"]
    assert row.split()[-2:] == ["4", "ok"], "what left the loop: 1 listed, 3 merged there"
    # With the listing every removed instruction is a row of the block, the hoisted ones with their cause.
    text = rr.format_report(report, listing=True)
    rows = [line.split() for line in text.splitlines() if line.startswith("    pos ")]
    assert ["pos", "-1", "(k", "5)", "[by", "hoisted]"] in rows and ["pos", "-1", "(k", "1)"] in rows
    assert not any(line.startswith("removed") for line in text.splitlines())
    # Another "by" a later LLVM may write is printed as written and counted with the folded ones.
    order["removed"] = folded + [dict(merged[0], by="something else")]
    assert "  region #3: 3 instructions folded or merged away: bitcast 2, mul 1" in rr.format_report(report)
    # A placement marker is not listed under the table, so the column does not count it either.
    order.update(removed=[dict(merged[0], ir="llvm.amdgcn.sched.barrier")], hoisted=[])
    row = next(line for line in rr.format_report(report).splitlines() if line.startswith("region #3"))
    assert row.split()[-2:] == ["0", "ok"]


def test_a_lock_error_names_the_hoist(kernel_file):
    """A lock error on a region hoist=True took instructions out of says so first: a lock written without it fails on them."""
    rr.check_locks(_report(), _regions(kernel_file), update=True)
    hoisted = _report(listing=LISTING[:4])
    hoisted["regions"][0]["order"].update(
        removed=[{"pos": -1, "k": 12, "asm": "", "ir": "add", "by": "hoisted"}], hoisted=[]
    )
    with pytest.raises(rr.RegionError, match="is locked but was not emitted") as exc:
        rr.check_locks(hoisted, _regions(kernel_file))
    assert (
        "\n  hoist=True took 1 instruction of the region out of its loop (the hoisted column of the report); if the "
        "lock was written without hoist=True, it is among the changes below\n  removed: position 4 "
    ) in str(exc.value)
    # The same difference without the hoist: no such line.
    del hoisted["regions"][0]["order"]["removed"][0]["by"]
    with pytest.raises(rr.RegionError, match="is locked but was not emitted") as plain:
        rr.check_locks(hoisted, _regions(kernel_file))
    assert "hoist=True" not in str(plain.value)


@pytest.mark.parametrize("left", ["hoisted", "removed"])
def test_a_lock_written_with_the_hoist_passes_and_an_edit_is_not_blamed_on_it(kernel_file, left):
    """A lock written from a compile in which hoist=True took instructions out of the loop matches that compile; an
    operand edited later is an error that does not open with the hoist."""
    item = {"pos": -1, "k": 12, "asm": "", "ir": "add"}

    def report(listing=LISTING):
        out = _report(listing=listing)
        order = out["regions"][0]["order"]
        if left == "hoisted":
            order.update(hoisted=[dict(item, asm="s_add_i32 s5, s2, 1", by="now in bb.3")])
        else:
            order.update(removed=[dict(item, by="hoisted")], hoisted=[])
        return out

    rr.check_locks(report(), _regions(kernel_file), update=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rr.check_locks(report(), _regions(kernel_file))
    assert not [w for w in caught if issubclass(w.category, rr.RegionWarning)]
    edited = LISTING[:3] + [LISTING[3].replace("offset:2048", "offset:4096")] + LISTING[4:]
    with pytest.raises(rr.RegionError, match="operands changed") as exc:
        rr.check_locks(report(edited), _regions(kernel_file))
    assert "hoist=True" not in str(exc.value)


def test_removed_instructions_and_reported_copies_are_not_violations():
    report = _report()
    order = report["regions"][0]["order"]
    order["removed"] = [
        {"pos": -1, "k": k, "asm": "", "ir": ir} for k, ir in enumerate(["add", "getelementptr", "add"])
    ]
    order["created"] = [{"pos": 17, "asm": "v_mov_b32 v40, v12", "by": "allocation"}]
    rr.check_report(report)  # folding and dead-code elimination stay; status decides
    # One line with the count by kind, not one line per instruction; the listing has them all.
    text = rr.format_report(report)
    assert "  region #3: 3 instructions folded or merged away: add 2, getelementptr 1" in text
    assert "removed" not in text
    assert rr.format_report(report, listing=True).count("\n    pos -1") == 3
    # A register placement is a marker, not an instruction: it is in neither.
    order["removed"] += [{"pos": -1, "k": 7 + k, "asm": "", "ir": "llvm.amdgcn.sched.vgpr.i32"} for k in range(2)]
    assert rr.format_report(report) == text
    assert rr.format_report(report, listing=True).count("\n    pos -1") == 3
    order["removed"] = order["removed"][3:]
    order["created"] = []
    assert "removed" not in rr.format_report(report, listing=True) and "folded" not in rr.format_report(report)


def test_unexplained_violation_still_fails():
    report = _report()
    report["regions"][0]["status"] = "violation"
    with pytest.raises(rr.RegionError, match="names no failed check"):
        rr.check_report(report)


def test_unlisted_checks_are_printed_from_violations():
    report = _report()
    report["regions"][0]["status"] = "violation"
    report["regions"][0]["violations"] = [
        {
            "check": "fully assigned",
            "message": "defines a register with no assignment",
            "pos": 4,
            "asm": "v_ashr v1, 31",
        }
    ]
    with pytest.raises(rr.RegionError, match="fully assigned: defines a register with no assignment: pos 4: v_ashr"):
        rr.check_report(report)


def test_manual_block_of_a_kernel_without_regions_is_named_by_its_block():
    report = _report()
    report["kernel_mode"] = "manual"
    region = report["regions"][0]
    del region["id"]
    region["status"] = "violation"
    region["order"].update(result="violation", reordered=[{"pos": 1, "asm": LISTING[1]}])
    with pytest.raises(rr.RegionError, match=r"block bb\.5 \(manual, bb\.5\):\n  order: reordered: pos 1"):
        rr.check_report(report)


def test_kernel_level_violation_fails():
    report = _report()
    report["status"] = "violation"
    report["plan"] = [{"kind": "pin", "tag": 7, "want": "v33", "result": "violated", "why": "odd start for 64 bits"}]
    with pytest.raises(rr.RegionError, match="kernel:\n  plan: pin #7 wants v33: odd start for 64 bits"):
        rr.check_report(report)


def test_a_plan_item_nothing_verified_is_not_a_passed_one():
    """``unchecked``: nothing looked at the register after allocation (a pin whose value has no register, a
    group nobody checked). A plan item names no region, so the rule is the kernel's: a finding when the
    kernel has a ``compiler="check"`` region, listed apart from the passed ones when it has none."""
    report = _report()
    report["plan"] = [
        {"kind": "pin", "tag": 7, "want": "v40-v43", "got": "v40-v43", "result": "honoured"},
        {"kind": "pin", "tag": 8, "want": "v44-v47", "result": "unchecked"},
        {
            "kind": "separate",
            "group": 2,
            "members": [{"tag": 7, "got": ["v40-v43"]}, {"tag": 8}],
            "result": "unchecked",
        },
    ]
    rr.name_report(report, {3: rr.RegionInfo("mma")}, {7: "acc0", 8: "acc1"})
    # No check region: the compile goes on, without a warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rr.check_report(report)
    # The printed report counts them apart and always shows their rows; a passed row only when asked for.
    text = rr.format_report(report)
    assert "register plan of the kernel: 3 items (1 honoured, 2 unchecked)" in text
    assert re.search(r"^pin acc1 +v44-v47 +- +unchecked$", text, re.M)
    assert re.search(r"^separate group 2 \[acc0, acc1\] +- +v40-v43; - +unchecked$", text, re.M)
    assert "pin acc0" not in text and "UNCHECKED" not in text
    assert re.search(r"^pin acc0 +v40-v43 +v40-v43 +honoured$", rr.format_report(report, plan=True), re.M)

    # A kernel with a check region: one finding each, although LLVM's status is "ok".
    checked = copy.deepcopy(report)
    checked["regions"].append(_entry(4, "0", "bb.6", ["v_add_u32_e64 v20, v2, v0"], compiler="check"))
    with pytest.raises(rr.RegionError) as exc:
        rr.check_report(checked)
    why = 'unchecked: nothing verified the placement, and the kernel has a compiler="check" region'
    assert str(exc.value).splitlines()[1:] == [
        "kernel:",
        f"  plan: pin acc1 wants v44-v47: {why}. {rr._KIND_CURES['unchecked']}",
        f"  plan: separate group 2 [acc0, acc1], got v40-v43; -: {why}",
    ]
    # Beside a violation it is one more line of the same block, and only in such a kernel.
    for kernel, lines in ((report, 1), (checked, 3)):
        failed = copy.deepcopy(kernel)
        failed["status"] = "violation"
        failed["plan"].append({"kind": "pin", "tag": 9, "want": "v33", "result": "violated", "why": "odd start"})
        with pytest.raises(rr.RegionError, match="plan: pin #9 wants v33: odd start") as exc:
            rr.check_report(failed)
        assert len(str(exc.value).splitlines()) == 2 + lines and ("unchecked" in str(exc.value)) == (lines == 3)
    # The plan of a region: the same rule, under the heading of the region.
    in_region = copy.deepcopy(report)
    in_region["plan"] = []
    in_region["regions"][0]["plan"].append({"kind": "pin", "tag": 8, "want": "v44-v47", "result": "unchecked"})
    rr.check_report(in_region)
    in_region["regions"][0]["compiler"] = "check"
    cure = re.escape(rr._KIND_CURES["unchecked"])
    with pytest.raises(
        rr.RegionError, match=rf'region "mma" \(check, bb.5\):\n  plan: pin #8 wants v44-v47: {why}\. {cure}$'
    ):
        rr.check_report(in_region)
    # The rule is the kernel's: the item is in the plan of one region, the check region is another one.
    in_region["regions"][0]["compiler"] = "assist"
    in_region["regions"].append(_entry(4, "0", "bb.6", ["v_add_u32_e64 v20, v2, v0"], compiler="check"))
    with pytest.raises(
        rr.RegionError, match=rf'region "mma" \(manual, bb.5\):\n  plan: pin #8 wants v44-v47: {why}\. {cure}$'
    ):
        rr.check_report(in_region)
    # A report that was not read with load_report says "exact" for the check region, and no compiler.
    del in_region["regions"][1]["compiler"]
    in_region["regions"][1]["mode"] = "exact"
    with pytest.raises(rr.RegionError, match=rf"plan: pin #8 wants v44-v47: {why}\. {cure}$"):
        rr.check_report(in_region)


@pytest.mark.parametrize("content", [None, "{not json", "[]", '{"kernel": "k"}', '{"regions": [{"id": 1}]}'])
def test_unreadable_report_is_a_region_error(tmp_path, content):
    path = tmp_path / "report.json"
    if content is not None:
        path.write_text(content)
    with pytest.raises(rr.RegionError, match="region report"):
        rr.load_report(path)


def test_enforce_keeps_a_named_copy_when_asked(tmp_path, monkeypatch, kernel_file):
    kept = tmp_path / "kept"
    monkeypatch.setenv("FLYDSL_REGION_REPORT", str(kept))
    rr.enforce(_write(tmp_path, _report()), _regions(kernel_file, lock=False), {11: "acc0"})
    saved = json.loads((kept / "gemm_kernel_0.gfx942.regions.json").read_text())
    assert saved["regions"][0]["name"] == "mma"
    assert saved["regions"][0]["plan"][0]["name"] == "acc0"


def test_enforce_keeps_the_copy_of_a_failing_report(tmp_path, monkeypatch):
    kept = tmp_path / "kept"
    monkeypatch.setenv("FLYDSL_REGION_REPORT", str(kept))
    report = _report()
    report["regions"][0]["status"] = "violation"
    with pytest.raises(rr.RegionError):
        rr.enforce(_write(tmp_path, report))
    assert (kept / "gemm_kernel_0.gfx942.regions.json").is_file(), "the report must survive the error it explains"


def test_the_report_says_what_moved_what_was_added_and_what_nobody_planned():
    report = _report(listing=[*LISTING[:4], "s_mov_b32 s8, s20", LISTING[4]])
    report["relocated"] = [
        "'s_add_u32 s10, s4, s8' in bb.2 (getelementptr) was written in region 3 and is outside it",
        "'s_lshl_b32 s1, s0, 2' in bb.0 (shl) was written in part 1 of region 9 and is outside it",
    ]
    region = rr.name_report(report, {3: rr.RegionInfo("mma")})["regions"][0]
    assert region["relocated"] == report["relocated"][:1], "arithmetic is counted in the region it was written in"
    assert region["added"] == {"waits": 1, "nops": 1, "copies": 1}
    # Without the placed accumulators v64-v79.
    assert region["unplanned_registers"] == ["s4", "s8", "s20", "v2", "v12", "v20", "v30-v37", "v40-v41"]
    text = rr.format_report(report)
    assert '  region "mma": arithmetic written here and emitted outside it; 1 of the 1 form an address:' in text
    moved = report["relocated"][0].replace("region 3", 'region "mma"')
    assert f"\n    address: {moved}\n" in text
    assert 'region "mma": registers nobody planned: s4 s8 s20 v2 v12 v20 v30-v37 v40-v41' in text
    row = next(line for line in text.splitlines() if line.startswith('region "mma"  manual'))
    # insts, waits and nops as written+added, copies, footprints, moved, order.
    assert row.split()[4:] == ["ok", "8", "0+1", "0+1", "1", "72", "0", "1", "ok"]


# --------------------------------------------------------------------------- #
# Region lock: what it compares
# --------------------------------------------------------------------------- #


def test_lock_names_unplanned_registers_as_values_and_keeps_planned_ones():
    report = _report()
    region = report["regions"][0]
    planned = frozenset(("v", n) for n in range(64, 80))
    assert rr.canonical_listing(region, planned) == VALUES
    assert rr.lock_lines(region, planned) == [
        VALUES[0],
        "~ s_waitcnt lgkmcnt(0)",
        VALUES[1],
        VALUES[2],
        "~ s_nop 1",
        VALUES[3],
        VALUES[4],
    ]
    # The section of a region: its parts under ": <name>"; the plan of the report says what is planned.
    assert rr.section_lines(report, 3) == [": 0", *rr.lock_lines(region, planned)]
    # Every register as emitted, for lock="literal" and for a check region (lock kind "check").
    assert rr.canonical_listing(region, planned, "literal") == LISTING
    assert rr.section_lines(report, 3, "literal")[:2] == ["= literal", ": 0"]
    # A checker that lists waits and nops inline instead of under "added_lines" gives the same lock.
    inline = _report(listing=[LISTING[0], "s_waitcnt  lgkmcnt(0)", *LISTING[1:3], "s_nop 1", *LISTING[3:]], padding=())
    for rec in inline["regions"][0]["listing"]:
        if rec["asm"].startswith("s_"):
            del rec["defs"]
    assert rr.lock_lines(inline["regions"][0], planned) == rr.lock_lines(region, planned)


def test_a_register_that_is_written_again_is_a_new_value():
    listing = ["v_mov_b32_e32 v1, 7", "v_add_u32_e32 v2, v1, v1", "v_mov_b32_e32 v1, 9", "v_add_u32_e32 v3, v1, v2"]
    region = _report(listing=listing, padding=())["regions"][0]
    assert rr.canonical_listing(region) == [
        "v_mov_b32_e32 v%0, 7",
        "v_add_u32_e32 v%1, v%0, v%0",
        "v_mov_b32_e32 v%2, 9",
        "v_add_u32_e32 v%3, v%2, v%1",
    ]


def test_update_switch_writes_the_lock_and_a_matching_listing_passes(kernel_file, monkeypatch):
    lock = rr.lock_file(kernel_file)
    assert lock.name == "my_kernel.py.regions.lock" and not lock.exists()
    # Comparing only, a file that exists without the region's section is an error, and is left as it was.
    lock.write_text("")
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "compare")
    with pytest.raises(
        rr.RegionError, match=r"\[gemm_kernel_0/mma@gfx942\] has no section in .*FLYDSL_REGION_LOCK=update"
    ):
        rr.check_locks(_report(), _regions(kernel_file))
    assert lock.read_text() == "", "a failed check must not write the lock"
    lock.unlink()

    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    rr.check_locks(_report(), _regions(kernel_file))
    assert lock.read_text().startswith(f"# FlyDSL region lock, format {rr.LOCK_FORMAT}.")
    assert rr.read_lock(lock) == {KEY: rr.section_lines(_report(), 3)}
    # An update that changes nothing leaves the file alone.
    stamp = lock.stat().st_mtime_ns
    rr.check_locks(_report(), _regions(kernel_file))
    assert lock.stat().st_mtime_ns == stamp

    monkeypatch.delenv("FLYDSL_REGION_LOCK")
    assert rr.check_locks(_report(), _regions(kernel_file)) == []
    assert rr.enforce(_write(kernel_file.parent, _report()), _regions(kernel_file))["regions"][0]["name"] == "mma"


def test_first_build_writes_a_missing_lock_file_and_goes_on(kernel_file, capsys):
    lock = rr.lock_file(kernel_file)
    with warnings.catch_warnings():
        warnings.simplefilter("error", rr.RegionWarning)
        assert rr.check_locks(_report(), _regions(kernel_file)) == []
    lines = len(rr.section_lines(_report(), 3))
    assert capsys.readouterr().err == (
        f"region lock: {lock} did not exist; wrote it with {lines} lines for 1 region. "
        "Later builds are compared with it.\n"
    )
    assert rr.read_lock(lock) == {KEY: rr.section_lines(_report(), 3)}
    # The next build is compared with it, and says nothing.
    assert rr.check_locks(_report(), _regions(kernel_file)) == []
    assert capsys.readouterr().err == ""
    with pytest.raises(rr.RegionError, match="no longer matches"):
        rr.check_locks(_report(listing=_swap(0, 3)), _regions(kernel_file))


def test_a_lock_file_takes_the_sections_it_lacks(kernel_file, capsys):
    lock = rr.lock_file(kernel_file)
    with rr.warnings_last():
        rr.check_locks(_report(), _regions(kernel_file))
    capsys.readouterr()
    # A later request: the same source built for another arch, shape or configuration.
    second = "second_kernel_0/mma@gfx942"
    with warnings.catch_warnings():
        warnings.simplefilter("error", rr.RegionWarning)
        with rr.warnings_last():
            assert rr.check_locks(dict(_report(), kernel="second_kernel_0"), _regions(kernel_file)) == []
    assert capsys.readouterr().err == (
        f"region lock: {lock} had no section for 1 region of this build; added "
        f"{len(rr.section_lines(_report(), 3))} lines. Later builds are compared with it.\n"
    )
    assert rr.read_lock(lock) == {KEY: rr.section_lines(_report(), 3), second: rr.section_lines(_report(), 3)}
    # The sections it holds are compared as always.
    with pytest.raises(rr.RegionError, match=re.escape(f"[{second}] no longer matches")):
        with rr.warnings_last():
            rr.check_locks(dict(_report(listing=_swap(0, 3)), kernel="second_kernel_0"), _regions(kernel_file))
    assert capsys.readouterr().err == ""


def test_a_lock_file_written_by_an_update_takes_the_sections_it_lacks_too(kernel_file, capsys):
    # As a file that was there when the process started.
    rr.check_locks(_report(), _regions(kernel_file), update=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", rr.RegionWarning)
        with rr.warnings_last():
            assert rr.check_locks(dict(_report(), kernel="second_kernel_0"), _regions(kernel_file)) == []
    assert "had no section for 1 region of this build" in capsys.readouterr().err
    assert set(rr.read_lock(rr.lock_file(kernel_file))) == {KEY, "second_kernel_0/mma@gfx942"}


def test_compare_writes_nothing_and_a_missing_file_or_section_is_an_error(kernel_file, monkeypatch, capsys):
    lock = rr.lock_file(kernel_file)
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "compare")
    with pytest.raises(rr.RegionError) as missing:
        rr.check_locks(_report(), _regions(kernel_file))
    assert re.search(
        re.escape(f"[{KEY}] has no section in {lock}: the file does not exist, and FLYDSL_REGION_LOCK=compare writes ")
        + r"none \(\d+ lines to lock\)\. "
        + re.escape("fix: write it with a build without FLYDSL_REGION_LOCK=compare, and keep it with the source"),
        str(missing.value),
    ), str(missing.value)
    assert not lock.exists() and capsys.readouterr().err == ""
    rr.check_locks(_report(), _regions(kernel_file), update=True)
    written = lock.read_text()
    assert rr.check_locks(_report(), _regions(kernel_file)) == [], "a section that matches passes"
    with pytest.raises(rr.RegionError, match=r"\[second_kernel_0/mma@gfx942\] has no section in .*; write it with"):
        rr.check_locks(dict(_report(), kernel="second_kernel_0"), _regions(kernel_file))
    assert lock.read_text() == written and capsys.readouterr().err == ""


def test_an_unknown_lock_switch_names_the_values_it_takes(kernel_file, monkeypatch):
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "Update")
    with pytest.raises(ValueError) as wrong:
        rr.check_locks(_report(), _regions(kernel_file))
    assert str(wrong.value) == (
        "Invalid value for environment variable FLYDSL_REGION_LOCK: 'Update'; it takes 'update' or 'compare', or "
        "is unset. fix: set one of them, or unset it"
    )


def _renumbered(listing=LISTING):
    """The same code after an edit elsewhere: every register nobody planned has another number."""
    table = {"v[30:33]": "v[50:53]", "v[30:31]": "v[50:51]", "v[32:33]": "v[52:53]", "v[34:37]": "v[44:47]"}
    table.update({"v[40:41]": "v[10:11]", "v20": "v3", "v12": "v19", "v2": "v9", "s4": "s11"})
    pattern = re.compile("|".join(re.escape(k) + r"(?![\w\[])" for k in sorted(table, key=len, reverse=True)))
    return [pattern.sub(lambda m: table[m.group(0)], line) for line in listing]


def test_an_edit_elsewhere_that_renumbers_unplanned_registers_passes(kernel_file):
    rr.check_locks(_report(), _regions(kernel_file), update=True)
    renumbered = _renumbered()
    assert renumbered != LISTING and all(a.split()[0] == b.split()[0] for a, b in zip(renumbered, LISTING))
    assert rr.check_locks(_report(listing=renumbered), _regions(kernel_file)) == []


def test_lock_literal_fails_on_the_renumbering(kernel_file):
    regions = _regions(kernel_file, lock="literal")
    rr.check_locks(_report(), regions, update=True)
    assert rr.read_lock(rr.lock_file(kernel_file))[KEY][:3] == ["= literal", ": 0", LISTING[0]]
    assert rr.check_locks(_report(), regions) == []
    with pytest.raises(rr.RegionError, match=r"position 0: operands changed: locked 'ds_read_b128 v\[30:33\], v2'"):
        rr.check_locks(_report(listing=_renumbered()), regions)
    # A lock written for the values is not one for the registers.
    with pytest.raises(rr.RegionError) as exc:
        rr.check_locks(_report(), _regions(kernel_file))
    # In the words of fx.region: what the lock was written for, and what the region is now.
    assert 'the lock was written for a lock="literal" region, the region is now a "manual" region with ' in str(
        exc.value
    )
    assert 'now a "manual" region with compiler="assist"\n' in str(exc.value)
    assert "'values'" not in str(exc.value) and "compared as" not in str(exc.value)
    with pytest.raises(rr.RegionError, match='the region is now an "auto" region\n'):
        rr.check_locks(_report(), _regions(kernel_file, mode="auto"))
    # Without the mode (a report read by a tool) the kind is still said in those words.
    values = rr.section_lines(_report(), 3)
    literal = rr.read_lock(rr.lock_file(kernel_file))[KEY]
    assert rr.diff_section(literal, values)[0] == (
        'the lock was written for a lock="literal" region, the region is now a lock=True region that is not '
        'compiler="check"'
    )
    assert rr.diff_section(values, literal)[0] == (
        'the lock was written for a lock=True region that is not compiler="check", the region is now a '
        'lock="literal" region'
    )


def _swap(i, j, listing=LISTING):
    listing = list(listing)
    listing[i], listing[j] = listing[j], listing[i]
    return listing


@pytest.mark.parametrize(
    "listing, expected",
    [
        pytest.param(
            # The first MFMA reads the other half of the tile: the same registers elsewhere, another value here.
            [LISTING[0], LISTING[1].replace("v[30:31]", "v[32:33]"), *LISTING[2:]],
            [
                "position 1: operands changed: locked 'v_mfma_f32_16x16x16_f16 v[64:67], v%[1:2], v%[5:6], v[64:67]',"
                " now 'v_mfma_f32_16x16x16_f16 v[64:67], v%[3:4], v%[5:6], v[64:67]'"
                " (emitted as 'v_mfma_f32_16x16x16_f16 v[64:67], v[32:33], v[40:41], v[64:67]')"
            ],
            id="value",
        ),
        pytest.param(
            # A planned register moved inside its placement.
            [LISTING[0], LISTING[1].replace("v[64:67], v[30:31]", "v[72:75], v[30:31]"), *LISTING[2:]],
            ["position 1: operands changed: locked 'v_mfma_f32_16x16x16_f16 v[64:67], v%[1:2], v%[5:6], v[64:67]'"],
            id="planned-register",
        ),
        pytest.param(
            [*LISTING[:4], "v_add_u32_e32 v20, s4, v12 ", "v_mov_b32_e32 v40, 0"],
            ["added: position 5 'v_mov_b32_e32 v%13, 0' (emitted as 'v_mov_b32_e32 v40, 0') was emitted but is not"],
            id="added",
        ),
        pytest.param(
            [*LISTING[:4]],
            ["removed: position 4 'v_add_u32_e32 v%12, s%0, v%11' is locked but was not emitted"],
            id="removed",
        ),
        pytest.param(
            [*LISTING[:4], "v_sub_u32_e32 v20, s4, v12"],
            [
                "removed: position 4 'v_add_u32_e32 v%12, s%0, v%11' is locked but was not emitted",
                "added: position 4 'v_sub_u32_e32 v%12, s%0, v%11' (emitted as 'v_sub_u32_e32 v20, s4, v12')",
            ],
            id="other-instruction",
        ),
    ],
)
def test_lock_difference_fails_and_names_the_instruction(kernel_file, listing, expected):
    rr.check_locks(_report(), _regions(kernel_file), update=True)
    before = rr.lock_file(kernel_file).read_text()
    with pytest.raises(rr.RegionError) as exc:
        rr.check_locks(_report(listing=listing), _regions(kernel_file))
    text = str(exc.value)
    assert "[gemm_kernel_0/mma@gfx942] no longer matches" in text
    for line in expected:
        assert line in text
    assert "--- locked" in text and "+++ compiled" in text, "the error carries a diff"
    assert "FLYDSL_REGION_LOCK=update" in text
    assert rr.lock_file(kernel_file).read_text() == before, "a failed check must not touch the lock"


def test_listing_differences_are_named_by_what_happened():
    lines = ["a v1", "b v2", "c v3", "d v4", "e v5"]
    assert rr.diff_listing(lines, _swap(2, 3, lines)) == ["swapped: positions 2 and 3: 'c v3' and 'd v4'"]
    assert rr.diff_listing(lines, [*lines[1:4], lines[0], lines[4]]) == ["moved: 'a v1' from position 0 to position 3"]
    # An instruction between two that changed is not "moved from position 2 to position 2".
    changed = rr.diff_listing(lines, ["a v1", "x v2", "c v3", "y v4", "z v0", "e v5"])
    assert not any("from position" in line for line in changed), changed
    assert rr.diff_listing(lines, list(lines)) == []


def test_a_swap_that_renumbers_the_values_behind_it_is_one_line(kernel_file):
    rr.check_locks(_report(), _regions(kernel_file), update=True)
    with pytest.raises(rr.RegionError) as exc:
        rr.check_locks(_report(listing=_swap(3, 4)), _regions(kernel_file))
    text = str(exc.value)
    swap = (
        "swapped: positions 3 and 4: 'ds_read_b128 v%[7:10], v%0 offset:2048' and 'v_add_u32_e32 v%12, s%0, v%11'"
        "; nothing else changed: the lines behind them name the same "
        "values, numbered anew in the order they are first used"
    )
    assert f"\n  {swap}\n" in text, text
    assert "operands changed" not in text and "is locked but was not emitted" not in text, text


def test_a_swap_of_two_lines_of_one_kind_is_found_behind_the_line_that_differs():
    # The pair numbers its values in the order it is written: only the reader behind it differs.
    locked = ["v_add_u32 v%2, v%0, v%1", "v_add_u32 v%5, v%3, v%4", "v_mul_f32 v%6, v%2, v%5"]
    current = ["v_add_u32 v%2, v%0, v%1", "v_add_u32 v%5, v%3, v%4", "v_mul_f32 v%6, v%5, v%2"]
    assert rr.diff_listing(locked, current) == [
        "swapped: positions 0 and 1: 'v_add_u32 v%2, v%0, v%1' and 'v_add_u32 v%5, v%3, v%4'; nothing else changed: the li"
        "nes behind them name the same values, numbered anew in the order they are first used"
    ]
    # Another change besides the swap is no swap.
    other = [*current[:2], "v_mul_f32 v%6, v%5, v%5"]
    assert not any(line.startswith("swapped") for line in rr.diff_listing(locked, other))


def test_a_long_listing_is_compared_in_one_pass(monkeypatch):
    # A part of a hot loop has thousands of lines: the search for a swap must not try each pair on the whole part.
    locked = [f"v_mfma_f32_16x16x16_f16 v%{k + 2}, v%0, v%1, v%{k + 2}" for k in range(4000)]
    calls = []
    monkeypatch.setattr(rr, "_renumber", lambda *a, _real=rr._renumber: calls.append(1) or _real(*a))
    changed = [*locked[:-1], locked[-1].replace("v%0,", "v%1,")]
    assert rr.diff_listing(locked, changed) == [
        f"position 3999: operands changed: locked '{locked[-1]}', now '{changed[-1]}'"
    ]
    swapped = [*locked[:2000], locked[2001], locked[2000], *locked[2002:]]
    assert rr.diff_listing(locked, swapped)[0].startswith("swapped: positions 2000 and 2001: ")
    # Two numberings of the lock, the lines in front of each pair once, and a few lines of each try.
    assert len(calls) < 4 * 4000 * 4


def _lock_warning(report, regions):
    """The one :class:`RegionWarning` of a lock check that passes, and nothing else."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert rr.check_locks(report, regions) == []
    texts = [str(w.message) for w in caught]
    assert len(texts) == 1 and all(issubclass(w.category, rr.RegionWarning) for w in caught), texts
    return texts[0]


_ADDED_HEAD = (
    "region lock: what the compiler added changed; the instructions, their order and the waves per SIMD are as locked"
)
_ADDED_TAIL = (
    "Code in front of a region can change what the compiler adds inside it: for example, a load it leaves pending "
    "is waited for at its first use in the region. A wait written in front of the region, or of its loop, keeps that out of the "
    "region. If the change is intended, rewrite the lock with FLYDSL_REGION_LOCK=update."
)


def test_a_change_of_what_the_compiler_added_is_a_warning_one_line_each(kernel_file, monkeypatch):
    rr.check_locks(_report(), _regions(kernel_file), update=True)
    before = rr.lock_file(kernel_file).read_text()
    moved = _report(padding=((1, "s_waitcnt lgkmcnt(0)"), (2, "s_nop 1"), (3, "s_nop 0")))
    assert _lock_warning(moved, _regions(kernel_file)) == "\n".join(
        [
            _ADDED_HEAD,
            "[gemm_kernel_0/mma@gfx942] what the compiler added changed (2 locked, 3 now):",
            f"  - s_waitcnt lgkmcnt(0) after position 0 ('{VALUES[0]}')",
            f"  + s_waitcnt lgkmcnt(0) after position 1 ('{VALUES[1]}')",
            f"  + s_nop 0 after position 3 ('{VALUES[3]}')",
            _ADDED_TAIL,
        ]
    )
    assert rr.lock_file(kernel_file).read_text() == before, "a warning must not touch the lock"
    # Made an error by the author's filter, it is the same text.
    with warnings.catch_warnings():
        warnings.simplefilter("error", rr.RegionWarning)
        with pytest.raises(rr.RegionWarning, match=re.escape(_ADDED_HEAD)):
            rr.check_locks(moved, _regions(kernel_file))
    # The report keeps it, with what the lock holds, and the table shows the counts against the lock.
    region = rr.name_report(moved, _regions(kernel_file))["regions"][0]
    _lock_warning(moved, _regions(kernel_file))
    assert region["locked"] == {"waits": 1, "nops": 1, "copies": 0}
    assert len(region["added_changes"]) == 3
    row = next(line for line in rr.format_report(moved).splitlines() if line.startswith('region "mma"  manual'))
    assert "0+1" in row and "0+2 (lock 1)" in row
    # One of two equal lines in one place is a change too.
    doubled = _report(padding=((0, "s_waitcnt lgkmcnt(0)"), (2, "s_nop 1"), (2, "s_nop 1")))
    twice = _lock_warning(doubled, _regions(kernel_file))
    assert "what the compiler added changed (2 locked, 3 now):" in twice
    assert twice.count("\n  + s_nop 1 after position 2 ") == 1 and "\n  - " not in twice
    rr.check_locks(doubled, _regions(kernel_file), update=True)
    once = _lock_warning(_report(), _regions(kernel_file))
    assert "what the compiler added changed (3 locked, 2 now):" in once
    assert once.count("\n  - s_nop 1 after position 2 ") == 1 and "\n  + " not in once
    rr.check_locks(_report(), _regions(kernel_file), update=True)
    # Together with a difference of the instructions: both, in one error, and no warning.
    changed = copy.deepcopy(moved)
    changed["regions"][0]["listing"][3]["asm"] = "ds_read_b128 v[34:37], v2 offset:4096"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(rr.RegionError, match="operands changed") as both:
            rr.check_locks(changed, _regions(kernel_file))
    assert "\n[gemm_kernel_0/mma@gfx942] what the compiler added changed (2 locked, 3 now):\n" in str(both.value)
    assert "note:" not in str(both.value) and _ADDED_HEAD not in str(both.value)
    # Whatever hazards= of the region says about a wait the compiler needs, the change is the warning.
    with pytest.warns(rr.RegionWarning, match="rewritten"):
        rr.check_locks(_report(), _regions(kernel_file, compiler="check"), update=True)
    for hazards in ("warn", "error", "fix"):
        check = _regions(kernel_file, compiler="check", hazards=hazards)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert rr.check_locks(_report(), check) == []
        assert "what the compiler added changed (2 locked, 3 now):" in _lock_warning(moved, check)
    # With the update switch nothing is compared: the lock is rewritten with what the compiler adds now.
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    rr.check_locks(moved, check)
    monkeypatch.delenv("FLYDSL_REGION_LOCK")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert rr.check_locks(moved, check) == []


def test_a_lock_error_carries_the_change_of_what_was_added_in_another_region(kernel_file):
    """One compile, one error: a region whose instructions changed fails the lock, and the change of what was
    added in another locked region is a line of that error, not a warning given beside it."""

    def two(padding=((0, "s_waitcnt lgkmcnt(0)"), (2, "s_nop 1")), tail="v_add_u32_e32 v20, s4, v12"):
        report = _report(padding=padding)
        report["regions"].append(_entry(5, "0", "bb.6", [tail], first=10))
        return report

    regions = {**_regions(kernel_file), 5: rr.RegionInfo("tail", lock=True, kernel_file=str(kernel_file))}
    rr.check_locks(two(), regions, update=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert rr.check_locks(two(), regions) == []
        with pytest.raises(rr.RegionError, match="operands changed") as exc:
            rr.check_locks(
                two(padding=((1, "s_waitcnt lgkmcnt(0)"), (2, "s_nop 1")), tail="v_add_u32_e32 v20, 4, v12"), regions
            )
    text = str(exc.value)
    assert "\n[gemm_kernel_0/mma@gfx942] what the compiler added changed (2 locked, 2 now):\n" in text
    assert "[gemm_kernel_0/tail@gfx942] no longer matches" in text
    assert text.index("/mma@") < text.index("/tail@"), "in the order of the regions"
    assert text.endswith("If the change is intended, rewrite the lock with FLYDSL_REGION_LOCK=update.")


def test_what_the_compiler_added_is_compared_where_the_instructions_are_the_locked_ones(kernel_file):
    rr.check_locks(_report(), _regions(kernel_file), update=True)
    # One instruction more in front: every position behind it is another one. The lock fails on the
    # instructions, and no line says that a wait or a nop moved.
    front = ["v_mov_b32_e32 v40, 0", *LISTING]
    shifted = _report(listing=front, padding=((1, "s_waitcnt lgkmcnt(0)"), (3, "s_nop 1")))
    with pytest.raises(rr.RegionError, match="no longer matches") as exc:
        rr.check_locks(shifted, _regions(kernel_file))
    assert "what the compiler added changed" not in str(exc.value)
    assert not shifted["regions"][0].get("added_changes")
    # A nop fewer there is still a line of the error, without a place.
    fewer = _report(listing=front, padding=((1, "s_waitcnt lgkmcnt(0)"),))
    with pytest.raises(rr.RegionError, match="no longer matches") as exc:
        rr.check_locks(fewer, _regions(kernel_file))
    assert "] what the compiler added changed (2 locked, 1 now):\n  - s_nop 1\n" in str(exc.value)
    # Another operand where a wait was: the "-" line names the instruction as the lock holds it.
    operand = _report(padding=((1, "s_waitcnt lgkmcnt(0)"), (2, "s_nop 1")))
    operand["regions"][0]["listing"][0]["asm"] = "ds_read_b128 v[30:33], v2 offset:64"
    with pytest.raises(rr.RegionError, match="operands changed") as exc:
        rr.check_locks(operand, _regions(kernel_file))
    assert f"\n  - s_waitcnt lgkmcnt(0) after position 0 ('{VALUES[0]}')\n" in str(exc.value)
    assert f"\n  + s_waitcnt lgkmcnt(0) after position 1 ('{VALUES[1]}')\n" in str(exc.value)


def test_a_change_of_the_waves_the_registers_allow_fails_the_lock(kernel_file):
    """The registers of the whole kernel decide how many waves a SIMD can hold: no line of the region shows it."""

    def report(vgprs, waves, by_lds=16):
        counts = {"vgprs": vgprs, "agprs": 0, "sgprs": 30, "lds_bytes": 0}
        limits = {"waves_per_simd": min(waves, by_lds), "waves_by_registers": waves, "waves_by_lds": by_lds}
        return dict(_report(), occupancy=dict(counts, **limits))

    rr.check_locks(report(60, 8), _regions(kernel_file), update=True)
    assert (
        "\n# occupancy: vgprs=60 agprs=0 sgprs=30 lds=0 waves=8 lds_waves=16\n" in rr.lock_file(kernel_file).read_text()
    )
    # More registers and the same number of waves: the lock holds.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert rr.check_locks(report(64, 8), _regions(kernel_file)) == []
        with pytest.raises(rr.RegionError) as exc:
            rr.check_locks(report(68, 7), _regions(kernel_file))
    assert str(exc.value) == (
        "region lock check failed\n"
        "[gemm_kernel_0/mma@gfx942] the registers of the kernel now allow 7 waves per SIMD, the lock was written at 8 "
        "(locked: vgprs=60 agprs=0 sgprs=30 lds=0 waves=8; now: vgprs=68 agprs=0 sgprs=30 lds=0 waves=7)\n"
        "If the change is intended, rewrite the lock with FLYDSL_REGION_LOCK=update."
    )
    # Recorded, not compared, by the update: no error, no note, and the new number is the locked one.
    assert rr.check_locks(report(68, 7), _regions(kernel_file), update=True) == []
    assert rr.check_locks(report(68, 7), _regions(kernel_file)) == []


def test_the_waves_one_launch_allows_are_kept_in_the_lock_and_not_compared(kernel_file):
    """One kernel, launched with two work-group sizes: the LDS of a launch limits its waves, the lock is one."""

    def report(by_lds, by_registers=8):
        counts = {"vgprs": 60, "agprs": 0, "sgprs": 30, "lds_bytes": 16384}
        limits = {
            "waves_per_simd": min(by_registers, by_lds),
            "waves_by_registers": by_registers,
            "waves_by_lds": by_lds,
        }
        return dict(_report(), occupancy=dict(counts, **limits))

    lock = rr.lock_file(kernel_file)
    for first, second in ((1, 4), (4, 1)):
        lock.unlink(missing_ok=True)
        rr.check_locks(report(first), _regions(kernel_file), update=True)
        text = lock.read_text()
        assert f"\n# occupancy: vgprs=60 agprs=0 sgprs=30 lds=16384 waves=8 lds_waves={first}\n" in text
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert rr.check_locks(report(second), _regions(kernel_file)) == []
            # An update by the other launch has nothing to record.
            assert rr.check_locks(report(second), _regions(kernel_file), update=True) == []
        assert lock.read_text() == text
        # The registers still decide, whatever the launch.
        with pytest.raises(rr.RegionError, match="the registers of the kernel now allow 7 waves per SIMD"):
            rr.check_locks(report(second, by_registers=7), _regions(kernel_file))


def test_a_copy_between_unplanned_registers_is_the_allocators(kernel_file):
    rr.check_locks(_report(), _regions(kernel_file), update=True)
    # After an edit elsewhere the allocator keeps v12 in v19 and copies it; the add reads the copy.
    listing = [*LISTING[:4], "v_mov_b32_e32 v19, v12", "v_add_u32_e32 v20, s4, v19"]
    copied = _report(listing=listing)
    region = copied["regions"][0]
    assert rr.lock_lines(region, frozenset(("v", n) for n in range(64, 80)))[-2:] == [
        "~ v_mov_b32_e32 v19, v12",
        VALUES[4],
    ]
    # What the allocator added against the lock: the instructions are the locked ones, and it is told.
    caught = _lock_warning(copied, _regions(kernel_file))
    assert "what the compiler added changed (2 locked, 3 now):" in caught
    assert f"  + v_mov_b32_e32 v19, v12 after position 3 ('{VALUES[3]}')" in caught
    assert "no longer matches" not in caught
    # Locked with the copy: another register for it is the allocator's choice, as for the instructions.
    rr.check_locks(copied, _regions(kernel_file), update=True)
    renumbered = _report(listing=[*LISTING[:4], "v_mov_b32_e32 v23, v12", "v_add_u32_e32 v20, s4, v23"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert rr.check_locks(renumbered, _regions(kernel_file)) == []
    # A copy in another place, a second one and none are changes of what the compiler added.
    elsewhere = _report(listing=[*LISTING[:3], "v_mov_b32_e32 v19, v12", LISTING[3], "v_add_u32_e32 v20, s4, v19"])
    moved = _lock_warning(elsewhere, _regions(kernel_file))
    assert "what the compiler added changed (3 locked, 3 now):" in moved
    assert f"  - v_mov_b32_e32 v19, v12 after position 3 ('{VALUES[3]}')" in moved
    assert f"  + v_mov_b32_e32 v19, v12 after position 2 ('{VALUES[2]}')" in moved
    twice = _report(listing=[*listing[:5], "v_mov_b32_e32 v21, v12", listing[5]])
    second = _lock_warning(twice, _regions(kernel_file))
    assert "what the compiler added changed (3 locked, 4 now):" in second
    assert second.count("\n  + v_mov_b32_e32") == 1 and "\n  - " not in second
    assert "what the compiler added changed (3 locked, 2 now):" in _lock_warning(_report(), _regions(kernel_file))
    rr.check_locks(_report(), _regions(kernel_file), update=True)
    # With lock="literal" a copy is an instruction like any other.
    literal = _regions(kernel_file, lock="literal")
    with pytest.warns(rr.RegionWarning, match="rewritten"):
        rr.check_locks(_report(), literal, update=True)
    with pytest.raises(rr.RegionError, match="added: position 4 'v_mov_b32_e32 v19, v12' was emitted but is not"):
        rr.check_locks(copied, literal)
    # A copy into a planned register, and one the author wrote as a machine instruction, are compared.
    planned = frozenset(("v", n) for n in range(64, 80))
    into_plan = _report(listing=[*LISTING, "v_mov_b32_e32 v64, v12"])["regions"][0]
    assert rr.canonical_listing(into_plan, planned)[-1] == "v_mov_b32_e32 v64, v%11"
    written = _report(listing=[*LISTING, "v_mov_b32_e32 v19, v12"])["regions"][0]
    written["listing"][-1]["ir"] = "llvm.amdgcn.fly.mir.i32"
    assert rr.canonical_listing(written, planned)[-1] == "v_mov_b32_e32 v%13, v%11"


# --------------------------------------------------------------------------- #
# Region lock: the file
# --------------------------------------------------------------------------- #


def test_update_rewrites_a_changed_region_and_keeps_other_sections(kernel_file, monkeypatch):
    lock = rr.lock_file(kernel_file)
    other = {
        "other_kernel_0/epi@gfx942": [": 0", "v_mov_b32_e32 v%0, 1"],
        "gemm_kernel_0/mma@gfx950": [": 0", "v_mov_b32_e32 v%0, 2"],
    }
    lock.write_text(
        "# FlyDSL region lock, format 3.\n# a comment\n"
        "[other_kernel_0/epi@gfx942]\n: 0\nv_mov_b32_e32   v%0, 1\n\n"
        "[gemm_kernel_0/mma@gfx950]\n: 0\nv_mov_b32_e32 v%0, 2\n"
        "[gemm_kernel_0/renamed@gfx942]\n: 0\nv_mov_b32_e32 v%0, 3\n"  # no region owns it any more
    )

    changed = _report(listing=_swap(0, 3))
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    rr.check_locks(changed, _regions(kernel_file))
    assert rr.read_lock(lock) == {**other, KEY: rr.section_lines(changed, 3)}

    monkeypatch.delenv("FLYDSL_REGION_LOCK")
    rr.check_locks(changed, _regions(kernel_file))
    with pytest.raises(rr.RegionError, match="no longer matches"):
        rr.check_locks(_report(), _regions(kernel_file))
    # Rewriting a section that differed says so.
    with pytest.warns(rr.RegionWarning, match=r"\[gemm_kernel_0/mma@gfx942\] rewritten in .*differences"):
        rr.check_locks(_report(), _regions(kernel_file), update=True)


def test_a_lock_of_the_first_format_is_not_compared(kernel_file):
    lock = rr.lock_file(kernel_file)
    old = (
        "# FlyDSL region lock. Each section is one locked region: its instructions and\n"
        "# registers in emitted order.\n\n"
        f"[{KEY}]\n"
        + "".join(f"{line}\n" for line in LISTING)
        + "\n[other_kernel_0/epi@gfx942]\nv_mov_b32_e32 v1, v2\n"
    )
    lock.write_text(old)
    with pytest.raises(rr.RegionError, match=r"is a region lock of format 1; rewrite it with FLYDSL_REGION_LOCK="):
        rr.check_locks(_report(), _regions(kernel_file))
    assert lock.read_text() == old, "neither passed nor failed on content, and not touched"
    # The update writes this kernel's section in the new format and says which ones it could not carry over.
    with pytest.warns(rr.RegionWarning, match=r"1 sections of other kernels.*dropped.*other_kernel_0/epi@gfx942"):
        rr.check_locks(_report(), _regions(kernel_file), update=True)
    assert rr.read_lock(lock) == {KEY: rr.section_lines(_report(), 3)}
    assert rr.check_locks(_report(), _regions(kernel_file)) == []


def test_a_lock_of_format_2_is_not_compared_either(kernel_file):
    """Format 2 marked a check region ``= exact``; formats 3 and 4 say ``= check``, and read no other word for it."""
    rr.check_locks(_branch_report(), _branch_regions(kernel_file), update=True)
    lock = rr.lock_file(kernel_file)
    new = lock.read_text()
    assert new.startswith(f"# FlyDSL region lock, format {rr.LOCK_FORMAT}.") and "\n= check\n" in new
    assert "= exact" not in new
    assert 'marked "= check" or "= literal"' in new
    old = new.replace(f"format {rr.LOCK_FORMAT}.", "format 2.", 1).replace("\n= check\n", "\n= exact\n")
    lock.write_text(old)
    with pytest.raises(rr.RegionError, match=r"is a region lock of format 2; rewrite it with FLYDSL_REGION_LOCK="):
        rr.check_locks(_branch_report(), _branch_regions(kernel_file))
    assert lock.read_text() == old
    rr.check_locks(_branch_report(), _branch_regions(kernel_file), update=True)
    assert lock.read_text() == new
    # The word of the old format in a file of this one is a difference, not another name of the same kind.
    lock.write_text(new.replace("\n= check\n", "\n= exact\n"))
    with pytest.raises(
        rr.RegionError, match="the lock was written for 'exact', the region is now a compiler=\"check\""
    ):
        rr.check_locks(_branch_report(), _branch_regions(kernel_file))


def test_a_lock_of_a_newer_format_says_that_a_newer_build_wrote_it(kernel_file):
    rr.check_locks(_report(), _regions(kernel_file), update=True)
    lock = rr.lock_file(kernel_file)
    newer = lock.read_text().replace(f"format {rr.LOCK_FORMAT}.", f"format {rr.LOCK_FORMAT + 1}.", 1)
    lock.write_text(newer)
    with pytest.raises(rr.RegionError) as exc:
        rr.check_locks(_report(), _regions(kernel_file))
    text = str(exc.value)
    assert f"is a region lock of format {rr.LOCK_FORMAT + 1}: it was written by a newer build of FlyDSL" in text
    assert f"reads and writes format {rr.LOCK_FORMAT}" in text
    # Not the text of an older format: rewriting is not what the author of that file wants.
    assert "; rewrite it with" not in text
    assert lock.read_text() == newer


def test_two_configurations_of_one_kernel_have_a_section_each(kernel_file, monkeypatch):
    digest_a, text_a = rr.config_digest({"b_preshuffled": False, "tile": (16, 16), "helper": print})
    digest_b, text_b = rr.config_digest({"b_preshuffled": True, "tile": (16, 16), "helper": print})
    # What is not a constant does not count.
    assert digest_a != digest_b and text_b == "b_preshuffled=True, tile=(16, 16)"
    first = _regions(kernel_file, spec=f"339c3ec5-{digest_a}", config=text_a)
    second = _regions(kernel_file, spec=f"339c3ec5-{digest_b}", config=text_b)
    other = _report(listing=_swap(0, 3))
    rr.check_locks(_report(), first, update=True)
    # The second configuration is not locked yet: comparing only, the error says the region is locked for another.
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "compare")
    with pytest.raises(rr.RegionError, match=rf"has no section.*locks this region for other.*#339c3ec5-{digest_a}"):
        rr.check_locks(other, second)
    rr.check_locks(other, second, update=True)
    assert sorted(rr.read_lock(rr.lock_file(kernel_file))) == sorted(
        f"{KEY}#339c3ec5-{digest}" for digest in (digest_a, digest_b)
    )
    assert "# b_preshuffled=True, tile=(16, 16)\n" in rr.lock_file(kernel_file).read_text()
    assert rr.check_locks(_report(), first) == [] and rr.check_locks(other, second) == []


def test_unlocked_regions_are_not_compared(kernel_file):
    assert rr.check_locks(_report(), _regions(kernel_file, lock=False)) == []
    assert not rr.lock_file(kernel_file).exists()


def test_locked_region_missing_from_the_report_fails(kernel_file):
    regions = {9: rr.RegionInfo("epi", lock=True, kernel_file=str(kernel_file))}
    with pytest.raises(rr.RegionError, match=r'region "epi" \(id 9\) is locked, but the region report'):
        rr.check_locks(_report(), regions, update=True)


def test_unknown_lock_switch_value_is_rejected(kernel_file, monkeypatch):
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "yes")
    with pytest.raises(ValueError, match="FLYDSL_REGION_LOCK"):
        rr.check_locks(_report(), _regions(kernel_file))


def test_text_outside_a_lock_section_is_rejected(kernel_file):
    rr.lock_file(kernel_file).write_text("# FlyDSL region lock, format 3.\nv_mov_b32_e32 v1, v2\n")
    with pytest.raises(rr.RegionError, match="outside a section"):
        rr.check_locks(_report(), _regions(kernel_file))


def test_a_lock_file_that_cannot_be_read_is_a_region_error(kernel_file):
    lock = rr.lock_file(kernel_file)
    lock.write_bytes(b"\xff\xfe not text")
    for update in (False, True):
        with pytest.raises(rr.RegionError, match=r"cannot read the region lock .*\.regions\.lock: "):
            rr.check_locks(_report(), _regions(kernel_file), update=update)
    lock.unlink()
    lock.mkdir()
    with pytest.raises(rr.RegionError, match=r"cannot read the region lock .*\.regions\.lock: "):
        rr.check_locks(_report(), _regions(kernel_file))


# --------------------------------------------------------------------------- #
# Regions of several parts, nested regions
# --------------------------------------------------------------------------- #


def _entry(rid, part, block, lines, first=0, **more):
    entry = {
        "id": rid,
        "part": part,
        "mode": "manual",
        "block": block,
        "status": "ok",
        "order": {"result": "ok", "removed": [], "moved_out": [], "reordered": [], "duplicated": [], "created": []},
        "plan": [],
        "instructions": len(lines),
        "waits": 0,
        "nops": 0,
        "vgpr_footprint": 8,
        "agpr_footprint": 0,
        "listing": _listing(lines, first),
        "added_lines": [],
    }
    entry.update(more)
    return entry


def _branch_report(then=("ds_read_b128 v[4:7], v1", "v_add_u32_e32 v9, v4, v0"), order=(0, 1, 2, 3, 4, 5)):
    """Region 3 around an if / else, with the check region 4 in its last block. ``order`` is the block layout.

    As the front end reads it: LLVM's one word for a region is its ``mode`` and ``compiler`` here.
    """
    entries = [
        _entry(3, "0", "bb.0", ["v_cmp_lt_i32_e32 vcc, v0, v1"]),
        _entry(3, "0.then.0", "bb.1", list(then)),
        _entry(3, "0.else.0", "bb.2", ["v_mov_b32_e32 v9, 0"]),
        _entry(3, "1", "bb.3", ["global_store_dword v2, v9, s[4:5]"]),
        _entry(4, "0", "bb.3", ["v_add_u32_e64 v20, v2, v0"], compiler="check", parent=3),
        _entry(3, "1+1", "bb.3", ["s_barrier v0"]),
    ]
    report = _report()
    # Blocks 3, 4 and 5 are one basic block: the nested region sits between the two stretches of its parent.
    report["regions"] = [entries[i] for i in order]
    return report


def _branch_regions(kernel_file, lock=True):
    return {
        3: rr.RegionInfo("epi", lock=lock, kernel_file=str(kernel_file)),
        4: rr.RegionInfo("sum", lock=lock, kernel_file=str(kernel_file), compiler="check"),
    }


def test_a_missing_instruction_of_a_region_of_several_parts_opens_with_the_hoist(kernel_file):
    """The changes of a region of several parts carry the part in front; the hoist sentence still sees a removal."""
    rr.check_locks(
        rr.name_report(_branch_report(), _branch_regions(kernel_file)), _branch_regions(kernel_file), update=True
    )
    report = _branch_report(then=("v_add_u32_e32 v9, v4, v0",))
    then = next(e for e in report["regions"] if e["id"] == 3 and e["part"] == "0.then.0")
    then["order"]["removed"] = [{"pos": -1, "k": 4, "asm": "", "ir": "load", "by": "hoisted"}]
    with pytest.raises(rr.RegionError) as exc:
        rr.check_locks(rr.name_report(report, _branch_regions(kernel_file)), _branch_regions(kernel_file))
    text = str(exc.value)
    assert "part 0.then.0: removed: " in text
    assert "hoist=True took 1 instruction of the region out of its loop" in text


def test_a_region_with_a_branch_is_locked_part_by_part(kernel_file):
    report = rr.name_report(_branch_report(), _branch_regions(kernel_file))
    assert [e["part"] for e in rr.region_parts(report)[3]] == ["0", "0.then.0", "0.else.0", "1", "1+1"]
    assert rr.section_lines(report, 3) == [
        ": 0",
        "v_cmp_lt_i32_e32 vcc, v%0, v%1",
        ": 0.then.0",
        "ds_read_b128 v%[1:4], v%0",
        "v_add_u32_e32 v%6, v%1, v%5",
        ": 0.else.0",
        "v_mov_b32_e32 v%0, 0",
        ": 1",
        "global_store_dword v%0, v%1, s%[0:1]",
        "@ sum",
        ": 1+1",
        "s_barrier v%0",
    ]
    # Every register of a check region is literal.
    assert rr.section_lines(report, 4) == ["= check", ": 0", "v_add_u32_e64 v20, v2, v0"]
    rr.check_locks(report, _branch_regions(kernel_file), update=True)
    assert rr.check_locks(report, _branch_regions(kernel_file)) == []
    # Which block comes first is the compiler's: the else arm laid out before the then arm is the same region.
    assert rr.check_locks(_branch_report(order=(0, 2, 1, 3, 4, 5)), _branch_regions(kernel_file)) == []
    assert 'region "epi" part 0.then.0' in rr.format_report(report)


def test_a_lock_difference_names_the_part(kernel_file):
    rr.check_locks(_branch_report(), _branch_regions(kernel_file), update=True)
    swapped = _branch_report(then=("v_add_u32_e32 v9, v4, v0", "ds_read_b128 v[4:7], v1"))
    with pytest.raises(rr.RegionError) as exc:
        rr.check_locks(swapped, _branch_regions(kernel_file))
    assert "[gemm_kernel_0/epi@gfx942] no longer matches" in str(exc.value)
    assert "part 0.then.0: " in str(exc.value) and "part 0.else.0" not in str(exc.value)
    # A part the lock has and the region has not, and the other way round.
    fewer = _branch_report()
    fewer["regions"] = [e for e in fewer["regions"] if e["part"] != "0.else.0"]
    with pytest.raises(rr.RegionError, match=r"part 0\.else\.0: is locked \(1 line\) but the region has no such"):
        rr.check_locks(fewer, _branch_regions(kernel_file))
    more = _branch_report()
    more["regions"].append(_entry(3, "2", "bb.9", ["s_nop_like v0"]))
    with pytest.raises(rr.RegionError, match=r"part 2: is new: the lock has no such part \(1 line\)"):
        rr.check_locks(more, _branch_regions(kernel_file))


def test_declared_regions_must_be_in_the_report_and_a_check_region_is_one_part(kernel_file):
    report = _branch_report()
    rr.check_complete(report, _branch_regions(kernel_file, lock=False), "auto")
    # The level is part of what was declared: the report must say it for a check region and only for one.
    with pytest.raises(rr.RegionError, match=r'region "sum" was declared \'manual\'.* says \'check\''):
        rr.check_complete(report, {4: rr.RegionInfo("sum")}, "auto")
    with pytest.raises(rr.RegionError, match=r'region "epi" was declared \'check\'.* says \'manual\''):
        rr.check_complete(report, {3: rr.RegionInfo("epi", compiler="check")}, "auto")
    check = {3: rr.RegionInfo("epi", compiler="check")}
    for entry in report["regions"]:
        entry["compiler"] = "check"
    with pytest.raises(rr.RegionError, match=r'"epi" is compiler="check" and has 5 parts \(0, 0.then.0, 0.else.0, 1'):
        rr.check_complete(report, check, "auto")
    with pytest.raises(rr.RegionError, match=r'region "gone" \(id 7\) was declared'):
        rr.check_complete(report, {7: rr.RegionInfo("gone")}, "auto")


def _padding_warning(report, regions):
    """The text of the one warning ``check_padding`` gives for the report."""
    with pytest.warns(rr.RegionWarning) as caught:
        rr.check_padding(report, regions)
    (warning,) = caught
    return str(warning.message)


def test_a_check_region_warns_about_compiler_padding_and_names_the_part(kernel_file):
    report = _branch_report()
    report["regions"][1]["added_lines"] = [{"after_pos": 0, "asm": "s_waitcnt lgkmcnt(0)", "for_pos": 1}]
    report["regions"][3]["added_lines"] = [{"after_pos": 0, "asm": "s_nop 0"}]
    # compiler="assist" (the default): added and reported, nothing to warn about.
    assist = {3: rr.RegionInfo("epi")}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rr.check_padding(rr.name_report(copy.deepcopy(report), assist), assist)
    regions = {3: rr.RegionInfo("epi", compiler="check")}
    for entry in rr.region_parts(report)[3]:
        entry["compiler"] = "check"
    kept = copy.deepcopy(report["regions"])
    # One warning for the kernel with every finding, not one for each; the report is as it was.
    text = _padding_warning(rr.name_report(report, regions), regions)
    assert [entry["added_lines"] for entry in report["regions"]] == [entry["added_lines"] for entry in kept]
    head, *findings = text.splitlines()
    assert 'compiler="check"' in head and "kernel gemm_kernel_0" in head
    # The heading of a finding: the name, the part, then the level that was written and the block.
    assert 'region "epi" part 0.then.0 (check, bb.1):' in findings and 'region "epi" part 1 (check, bb.3):' in findings
    assert "'s_waitcnt lgkmcnt(0)' for pos 1 (k 1): v_add_u32_e32 v9, v4, v0 (gemm.py:92); write fx.rocdl." in text
    assert "'s_nop 0' after pos 0; write fx.rocdl.s_nop(0) to own it" in text


def test_the_padding_warning_is_its_own_category_and_an_error_when_filtered_so():
    # Beside RegionError, and not one: a filter on the category decides, nothing else changes with it.
    assert flydsl.RegionWarning is rr.RegionWarning and issubclass(rr.RegionWarning, Warning)
    assert not issubclass(rr.RegionWarning, rr.RegionError)
    regions = {3: rr.RegionInfo("mma", compiler="check")}
    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        with pytest.raises(flydsl.RegionWarning, match="'s_nop 1' after pos 2"):
            rr.check_padding(_report(), regions)
        # Not a region with compiler="check": nothing to raise.
        rr.check_padding(_report(), {3: rr.RegionInfo("mma")})


def test_hazards_decides_what_a_padding_finding_becomes(tmp_path):
    def regions(hazards):
        return {3: rr.RegionInfo("mma", compiler="check", hazards=hazards)}

    # "warn" is the default.
    assert rr.RegionInfo("mma", compiler="check") == regions("warn")[3]
    text = _padding_warning(_report(), regions("warn"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # "error": a RegionError with the same lines, and the report.
        with pytest.raises(rr.RegionError) as exc:
            rr.check_padding(_report(), regions("error"))
        assert str(exc.value) == text and exc.value.report == _report()
        # "fix": nothing; the report has what the compiler did.
        rr.check_padding(_report(), regions("fix"))
        fixed = _report()
        fixed["regions"][0]["compiler"] = "check"
        assert (
            rr.enforce(_write(tmp_path, fixed), regions("fix"))["regions"][0]["added_lines"]
            == _report()["regions"][0]["added_lines"]
        )
        # Only for a check region: in an assist one nothing is a finding, whatever the value.
        rr.check_padding(_report(), {3: rr.RegionInfo("mma", hazards="error")})
    # Each region has its own: the error holds the lines of the "error" one. A check that fails does not
    # warn: the lines of the "warn" one come with the compile that passes.
    two = _report()
    two["regions"].append(
        dict(copy.deepcopy(two["regions"][0]), id=4, added_lines=[{"after_pos": 1, "asm": "s_nop 7"}])
    )
    both = {3: regions("warn")[3], 4: rr.RegionInfo("epi", compiler="check", hazards="error")}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(rr.RegionError) as exc:
            rr.check_padding(rr.name_report(two, both), both)
    assert "s_nop 7" in str(exc.value) and "s_nop 1" not in str(exc.value)
    assert "s_nop 1" in _padding_warning(two, {3: both[3], 4: rr.RegionInfo("epi", compiler="check", hazards="fix")})


def test_hazards_error_leaves_what_is_in_front_of_a_straight_line_region_a_warning():
    """In front of the first instruction of straight-line code, what is pending comes from the code before the
    region, which its author did not order: a warning under "error" too. Behind the first instruction, and in a
    block that branches back to itself, it is the region's own: the error."""
    error = {3: rr.RegionInfo("mma", compiler="check", hazards="error")}
    front = "in front of the first instruction of the region, "
    # In front, straight-line code: the warning, with the lines "warn" gives, and no error.
    text = _padding_warning(_report(padding=((-1, "s_nop 1"),)), error)
    assert text == _padding_warning(_report(padding=((-1, "s_nop 1"),)), {3: rr.RegionInfo("mma", compiler="check")})
    assert front + "for the code before the region)" in text
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # Behind the first instruction: the error.
        with pytest.raises(rr.RegionError, match="'s_nop 1' after pos 0"):
            rr.check_padding(_report(padding=((0, "s_nop 1"),)), error)
        # In front, in a block that branches back to itself: the error.
        looping = _report(padding=((-1, "s_nop 1"),))
        looping["regions"][0]["loop_block"] = True
        with pytest.raises(rr.RegionError, match="paid on every iteration"):
            rr.check_padding(looping, error)
        # "fix" stays silent for all three.
        fix = {3: rr.RegionInfo("mma", compiler="check", hazards="fix")}
        for report in (_report(padding=((-1, "s_nop 1"), (0, "s_nop 2"))), looping):
            rr.check_padding(report, fix)
    # Both in one region: the error is raised with the line behind the first instruction alone, and nothing
    # warns, also with the warning made an error. The entry line is in the report, and is the warning of the
    # compile that passes. Each names the region.
    both = _report(padding=((-1, "s_nop 1"), (2, "s_nop 3")))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(rr.RegionError) as exc:
            rr.check_padding(rr.name_report(both, error), error)
    assert "s_nop 3" in str(exc.value) and "s_nop 1" not in str(exc.value)
    assert both["regions"][0]["entry_added_lines"] == ["s_nop 1"]
    warning = _padding_warning(rr.name_report(_report(padding=((-1, "s_nop 1"),)), error), error)
    heading = 'region "mma" (manual, bb.5):'
    assert heading in warning.splitlines() and heading in str(exc.value).splitlines()


def test_today_the_compiler_adds_the_wait_it_needs():
    """What the compiler did is one word of the finding, taken from the report: today "added".

    The one test that holds the word. What a compiler that leaves the wait out says is held by
    test_a_compiler_that_leaves_the_wait_out_says_so.
    """
    text = _padding_warning(_report(padding=((2, "s_nop 1"),)), {3: rr.RegionInfo("mma", compiler="check")})
    assert "  the compiler added 's_nop 1' after pos 2; write fx.rocdl.s_nop(1) to own it\n" in text


def test_a_padding_warning_leaves_the_other_findings_an_error(tmp_path):
    report = _report()
    report["regions"][0]["compiler"] = "check"
    regions = {3: rr.RegionInfo("mma", compiler="check")}
    # Nothing else is wrong: the compile goes on, and the report is returned.
    with pytest.warns(rr.RegionWarning, match="'s_nop 1' after pos 2"):
        assert rr.enforce(_write(tmp_path, report), regions)["regions"][0]["name"] == "mma"
    # With a violation too: the error for the violation alone, and no warning. A filter that makes the
    # warning an error does not put the wait in front of the violation.
    report["regions"][0].update(status="violation", violations=[{"check": "exact", "message": "'v_add' is arithmetic"}])
    with warnings.catch_warnings():
        warnings.simplefilter("error", rr.RegionWarning)
        with pytest.raises(rr.RegionError, match="exact: 'v_add' is arithmetic") as exc:
            rr.enforce(_write(tmp_path, report), regions)
    assert "s_nop" not in str(exc.value)
    # hazards="error": one error with every finding of the kernel, the violation and the waits.
    strict = {3: rr.RegionInfo("mma", compiler="check", hazards="error")}
    with warnings.catch_warnings():
        warnings.simplefilter("error", rr.RegionWarning)
        with pytest.raises(rr.RegionError, match="exact: 'v_add' is arithmetic") as exc:
            rr.enforce(_write(tmp_path, report), strict)
    assert "'s_nop 1' after pos 2" in str(exc.value)


def test_a_padding_finding_says_what_to_write():
    regions = {3: rr.RegionInfo("mma", compiler="check")}
    text = _padding_warning(_report(padding=((0, "s_waitcnt vmcnt(0) lgkmcnt(1)"), (2, "s_nop 3"))), regions)
    # On a gfx9 target the call that writes it, with the counters of the wait the compiler needs.
    assert "'s_waitcnt vmcnt(0) lgkmcnt(1)' after pos 0; write fx.rocdl.wait(vmcnt=0, lgkmcnt=1) to own it" in text
    assert "'s_nop 3' after pos 2; write fx.rocdl.s_nop(3) to own it" in text
    # Anything else is named as the assembly it is.
    other = _report(padding=((0, "s_wait_loadcnt 0x0"), (2, "s_waitcnt 0x3f0f")))
    other["arch"] = "gfx1250"
    text = _padding_warning(other, regions)
    assert "'s_wait_loadcnt 0x0' after pos 0; write fx.rocdl.wait(loadcnt=0) to own it\n" in text
    # What no call writes leaves the switch that lets the compiler add it.
    assert "'s_waitcnt 0x3f0f' after pos 2; no call writes it on gfx1250: write hazards=\"fix\"\n" in text
    raw = _padding_warning(_report(padding=((0, "s_waitcnt 0x3f0f"),)), regions)
    assert "'s_waitcnt 0x3f0f' after pos 0; no call writes it on gfx942: write hazards=\"fix\"\n" in raw


def test_padding_in_front_of_the_first_instruction_is_the_code_before_the_region():
    """A wait or nop the compiler puts before the first instruction of a region is needed by what precedes it."""
    report = _report(padding=((-1, "s_nop 1"),))
    regions = {3: rr.RegionInfo("mma", compiler="check")}
    text = _padding_warning(rr.name_report(report, regions), regions)
    front = "'s_nop 1' after pos -1 (in front of the first instruction of the region, "
    assert front + "for the code before the region); write fx.rocdl.s_nop(1) to own it" in text
    assert report["regions"][0]["entry_added_lines"] == ["s_nop 1"]
    assert "in front of its first instruction, for the code before it: s_nop 1" in rr.format_report(report)
    # The same nop after the first instruction is the region's: no such note.
    behind = _report(padding=((0, "s_nop 1"),))
    assert "'s_nop 1' after pos 0; write" in _padding_warning(behind, regions)
    assert "entry_added_lines" not in behind["regions"][0]
    # In a block that branches back to itself the code before the region is the end of the same block:
    # the nop is paid on every iteration.
    looping = _report(padding=((-1, "s_nop 1"),))
    looping["regions"][0]["loop_block"] = True
    text = _padding_warning(rr.name_report(looping, regions), regions)
    assert front + "in a block that branches back to itself: paid on every iteration); write" in text
    assert "entry_added_lines" not in looping["regions"][0]


# --------------------------------------------------------------------------- #
# A check region the compiler adds nothing to
# --------------------------------------------------------------------------- #

_BUILT_WITHOUT = "The code was built without them: on the device it can read a value before it has arrived."


def _pass_record(asm):
    """The pass and the kind of a wait or nop, as the compiler names them in a record."""
    wait = asm.startswith("s_wait")
    return {"pass": "si-insert-waitcnts" if wait else "gcn-hazard-recognizer", "kind": "wait" if wait else "nop"}


def _unpadded(findings=(), entry=(), written=()):
    """The report of ``_report`` from a compiler that adds no wait and no nop in the check region.

    ``findings`` are ``(pos, would_add)``: what the instruction at ``pos`` needs in front of it and did not
    get. ``entry`` is what the compiler added in front of the region, ``written`` the author's waits and nops.
    """
    report = _report(padding=())
    region = report["regions"][0]
    listing = region["listing"]
    region.update(
        compiler="check",
        instructions=len(listing),
        waits=sum(1 for _pos, asm in written if asm.startswith("s_waitcnt")),
        nops=sum(1 for _pos, asm in written if asm.startswith("s_nop")),
        added_lines=[{"after_pos": pos, "asm": asm, "origin": "author"} for pos, asm in written],
        compiler_adds=False,
        findings=[
            dict(
                _pass_record(would_add),
                pos=pos,
                asm=listing[pos]["asm"] if pos < len(listing) else "",
                would_add=would_add,
            )
            for pos, would_add in findings
        ],
        entry_added=[dict(_pass_record(asm), asm=asm) for asm in entry],
    )
    report["finding_count"] = len(findings)
    return report


def _check(hazards="warn"):
    return {3: rr.RegionInfo("mma", compiler="check", hazards=hazards)}


def test_hazards_decides_what_a_wait_that_was_not_added_becomes():
    """With ``compiler_adds`` false the waits and nops the region needs are not in the code: each one is a
    record of ``findings``, for the instruction it would stand in front of."""
    report = _unpadded(findings=((1, "s_waitcnt lgkmcnt(0)"), (3, "s_nop 1")))
    head, heading, wait, nop, tail, built = _padding_warning(report, _check()).splitlines()
    assert 'compiler="check"' in head and "kernel gemm_kernel_0" in head
    assert heading == 'region "mma" (check, bb.5):'
    # Each line names the instruction and the call that writes what it needs.
    for line, need, instruction, call in (
        (wait, "'s_waitcnt lgkmcnt(0)'", f"pos 1 (k 1): {LISTING[1]} (gemm.py:92)", "wait(lgkmcnt=0)"),
        (nop, "'s_nop 1'", f"pos 3 (k 3): {LISTING[3]} (gemm.py:94)", "s_nop(1)"),
    ):
        assert line.startswith("  the compiler ") and f" {need} for {instruction}, " in line
        assert line.endswith(f"; write fx.rocdl.{call} to own it")
    assert tail.startswith("fix: write the call each line names in the region, or change the order")
    # The warning ends with what it means for the binary of this compile.
    assert built == _BUILT_WITHOUT
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # "error": a RegionError with the same lines. Nothing was built, so it does not say what was.
        with pytest.raises(rr.RegionError) as exc:
            rr.check_padding(report, _check("error"))
        assert str(exc.value).splitlines() == [head, heading, wait, nop, tail] and exc.value.report == report
        # "fix": the compiler adds in such a region, so its report has no such key; nothing is said.
        rr.check_padding(_report(), _check("fix"))
        # A wait the author wrote is the author's: no finding, whatever the value.
        for hazards in ("warn", "error"):
            rr.check_padding(_unpadded(written=((0, "s_waitcnt lgkmcnt(0)"), (2, "s_nop 1"))), _check(hazards))
        # Only for a check region.
        rr.check_padding(report, {3: rr.RegionInfo("mma", hazards="error")})


def test_a_compiler_that_leaves_the_wait_out_says_so():
    """The other word of a finding, for a region the compiler adds nothing to: "needs ..., not added".

    The test of this file that holds the word of the line, as test_today_the_compiler_adds_the_wait_it_needs
    holds "added".
    """
    text = _padding_warning(_unpadded(findings=((2, "s_nop 1"),)), _check())
    line = f"  the compiler needs 's_nop 1' for pos 2 (k 2): {LISTING[2]} (gemm.py:93), not added"
    assert f"{line}; write fx.rocdl.s_nop(1) to own it\n" in text


def test_a_wait_that_was_not_added_says_what_to_write():
    # What a pass would add as several instructions is one record: a line for each, each with its call.
    text = _padding_warning(_unpadded(findings=((2, "s_nop 15; s_nop 2"),)), _check())
    lines = [line for line in text.splitlines() if "s_nop" in line]
    assert [line.split("'")[1] for line in lines] == ["s_nop 15", "s_nop 2"]
    assert [line.rpartition("; ")[2] for line in lines] == [
        "write fx.rocdl.s_nop(15) to own it",
        "write fx.rocdl.s_nop(2) to own it",
    ]
    assert all(" for pos 2 (k 2): " in line for line in lines)
    # Without one call that writes it, the line ends with the instruction it is for.
    other = _unpadded(findings=((0, "s_wait_loadcnt 0x0"),))
    other["arch"] = "gfx1250"
    text = _padding_warning(other, _check())
    (line,) = [line for line in text.splitlines() if "s_wait_loadcnt" in line]
    assert " 's_wait_loadcnt 0x0' for pos 0 (k 0): " in line and line.endswith(
        "write fx.rocdl.wait(loadcnt=0) to own it"
    )


def test_a_wait_that_was_not_added_behind_the_last_instruction():
    # A position that is the number of instructions: nothing of the region follows.
    text = _padding_warning(_unpadded(findings=((len(LISTING), "s_waitcnt vmcnt(0)"),)), _check())
    (line,) = [line for line in text.splitlines() if "s_waitcnt" in line]
    assert " 's_waitcnt vmcnt(0)' behind the last instruction of the region, " in line
    assert line.endswith("; write fx.rocdl.wait(vmcnt=0) to own it")


def test_what_the_first_instruction_of_a_loop_block_needs_is_the_regions_own():
    """In a block that branches back to itself the code before the region is the end of the same block: the
    compiler adds nothing in front of the region, and the need of the first instruction is a finding."""
    looping = _unpadded(findings=((0, "s_waitcnt vmcnt(0)"),))
    looping["regions"][0]["loop_block"] = True
    text = _padding_warning(looping, _check())
    (line,) = [line for line in text.splitlines() if "s_waitcnt" in line]
    assert f" for pos 0 (k 0): {LISTING[0]} (gemm.py:91) " in line
    assert "(pending from the end of the same block, on every iteration)" in line
    assert line.endswith("; write fx.rocdl.wait(vmcnt=0) to own it") and text.endswith(_BUILT_WITHOUT)
    assert "entry_added_lines" not in looping["regions"][0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(rr.RegionError, match="pending from the end of the same block, on every iteration"):
            rr.check_padding(looping, _check("error"))
    # Behind the first instruction it is a need like any other.
    assert "pending from" not in _padding_warning(_unpadded(findings=((1, "s_nop 1"),)), _check())


def test_what_the_compiler_added_in_front_of_a_region_in_a_loop_block_is_paid_on_every_iteration():
    """A region behind other code of a block that branches back to itself: what the compiler adds in front
    of the region is in the author's loop. It follows ``hazards``, and it is not an entry of the region."""
    loop = "in a block that branches back to itself: paid on every iteration"
    paid = f"'s_waitcnt vmcnt(0)' in front of the region ({loop})"
    looping = _unpadded(entry=("s_waitcnt vmcnt(0)",))
    looping["regions"][0]["loop_block"] = True
    text = _padding_warning(rr.name_report(looping, _check()), _check())
    # The wait is in the code: the warning does not say that the code was built without it.
    _head, _heading, line, tail = text.splitlines()
    own = "; write fx.rocdl.wait(vmcnt=0) first in the region to own it"
    assert line.endswith(paid + own) and tail.startswith("fix: write the call each line names in the region")
    assert "entry_added_lines" not in looping["regions"][0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # "error": the error with the same lines, and no warning.
        with pytest.raises(rr.RegionError) as exc:
            rr.check_padding(looping, _check("error"))
        assert str(exc.value) == text
        rr.check_padding(looping, _check("fix"))
    # With a need in the region too, one warning or one error has both lines; only the need was not built.
    both = _unpadded(findings=((2, "s_nop 3"),), entry=("s_waitcnt vmcnt(0)",))
    both["regions"][0]["loop_block"] = True
    text = _padding_warning(both, _check())
    assert paid in text and "'s_nop 3' for pos 2" in text and text.endswith(_BUILT_WITHOUT)
    with pytest.raises(rr.RegionError) as exc:
        rr.check_padding(both, _check("error"))
    assert str(exc.value) == text.removesuffix(f"\n{_BUILT_WITHOUT}")


def test_what_the_compiler_added_in_front_of_the_region_stays_a_warning():
    """What the first instruction needs in straight-line code comes from the code before the region: the
    compiler adds it in front of the region, also when it adds nothing in it."""
    front = "'s_waitcnt vmcnt(0)' in front of the region, for the code before the region"
    report = rr.name_report(_unpadded(entry=("s_waitcnt vmcnt(0)",)), _check())
    text = _padding_warning(report, _check())
    assert text.splitlines()[2].endswith(front + "; write fx.rocdl.wait(vmcnt=0) first in the region to own it")
    # It is in the code, so there is nothing to say about a code without it; written first in the region it
    # is the author's, and the warning goes.
    assert _BUILT_WITHOUT not in text and text.count("to own it") == 1
    assert report["regions"][0]["entry_added_lines"] == ["s_waitcnt vmcnt(0)"]
    assert "in front of its first instruction, for the code before it: s_waitcnt vmcnt(0)" in rr.format_report(report)
    # "error": the same warning, and no error.
    assert _padding_warning(_unpadded(entry=("s_waitcnt vmcnt(0)",)), _check("error")) == text
    # With a need inside the region too: the error has that line alone and nothing warns; the entry is in the
    # report. Under "warn" the one warning has both.
    both = _unpadded(findings=((2, "s_nop 3"),), entry=("s_waitcnt vmcnt(0)",))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(rr.RegionError) as exc:
            rr.check_padding(both, _check("error"))
    assert "s_nop 3" in str(exc.value) and "s_waitcnt" not in str(exc.value)
    assert both["regions"][0]["entry_added_lines"] == ["s_waitcnt vmcnt(0)"]
    text = _padding_warning(both, _check())
    assert front in text and "'s_nop 3' for pos 2" in text and text.endswith(_BUILT_WITHOUT)


def test_what_the_compiler_added_in_front_of_a_later_part_is_between_the_parts():
    report = _branch_report()
    for entry in rr.region_parts(report)[3]:
        entry.update(compiler="check", compiler_adds=False, findings=[], entry_added=[])
    first, then = rr.region_parts(report)[3][:2]
    first["entry_added"] = [dict(_pass_record("s_nop 0"), asm="s_nop 0")]
    then["entry_added"] = [dict(_pass_record("s_nop 1"), asm="s_nop 1")]
    regions = {3: rr.RegionInfo("epi", compiler="check")}
    lines = _padding_warning(rr.name_report(report, regions), regions).splitlines()
    assert lines[1] == 'region "epi" part 0 (check, bb.0):'
    assert lines[2].endswith(
        "'s_nop 0' in front of the region, for the code before the region; write fx.rocdl.s_nop(0) first in the region to own it"
    )
    assert lines[3] == 'region "epi" part 0.then.0 (check, bb.1):'
    assert lines[4].endswith(
        "'s_nop 1' between the parts of the region; write fx.rocdl.s_nop(1) first in the region to own it"
    )
    assert (first["entry_added_lines"], then["entry_added_lines"]) == (["s_nop 0"], ["s_nop 1"])


def test_a_part_the_compiler_adds_to_is_read_as_before():
    """``compiler_adds`` is a key of the part: a region without it, in the same kernel, has what was added."""
    two = _unpadded(findings=((1, "s_waitcnt lgkmcnt(0)"),))
    old = dict(_report()["regions"][0], id=4, compiler="check")
    two["regions"].append(old)
    regions = {**_check(), 4: rr.RegionInfo("epi", compiler="check")}
    text = _padding_warning(rr.name_report(two, regions), regions)
    assert "'s_waitcnt lgkmcnt(0)' for pos 1 (k 1): " in text and "'s_nop 1' after pos 2; write" in text
    assert text.endswith(_BUILT_WITHOUT)
    # Only what was added: the code has every wait it needs.
    alone = {"regions": [old], **{key: value for key, value in two.items() if key != "regions"}}
    assert _BUILT_WITHOUT not in _padding_warning(alone, {4: regions[4]})
    # Each region has its own hazards=, whichever way its part is read.
    strict = {3: _check("error")[3], 4: rr.RegionInfo("epi", compiler="check", hazards="fix")}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(rr.RegionError) as exc:
            rr.check_padding(two, strict)
    assert "'s_waitcnt lgkmcnt(0)' for pos 1" in str(exc.value) and "s_nop" not in str(exc.value)


def test_the_report_has_what_was_needed_beside_what_was_added():
    report = _unpadded(
        findings=((1, "s_waitcnt lgkmcnt(0)"), (2, "s_nop 15; s_nop 2")), written=((0, "s_waitcnt vmcnt(0)"),)
    )
    region = rr.name_report(report, _check())["regions"][0]
    # Nothing was added; the needs are counted by instruction, as what is added is.
    assert region["added"] == {"waits": 0, "nops": 0, "copies": 0}
    assert region["needed"] == {"waits": 1, "nops": 2}
    text = rr.format_report(report)
    assert 'region "mma": needs, not added: s_waitcnt lgkmcnt(0), s_nop 15, s_nop 2' in text.splitlines()
    row = next(line for line in text.splitlines() if line.startswith('region "mma"  check'))
    # insts, then waits and nops as written+added: the needs are not a column.
    assert row.split()[5:8] == [str(len(LISTING)), "1+0", "0+0"]
    # Nothing needed: the count says so, and there is no line.
    clean = rr.name_report(_unpadded(), _check())
    assert clean["regions"][0]["needed"] == {"waits": 0, "nops": 0}
    assert "needs, not added" not in rr.format_report(clean)
    # A part the compiler adds to has no such count.
    old = rr.name_report(_report(), {3: rr.RegionInfo("mma")})
    assert "needed" not in old["regions"][0] and "needs, not added" not in rr.format_report(old)


def test_a_compile_checks_what_was_not_added_last_and_again_on_its_kept_report(tmp_path):
    report = _unpadded(findings=((1, "s_waitcnt lgkmcnt(0)"),), entry=("s_nop 1",))
    with pytest.warns(rr.RegionWarning) as caught:
        kept = rr.enforce(_write(tmp_path, report), _check())
    text = str(caught[0].message)
    assert len(caught) == 1 and "'s_waitcnt lgkmcnt(0)' for pos 1" in text and "'s_nop 1' in front of" in text
    assert (kept["regions"][0]["needed"], kept["regions"][0]["entry_added_lines"]) == (
        {"waits": 1, "nops": 0},
        ["s_nop 1"],
    )
    # The report a compile keeps with its binary is checked on a cache hit: the same warning.
    assert _padding_warning(kept, _check()) == text
    # With a violation too: the error for the violation alone under "warn", for both under "error".
    report["regions"][0].update(status="violation", violations=[{"check": "exact", "message": "'v_add' is arithmetic"}])
    for hazards, in_error in (("warn", False), ("error", True)):
        with warnings.catch_warnings():
            warnings.simplefilter("error", rr.RegionWarning)
            with pytest.raises(rr.RegionError, match="exact: 'v_add' is arithmetic") as exc:
                rr.enforce(_write(tmp_path, report), _check(hazards))
        assert ("'s_waitcnt lgkmcnt(0)' for pos 1" in str(exc.value)) is in_error
        assert "s_nop 1" not in str(exc.value) and _BUILT_WITHOUT not in str(exc.value)


_WEAK = "s_waitcnt vmcnt(63) expcnt(7) lgkmcnt(15)"


def _too_weak(*findings):
    """``_unpadded`` with findings ``(pos, would_add, written, merged)``: the waits written directly in front
    of the instruction at ``pos`` are too weak for it, and ``merged`` is the one wait it needs in their place."""
    report = _unpadded(
        findings=[finding[:2] for finding in findings],
        written=[(pos - 1, asm) for pos, _would_add, written, _merged in findings for asm in written],
    )
    for rec, (_pos, _would_add, written, merged) in zip(report["regions"][0]["findings"], findings):
        rec.update(written=list(written), merged=merged)
    return report


def test_a_written_wait_that_is_too_weak_is_named_with_the_wait_to_write_in_its_place():
    """A wait the author wrote in front of an instruction that needs a stronger one: the finding names the
    written line and the one wait that replaces it, so that the author does not add a second line."""
    report = _too_weak((4, "s_waitcnt vmcnt(62)", [_WEAK], "s_waitcnt vmcnt(62)"))
    head, heading, line, tail, built = _padding_warning(report, _check()).splitlines()
    assert line == (
        f"  the compiler needs 's_waitcnt vmcnt(62)' for pos 4 (k 4): {LISTING[4]} (gemm.py:95) where '{_WEAK}' "
        "is written, not changed; write fx.rocdl.wait(vmcnt=62) in its place to own it"
    )
    # It is a need like any other: the code was built with the wait as written.
    assert tail.startswith("fix: write the call each line names in the region") and built == _BUILT_WITHOUT
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(rr.RegionError) as exc:
            rr.check_padding(report, _check("error"))
    assert str(exc.value).splitlines() == [head, heading, line, tail]


def test_written_waits_that_are_too_weak_are_replaced_by_one_wait():
    # Two waits written next to each other: one line, and one call with the counters of both.
    two = ["s_waitcnt vmcnt(11)", "s_waitcnt lgkmcnt(0)"]
    report = _too_weak((2, "s_waitcnt vmcnt(10)", two, "s_waitcnt vmcnt(10) lgkmcnt(0)"))
    text = _padding_warning(report, _check())
    # What the compiler would add beside the written ones is not a line of its own.
    (line,) = [line for line in text.splitlines() if line.startswith("  the compiler ")]
    assert line == (
        f"  the compiler needs 's_waitcnt vmcnt(10) lgkmcnt(0)' for pos 2 (k 2): {LISTING[2]} (gemm.py:93) where "
        "'s_waitcnt vmcnt(11)' and 's_waitcnt lgkmcnt(0)' are written, not changed; "
        "write fx.rocdl.wait(vmcnt=10, lgkmcnt=0) in their place to own it"
    )
    assert text.endswith(_BUILT_WITHOUT)
    with pytest.raises(rr.RegionError) as exc:
        rr.check_padding(report, _check("error"))
    assert line in str(exc.value).splitlines() and _BUILT_WITHOUT not in str(exc.value)
    three = [*two, "s_waitcnt expcnt(0)"]
    report = _too_weak((2, "s_waitcnt vmcnt(10)", three, "s_waitcnt vmcnt(10) expcnt(0) lgkmcnt(0)"))
    text = _padding_warning(report, _check())
    assert " where 's_waitcnt vmcnt(11)', 's_waitcnt lgkmcnt(0)' and 's_waitcnt expcnt(0)' are written, " in text
    assert text.count("the compiler needs") == 1
    assert "; write fx.rocdl.wait(vmcnt=10, expcnt=0, lgkmcnt=0) in their place to own it\n" in text
    # Without one call that writes the wait, the line ends with what the compiler did.
    other = _too_weak((2, "s_wait_loadcnt 0x0", ["s_wait_loadcnt 0x1"], "s_wait_loadcnt 0x0"))
    other["arch"] = "gfx1250"
    (line,) = [line for line in _padding_warning(other, _check()).splitlines() if "s_wait_loadcnt" in line]
    assert line.endswith(
        " where 's_wait_loadcnt 0x1' is written, not changed; write fx.rocdl.wait(loadcnt=0) in its place to own it"
    )
    # A finding that names no written wait is the line of a wait nobody wrote.
    plain = _unpadded(findings=((2, "s_waitcnt vmcnt(10)"),))
    plain["regions"][0]["findings"][0]["written"] = []
    (line,) = [line for line in _padding_warning(plain, _check()).splitlines() if "vmcnt" in line]
    assert line.endswith(f"{LISTING[2]} (gemm.py:93), not added; write fx.rocdl.wait(vmcnt=10) to own it")


def test_a_written_wait_that_is_too_weak_for_the_first_instruction_of_a_loop_block():
    looping = _too_weak((0, "s_waitcnt vmcnt(0)", ["s_waitcnt vmcnt(1)"], "s_waitcnt vmcnt(0)"))
    looping["regions"][0]["loop_block"] = True
    (line,) = [line for line in _padding_warning(looping, _check()).splitlines() if "s_waitcnt" in line]
    assert line == (
        f"  the compiler needs 's_waitcnt vmcnt(0)' for pos 0 (k 0): {LISTING[0]} (gemm.py:91) "
        "(pending from the end of the same block, on every iteration) where 's_waitcnt vmcnt(1)' is written, "
        "not changed; write fx.rocdl.wait(vmcnt=0) in its place to own it"
    )


def test_the_report_has_the_wait_to_write_in_place_of_the_written_ones():
    report = _too_weak(
        (2, "s_waitcnt vmcnt(10)", ["s_waitcnt vmcnt(11)", "s_waitcnt lgkmcnt(0)"], "s_waitcnt vmcnt(10) lgkmcnt(0)"),
        # Whatever would be added beside the written wait: the finding is one wait to write.
        (4, "s_waitcnt vmcnt(62); s_waitcnt lgkmcnt(0)", [_WEAK], "s_waitcnt vmcnt(62) lgkmcnt(0)"),
    )
    report["regions"][0]["findings"].append(dict(_pass_record("s_nop 1"), pos=3, asm=LISTING[3], would_add="s_nop 1"))
    region = rr.name_report(report, _check())["regions"][0]
    assert region["added"] == {"waits": 0, "nops": 0, "copies": 0}
    assert region["needed"] == {"waits": 2, "nops": 1}
    needs = (
        "s_waitcnt vmcnt(10) lgkmcnt(0) in place of s_waitcnt vmcnt(11) + s_waitcnt lgkmcnt(0), "
        f"s_waitcnt vmcnt(62) lgkmcnt(0) in place of {_WEAK}, s_nop 1"
    )
    assert f'region "mma": needs, not added: {needs}' in rr.format_report(report).splitlines()


def test_written_waits_the_compiler_changed_are_in_the_report_and_no_finding(tmp_path):
    """Where the compiler adds, it may merge two waits written next to each other and tighten one that is
    too weak. The part lists each such place as ``rewritten``; nothing warns and nothing fails."""
    two = ["s_waitcnt vmcnt(56)", "s_waitcnt lgkmcnt(0)"]
    rewritten = [
        {"pos": 2, "written": two, "emitted": "s_waitcnt vmcnt(56) lgkmcnt(0)"},
        {"pos": 4, "written": ["s_waitcnt vmcnt(11)"], "emitted": "s_waitcnt vmcnt(10)"},
    ]
    emitted = [{"after_pos": rec["pos"] - 1, "asm": rec["emitted"], "origin": "author"} for rec in rewritten]

    def changed():
        report = _report(padding=())
        report["regions"][0].update(compiler="check", waits=2, added_lines=copy.deepcopy(emitted))
        report["regions"][0]["rewritten"] = copy.deepcopy(rewritten)
        return report

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for hazards in ("fix", "warn", "error"):
            rr.check_padding(changed(), _check(hazards))
        kept = rr.enforce(_write(tmp_path, changed()), _check("fix"))
    # The key of the part stays as the compiler wrote it: in the report a compile keeps with its binary,
    # and when that one is named again on a cache hit.
    assert kept["regions"][0]["rewritten"] == rewritten
    again = rr.name_report(copy.deepcopy(kept), _check("fix"))
    assert again["regions"][0]["rewritten"] == rewritten and "needed" not in again["regions"][0]
    lines = rr.format_report(kept).splitlines()
    told = [
        'region "mma": waits you wrote, changed by the compiler: '
        "s_waitcnt vmcnt(56) + s_waitcnt lgkmcnt(0) -> s_waitcnt vmcnt(56) lgkmcnt(0)",
        'region "mma": waits you wrote, changed by the compiler: s_waitcnt vmcnt(11) -> s_waitcnt vmcnt(10)',
    ]
    assert [line for line in lines if "changed by the compiler" in line] == told
    assert "changed by the compiler" not in rr.format_report(rr.name_report(_report(), _check("fix")))
    # Written waits of which nothing is left in the part: the record has no emitted line and no place.
    gone = changed()
    gone["regions"][0]["rewritten"] = [{"pos": -1, "written": two, "emitted": ""}]
    (line,) = [line for line in rr.format_report(rr.name_report(gone, _check("fix"))).splitlines() if " -> " in line]
    assert line.endswith("s_waitcnt vmcnt(56) + s_waitcnt lgkmcnt(0) -> nothing left in this part")
    # A lock holds the waits of the part as they were emitted, and nothing of ``rewritten``.
    plain = changed()
    del plain["regions"][0]["rewritten"]
    locked = rr.section_lines(changed(), 3)
    assert locked == rr.section_lines(plain, 3)
    assert [line for line in locked if "s_waitcnt" in line] == [rec["emitted"] for rec in rewritten]


# --------------------------------------------------------------------------- #
# tools/region_report.py
# --------------------------------------------------------------------------- #


def test_tool_prints_tables_and_fails_on_a_violation(tmp_path, capsys):
    clean = rr.name_report(_report(), {3: rr.RegionInfo("mma")}, {11: "acc0"})
    assert tool.main([str(_write(tmp_path, clean, "clean.regions.json")), "--listing"]) == 0
    out = capsys.readouterr().out
    assert "kernel gemm_kernel_0  arch gfx942  llvm e2ce52c885+fly  kernel mode auto  VGPR budget 256" in out
    row = next(line for line in out.splitlines() if line.startswith('region "mma"  manual'))
    assert row.split()[2:] == ["manual", "bb.5", "ok", "7", "0+1", "0+1", "0", "72", "0", "0", "ok"]
    assert "pin acc0    v64-v79  v64-v79  honoured" in out
    assert "0    0  ds_read_b128 v[30:33], v2" in out and "gemm.py:91" in out
    assert "~       s_waitcnt lgkmcnt(0)" in out

    bad = copy.deepcopy(clean)
    bad["regions"][0]["status"] = "violation"
    bad["regions"][0]["plan"][0].update(result="violated", got="v8-v23", why="overlaps pin acc1")
    _write(tmp_path, bad, "bad.regions.json")
    assert tool.main([str(tmp_path)]) == 1, "a directory prints every report in it"
    out = capsys.readouterr().out
    assert out.count("== ") == 2 and "VIOLATION" in out
    assert "pin acc0    v64-v79  v8-v23  VIOLATED  overlaps pin acc1" in out


def test_tool_fails_on_a_folder_without_reports_and_names_the_one_below(tmp_path, capsys):
    run = tmp_path / "run"
    (run / "regions").mkdir(parents=True)
    _write(run / "regions", _report(), "gemm_kernel_0.gfx942.regions.json")
    # The folder a run wrote, above its regions/: printing nothing would read as "no finding".
    assert tool.main([str(run)]) == 1
    err = capsys.readouterr().err
    assert (
        f"cannot read the region report {run}: the folder holds no *.regions.json. fix: pass {run / 'regions'}, "
        "which holds them"
    ) in err
    assert tool.main([str(tmp_path / "missing")]) == 1
    err = capsys.readouterr().err
    assert f"cannot read the region report {tmp_path / 'missing'}: [Errno 2]" in err
    assert (
        "fix: pass a *.regions.json file, or the folder that holds them: the folder FLYDSL_REGION_REPORT names, "
        "or `regions` in the folder a run wrote"
    ) in err
    empty = tmp_path / "empty"
    empty.mkdir()
    assert tool.main([str(empty)]) == 1
    assert (
        f"cannot read the region report {empty}: the folder holds no *.regions.json. fix: pass the folder "
        "FLYDSL_REGION_REPORT named for the compile, or one of its *.regions.json files; if this is that folder, the "
        "compile wrote no report: it writes one only for a kernel that has a region or a placed register, and none "
        "when the compile stops before code generation"
    ) in capsys.readouterr().err
    assert tool.main([str(run / "regions")]) == 0


def test_tool_prints_the_placements_of_the_kernel(tmp_path, capsys):
    report = _report()
    placed = [f"v{64 + 4 * i}-v{67 + 4 * i}" for i in range(4)]
    report["plan"] = [
        {"kind": "pin", "register": f"%{100 + i}", "want": want, "got": want, "result": "honoured"}
        for i, want in enumerate(placed)
    ] + [{"kind": "pin", "register": "%9", "want": "s44-s47", "got": "s4", "result": "violated", "why": "bad start"}]
    path = str(_write(tmp_path, report, "plan.regions.json"))
    tool.main([path])
    out = capsys.readouterr().out
    # One line for the plan, and always the placements that were not met.
    assert "register plan of the kernel: 5 items (4 honoured, 1 violated)" in out
    assert "pin of %9" in out and "pin of %100" not in out
    tool.main([path, "--plan"])
    assert capsys.readouterr().out.count("honoured") >= 5


def test_tool_compares_with_a_lock(tmp_path, kernel_file, capsys):
    regions = _regions(kernel_file, spec="339c3ec5-0a1b2c3d")
    named = rr.name_report(_report(), regions)
    rr.check_locks(named, regions, update=True)
    lock = str(rr.lock_file(kernel_file))
    key = f"{KEY}#339c3ec5-0a1b2c3d"
    # A report a compile kept names its section.
    assert named["regions"][0]["lock_key"] == key
    assert tool.main([str(_write(tmp_path, named, "same.json")), "--lock", lock]) == 0
    assert f"[{key}] matches the lock" in capsys.readouterr().out

    changed = rr.name_report(_report(listing=_swap(0, 3)), regions)
    assert tool.main([str(_write(tmp_path, changed, "changed.json")), "--lock", lock]) == 1
    out = capsys.readouterr().out
    assert f"[{key}] differs from the lock:" in out and "position 0: operands changed" in out

    # A report without the key is matched by kernel, region and arch.
    by_name = rr.name_report(_report(), {3: rr.RegionInfo("mma")})
    assert tool.main([str(_write(tmp_path, by_name, "by_name.json")), "--lock", lock]) == 0
    assert f"[{key}] matches the lock" in capsys.readouterr().out

    other = copy.deepcopy(named)
    other["regions"][0]["lock_key"] = f"{KEY}#00000000-00000000"
    tool.main([str(_write(tmp_path, other, "other.json")), "--lock", lock])
    assert f"[{KEY}#00000000-00000000] not in the lock file. fix: give --lock the lock of" in capsys.readouterr().out

    unnamed = _report()  # without the front end's names the region is not found in the lock
    assert tool.main([str(_write(tmp_path, unnamed, "unnamed.json")), "--lock", lock]) == 0
    assert "[gemm_kernel_0/3@gfx942] not locked" in capsys.readouterr().out


def test_tool_says_that_a_lock_of_another_format_is_not_read(tmp_path, kernel_file, capsys):
    regions = _regions(kernel_file)
    named = rr.name_report(_report(), regions)
    rr.check_locks(named, regions, update=True)
    lock = rr.lock_file(kernel_file)
    lock.write_text(lock.read_text().replace(f"format {rr.LOCK_FORMAT}.", "format 2.", 1))
    # The text of the format, and a status that is not 0; no traceback.
    assert tool.main([str(_write(tmp_path, named, "same.json")), "--lock", str(lock)]) == 1
    captured = capsys.readouterr()
    assert "is a region lock of format 2; rewrite it with FLYDSL_REGION_LOCK=update" in captured.err
    assert captured.err.startswith("region_report: ") and captured.out == ""


def test_tool_says_that_the_lock_file_given_does_not_exist(tmp_path, kernel_file, capsys):
    named = rr.name_report(_report(), _regions(kernel_file))
    missing = tmp_path / "elsewhere.py.regions.lock"
    # Not an empty lock: that would print every region as "not in the lock file" and exit 0.
    assert tool.main([str(_write(tmp_path, named, "same.json")), "--lock", str(missing)]) == 1
    captured = capsys.readouterr()
    assert captured.err == (
        f"region_report: --lock {missing}: no such file. fix: give the <source file>.regions.lock beside the "
        "kernel's source\n"
    )
    assert captured.out == ""


def test_a_kept_report_with_a_retired_key_is_a_usage_error_of_both_tools(tmp_path, kernel_file, capsys):
    named = rr.name_report(_report(), _regions(kernel_file))
    named["regions"][0]["padding"] = named["regions"][0].pop("added_lines")
    kept = _write(tmp_path, named, "kept.regions.json")
    assert tool.main([str(kept)]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == (
        f"region_report: {kept}: region 'mma' has the key 'padding'; a report names it 'added_lines'. fix: write "
        "the report again: compile the kernel with FLYDSL_REGION_REPORT=<folder> and give the new file\n"
    )
    spec = importlib.util.spec_from_file_location("region_compare_tool", REPO_ROOT / "tools" / "region_compare.py")
    compare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compare)
    with pytest.raises(SystemExit) as stopped:
        compare.load_reports(kept)
    assert stopped.value.code == 2 and capsys.readouterr().err.startswith(f"region_compare: {kept}: region 'mma'")
    # LLVM's own report names the lines it added "padding": read, not refused.
    raw = _report()
    raw["regions"][0]["padding"] = raw["regions"][0].pop("added_lines")
    assert tool.main([str(_write(tmp_path, raw, "llvm.json"))]) != 2
    assert "has the key" not in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# A none region (compiler="none")
# --------------------------------------------------------------------------- #

#: Where a region of two instructions, a label and a third instruction is written: the label is item 2.
RAW_TABLE = {
    "files": ["kernel.py", "helper.py"],
    "items": [[0, 12], [0, 13], [0, 14], [1, 5]],
    "labels": [2],
    "region": [0, 11],
}
WAIT = {
    "pass": "si-insert-waitcnts",
    "kind": "wait",
    "pos": 1,
    "asm": "v_add_u32_e64 v2, v1, v1",
    "would_add": "s_waitcnt vmcnt(0)",
}
#: Two waits, a finding of a kind this reader has no name for, and behind the last instruction the code the
#: compiler emitted there.
FINDINGS = [
    WAIT,
    {**WAIT, "pos": 2},
    {"kind": "sparkle", "pos": 0, "colour": "blue"},
    {"pass": "amdgpu-fly-mir-raw", "kind": "tail", "pos": 3, "asm": "", "would_add": "s_dcache_wb; s_endpgm"},
]
INDEXED = [{"pos": 0, "asm": "v_mov_b32_e32 v1, v0"}]


def _raw_report(findings=(), **more):
    """A report as LLVM writes it for a kernel that is one none region."""
    return {
        "kernel": "count_0",
        "arch": "gfx942",
        "llvm": "e2ce52c885+fly",
        "kernel_mode": "auto",
        "vgpr_budget": 256,
        "status": "ok",
        "regions": [],
        "raw": {
            "id": 1,
            "instructions": 3,
            "bytes": 16,
            "launch_registers": ["s4", "exec"],
            "undefined_reads": ["s30"],
            "written": ["s5", "v[1:2]", "scc"],
            "highest_vgpr": 2,
            "highest_agpr": -1,
            "highest_sgpr": 30,
            "descriptor": {
                "vgprs": {"value": 3, "from": "code"},
                "agprs": {"value": 0, "from": "code"},
                "sgprs": {"value": 40, "from": "attribute"},
            },
            "occupancy": 8,
            "findings": list(findings),
            "not_applied": ["si-pre-emit-peephole"],
            **more,
        },
    }


def test_the_raw_regions_of_a_report_are_read_in_one_place():
    one = _raw_report()
    assert rr.raw_regions(one) == {1: one["raw"]}
    several = {**one, "raw": [one["raw"], {**one["raw"], "id": 4}]}
    assert sorted(rr.raw_regions(several)) == [1, 4]
    for nothing in ({}, {"raw": None}, {"raw": []}, {"raw": {"instructions": 3}}, {"raw": "k"}):
        assert rr.raw_regions(nothing) == {}
    # The regions of a kernel with other code are a list under a key of their own: the same shape.
    listed = {**_raw_report(), "raw_regions": several["raw"]}
    del listed["raw"]
    assert rr.raw_regions(listed) == rr.raw_regions(several)
    # The check that the declared regions are there, and no other, reads it the same way.
    declared = {1: rr.RegionInfo("count", compiler="none"), 4: rr.RegionInfo("tail", compiler="none")}
    rr.check_complete(several, declared, "auto")
    rr.check_complete(listed, declared, "auto")
    with pytest.raises(rr.RegionError, match="has no such region under 'raw'"):
        rr.check_complete(one, declared, "auto")


def test_an_entry_of_a_raw_region_has_two_numberings():
    # An item counts the label in front of it, a pos does not.
    assert rr.raw_line(RAW_TABLE, item=1) == rr.raw_line(RAW_TABLE, pos=1) == ("kernel.py", 13)
    assert rr.raw_line(RAW_TABLE, item=2) == ("kernel.py", 14)
    assert rr.raw_line(RAW_TABLE, item=3) == rr.raw_line(RAW_TABLE, pos=2) == ("helper.py", 5)
    # A pos behind the last instruction has the line of that instruction.
    assert rr.raw_line(RAW_TABLE, pos=3) == ("helper.py", 5)
    # Without a number, or with one the table does not have: the with statement.
    assert (
        rr.raw_line(RAW_TABLE) == rr.raw_line(RAW_TABLE, item=9) == rr.raw_line(RAW_TABLE, pos=-1) == ("kernel.py", 11)
    )


def test_the_reader_counts_the_findings_of_a_raw_region_whatever_their_kind(tmp_path):
    written = _raw_report(FINDINGS, indexed=INDEXED, shape="new")
    raw = rr.load_report(_write(tmp_path, written))["raw"]
    # LLVM writes neither the level of the region nor a count.
    assert (raw["mode"], raw["compiler"]) == ("manual", "none")
    assert raw["finding_count"] == 4 and raw["finding_counts"] == {"wait": 2, "sparkle": 1, "tail": 1}
    # What the reader does not know stays as it was written.
    assert raw["findings"] == FINDINGS and raw["indexed"] == INDEXED and raw["shape"] == "new"

    # Nothing depends on a key or a kind of a later LLVM being there.
    plain = rr.load_report(_write(tmp_path, _raw_report([WAIT]), "plain.json"))["raw"]
    assert plain["finding_counts"] == {"wait": 1} and "indexed" not in plain
    bare = _raw_report()
    del bare["raw"]["findings"]
    assert rr.load_report(_write(tmp_path, bare, "bare.json"))["raw"]["finding_counts"] == {}
    with pytest.raises(rr.RegionError, match="'findings' of a none region is not a list of objects"):
        rr.load_report(_write(tmp_path, _raw_report(["wait"]), "odd.json"))


def test_the_printed_report_of_a_raw_region(tmp_path):
    path = _write(tmp_path, _raw_report(FINDINGS, indexed=INDEXED))
    report = rr.name_report(rr.load_report(path), {1: rr.RegionInfo("count", compiler="none", raw=RAW_TABLE)})
    # No table of regions: the kernel is the region. A finding of the kind "tail" was emitted, and stands apart.
    assert rr.format_report(report).splitlines()[1:] == [
        "",
        'region "count": none, 3 instructions, 16 bytes, emitted as written, and it runs into code of the compiler '
        "behind it",
        "  launch registers: s4 exec",
        "  undefined reads: s30",
        "  registers written: s5 v[1:2] scc",
        "  highest register: VGPR 2, AGPR -, SGPR 30",
        "  descriptor: 3 VGPRs (from the code), 0 AGPRs (from the code), 40 SGPRs (from the hint)",
        "  occupancy: 8 waves per SIMD",
        "  not applied: si-pre-emit-peephole",
        "  findings, what the compiler would have added and did not: 3 (wait 2, sparkle 1)",
        "  emitted by the compiler behind the region (tail): 1",
        "  instructions with an operand the index mode may index (indexed): 1",
    ]
    # The list itself, each entry with the line its instruction is written on, is the listing.
    listed = rr.format_report(report, listing=True).splitlines()
    wait = "v_add_u32_e64 v2, v1, v1 (kernel.py:13): would add 's_waitcnt vmcnt(0)' [wait, si-insert-waitcnts]"
    assert listed[11:14] == [
        f"    pos 1: {wait}",
        f"    pos 2: {wait.replace(':13', ':5').replace('kernel', 'helper')}",
    ] + ["    pos 0 (kernel.py:12) [sparkle]"]
    # Behind the last instruction: the line of the last one. This one is in the code.
    emitted = "emitted 's_dcache_wb; s_endpgm' [tail, amdgpu-fly-mir-raw]"
    assert listed[14:16] == [
        "  emitted by the compiler behind the region (tail): 1",
        f"    pos 3 (helper.py:5): {emitted}",
    ]
    assert listed[16:] == [
        "  instructions with an operand the index mode may index (indexed): 1",
        "    pos 0: v_mov_b32_e32 v1, v0 (kernel.py:12)",
    ]

    # Without the table of the region a finding has no line, and without findings there is a count of 0.
    unnamed = rr.load_report(path)
    assert f"    pos 3: {emitted}" in rr.format_report(unnamed, listing=True).splitlines()
    assert rr.format_report(unnamed).splitlines()[2].startswith("region #1: none, 3 instructions")
    clean = rr.format_report(rr.load_report(_write(tmp_path, _raw_report(), "clean.json")))
    assert "16 bytes, emitted as written\n" in clean
    assert clean.endswith("  findings, what the compiler would have added and did not: 0\n")


@pytest.mark.parametrize("hazards", ["warn", "error", "fix"])
def test_the_findings_of_a_raw_region_are_neither_a_warning_nor_an_error(tmp_path, monkeypatch, hazards):
    monkeypatch.delenv("FLYDSL_REGION_LOCK", raising=False)
    monkeypatch.delenv("FLYDSL_REGION_REPORT", raising=False)
    path = _write(tmp_path, _raw_report(FINDINGS))
    # Whatever the entry of the region table says of hazards: they are for a compiler="check" region.
    regions = {1: rr.RegionInfo("count", compiler="none", hazards=hazards, raw=RAW_TABLE)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = rr.enforce(path, regions, kernel_mode="auto")
        rr.check_padding(report, regions)
        assert rr.check_locks(report, regions) == []
    assert report["raw"]["name"] == "count" and report["raw"]["finding_count"] == 4
    assert report["raw"]["findings"][0]["src"] == "kernel.py:13"
    # The report is still the proof that the region was read: one without it fails.
    with pytest.raises(rr.RegionError, match="has no such region under 'raw'"):
        rr.enforce(path, {2: rr.RegionInfo("other", compiler="none")}, kernel_mode="auto")


def _refusals(*texts):
    """Diagnostics of LLVM, each at the place of the op the region is."""
    return [DiagRecord(text, [SourceFrame("op.py", 1)]) for text in texts]


def test_a_refusal_of_llvm_gets_the_line_of_what_it_names():
    kernels = {
        "count_0": {"regions": [{"id": 1, "name": "count", "raw": RAW_TABLE}]},
        "other_0": {
            "regions": [
                {"id": 1, "name": "k", "raw": {**RAW_TABLE, "files": ["other.py", "helper.py"]}},
                {"id": 2, "name": "epilogue"},
            ]
        },
    }
    count, other, region = (
        "in function count_0 void (i64): ",
        "in function other_0 void (): ",
        "fly.mir.raw: raw region 1",
    )
    lines = {
        f"{count}{region}: item 3: unknown machine instruction 'S_NO_SUCH'": ("helper.py", 5),
        f"{count}{region}, item 1: 'S_NOP' cannot be encoded as written on gfx942": ("kernel.py", 13),
        f"{count}{region}: pos 2 ('S_CMP_LT_U32'): reads s4 at launch: the hardware loads": ("helper.py", 5),
        f"{count}{region}: pos 3 ('S_ENDPGM'): behind the last instruction": ("helper.py", 5),
        # Both kernels have a region 1: the function says which.
        f"{other}{region}: pos 0 ('S_MOV_B32'): uses s50": ("other.py", 12),
        # Neither an item nor a pos: the region, also when the text has no number for it.
        f"{count}{region}: a raw kernel is the whole function, the call and 'ret void'; found 2 basic blocks": (
            "kernel.py",
            11,
        ),
        f"{other}fly.mir.raw: the number of the raw region is an i32 that is not negative, got 'i32 -1'": (
            "other.py",
            11,
        ),
    }
    error = rr.raw_refusal(_refusals(*lines), kernels, lambda text: "the hint" if " at launch: " in text else None)
    assert type(error) is rr.RegionError
    assert [(record.chain[0].filename, record.chain[0].line) for record in error.diagnostics] == list(lines.values())
    assert all(len(record.chain) == 1 for record in error.diagnostics)
    # LLVM knows the region by its number: a note says which region of the kernel that is, in front of a hint.
    name, hint = 'none region 1 is the region "count"', "the hint"
    notes = [[name], [name], [name, hint], [name], ['none region 1 is the region "k"'], [name], []]
    assert [record.notes for record in error.diagnostics] == notes
    # LLVM's text is the text of the error, in the words of the front end.
    relayed = [re.sub(r"\braw (regions?)\b", r"none \1", text) for text in lines]
    assert all(text in str(error) for text in relayed) and "  note: the hint" in str(error)

    # Nothing says where: the place the diagnostic came with stays.
    unplaced = rr.raw_refusal(
        _refusals(
            f"{region}: item 0: no function is named, and two kernels have such a region",
            f"{count}fly.mir.raw: raw region 7: item 0: not a region of the kernel",
            f"{count}another error of the code generator",
        ),
        kernels,
    )
    assert [record.chain for record in unplaced.diagnostics] == [[SourceFrame("op.py", 1)]] * 3
    # One kernel with such a region: it is the one, named or not.
    alone = rr.raw_refusal(_refusals(f"{region}: item 0: unknown machine instruction"), {"count_0": kernels["count_0"]})
    assert alone.diagnostics[0].chain == [SourceFrame("kernel.py", 12)]


@pytest.mark.parametrize("asm", ["s_delay_alu instid0(VALU_DEP_1)", "s_wait_expcnt 0x0"])
def test_a_padding_line_that_no_call_writes_names_the_switch(asm):
    """A wait or nop that no call writes on the target (an ``s_delay_alu`` of gfx1250, a wait on a counter
    ``fx.rocdl.wait`` does not take there): only the compiler can add it, so the line names ``hazards="fix"``,
    and the message ends with the cure."""
    report = _report(padding=((0, asm), (2, "s_nop 1")))
    report["arch"] = "gfx1250"
    lines = _padding_warning(report, _check()).splitlines()
    assert lines[2].endswith(f"'{asm}' after pos 0; no call writes it on gfx1250: write hazards=\"fix\"")
    assert lines[-1].startswith("fix: write the call each line names in the region") and lines[-1].endswith(
        '; or accept: write hazards="fix" on the region, and the compiler adds them.'
    )


def test_each_region_says_what_it_asks_of_the_author_and_the_report_whether_anything_does():
    """``regions[].action`` is "none", "switch" (a switch is also a cure) or "edit"; ``action_needed`` is true
    when any region, or the kernel's own plan, asks for something."""
    clean = rr.name_report(_report(), {3: rr.RegionInfo("mma")})
    assert clean["regions"][0]["action"] == "none" and clean["action_needed"] is False
    violation = _report()
    violation["regions"][0]["status"] = "violation"
    assert rr.name_report(violation)["regions"][0]["action"] == "edit"
    # A wait the compiler added in a check region: write it, or write hazards="fix".
    added = _report()
    added["regions"][0]["compiler"] = "check"
    marked = rr.name_report(copy.deepcopy(added), _check())
    assert marked["regions"][0]["action"] == "switch" and marked["action_needed"] is True
    assert rr.name_report(copy.deepcopy(added), _check("fix"))["action_needed"] is False
    # A wait the code was built without: the source has to change.
    needed = rr.name_report(_unpadded(findings=((1, "s_waitcnt lgkmcnt(0)"),)), _check())
    assert needed["regions"][0]["action"] == "edit" and needed["action_needed"] is True
    # The two keys are added; no other key of the report changes.
    strip = lambda rep: {k: v for k, v in rep.items() if k != "action_needed"} | {  # noqa: E731
        "regions": [{k: v for k, v in r.items() if k != "action"} for r in rep["regions"]]
    }
    assert strip(rr.mark_actions(copy.deepcopy(needed), _check())) == strip(needed)
    quiet = rr.name_report(_unpadded(), _check())
    assert quiet["regions"][0]["action"] == "none" and quiet["action_needed"] is False
    # A placement nothing verified, in a kernel with a check region: the kernel asks, no region does.
    unverified = _unpadded()
    unverified["plan"] = [{"kind": "pin", "tag": 8, "want": "v44-v47", "result": "unchecked"}]
    unverified = rr.name_report(unverified, _check())
    assert unverified["regions"][0]["action"] == "none" and unverified["action_needed"] is True


@pytest.mark.parametrize("hazards", ["warn", "error", "fix"])
def test_a_check_region_says_the_hazards_value_its_compile_ran_with(hazards):
    """The front end resolves ``hazards=``, written or by the target's default; the report keeps that value."""
    added = _report()
    added["regions"][0]["compiler"] = "check"
    named = rr.name_report(added, _check(hazards))
    assert named["regions"][0]["hazards"] == hazards
    assert f'\nregion "mma": hazards="{hazards}"\n' in rr.format_report(named) + "\n"
    # A region at another level has no value: no key, no line.
    other = rr.name_report(_report(), {3: rr.RegionInfo("mma")})
    assert "hazards" not in other["regions"][0] and "hazards=" not in rr.format_report(other)


def test_the_occupancy_line_says_that_it_counts_the_static_lds_only():
    counts = {"vgprs": 60, "agprs": 0, "sgprs": 30, "lds_bytes": 16384}
    limits = {"waves_per_simd": 4, "waves_by_registers": 8, "waves_by_lds": 4}
    text = rr.format_report(dict(_report(), occupancy=dict(counts, **limits)))
    assert (
        "registers 60 VGPRs, 0 AGPRs, 30 SGPRs, LDS 16384 bytes (static LDS only): 4 waves per SIMD "
        "(registers allow 8, LDS allows 4)"
    ) in text.splitlines()


_KIND_LINES = {
    "moved out": "order: moved out of the region: pos 1 (k 1): v_add_u32_e32 v9, v4, v0",
    "reordered": "order: reordered: pos 2 (k 2): v_mfma_f32_16x16x16_f16 v[0:3], v[4:5], v[6:7], v[0:3]",
    "duplicated": "order: duplicated: pos 3 (k 3): v_mul_lo_u32 v10, v9, v0",
    "created": "order: created: pos 0 (k 0): s_mov_b32 s2, 0xc2aeac50 [by compiler]",
    "removed": "removed: 'load.as1' was written in region 1 and is in no emitted instruction",
    "unassigned": "unassigned: '%8:vgpr_32 = V_ADD_U32_e64 %6, %7, 0' defines %8 (32 bits), which has no placement",
    "past-budget": "plan: pin of %9 wants v130, got v0: past-budget: v130 is past the VGPR budget of 128",
    "unchecked": "plan: pin of %8 wants v44: unchecked: nothing verified the placement",
    "bad-start": "plan: pin of %9 wants s8-s9, got s14-s15: bad-start: the place does not fit",
    "overlap": "plan: pin of %9 wants v64-v79, got v8-v23: overlap: v64-v79 and v72-v87 share a register",
    "not one instruction": "check: 'v_lshlrev_b32_e32 v2, 3, v0' (getelementptr) is not an instruction-level op",
}


def test_a_part_of_a_wider_value_placed_alone_is_cured_by_placing_the_whole_value():
    # Two words of a buffer resource placed alone, as a live-in of a lifted region.
    line = (
        "plan: pin of %90 wants s8-s9, got s14-s15: bad-start: s8-s9 was asked for a 64-bit value, which the "
        "compiler holds as words 2-3 of the 128-bit register %90 (the value is a part of a wider one: an element "
        "of a vector, ...), so the whole register is asked to be at s6-s9: s6-s9 is not a place for a 128-bit "
        "value: a 128-bit SGPR register starts at a multiple of 4, the nearest places are s4-s7 and s8-s11"
    )
    assert rr._cured([line], set()) == [
        f"{line}. fix: place the whole 128-bit value this one is a part of (`reg.rocdl.SGPR32[n:n + 4](whole)`, "
        "n a multiple of 4) and leave the part unplaced, so its words are where the whole value puts them; or ask "
        "for s6-s7 or s10-s11, where the 128-bit register that holds the value starts at a multiple of 4."
    ]


_OVERLAP = (
    "plan: pin of %93 wants {f}2, got {f}2: overlap: {f}2 and {f}2 share a register and both values are live at "
    "once ({F}GPR budget 102): %93 (32 bits) '...' and %176 (32 bits) '...'"
)


@pytest.mark.parametrize("f", ["s", "v"])
@pytest.mark.parametrize(
    "tail, cure",
    [
        (
            "; both are asked to be there, so they are two values of one placed variable, such as a slot of "
            "register memory that is written while its previous value is still in use, and one of them gets "
            "another register",
            "fix: place the variable's value where it is read and again where it is written, rebinding the name "
            "(`x = reg.rocdl.{C}[n](x)` before the reads, `x = reg.rocdl.{C}[n](x + 16)` to advance it), so that "
            "nothing reads the old value after the new one is made; or give one of the two a register of its own.",
        ),
        (
            " [the value this pin was made from, still used after the pin: use only the placed value after placing it]",
            "fix: after `y = reg.rocdl.{C}[n](x)`, read y and not x: the value a pin was made from is not read after "
            "the pin.",
        ),
        ("", rr._KIND_CURES["overlap"]),
    ],
)
def test_an_overlap_of_placed_values_is_cured_by_its_case(f, tail, cure):
    line = _OVERLAP.format(f=f, F=f.upper()) + tail
    cls = "SGPR32" if f == "s" else "VGPR32"
    assert rr._cured([line], set()) == [f"{line.rstrip('.')}. {cure.format(C=cls)}"]


@pytest.mark.parametrize(
    "why, places",
    [
        (
            "bad-start: s45-s48 is not a place for a 128-bit value: a 128-bit SGPR register starts at a multiple of 4",
            "s44-s47 or s48-s51, where the register starts at a multiple of 4",
        ),
        (
            "bad-start: v33-v34 is not a place for a 64-bit value: a 64-bit VGPR register starts at a multiple of 2",
            "v32-v33 or v34-v35, where the register starts at a multiple of 2",
        ),
    ],
)
def test_a_misplaced_start_names_the_nearest_places_that_fit(why, places):
    line = f"plan: pin of %9 wants s8-s9, got s14-s15: {why}"
    assert rr._cured([line], set()) == [f"{line}. fix: ask for {places}, or place that whole value."]


def test_an_op_of_more_than_one_instruction_in_a_check_region_is_named_by_the_level_and_cured():
    line = (
        "  exact: 's_mov_b32 s8, s14' (insertelement) is not an instruction-level op: an exact region holds only "
        "ops that are one instruction"
    )
    [cured] = rr._cured([line], set())
    assert cured.startswith("  check: 's_mov_b32 s8, s14' (insertelement) is not an instruction-level op: a ")
    assert 'compiler="check" region holds only ops that are one instruction. ' in cured
    assert cured.endswith(rr._KIND_CURES["not one instruction"]) and "exact" not in cured


@pytest.mark.parametrize("bits, words, align", [(64, 2, 2), (96, 3, 4), (256, 8, 4)])
def test_a_scalar_word_of_a_fused_value_is_cured_by_placing_the_whole_value(bits, words, align):
    inst = "%143:sgpr_32 = COPY %4.sub0:sreg_64"
    item = {"kind": "pin", "register": "%143", "want": "s8", "result": "unchecked", "inst": inst}
    whole = [item, {"kind": "pin", "inst": inst, "merged": {"bits": bits, "got": "s8-s9"}}]
    text = rr._fused_pin(item, whole)
    # The start follows the scalar register tuples: even for 64 bits, a multiple of 4 for any wider value.
    assert text.endswith(
        f"fix: place the whole value instead of each word: `reg.rocdl.SGPR32[n:n + {words}](value)`, "
        f"with n a multiple of {align}."
    )
    assert "VGPR" not in text and "which got s8-s9" in text


@pytest.mark.parametrize(
    "want, end",
    [
        (
            "v1",
            "so the word is at v1 already. fix: drop the placement of the word (for a fragment, its "
            "`reg.register_place`); the pin of the whole value places it.",
        ),
        (
            "v9",
            "so the word is at v1. fix: drop the placement of the word (for a fragment, its "
            "`reg.register_place`), or place the whole value so that word 1 is at v9.",
        ),
    ],
)
def test_a_word_of_a_value_whose_whole_pin_holds_is_cured_by_dropping_the_word_placement(want, end):
    # A placed fragment that the region also reads whole (a fill, not an access): no anchor applies.
    inst = "%192:vgpr_32 = V_SCHEDULE_VGPR_B32 %239.sub1:vreg_128_align2, 1, 1, implicit $exec"
    item = {"kind": "pin", "register": "%192", "want": want, "result": "unchecked", "inst": inst}
    whole = {"kind": "pin", "register": "%239", "want": "v0-v3", "got": "v0-v3", "result": "honoured"}
    text = rr._fused_pin(item, [whole, item])
    assert text == "; the value is word 1 of %239, which a pin of its own places at v0-v3, " + end
    assert "anchor" not in text
    # A pin of the whole value that did not hold says nothing about the word.
    assert "anchor" in rr._fused_pin(item, [dict(whole, result="failed"), item])


@pytest.mark.parametrize(
    "want, end",
    [
        (
            "v2-v3",
            "so the words are at v2-v3 already. fix: drop the placement of the words (for a fragment, its "
            "`reg.register_place`); the pin of the whole value places them.",
        ),
        (
            "v6-v7",
            "so the words are at v2-v3. fix: drop the placement of the words (for a fragment, its "
            "`reg.register_place`), or place the whole value so that words 2-3 are at v6-v7.",
        ),
    ],
)
def test_a_pair_of_words_of_a_value_whose_whole_pin_holds_is_compared_as_a_pair(want, end):
    inst = "%192:vreg_64_align2 = COPY %239.sub2_sub3:vreg_128_align2"
    item = {"kind": "pin", "register": "%192", "want": want, "result": "unchecked", "inst": inst}
    whole = {"kind": "pin", "register": "%239", "want": "v0-v3", "got": "v0-v3", "result": "honoured"}
    text = rr._fused_pin(item, [whole, item])
    assert text == "; the value is words 2-3 of %239, which a pin of its own places at v0-v3, " + end


@pytest.mark.parametrize("kind", sorted(_KIND_LINES))
def test_the_first_line_of_each_kind_ends_with_its_cure(kind):
    line = _KIND_LINES[kind]
    cure = rr._KIND_CURES[kind]
    assert cure.startswith(("fix: ", "accept: "))
    # Once per kind: the second line of the kind is left as it is.
    assert rr._cured([line, line], set()) == [f"{line}. {cure}", line]


@pytest.mark.parametrize(
    "key, verb, kind",
    [
        ("moved_out", "moved out of the region", "moved out"),
        ("reordered", "reordered", "reordered"),
        ("duplicated", "duplicated", "duplicated"),
        ("created", "created", "created"),
    ],
)
def test_an_order_finding_of_a_compile_error_ends_with_the_cure_of_its_kind(key, verb, kind):
    report = _report()
    region = report["regions"][0]
    region["status"] = "violation"
    region["order"] = dict(region["order"], result="violated")
    region["order"][key] = [{"pos": pos, "k": pos, "asm": LISTING[pos]} for pos in (1, 2)]
    with pytest.raises(rr.RegionError) as exc:
        rr.check_report(report)
    lines = [line.strip() for line in str(exc.value).splitlines() if line.strip().startswith(f"order: {verb}: ")]
    assert len(lines) == 2
    assert lines[0].endswith(f". {rr._KIND_CURES[kind]}") and rr._KIND_CURES[kind] not in lines[1]


def test_what_the_checks_allow_is_one_block_by_region_name():
    """A clean report keeps what was folded, merged or emitted elsewhere apart from the findings: one block,
    each line naming its region, with the listing each removed instruction a row of it."""
    report = _report()
    order = report["regions"][0]["order"]
    order["removed"] = [{"pos": -1, "k": k, "asm": "", "ir": "load"} for k in (12, 13)]
    report["relocated"] = ["'s_lshl_b32 s1, s0, 2' in bb.0 (shl) was written in region 3 and is outside it"]
    rr.name_report(report, {3: rr.RegionInfo("hot")})
    for listing in (False, True):
        lines = rr.format_report(report, listing=listing).splitlines()
        at = lines.index("allowed, no action:")
        block = lines[at + 1 : at + (6 if listing else 4)]
        assert block[0] == '  region "hot": 2 instructions folded or merged away: load 2'
        if listing:
            assert block[1:3] == ["    pos -1 (k 12)", "    pos -1 (k 13)"]
        assert block[-2:] == [
            '  region "hot": arithmetic written here and emitted outside it:',
            "    's_lshl_b32 s1, s0, 2' in bb.0 (shl) was written in region \"hot\" and is outside it",
        ]
        assert not any("removed" in line or "(allowed)" in line for line in lines)
    # Nothing allowed happened: no block.
    assert "allowed, no action:" not in rr.format_report(rr.name_report(_report(), {3: rr.RegionInfo("hot")}))


def test_the_listing_marks_a_copy_the_compiler_added():
    report = _report(listing=[*LISTING[:4], "s_mov_b32 s8, s20", LISTING[4]])
    rr.name_report(report, {3: rr.RegionInfo("mma")})
    lines = rr.format_report(report, listing=True).splitlines()
    head = next(line for line in lines if line.startswith('region "mma": listing'))
    assert head.endswith("('~' marks waits and nops the compiler added, 'c' a copy it added)")
    marked = [line.split()[0] for line in lines[lines.index(head) + 2 :]]
    assert marked.count("c") == 1 == report["regions"][0]["added"]["copies"]
    assert next(line for line in lines if line.startswith("c ")).split()[2:5] == ["s_mov_b32", "s8,", "s20"]


def test_the_printed_head_says_what_a_fenced_loop_is():
    head = rr.format_report(_report()).splitlines()[0]
    assert head.endswith(
        "fenced loops bb.5 (loops that hold manual code: the compiler moves nothing out of them, except the "
        "arithmetic of a hoist=True region)"
    )
    # An error head stays one short line.
    with pytest.raises(rr.RegionError, match=r"fenced loops bb.5\n"):
        rr.check_report(dict(_report(), status="violation", violations=[{"check": "one-block", "message": "x"}]))
