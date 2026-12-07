# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Region report reader, RegionError and tools/region_report.py.

The LLVM checker that writes the report is not part of these tests: every
report here is synthetic and follows the layout documented in
flydsl/compiler/region_report.py.
"""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

import flydsl
from flydsl.compiler import region_report as rr
from flydsl.compiler.diagnostics import DSLCompileError

pytestmark = pytest.mark.l0_backend_agnostic

REPO_ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("region_report_tool", REPO_ROOT / "tools" / "region_report.py")
tool = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(tool)

# The accumulators v64-v79 are placed registers; nothing else is.
LISTING = [
    "ds_read_b128 v[30:33], v2",
    "v_mfma_f32_16x16x16_f16 v[64:67], v[30:31], v[40:41], v[64:67]",
    "v_mfma_f32_16x16x16_f16 v[68:71], v[32:33], v[40:41], v[68:71]",
    "ds_read_b128 v[34:37], v2 offset:2048",
    "v_add_u32_e32 v20, s4, v12",
]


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
    """A clean report: one manual region, in a kernel whose default mode is auto."""
    return {
        "kernel": "gemm_kernel_0",
        "arch": "gfx942",
        "llvm": "e2ce52c885+fly",
        "kernel_mode": "auto",
        "fenced_loops": ["bb.5"],
        "regions": [
            {
                "id": 3,
                "mode": "manual",
                "block": "bb.5",
                "status": "ok",
                "order": {"result": "ok", "removed": [], "moved_out": [], "reordered": []},
                "instructions": len(listing) + len(padding),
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
    monkeypatch.delenv("FLYDSL_REGION_REPORT", raising=False)
    path = tmp_path / "my_kernel.py"
    path.write_text("# kernel\n")
    return path


def _regions(kernel_file, **more):
    return {3: rr.RegionInfo("mma", kernel_file=str(kernel_file), **more)}


# --------------------------------------------------------------------------- #
# Report reader and RegionError
# --------------------------------------------------------------------------- #


def test_region_error_is_the_public_compile_error():
    assert flydsl.RegionError is rr.RegionError
    assert issubclass(rr.RegionError, DSLCompileError)


def test_a_mode_the_reader_does_not_know_is_refused(tmp_path):
    raw = _branch_report()
    raw["regions"].append(_entry(5, "0", "bb.4", ["s_nop_like v0"], mode="auto"))
    report = rr.load_report(_write(tmp_path, raw))
    assert {(e["id"], e["mode"]) for e in report["regions"]} == {(3, "manual"), (4, "manual"), (5, "auto")}
    raw["regions"][0]["mode"] = "strict"
    with pytest.raises(rr.RegionError, match=r"malformed region report .*'strict'"):
        rr.load_report(_write(tmp_path, raw))


def test_clean_report_passes(tmp_path):
    report = rr.load_report(_write(tmp_path, _report()))
    rr.check_report(report)
    assert rr.enforce(_write(tmp_path, _report())) == rr.name_report(report)


def test_violation_names_the_region_and_every_failed_item():
    report = _report()
    region = report["regions"][0]
    region["status"] = "violation"
    region["order"].update(result="violation", reordered=[{"pos": 1, "asm": LISTING[1]}])
    region["violations"] = [
        {"check": "shape", "message": "the loop has a second exit", "pos": 4, "asm": LISTING[4]},
        {"check": "one-block", "message": "the region is in two blocks"},
    ]
    rr.name_report(report, {3: rr.RegionInfo("mma")})
    with pytest.raises(rr.RegionError) as exc:
        rr.check_report(report)
    text = str(exc.value)
    assert 'region "mma" (manual, bb.5)' in text
    assert "kernel gemm_kernel_0" in text
    assert f"order: reordered: pos 1: {LISTING[1]}" in text
    assert f"shape: the loop has a second exit: pos 4: {LISTING[4]}" in text
    assert "one-block: the region is in two blocks" in text
    assert exc.value.report is report


@pytest.mark.parametrize(
    "kind, verb",
    [
        ("moved_out", "moved out of the region"),
        ("reordered", "reordered"),
        ("duplicated", "duplicated"),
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
    report["violations"] = [{"check": "one-block", "message": "a region is in two blocks"}]
    with pytest.raises(rr.RegionError, match="kernel:\n  one-block: a region is in two blocks"):
        rr.check_report(report)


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
    rr.enforce(_write(tmp_path, _report()), _regions(kernel_file))
    saved = json.loads((kept / "gemm_kernel_0.gfx942.regions.json").read_text())
    assert saved["regions"][0]["name"] == "mma"


def test_enforce_keeps_the_copy_of_a_failing_report(tmp_path, monkeypatch):
    kept = tmp_path / "kept"
    monkeypatch.setenv("FLYDSL_REGION_REPORT", str(kept))
    report = _report()
    report["regions"][0]["status"] = "violation"
    with pytest.raises(rr.RegionError):
        rr.enforce(_write(tmp_path, report))
    assert (kept / "gemm_kernel_0.gfx942.regions.json").is_file(), "the report must survive the error it explains"


def test_the_report_says_what_moved_and_what_was_added():
    report = _report(listing=[*LISTING[:4], "s_mov_b32 s8, s20", LISTING[4]])
    report["relocated"] = [
        "'s_add_u32 s10, s4, s8' in bb.2 (getelementptr) was written in region 3 and is outside it",
        "'s_lshl_b32 s1, s0, 2' in bb.0 (shl) was written in part 1 of region 9 and is outside it",
    ]
    region = rr.name_report(report, {3: rr.RegionInfo("mma")})["regions"][0]
    assert region["relocated"] == report["relocated"][:1], "arithmetic is counted in the region it was written in"
    assert region["added"] == {"waits": 1, "nops": 1, "copies": 1}
    text = rr.format_report(report)
    assert '  region "mma": arithmetic written here and emitted outside it; 1 of the 1 form an address:' in text
    moved = report["relocated"][0].replace("region 3", 'region "mma"')
    assert f"\n    address: {moved}\n" in text
    row = next(line for line in text.splitlines() if line.startswith('region "mma"  manual'))
    # insts, waits and nops as written+added, copies, footprints, moved, order.
    assert row.split()[4:] == ["ok", "8", "0+1", "0+1", "1", "72", "0", "1", "ok"]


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


def _branch_report():
    """Region 3 around an if / else, with the region 4 nested in its last block."""
    entries = [
        _entry(3, "0", "bb.0", ["v_cmp_lt_i32_e32 vcc, v0, v1"]),
        _entry(3, "0.then.0", "bb.1", ["ds_read_b128 v[4:7], v1", "v_add_u32_e32 v9, v4, v0"]),
        _entry(3, "0.else.0", "bb.2", ["v_mov_b32_e32 v9, 0"]),
        _entry(3, "1", "bb.3", ["global_store_dword v2, v9, s[4:5]"]),
        _entry(4, "0", "bb.3", ["v_add_u32_e64 v20, v2, v0"], parent=3),
        _entry(3, "1+1", "bb.3", ["s_barrier v0"]),
    ]
    report = _report()
    # Blocks 3, 4 and 5 are one basic block: the nested region sits between the two stretches of its parent.
    report["regions"] = entries
    return report


def _branch_regions(kernel_file):
    return {
        3: rr.RegionInfo("epi", kernel_file=str(kernel_file)),
        4: rr.RegionInfo("sum", kernel_file=str(kernel_file)),
    }


def test_declared_regions_must_be_in_the_report(kernel_file):
    report = _branch_report()
    rr.check_complete(report, _branch_regions(kernel_file), "auto")
    # The mode is part of what was declared.
    with pytest.raises(rr.RegionError, match=r'region "sum" was declared \'auto\'.* says \'manual\''):
        rr.check_complete(report, {4: rr.RegionInfo("sum", mode="auto")}, "auto")
    with pytest.raises(rr.RegionError, match=r'region "gone" \(id 7\) was declared'):
        rr.check_complete(report, {7: rr.RegionInfo("gone")}, "auto")


def test_the_region_warning_is_its_own_category():
    # Beside RegionError, and not one: a filter on the category decides, nothing else changes with it.
    assert flydsl.RegionWarning is rr.RegionWarning and issubclass(rr.RegionWarning, Warning)
    assert not issubclass(rr.RegionWarning, rr.RegionError)


# --------------------------------------------------------------------------- #
# tools/region_report.py
# --------------------------------------------------------------------------- #


def test_tool_prints_tables_and_fails_on_a_violation(tmp_path, capsys):
    clean = rr.name_report(_report(), {3: rr.RegionInfo("mma")})
    assert tool.main([str(_write(tmp_path, clean, "clean.regions.json")), "--listing"]) == 0
    out = capsys.readouterr().out
    assert "kernel gemm_kernel_0  arch gfx942  llvm e2ce52c885+fly  kernel mode auto" in out
    row = next(line for line in out.splitlines() if line.startswith('region "mma"  manual'))
    assert row.split()[2:] == ["manual", "bb.5", "ok", "7", "0+1", "0+1", "0", "72", "0", "0", "ok"]
    assert "0    0  ds_read_b128 v[30:33], v2" in out and "gemm.py:91" in out
    assert "~       s_waitcnt lgkmcnt(0)" in out

    bad = copy.deepcopy(clean)
    bad["regions"][0]["status"] = "violation"
    bad["regions"][0]["violations"] = [{"check": "shape", "message": "the loop has a second exit"}]
    _write(tmp_path, bad, "bad.regions.json")
    assert tool.main([str(tmp_path)]) == 1, "a directory prints every report in it"
    out = capsys.readouterr().out
    assert out.count("== ") == 2 and "VIOLATION" in out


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
        'compile wrote no report: it writes one only for a kernel that has a region or whose mode is "manual", and '
        "none when the compile stops before code generation"
    ) in capsys.readouterr().err
    assert tool.main([str(run / "regions")]) == 0


def test_each_region_says_what_it_asks_of_the_author_and_the_report_whether_anything_does():
    """``regions[].action`` is "none" or "edit"; ``action_needed`` is true when any region, or the kernel's
    own status, asks for something."""
    clean = rr.name_report(_report(), {3: rr.RegionInfo("mma")})
    assert clean["regions"][0]["action"] == "none" and clean["action_needed"] is False
    violation = _report()
    violation["regions"][0]["status"] = "violation"
    violation = rr.name_report(violation)
    assert violation["regions"][0]["action"] == "edit" and violation["action_needed"] is True
    # The two keys are added; no other key of the report changes.
    strip = lambda rep: {k: v for k, v in rep.items() if k != "action_needed"} | {  # noqa: E731
        "regions": [{k: v for k, v in r.items() if k != "action"} for r in rep["regions"]]
    }
    assert strip(rr.mark_actions(copy.deepcopy(violation))) == strip(violation)
    # A violation of the kernel: the kernel asks, no region does.
    failed = _report()
    failed["status"] = "violation"
    failed = rr.name_report(failed, {3: rr.RegionInfo("mma")})
    assert failed["regions"][0]["action"] == "none" and failed["action_needed"] is True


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
    "removed": "removed: 'load.as1' was written in region 1 and is in no emitted instruction",
}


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


@pytest.mark.parametrize("mode, result", [("manual", "violated"), ("auto", "unchecked")])
def test_an_instruction_the_compiler_made_is_listed_and_is_no_failed_item(mode, result):
    """A region that fails a check and holds an instruction the compiler made: the error names the failed check
    only, and the tables of the report still list the instruction."""
    report = _report()
    region = report["regions"][0]
    region["mode"] = mode
    region["status"] = "violation"
    region["order"] = dict(region["order"], result=result)
    region["order"]["created"] = [{"pos": 1, "k": 0, "asm": "v_mov_b32_e32 v5, v1", "by": "compiler"}]
    region["violations"] = [{"check": "shape", "message": "the loop has a second exit"}]
    with pytest.raises(rr.RegionError) as exc:
        rr.check_report(report)
    problems = [line.strip() for line in str(exc.value).splitlines()[2:]]
    assert problems == [f"shape: the loop has a second exit. {rr._KIND_CURES['shape']}"]
    assert "created" not in rr._KIND_CURES and "created" not in str(exc.value)
    # No line gets a cure for it either, however it begins.
    line = "order: created: pos 1 (k 0): v_mov_b32_e32 v5, v1 [by compiler]"
    assert rr._cured([line], set()) == [line]
    rows = [line.split(None, 1) for line in rr.format_report(report).splitlines()]
    assert ["created", "pos 1 (k 0): v_mov_b32_e32 v5, v1 [by compiler]"] in rows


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


def test_the_listing_marks_the_m0_copy_in_front_of_a_load_into_lds():
    load = "llvm.amdgcn.raw.ptr.buffer.load.lds"
    listing = [
        ("buffer_load_dword v1, s[8:11], 0 offen lds", load),
        ("s_mov_b32 m0, s6", load),
        ("buffer_load_dword v1, s[8:11], 0 offen offset:256 lds", load),
        ("s_movk_i32 m0, 0x100", load),
        ("v_add_u32_e32 v20, s4, v12", "add"),
    ]
    report = _report(listing=[asm for asm, _ir in listing])
    for rec, (_asm, ir) in zip(report["regions"][0]["listing"], listing):
        rec["ir"] = ir
    lines = rr.format_report(report, listing=True).splitlines()
    # The copy of a register is marked; a constant written to M0 is the address of the load and no copy.
    assert [line.split()[1:3] for line in lines if line.startswith("c ")] == [["1", "s_mov_b32"]]


def test_the_printed_head_says_what_a_fenced_loop_is():
    head = rr.format_report(_report()).splitlines()[0]
    assert head.endswith("fenced loops bb.5 (loops that hold manual code: the compiler moves nothing out of them)")
    # An error head stays one short line.
    with pytest.raises(rr.RegionError, match=r"fenced loops bb.5\n"):
        rr.check_report(dict(_report(), status="violation", violations=[{"check": "one-block", "message": "x"}]))
