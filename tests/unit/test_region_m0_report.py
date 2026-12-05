"""``regions[].m0`` and the M0 copy in front of an LDS load: the report line, and a ``~`` line of the lock."""

import re
import warnings

import pytest
from test_region_report import _report

from flydsl.compiler import region_report as rr

LOAD = "llvm.amdgcn.raw.ptr.buffer.load.lds"
WRITE = "llvm.amdgcn.fly.mir.se.i32"


def _lds_report(copies=1, m0=True):
    """Two LDS loads; the author writes M0 once, and the compiler copies it again in front of the second load."""
    listing = [
        ("s_mov_b32 m0, s6", WRITE),
        ("buffer_load_dword v1, s[8:11], 0 offen lds", LOAD),
        *[("s_mov_b32 m0, s6", LOAD)] * copies,
        ("buffer_load_dword v1, s[8:11], 0 offen offset:256 lds", LOAD),
        ("v_add_u32_e32 v20, s4, v12", "add"),
    ]
    report = _report(listing=[asm for asm, _ir in listing])
    region = report["regions"][0]
    for rec, (_asm, ir) in zip(region["listing"], listing):
        rec["ir"] = ir
    if m0:
        region["m0"] = {"written": 1, "recopied": copies}
    return report


@pytest.fixture
def kernel_file(tmp_path, monkeypatch):
    monkeypatch.delenv("FLYDSL_REGION_LOCK", raising=False)
    monkeypatch.delenv("FLYDSL_REGION_REPORT", raising=False)
    path = tmp_path / "my_kernel.py"
    path.write_text("# kernel\n")
    return path


@pytest.mark.parametrize("m0", [True, False], ids=["m0=", "without m0="])
@pytest.mark.parametrize("kind", ["values", "literal", "check"])
def test_the_m0_copy_of_a_load_is_what_the_compiler_added(m0, kind):
    lines = rr.section_lines(_lds_report(m0=m0), 3, kind)
    m0_lines = [line for line in lines if "m0" in line]
    # The author's write is locked; the copy in front of the second load is the compiler's.
    assert m0_lines[0].startswith("s_mov_b32 m0, s")
    assert m0_lines[1] == "~ s_mov_b32 m0, s6"
    assert len(m0_lines) == 2


def test_the_report_says_how_often_m0_was_written_and_copied_again():
    text = rr.format_report(_lds_report())
    assert "m0: 1 written by write_m0(), 1 copied again by the compiler" in text
    assert "m0: 1 written by write_m0(), 0 copied again by the compiler" in rr.format_report(_lds_report(copies=0))
    # A region without m0= has no such line.
    assert "written by write_m0()" not in rr.format_report(_lds_report(m0=False))
    # Nor one whose M0 nobody wrote and nobody copied.
    quiet = _lds_report(copies=0)
    quiet["regions"][0]["m0"] = {"written": 0, "recopied": 0}
    assert "written by write_m0()" not in rr.format_report(quiet)
    listed = rr.format_report(_lds_report(), listing=True).splitlines()
    assert any(line.split()[:3] == [rr._COPY_MARK, "2", "s_mov_b32"] for line in listed), "the copy is marked"


def test_a_lock_holds_when_the_compiler_copies_m0_again_or_not(kernel_file):
    regions = {3: rr.RegionInfo("mma", lock=True, kernel_file=str(kernel_file))}
    rr.check_locks(_lds_report(copies=1), regions, update=True)
    assert rr.check_locks(_lds_report(copies=1), regions) == []
    # What the compiler adds is told, not compared.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert rr.check_locks(_lds_report(copies=0), regions) == []
    assert any("what the compiler added changed" in str(w.message) for w in caught)
    # The author's write is compared.
    moved = _lds_report()
    moved["regions"][0]["listing"][0]["ir"] = LOAD
    with pytest.raises(rr.RegionError, match="no longer matches"):
        rr.check_locks(moved, regions)


def test_a_changed_m0_constant_of_a_plain_load_is_a_lock_error(kernel_file):
    """The constant is the only place the lock holds the load's LDS address: it is compared, not told."""

    def plain(address):
        report = _report(listing=[f"s_movk_i32 m0, {address}", "buffer_load_dword v1, s[8:11], 0 offen lds"])
        for rec in report["regions"][0]["listing"]:
            rec["ir"] = LOAD
        return report

    regions = {3: rr.RegionInfo("mma", lock=True, kernel_file=str(kernel_file))}
    rr.check_locks(plain("0x100"), regions, update=True)
    assert "s_movk_i32 m0, 0x100" in rr.read_lock(rr.lock_file(kernel_file))["gemm_kernel_0/mma@gfx942"]
    assert rr.check_locks(plain("0x100"), regions) == []
    with pytest.raises(rr.RegionError, match="no longer matches"):
        rr.check_locks(plain("0x200"), regions)


def test_the_rule_changes_no_lock_of_the_region_mode_examples():
    """The ~ rule takes only an ``s_mov_b32 m0, sN`` line; no lock of these examples compares one, so none changes."""
    from test_region_lock_digest import REPO

    # A lock of the values kind writes registers as s%N, which _M0_COPY (written for the asm) would not see.
    copy = re.compile(r"s_mov_b32 m0, s%?\d+")

    locks = sorted((REPO / "examples/experimental/region_modes").glob("*.regions.lock"))
    assert locks
    taken = {
        (path.name, key): line
        for path in locks
        for key, lines in rr.read_lock(path).items()
        for line in lines
        if not line.startswith("~") and copy.search(line)
    }
    assert taken == {}
