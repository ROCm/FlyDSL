"""``lock="digest"``: a lock that keeps one sha256 line per part, and the lock format that holds it."""

import re
import warnings
from pathlib import Path

import pytest
from test_region_report import KEY, LISTING, _branch_report, _report, _swap

from flydsl.compiler import region_report as rr

REPO = Path(__file__).resolve().parents[2]
DIGEST = re.compile(r"= digest sha256:[0-9a-f]{64} lines=\d+ waits=\d+ nops=\d+ copies=\d+")


@pytest.fixture
def kernel_file(tmp_path, monkeypatch):
    monkeypatch.delenv("FLYDSL_REGION_LOCK", raising=False)
    monkeypatch.delenv("FLYDSL_REGION_REPORT", raising=False)
    path = tmp_path / "my_kernel.py"
    path.write_text("# kernel\n")
    return path


def _regions(kernel_file, lock="digest"):
    return {3: rr.RegionInfo("mma", lock=lock, kernel_file=str(kernel_file))}


def _branch_regions(kernel_file):
    return {
        3: rr.RegionInfo("epi", lock="digest", kernel_file=str(kernel_file)),
        4: rr.RegionInfo("sum", lock=True, kernel_file=str(kernel_file), compiler="check"),
    }


def _branch(kernel_file, **changes):
    return rr.name_report(_branch_report(**changes), _branch_regions(kernel_file))


def test_a_digest_lock_holds_one_line_per_part_and_passes_on_the_same_code(kernel_file):
    rr.check_locks(_report(), _regions(kernel_file), update=True)
    section = rr.read_lock(rr.lock_file(kernel_file))[KEY]
    assert len(section) == 2 and section[0] == ": 0" and DIGEST.fullmatch(section[1])
    # What lock=True compares: the lines without those the compiler added.
    assert section[1].endswith(f" lines={len(LISTING)} waits=1 nops=1 copies=0")
    assert rr.lock_file(kernel_file).read_text().startswith(f"# FlyDSL region lock, format {rr.LOCK_FORMAT}.")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert rr.check_locks(_report(), _regions(kernel_file)) == []


def test_one_changed_line_in_a_digest_part_is_an_error_that_names_the_part(kernel_file):
    rr.check_locks(_report(), _regions(kernel_file), update=True)
    changed = list(LISTING)
    changed[4] = changed[4].replace("v_add", "v_sub")
    with pytest.raises(rr.RegionError) as exc:
        rr.check_locks(_report(listing=changed), _regions(kernel_file))
    text = str(exc.value)
    assert f"[{KEY}] no longer matches" in text
    assert (
        "part 0: differs from the digest the lock holds (5 lines locked, 5 now), and a digest keeps no lines." in text
    )
    assert (
        "fix: to see the lines, lock the region with lock=True and rewrite the lock with FLYDSL_REGION_LOCK=update"
        in text
    )
    # The lock keeps no text of the code, so the error shows none.
    assert "v_sub_u32" not in text
    # An order change is one too, and a part that lost a line says how many it has now.
    with pytest.raises(rr.RegionError, match=r"part 0: differs from the digest .*\(5 lines locked, 5 now\)"):
        rr.check_locks(_report(listing=_swap(0, 3)), _regions(kernel_file))
    with pytest.raises(rr.RegionError, match=r"part 0: differs from the digest .*\(5 lines locked, 4 now\)"):
        rr.check_locks(_report(listing=LISTING[:4]), _regions(kernel_file))


def test_an_edited_digest_line_fails_too(kernel_file):
    rr.check_locks(_report(), _regions(kernel_file), update=True)
    lock = rr.lock_file(kernel_file)
    text = lock.read_text()
    digest = re.search(r"sha256:([0-9a-f]{64})", text).group(1)
    lock.write_text(text.replace(digest, digest[:-1] + ("1" if digest[-1] == "0" else "0")))
    with pytest.raises(rr.RegionError, match="part 0: differs from the digest the lock holds"):
        rr.check_locks(_report(), _regions(kernel_file))


def test_a_changed_count_of_what_the_compiler_added_in_a_digest_part_warns_without_lines(kernel_file):
    rr.check_locks(_report(), _regions(kernel_file), update=True)
    # The same counts at other places: a digest keeps no places.
    moved = _report(padding=((1, "s_waitcnt lgkmcnt(0)"), (3, "s_nop 1")))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert rr.check_locks(moved, _regions(kernel_file)) == []
    assert moved["regions"][0]["locked"] == {"waits": 1, "nops": 1, "copies": 0}
    fewer = _report(padding=((1, "s_waitcnt lgkmcnt(0)"),))
    with pytest.warns(rr.RegionWarning) as caught:
        assert rr.check_locks(fewer, _regions(kernel_file)) == []
    (text,) = [str(w.message) for w in caught]
    assert text.startswith("region lock: what the compiler added changed;"), text
    assert f"[{KEY}] what the compiler added changed (2 locked, 1 now):\n  nops: 1 locked, 0 now\n" in text, text
    assert "s_nop" not in text and "s_waitcnt" not in text, "a digest keeps no lines, and the warning shows none"
    assert fewer["regions"][0]["added_changes"] == ["nops: 1 locked, 0 now"]


def test_a_digest_line_without_counts_is_read_and_gains_them_on_an_update(kernel_file):
    rr.check_locks(_report(), _regions(kernel_file), update=True)
    lock = rr.lock_file(kernel_file)
    text = lock.read_text()
    old = re.sub(r" waits=\d+ nops=\d+ copies=\d+\n", "\n", text)
    assert old != text
    lock.write_text(old)
    fewer = _report(padding=((1, "s_waitcnt lgkmcnt(0)"),))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert rr.check_locks(fewer, _regions(kernel_file)) == []
    assert "locked" not in fewer["regions"][0] and "added_changes" not in fewer["regions"][0]
    assert lock.read_text() == old, "a check writes nothing"
    with pytest.raises(rr.RegionError, match=r"part 0: differs from the digest the lock holds \(5 lines locked"):
        rr.check_locks(_report(listing=_swap(0, 3)), _regions(kernel_file))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert rr.check_locks(_report(), _regions(kernel_file), update=True) == []
    assert lock.read_text() == text


def test_only_the_changed_part_of_a_region_of_several_parts_is_named(kernel_file):
    rr.check_locks(_branch(kernel_file), _branch_regions(kernel_file), update=True)
    sections = rr.read_lock(rr.lock_file(kernel_file))
    epi = sections["gemm_kernel_0/epi@gfx942"]
    assert [line for line in epi if line.startswith(": ")] == [": 0", ": 0.then.0", ": 0.else.0", ": 1", ": 1+1"]
    assert sum(1 for line in epi if DIGEST.fullmatch(line)) == 5
    # Each region has its own kind of lock: the nested one keeps its text.
    assert "v_add_u32_e64 v20, v2, v0" in sections["gemm_kernel_0/sum@gfx942"]
    assert rr.check_locks(_branch(kernel_file), _branch_regions(kernel_file)) == []
    changed = _branch(kernel_file, then=("ds_read_b128 v[4:7], v1", "v_add_u32_e32 v9, v4, v1"))
    with pytest.raises(rr.RegionError) as exc:
        rr.check_locks(changed, _branch_regions(kernel_file))
    assert re.findall(r"part ([\w.+]+): differs from the digest", str(exc.value)) == ["0.then.0"]


def test_a_part_the_lock_lacks_is_shown_as_a_digest_with_the_way_to_see_its_lines(kernel_file):
    rr.check_locks(_branch(kernel_file), _branch_regions(kernel_file), update=True)
    lock = rr.lock_file(kernel_file)
    # The lock of a version of the region without its last part.
    lock.write_text(re.sub(r": 1\+1\n= digest [^\n]*\n", "", lock.read_text(), count=1))
    with pytest.raises(rr.RegionError) as exc:
        rr.check_locks(_branch(kernel_file), _branch_regions(kernel_file))
    text = str(exc.value)
    assert "part 1+1: is new: the lock has no such part (1 lines)" in text
    assert "s_barrier" not in text
    assert sum(1 for line in text.splitlines() if line.startswith("+") and DIGEST.search(line)) == 1
    assert (
        "a digest lock keeps no lines, so the parts are shown as digests. fix: to see the lines, lock the region with "
        "lock=True and rewrite the lock with FLYDSL_REGION_LOCK=update" in text
    )


def test_a_digest_part_with_fewer_lines_opens_with_the_hoist(kernel_file):
    rr.check_locks(_branch(kernel_file), _branch_regions(kernel_file), update=True)
    report = _branch_report(then=("v_add_u32_e32 v9, v4, v0",))
    then = next(e for e in report["regions"] if e["id"] == 3 and e["part"] == "0.then.0")
    then["order"]["removed"] = [{"pos": -1, "k": 4, "asm": "", "ir": "load", "by": "hoisted"}]
    with pytest.raises(rr.RegionError) as exc:
        rr.check_locks(rr.name_report(report, _branch_regions(kernel_file)), _branch_regions(kernel_file))
    text = str(exc.value)
    assert "part 0.then.0: differs from the digest the lock holds (2 lines locked, 1 now)" in text
    assert "hoist=True took 1 instruction" in text
    # One line more is no instruction that left the loop.
    more = _branch_report(then=("ds_read_b128 v[4:7], v1", "v_add_u32_e32 v9, v4, v0", "v_mov_b32_e32 v9, 1"))
    then = next(e for e in more["regions"] if e["id"] == 3 and e["part"] == "0.then.0")
    then["order"]["removed"] = [{"pos": -1, "k": 4, "asm": "", "ir": "load", "by": "hoisted"}]
    with pytest.raises(rr.RegionError) as exc:
        rr.check_locks(rr.name_report(more, _branch_regions(kernel_file)), _branch_regions(kernel_file))
    assert "hoist=True" not in str(exc.value)


def test_a_lock_written_with_text_is_compared_with_a_digest_and_the_other_way(kernel_file):
    # lock=True and lock="digest" lock the same code: switching between them needs no update.
    rr.check_locks(_report(), _regions(kernel_file, lock=True), update=True)
    assert rr.check_locks(_report(), _regions(kernel_file)) == []
    with pytest.raises(rr.RegionError, match="no longer matches"):
        rr.check_locks(_report(listing=_swap(0, 3)), _regions(kernel_file))
    rr.check_locks(_report(), _regions(kernel_file), update=True)
    assert rr.check_locks(_report(), _regions(kernel_file, lock=True)) == []
    with pytest.raises(rr.RegionError, match="part 0: differs from the digest the lock holds"):
        rr.check_locks(_report(listing=_swap(0, 3)), _regions(kernel_file, lock=True))


def test_a_lock_of_format_3_is_read_compared_and_kept_by_an_update(kernel_file):
    rr.check_locks(_report(), _regions(kernel_file, lock=True), update=True)
    lock = rr.lock_file(kernel_file)
    old = lock.read_text().replace(f"format {rr.LOCK_FORMAT}.", "format 3.", 1)
    old = re.sub(r" lds_waves=\d+", "", old) + "\n[other_kernel_0/epi@gfx942]\n: 0\nv_mov_b32_e32 v%0, 1\n"
    lock.write_text(old)
    assert rr.check_locks(_report(), _regions(kernel_file, lock=True)) == []
    with pytest.raises(rr.RegionError, match="no longer matches"):
        rr.check_locks(_report(listing=_swap(0, 3)), _regions(kernel_file, lock=True))
    # Format 3 is this format without digests: an update keeps what it held.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rr.check_locks(_report(), _regions(kernel_file), update=True)
    sections = rr.read_lock(lock)
    assert sections["other_kernel_0/epi@gfx942"] == [": 0", "v_mov_b32_e32 v%0, 1"]
    assert DIGEST.fullmatch(sections[KEY][1])
    assert lock.read_text().startswith(f"# FlyDSL region lock, format {rr.LOCK_FORMAT}.")


def test_the_tool_compares_a_digest_section_with_a_report():
    lines = rr.section_lines(_report(), 3)
    locked = rr.digest_section(lines)
    assert rr.digest_section(locked) == locked
    assert rr.diff_section(locked, lines) == []
    [change] = rr.diff_section(locked, rr.section_lines(_report(listing=_swap(0, 3)), 3))
    assert change.startswith("part 0: differs from the digest the lock holds (5 lines locked, 5 now)")


def _tree_locks():
    return sorted(REPO.glob("examples/**/*.regions.lock")) + sorted(REPO.glob("tests/**/*.regions.lock"))


def test_the_tree_has_locks_to_go_round():
    assert _tree_locks(), "no lock file in the tree: the round trip shows nothing"


@pytest.mark.parametrize("path", _tree_locks(), ids=lambda path: path.name)
def test_every_lock_of_the_tree_reads_writes_and_digests_round(path, tmp_path):
    sections = rr.read_lock(path)
    comments = {key: "\n".join(lines) for key, lines in rr._read_comments(path).items()}
    assert sections
    again = tmp_path / "again.regions.lock"
    rr._write_lock(again, sections, comments)
    assert rr.read_lock(again) == sections
    assert {key: "\n".join(lines) for key, lines in rr._read_comments(again).items()} == comments
    digests = {key: rr.digest_section(lines) for key, lines in sections.items()}
    small = tmp_path / "digest.regions.lock"
    rr._write_lock(small, digests, comments)
    assert rr.read_lock(small) == digests
    for key, lines in sections.items():
        # A digest stands for the text it was made of, and one changed line is not that text.
        assert rr.diff_section(digests[key], lines) == []
        compared = [i for i, line in enumerate(lines) if line[:1] not in ":=@~"]
        if not compared:
            # A section locked as a digest has no line left to change; it is its own digest.
            assert digests[key] == lines
            continue
        edited = list(lines)
        edited[compared[-1]] += " 1"
        [change] = rr.diff_section(digests[key], edited)
        assert re.match(r"part [\w.+]+: differs from the digest the lock holds", change)
