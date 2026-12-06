# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""What a lock error says changed in the key of a region: the arch, the signature, a constant."""

import hashlib
import re

import pytest
from test_region_report import KEY, LISTING, _report

from flydsl.compiler import region_report as rr

SIG, OTHER_SIG = "aaaaaaaa", "bbbbbbbb"


@pytest.fixture
def kernel_file(tmp_path, monkeypatch):
    for name in ("FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / "my_kernel.py"
    path.write_text("# kernel\n")
    return path


def _regions(kernel_file, config="", signature=SIG):
    # As the compiler makes it (config_digest): a digest of the text the lock keeps beside the section.
    constants = hashlib.sha256(config.encode()).hexdigest()[:8] if config else ""
    spec = f"{signature}-{constants}" if constants else signature
    return {3: rr.RegionInfo("mma", lock=True, kernel_file=str(kernel_file), spec=spec, config=config)}


def _refused(kernel_file, monkeypatch, report, regions):
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "compare")
    with pytest.raises(rr.RegionError, match="has no section") as exc:
        rr.check_locks(report, regions)
    return str(exc.value)


def _changed(kernel_file, monkeypatch, locked, now, report=None):
    rr.check_locks(_report(), _regions(kernel_file, **locked), update=True)
    text = _refused(kernel_file, monkeypatch, report or _report(), _regions(kernel_file, **now))
    return text.split("what changed in the key: ", 1)[1].split(". ", 1)[0]


def test_a_changed_constant_is_named_with_both_values(kernel_file, monkeypatch):
    changed = _changed(kernel_file, monkeypatch, {"config": "order=(1, 2)"}, {"config": "order=(2, 1)"})
    assert changed == "the constant order (locked (1, 2), now (2, 1))"


def test_a_new_constant_is_named_with_its_value(kernel_file, monkeypatch):
    changed = _changed(kernel_file, monkeypatch, {"config": "order=(1, 2)"}, {"config": "depth=3, order=(1, 2)"})
    assert changed == "a new constant depth=3"


def test_a_constant_that_is_gone_is_named_with_its_locked_value(kernel_file, monkeypatch):
    changed = _changed(kernel_file, monkeypatch, {"config": "depth=3, order=(1, 2)"}, {"config": "order=(1, 2)"})
    assert changed == "the constant depth is gone (locked 3)"


def test_a_changed_signature_is_named_with_both_digests(kernel_file, monkeypatch):
    changed = _changed(kernel_file, monkeypatch, {}, {"signature": OTHER_SIG})
    assert changed == f"the kernel's signature (digest locked {SIG}, now {OTHER_SIG})"


def test_another_arch_is_named_and_the_cure_is_an_update(kernel_file, monkeypatch):
    rr.check_locks(_report(), _regions(kernel_file), update=True)
    report = _report()
    report["arch"] = "gfx950"
    text = _refused(kernel_file, monkeypatch, report, _regions(kernel_file))
    new_key = f"{KEY.replace('gfx942', 'gfx950')}#{SIG}"
    assert re.search(
        re.escape(f"[{new_key}] has no section in {rr.lock_file(kernel_file)} (")
        + r"\d+ lines to lock\)"
        + re.escape(
            f"; the file locks this region for other arches: {KEY}#{SIG}. what changed in the key: the arch "
            "(locked gfx942, now gfx950). fix: write it with FLYDSL_REGION_LOCK=update"
        ),
        text,
    ), text


def test_a_long_value_is_named_without_its_values(kernel_file, monkeypatch):
    long, longer = repr(tuple(range(20))), repr(tuple(range(21)))
    changed = _changed(kernel_file, monkeypatch, {"config": f"table={long}"}, {"config": f"table={longer}"})
    assert changed == "the constant table"
    assert rr._key_changes(f"k/r@a#{SIG}-1", f"k/r@a#{SIG}-2", "n=1", f"n={'7' * 40}") == [
        f"the constant n (locked 1, now {'7' * 40})"
    ], "40 characters are still short"


def test_constants_without_their_text_are_named_by_digest():
    # A section written by hand keeps no text of its constants.
    assert rr._key_changes(f"k/r@a#{SIG}-22222222", f"k/r@a#{SIG}-11111111", "", "order=(2, 1)") == [
        "the constants (digest locked 11111111, now 22222222)"
    ]
    assert rr._key_changes(f"k/r@a#{SIG}", f"k/r@a#{SIG}-11111111", "order=(1, 2)", "") == [
        "the constant order is gone (locked (1, 2))"
    ]


def test_the_nearest_section_is_the_one_compared():
    others = [f"k/r@gfx950#{SIG}-11111111", f"k/r@gfx942#{OTHER_SIG}-11111111", f"k/r@gfx942#{SIG}-22222222"]
    assert rr._nearest_key(f"k/r@gfx942#{SIG}-11111111", others) == f"k/r@gfx942#{SIG}-22222222"
    assert rr._nearest_key(f"k/r@gfx942#{SIG}-11111111", others[:2]) == others[1], "the same arch first"


def test_an_update_note_says_what_changed_in_the_key(kernel_file, capsys):
    rr.check_locks(_report(), _regions(kernel_file, config="order=(1, 2)"), update=True)
    capsys.readouterr()
    rr.check_locks(_report(), _regions(kernel_file, config="order=(2, 1)"))
    told = capsys.readouterr().err
    assert "had no section for 1 region of this build" in told
    assert ". what changed in the key: the constant order (locked (1, 2), now (2, 1)). The key of a section" in told
    assert "which is not part of the key; FLYDSL_REGION_LOCK=compare refuses a missing section" in told


def test_a_section_that_no_longer_matches_says_the_key_is_the_same(kernel_file):
    regions = _regions(kernel_file, config="order=(1, 2)")
    rr.check_locks(_report(), regions, update=True)
    changed = list(LISTING)
    changed[4] = changed[4].replace("v_add", "v_sub")
    with pytest.raises(rr.RegionError) as exc:
        rr.check_locks(_report(listing=changed), regions)
    lines = str(exc.value).split("\n")
    at = next(i for i, line in enumerate(lines) if line.endswith(f" no longer matches {rr.lock_file(kernel_file)}:"))
    second = lines[at + 1]
    assert second == (
        "  the key is the same (signature, constants and arch did not change), so the difference comes from the "
        "region's source, the compile hints or the compiler"
    )
