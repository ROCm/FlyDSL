# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""The part of ci_downstream.sh that runs inside the downstream container."""

import importlib.metadata as metadata
import itertools
import os
import shutil
import sys
import xml.etree.ElementTree as ET


def save(stock):
    """Copy the files of the installed FlyDSL under ``stock``, at their absolute paths."""
    try:
        files = metadata.files("flydsl")
    except metadata.PackageNotFoundError:
        files = None
    if not files:
        print("The image has no FlyDSL of its own to keep.")
        return
    for file in files:
        src = os.path.realpath(file.locate())
        if os.path.isfile(src):
            dst = stock + src
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
    print("Kept the image's FlyDSL", metadata.version("flydsl"))


def restore(stock):
    """Copy the files under ``stock`` back; existing directories keep their attributes."""
    for parent, _, names in os.walk(stock):
        target = parent[len(stock) :] or "/"
        os.makedirs(target, exist_ok=True)
        for name in names:
            shutil.copy2(os.path.join(parent, name), os.path.join(target, name))
    print("Restored the image's FlyDSL", metadata.version("flydsl"))


def failures(path):
    """The failed tests of a JUnit report, as ``{test: (kind, message)}``."""
    try:
        cases = list(ET.parse(path).iter("testcase"))
    except (OSError, ET.ParseError):
        return {}
    found = {}
    for case in cases:
        for kind in ("failure", "error"):
            node = case.find(kind)
            if node is not None:
                found[f"{case.get('classname')}::{case.get('name')}"] = (kind, node.get("message") or "")
    return found


def annotate(level, message):
    print(f"::{level}::{message}", file=sys.stderr)


def compare(report, stock_report):
    """Fail unless every test that failed with the CI wheel fails the same way with the image's FlyDSL.

    Writes a Markdown summary to stdout and the annotations to stderr.
    """
    with_wheel, with_stock = failures(report), failures(stock_report)
    if not with_wheel:
        annotate("error", "pytest reported failed tests, but its JUnit report names none")
        sys.exit(1)
    # Only the same failure is excused. A test that passes, is skipped or is not
    # reached with the image's FlyDSL, or fails there in another way, may well be
    # broken by the wheel.
    ours = sorted(test for test, failure in with_wheel.items() if with_stock.get(test) != failure)
    theirs = sorted(set(with_wheel) - set(ours))
    if theirs:
        title = f"{len(theirs)} test(s) fail the same way with the image's own FlyDSL: not counted against the CI wheel"
        annotate("warning", title)
        print(f"### {title}\n")
        print(*(f"- `{test}`" for test in theirs), sep="\n")
        print()
    if ours:
        title = f"{len(ours)} test(s) fail with the FlyDSL CI wheel and not, or not the same way, with the image's own"
        annotate("error", title)
        print(f"### {title}\n")
        for test in ours:
            print(f"- `{test}`")
            if test not in with_stock:
                print("  - with the image's FlyDSL: did not fail")
                continue
            # Kind and message, down to the first line that differs.
            wheel, stock = (f"{kind}: {message}".splitlines() for kind, message in (with_wheel[test], with_stock[test]))
            for a, b in itertools.zip_longest(wheel, stock, fillvalue=""):
                if a != b:
                    print(f"  - with the CI wheel: `{a}`")
                    print(f"  - with the image's FlyDSL: `{b}`")
                    break
        sys.exit(1)


if __name__ == "__main__":
    {"save": save, "restore": restore, "compare": compare}[sys.argv[1]](*sys.argv[2:])
