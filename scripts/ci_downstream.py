# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""The part of ci_downstream.sh that runs inside the downstream container."""

import importlib.metadata as metadata
import itertools
import os
import re
import shutil
import sys
import xml.etree.ElementTree as ET

# pytest gives every file that fails to collect this JUnit message.
COLLECTION_FAILURE = "collection failure"
# What two runs of one failure spell differently: object addresses, and the
# number of pytest's temporary directory.
VOLATILE = (
    (re.compile(r"0x[0-9a-fA-F]{9,}"), "0x..."),
    (re.compile(r"(/pytest-of-[^/\s]+/pytest-)\d+"), r"\1N"),
)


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
    """The failed tests of a JUnit report, as ``{test: ((kind, message), ...)}``.

    A test has one entry per phase that failed: its body and its teardown are
    two test cases of the same name.
    """
    try:
        cases = list(ET.parse(path).iter("testcase"))
    except (OSError, ET.ParseError):
        return {}
    found = {}
    for case in cases:
        for node in case:
            if node.tag not in ("failure", "error"):
                continue
            message = node.get("message") or ""
            if message == COLLECTION_FAILURE:
                # The cause is the last line of the body, the exception.
                message += ": " + ((node.text or "").strip().splitlines() or [""])[-1].strip()
            for pattern, stable in VOLATILE:
                message = pattern.sub(stable, message)
            found.setdefault(f"{case.get('classname')}::{case.get('name')}", []).append((node.tag, message))
    return {test: tuple(sorted(phases)) for test, phases in found.items()}


def rerun_args(report):
    """Print the pytest options that rerun the failed tests of ``report``, and nothing else."""
    kinds = {message.startswith(COLLECTION_FAILURE) for phases in failures(report).values() for _, message in phases}
    if kinds == {True}:
        # No test failed, only files failed to collect: --last-failed would then run every test.
        print("--collect-only")
    else:
        print("--last-failed --last-failed-no-failures none")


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
            wheel, stock = (
                "\n".join(f"{kind}: {message}" for kind, message in phases).splitlines()
                for phases in (with_wheel[test], with_stock[test])
            )
            for a, b in itertools.zip_longest(wheel, stock, fillvalue="(no further failure)"):
                if a != b:
                    print(f"  - with the CI wheel: `{a}`")
                    print(f"  - with the image's FlyDSL: `{b}`")
                    break
        sys.exit(1)


if __name__ == "__main__":
    commands = {"save": save, "restore": restore, "rerun-args": rerun_args, "compare": compare}
    commands[sys.argv[1]](*sys.argv[2:])
