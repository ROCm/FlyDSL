# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""``run_arm.py --json``: compile one case and answer with one JSON result, also when the compile raises.

The compile is run_arm.py's own ``--compile-only`` run; this module only wraps it. stdout holds the JSON and
nothing else (every other line goes to stderr); ``<out>/compile.json`` holds the same. No result at all, stdout
empty: a compiler that aborts the process (an LLVM ERROR), and an --out that run_arm.py did not make.

An --out that an earlier run made is not deleted: it is renamed ``<out>.earlier-<n>`` (n = 1, 2, ..., the first
name free), stderr says so, and the key ``replaced`` describes that earlier run. Keys:

    ok          true when the compile passed, its lock with it, and (with --fail-on-warning) no RegionWarning
    failed      null, or why not: "compile", "lock", "warning", "arch"
    error       null, or the message of the failure (no traceback)
    case, arch, out
    replaced    null, or the earlier run that --out held, now in <out>.earlier-<n>: {"code_object_sha256", "ok"}
                of that run. Its "ok" is the earlier run's; whether this run passed is the "ok" at the top. Last key.
    code_objects  {name: {file, bytes, sha256}}
    hotloop     {listing, whole_function, counts}: the hot loop, or the whole function of a kernel without a loop
    report      {files: [*.regions.json], text: report.txt, the text tools/region_report.py prints}
    lock        {verdict, lines}: "none" (no locked region), "match", "written" (a lock file or section was written,
                nothing compared for it), "differs", "missing" (FLYDSL_REGION_LOCK=compare and no file or section
                for a region, none differing)
    warnings    the RegionWarning texts of the compile
    unscoped_lds_loads  {"integer": n, "m0": n}: the loads into LDS of manual regions that have no alias scope,
                summed by cause over ``regions[].unscoped_lds_loads`` of the reports (all 0 when they hold none).
                "integer": the address was made from an integer. "m0": the address came from fx.rocdl.write_m0; the
                compiler adds no wait for a later LDS read of the loaded data, so that wait is the author's

Exit status: 0 ok; 1 a failed result (printed all the same); 2 usage.
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import time
import traceback
import warnings
from pathlib import Path

RESULT = "compile.json"
LDS_LOAD_CAUSES = ("integer", "m0")
REPORT_TEXT = "report.txt"
# Python hides these by default; "always" (needed to see each RegionWarning) would print them from every library.
_QUIET = (ResourceWarning, DeprecationWarning, PendingDeprecationWarning, ImportWarning)


class _Tee(io.TextIOBase):
    """stderr as it is, and a copy of it: the lock lines of a compile are only printed there."""

    def __init__(self, stream):
        self.stream, self.copy = stream, io.StringIO()

    def write(self, text):
        self.copy.write(text)
        return self.stream.write(text)

    def flush(self):
        self.stream.flush()


def _usage(ap, a):
    if a.time or a.save_output:
        ap.error("--json compiles only, so no --time and no --save-output. fix: drop them, or drop --json")


def _keep_earlier(path):
    """Rename the folder of an earlier run to the first free ``<path>.earlier-<n>``; returns the new path.

    A caller that gives the same --out again still has the outputs of the run before: its listing and code object
    are what the new ones are compared with.
    """
    n = 1
    while True:
        kept = path.with_name(f"{path.name}.earlier-{n}")
        try:
            kept.mkdir()  # claims the name, also against a run started at the same time
        except FileExistsError:
            n += 1
            continue
        path.replace(kept)  # an empty directory is replaced by a rename on POSIX
        return kept


def _take_out(out):
    """Make ``out`` free for this run: ``(path, what it held)``; only a folder run_arm.py made is moved aside."""
    if out is None:
        path = Path(tempfile.mkdtemp(prefix="run_arm-", dir=Path.cwd()))
        path.rmdir()  # run_arm.py makes it
        return path, None
    path = Path(out).resolve()
    if not path.exists():
        return path, None
    if not (path / "whoami.json").is_file():
        raise SystemExit(
            f"run_arm: {path} exists and run_arm.py did not make it (no whoami.json), so --json does not replace "
            "it. fix: give --out a new path, or the folder of an earlier run_arm.py run"
        )
    earlier = None
    for name in (RESULT, "result.json"):
        try:
            earlier = json.loads((path / name).read_text())
            break
        except (OSError, ValueError):
            continue
    if earlier is None:
        replaced = {"code_object_sha256": None, "ok": None}
    elif "code_objects" in earlier:
        replaced = {
            "code_object_sha256": {n: c.get("sha256") for n, c in (earlier.get("code_objects") or {}).items()},
            "ok": earlier.get("ok", True),  # run_arm.py writes result.json only for a compile that passed
        }
    else:
        replaced = {"code_object_sha256": None, "ok": earlier.get("ok")}
    kept = _keep_earlier(path)
    was = {True: "passed", False: "failed"}.get(replaced["ok"], "left no result")
    print(
        f'run_arm: --out {path} held an earlier run, which {was}; it is kept as {kept}. "replaced" in the result '
        'describes that run; this run\'s own result is the "ok" at the top. accept: delete the earlier folder when '
        "it is no longer needed",
        file=sys.stderr,
    )
    return path, replaced


def _inner_argv(argv, out):
    """run_arm.py's arguments for its own compile-only run: --json, --fail-on-warning and --expect-arch are ours."""
    inner, skip = [], False
    for arg in argv:
        if skip:
            skip = False
            continue
        if arg in ("--json", "--fail-on-warning", "--compile-only"):
            continue
        if arg in ("--out", "--expect-arch"):
            skip = True
            continue
        if arg.startswith(("--out=", "--expect-arch=")):
            continue
        inner.append(arg)
    return inner + ["--compile-only", "--out", str(out)]


def _message(exc):
    if isinstance(exc, SystemExit):
        return exc.code if isinstance(exc.code, str) else f"run_arm.py exited with {exc.code}"
    if type(exc).__name__ == "RegionError":
        return str(exc)  # its text names the region and the cure; the lock verdict is read from its first line
    return f"{type(exc).__name__}: {exc}"


def _reports(out, started):
    """The region reports this compile wrote: its own folder, or the one FLYDSL_REGION_REPORT named."""
    folder = Path(os.environ.get("FLYDSL_REGION_REPORT") or out / "regions")
    found = sorted(p for p in folder.glob("*.regions.json") if p.stat().st_mtime >= started)
    if not found:
        return None
    lines = []
    try:
        from flydsl.compiler import region_report as rr

        for path in found:
            report = rr.load_report(path)
            if any("added" not in region for region in report["regions"]):
                rr.name_report(report)  # a report LLVM wrote, not one a compile kept
            lines.append(f"== {path}\n" + rr.format_report(report))
    except Exception as exc:  # the result is still given; the text says why it is short
        lines.append(f"the reports could not be printed: {_message(exc)}")
    text = out / REPORT_TEXT
    text.write_text("\n".join(lines))
    return {"files": [str(p) for p in found], "text": str(text)}


def _lock(reports, lock_lines, error):
    if error and error.startswith("region lock check failed"):
        lines = error.splitlines()
        # Under FLYDSL_REGION_LOCK=compare a region with no file or section fails the same check as one that differs.
        # Each finding starts "[key] "; only when every one of them is a missing section is the verdict "missing".
        # What the compiler added is a note that rides along with the errors, not a difference of the region.
        found = [x for x in lines if x.startswith("[") and "] " in x and "] what the compiler added changed" not in x]
        missing = bool(found) and all("] has no section in " in line for line in found)
        compare = os.environ.get("FLYDSL_REGION_LOCK", "") == "compare"
        return {"verdict": "missing" if compare and missing else "differs", "lines": lines}
    if lock_lines:
        return {"verdict": "written", "lines": lock_lines}
    locked = False
    for path in (reports or {}).get("files", ()):
        try:
            locked |= any(r.get("lock_key") for r in json.loads(Path(path).read_text()).get("regions", ()))
        except (OSError, ValueError):
            continue
    return {"verdict": "match" if locked and not error else "none", "lines": []}


def _unscoped_lds_loads(reports):
    sums = dict.fromkeys(LDS_LOAD_CAUSES, 0)
    for path in (reports or {}).get("files", ()):
        try:
            regions = json.loads(Path(path).read_text()).get("regions") or ()
        except (OSError, ValueError, AttributeError):
            continue
        for region in regions:
            for item in (region.get("unscoped_lds_loads") or ()) if isinstance(region, dict) else ():
                if isinstance(item, dict) and item.get("cause") in sums and isinstance(item.get("loads"), int):
                    sums[item["cause"]] += item["loads"]
    return sums


def run(ap, a, argv, run_arm_main):
    """``run_arm.py --json``: returns the exit status after printing the one JSON result."""
    _usage(ap, a)
    out, replaced = _take_out(a.out)
    stdout, stderr = sys.stdout, _Tee(sys.stderr)
    started = time.time() - 1  # file times are coarser than the clock on some file systems
    error, failed = None, None
    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(sys.stderr):
        warnings.simplefilter("always")
        sys.stderr = stderr
        try:
            run_arm_main(_inner_argv(argv, out))
        except (Exception, SystemExit) as exc:
            error, failed = _message(exc), "compile"
            if not isinstance(exc, SystemExit) and type(exc).__name__ != "RegionError":
                traceback.print_exc()  # an unexpected failure keeps its traceback, on stderr only
        finally:
            sys.stderr = stderr.stream
    region_warnings = []
    for w in caught:
        if issubclass(w.category, _QUIET):
            continue
        print(warnings.formatwarning(w.message, w.category, w.filename, w.lineno), end="", file=sys.stderr)
        if w.category.__name__ == "RegionWarning":
            region_warnings.append(str(w.message))
    lock_lines = [
        line
        for line in stderr.copy.getvalue().splitlines()
        if line.startswith("region lock: ") or line.startswith("FLYDSL_REGION_LOCK=update is set")
    ]

    done = {}
    try:
        done = json.loads((out / "result.json").read_text())
    except (OSError, ValueError):
        pass
    hotloop = done.get("hotloop")
    arch = (hotloop or {}).get("arch")
    if done.get("code_objects") and arch is None:
        import hotloop as _hl

        arch = sorted({_hl.disassemble(c["file"])[0] for c in done["code_objects"].values()})[0]
    reports = _reports(out, started) if out.is_dir() else None
    lock = _lock(reports, lock_lines, error)
    if failed and lock["verdict"] in ("differs", "missing"):
        failed = "lock"
    if not failed and a.expect_arch and arch != a.expect_arch:
        failed, error = "arch", f"run_arm: the code object targets {arch}, expected {a.expect_arch}"
    if not failed and a.fail_on_warning and region_warnings:
        failed = "warning"
        error = f"{len(region_warnings)} RegionWarning(s) and --fail-on-warning. fix: cure each one (see warnings)"
    result = {
        "ok": failed is None,
        "failed": failed,
        "error": error,
        "case": a.case,
        "arch": arch,
        "out": str(out),
        "code_objects": done.get("code_objects", {}),
        "hotloop": (
            {
                "listing": str(out / "hotloop.lst"),
                "whole_function": hotloop.get("whole_function"),
                "counts": hotloop.get("counts"),
            }
            if hotloop
            else None
        ),
        "report": reports,
        "lock": lock,
        "warnings": region_warnings,
        "unscoped_lds_loads": _unscoped_lds_loads(reports),
        # Last, and apart from this run's keys: its "ok" is the earlier run's and was read as this run's.
        "replaced": replaced,
    }
    text = json.dumps(result, indent=1)
    if out.is_dir():
        (out / RESULT).write_text(text + "\n")
    stdout.write(text + "\n")
    return 0 if result["ok"] else 1
