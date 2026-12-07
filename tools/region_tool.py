#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""region_tool.py: one entry to the region tools, one subcommand per task.

    python3 tools/region_tool.py SUBCOMMAND [ARGS...]
    python3 tools/region_tool.py SUBCOMMAND --help      # the options of the tool that does the task

Each subcommand runs one tool beside this file with ARGS, as the table ROWS below says; the tools stay
runnable on their own, and a tool called directly behaves as it always has. The entry adds two things:

- `lift-structured` without --oplist gets one: the entry has LLVM write the instruction list of the arch
  into --out as machine-op-list-<arch>.tsv (the name asm2raw.py and asm2region.py use) and passes --oplist.
- One exit status: 0 when what was asked was done and every check asked for passed; 2 a usage error;
  1 anything else the tool ends with (a refusal, a failed check, a difference; its text is printed).
"""

import argparse
import contextlib
import importlib
import os
import sys
from typing import NamedTuple, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # the tools are beside this file

PROG = "region_tool.py"


class Row(NamedTuple):
    name: str  # the subcommand
    tool: str  # the script beside this file that does the task
    forward: Optional[Tuple[str, ...]]  # put in front of ARGS for the tool's main(); None: done by the entry
    task: str
    takes: str  # the input


ROWS = (
    Row("lift-region", "asm2region.py", (), 'lift a fragment of assembly into a compiler="check" region',
        "llvm-objdump -d text, a hotloop.py listing, or a code object"),
    Row("lift-kernel", "asm2raw.py", (), 'lift the kernels of a code object one to one into compiler="none" regions',
        "a code object (.co, .hsaco)"),
    Row("lift-structured", "asm2kernel.py", ("lift",),
        "experimental: lift a whole kernel into blocks, regions and FlyDSL control flow",
        "a code object, or llvm-objdump -d text"),
    Row("verify", "asm2raw.py", ("--check",), "lift a code object one to one, compile it and compare the two",
        "a code object (.co, .hsaco)"),
    Row("compare", "region_compare.py", (), "what manual regions have more or less of than the compiler's build",
        "two region reports, or a command after --"),
    Row("report", "region_report.py", (), "print region reports, compare them with a region lock",
        "region reports (files or directories of *.regions.json)"),
    Row("oplist", "asm2raw.py", None, "write the machine-instruction list of an arch into a file",
        "--arch ARCH and the file to write"),
)  # fmt: skip
BY_NAME = {row.name: row for row in ROWS}

EXPERIMENTAL = (
    "region_tool.py: lift-structured is experimental: the compiler regenerates the control flow, so instruction "
    "identity with the original is not guaranteed. accept: compare the rebuilt kernel with the original before "
    "relying on it"
)


def listing() -> str:
    """The subcommands by task, as --help and a usage error print them."""
    width = max(len(row.name) for row in ROWS)
    lines = [f"usage: {PROG} SUBCOMMAND [ARGS...]   ({PROG} SUBCOMMAND --help: its options)", "", "subcommands:"]
    lines += [f"  {row.name:<{width}}  {row.task} ({row.tool}; input: {row.takes})" for row in ROWS]
    return "\n".join(lines) + "\n"


@contextlib.contextmanager
def _named(prog: str, sub: Optional[str]):
    """The usage lines of the tool say ``prog``: its first parser, and with ``sub`` that subparser of it."""
    init, add = argparse.ArgumentParser.__init__, argparse._SubParsersAction.add_parser
    first = [True]

    def named_init(self, *args, **kwargs):
        if first[0] and not args and "prog" not in kwargs:
            kwargs["prog"] = prog
        first[0] = False
        init(self, *args, **kwargs)

    def named_add(self, name, **kwargs):
        if name == sub:
            kwargs.setdefault("prog", prog)
        return add(self, name, **kwargs)

    argparse.ArgumentParser.__init__, argparse._SubParsersAction.add_parser = named_init, named_add
    try:
        yield
    finally:
        argparse.ArgumentParser.__init__, argparse._SubParsersAction.add_parser = init, add


def _status(call) -> int:
    """0, 2 or 1 for what ``call`` returns or exits with; the text of a SystemExit is printed."""
    try:
        code = call()
    except SystemExit as stop:
        code = stop.code
        if code is not None and not isinstance(code, int):
            print(code, file=sys.stderr)
            return 1
    if not code:
        return 0
    return 2 if code == 2 else 1


def _write_list(arch: str, path: str, llvm: Optional[str]) -> Optional[str]:
    """Have LLVM write the instruction list of ``arch`` to ``path`` (asm2raw.py's way); the reason when it cannot."""
    import asm2raw

    tools = asm2raw.find_tools(llvm)
    try:
        asm2raw.make_list(tools, arch, path)
    except asm2raw.subprocess.CalledProcessError as err:
        return f"{tools['llc']}: " + ((err.stderr or "").strip().splitlines() or ["it failed"])[-1]
    except (OSError, RuntimeError) as err:
        return f"{tools['llc']}: {err}"
    return None


def _oplist(argv) -> int:
    ap = argparse.ArgumentParser(prog=f"{PROG} oplist", description=BY_NAME["oplist"].task)
    ap.add_argument("file", help="the file to write (a .tsv)")
    ap.add_argument("--arch", required=True, help="the target, such as gfx942")
    ap.add_argument("--llvm", help="LLVM install with the fly.mir.raw extension (default: $MLIR_PATH, $REF_LLVM)")
    a = ap.parse_args(argv)
    if os.path.dirname(a.file):
        os.makedirs(os.path.dirname(a.file), exist_ok=True)
    why = _write_list(a.arch, a.file, a.llvm)
    if why:
        print(
            f"region_tool.py oplist: no instruction list for {a.arch} was written ({why}). fix: give --llvm DIR, "
            "an LLVM install built with the fly-machine-op extension, or set REF_LLVM to one",
            file=sys.stderr,
        )
        return 1
    print(f"{a.file}: the machine-instruction list of {a.arch}")
    return 0


class _Parsed(Exception):
    def __init__(self, namespace):
        super().__init__()
        self.namespace = namespace


def _with_oplist(module, args):
    """ARGS of `lift-structured` with --oplist: the given one, or the list written into --out for the arch.

    The tool's own parser reads ARGS behind a stand-in --oplist (a given one comes later and wins), so the listing,
    --out and --arch are what the tool will see; a usage error or --help ends here, said by the tool.
    None: no listing, or the list could not be written (said)."""
    parse = argparse.ArgumentParser.parse_args

    def parsed(self, *a, **k):
        raise _Parsed(parse(self, *a, **k))

    argparse.ArgumentParser.parse_args = parsed
    try:
        module.main(["lift", "--oplist", os.devnull, *args])
    except _Parsed as got:
        a = got.namespace
    finally:
        argparse.ArgumentParser.parse_args = parse
    if a.oplist != os.devnull:
        return list(args)
    if not os.path.isfile(a.listing):
        print(
            f"region_tool.py lift-structured: {a.listing}: no such file, the code object or listing. fix: give the "
            "path of an existing file",
            file=sys.stderr,
        )
        return None
    try:
        arch = module.A.codeobject.lifter_arch(a.listing, a.arch)
    except ValueError:
        return list(args)  # the tool says why
    path = os.path.join(a.out, f"machine-op-list-{arch}.tsv")
    if not os.path.exists(path):
        os.makedirs(a.out, exist_ok=True)
        why = _write_list(arch, path, None)
        if why:
            print(
                f"region_tool.py lift-structured: no --oplist was given and no instruction list for {arch} was "
                f"written ({why}). fix: give --oplist FILE, or set REF_LLVM to an LLVM install built with the "
                "fly-machine-op extension",
                file=sys.stderr,
            )
            return None
    return [*args, "--oplist", path]


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("-h", "--help"):
        print(__doc__.split("\n\n")[0] + "\n\n" + listing(), end="")
        return 0
    if not argv or argv[0] not in BY_NAME:
        said = f"unknown subcommand {argv[0]!r}" if argv else "no subcommand"
        print(f"{PROG}: {said}. fix: give one of the subcommands below\n\n{listing()}", end="", file=sys.stderr)
        return 2
    row, args = BY_NAME[argv[0]], argv[1:]
    if row.forward is None:
        return _status(lambda: _oplist(args))
    module = importlib.import_module(os.path.splitext(row.tool)[0])
    sub = row.forward[0] if row.forward and not row.forward[0].startswith("-") else None

    prog = f"{PROG} {row.name}"

    def run():
        forwarded = args
        if row.name == "lift-structured":
            print(EXPERIMENTAL, file=sys.stderr)
            with _named(prog, sub):
                forwarded = _with_oplist(module, args)
            if forwarded is None:
                return 1
        with _named(prog, sub):
            return module.main([*row.forward, *forwarded])

    return _status(run)


if __name__ == "__main__":
    sys.exit(main())
