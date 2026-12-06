# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Region report and region lock.

The region checker in LLVM never fails a compile. It writes one JSON report per
kernel; this module reads it, raises :class:`RegionError` for a region or a
manual-mode block that does not keep what the kernel source declares, prints the
report as tables, and maintains the region lock.

Report, one object per kernel::

    {"kernel": "gemm_kernel_0", "arch": "gfx942", "llvm": "...", "kernel_mode": "auto",
     "vgpr_budget": 256, "fenced_loops": ["bb.5"], "status": "ok", "plan": [], "violations": [],
     "relocated": ["'s_add_u32 ...' in bb.2 (getelementptr) was written in region 3 and is outside it"],
     "regions": [{"id": 3, "part": "0.then.0", "parent": 2, "mode": "manual", "compiler": "assist", "block": "bb.5",
                  "status": "ok" | "violation",
                  "order": {"result": "ok", "removed": [], "moved_out": [], "reordered": [],
                            "duplicated": [], "created": [{"pos": 17, "asm": "...", "by": "allocation"}]},
                  "plan": [{"kind": "cap", "vgprs": 72, "got": "v72 a0", "result": "honoured"}],
                  "violations": [{"check": "one-block", "message": "..."}],
                  "listing": [{"pos": 0, "k": 7, "asm": "ds_read_b128 v[30:33], v2", "defs": ["v[30:33]"],
                               "src": "...", "ir": "..."}],
                  "added_lines": [{"after_pos": 9, "asm": "s_waitcnt lgkmcnt(0)", "origin": "compiler", "for_pos": 10}],
                  "compiler_adds": false,
                  "findings": [{"kind": "wait", "pos": 10, "asm": "...", "would_add": "s_waitcnt lgkmcnt(0)"}],
                  "entry_added": [{"kind": "wait", "asm": "s_waitcnt vmcnt(0)"}],
                  "atom_calls": [{"op": "fx.copy", "src": "k.py:41", "ops": 1, "calls": 8}],
                  "unscoped_lds_loads": [{"src": "k.py:52", "loads": 4, "lds_variables": 2, "cause": "integer"}],
                  "unbounded_resources": [{"src": "k.py:60", "made": "k.py:44", "uses": 2}]}]}

``mode`` and ``compiler`` of an entry are the front end's words, ``"auto"`` /
``"manual"`` and ``"assist"`` / ``"check"`` (an auto region has no level and is
``"assist"``). LLVM writes one word for the two; :func:`load_report` is where
it becomes them, so a kept report and every reader of one see only these.

``status`` decides: any value but ``"ok"`` is a violation, and the items whose
``result`` is not ``"ok"`` / ``"honoured"`` say why. One result is neither: a
plan item that is ``"unchecked"`` was verified by nothing. In a kernel that has
a ``compiler="check"`` region it is a finding of the :class:`RegionError`; in
any other kernel the printed report lists it. A manual-mode block of a
kernel without regions is an entry without ``id``. Ids and tags are integers;
the front end owns their names and passes them in (:class:`RegionInfo`, ``tags``).

A region that holds a branch, a loop or another region is reported as its
**parts**, one entry per part with the same ``id``: a part is a stretch of one
basic block, named by its place in the control structure the kernel source wrote
(``0``, ``1``, ``0.then.0``, ``0.else.0``, ``1.loop.0``, ``0+1`` for the stretch
after a nested region). A nested region has entries of its own, with ``parent``.

``added_lines`` holds the waits and nops of a part. ``origin`` is ``"author"`` for
one the kernel source wrote and ``"compiler"`` for one LLVM added for the
instruction at ``for_pos``. LLVM recomputes its own for the final order and
registers; nothing here removes or weakens one. In a region declared with
``compiler="check"`` each one the compiler needs and the author did not write
is a finding that names the instruction it is for and what to write, with or
without a lock. ``hazards=`` of the region says what it becomes: a
:class:`RegionWarning` and the compile goes on (``"warn"``, the default), a
:class:`RegionError` (``"error"``; one in front of the first instruction in
straight-line code stays the warning), or nothing but its place in the report
(``"fix"``).

Under ``"fix"`` the compiler adds them: they are the ``added_lines`` records of
origin ``"compiler"``. Under ``"warn"`` and ``"error"`` a compiler that can
leave them out does, and its part says so with ``"compiler_adds": false`` (the
three last keys above are in such a part only). Its ``added_lines`` then holds the
author's alone. ``findings`` lists what the compiler needs and did not add,
each in front of the instruction at ``pos`` of the listing (the number of
instructions: behind the last one); ``would_add`` is one instruction or
several joined by ``"; "``. The binary of a compile that only warns is the
region as written, without them. ``entry_added`` is what the compiler added in
front of the region for its first instruction: that is pending from the code
before the region, and is the warning under ``"error"`` too. In a part that is
a block branching back to itself (``loop_block``) the code before the region
is the author's loop: an ``entry_added`` there is paid on every iteration and
follows ``hazards``. A region that begins such a block has none: what its
first instruction needs is pending from the end of the same block and is one
of its ``findings``. A part without ``compiler_adds`` is read from its
``added_lines`` whatever ``hazards`` says: there the compiler added what it needed.

A finding for an instruction with waits written directly in front of it that
are too weak names them: ``written`` lists those waits, in order, and
``merged`` is the one wait to write in their place. Replacing them gives the
code of ``"fix"`` at that place; ``would_add`` beside them would be one
instruction more. Where the compiler adds, it may merge two waits written next
to each other into one and tighten one that is too weak: the part then has
``rewritten``, one record for each such place with ``pos`` (the index in
``listing`` of the instruction the emitted wait stands in front of),
``written`` and ``emitted``; where nothing of the written waits is left in the
part, ``pos`` is -1 and ``emitted`` is empty. That is in the report and no
finding.

A region lock is the listing of a region kept in ``<kernel file>.regions.lock``
and compared on every compile. It compares the instruction order, opcodes,
immediates, the waits and nops the author wrote, and the registers the author
planned. A register nobody planned stands for a value: it is written
``<class>%<n>``, numbered by first appearance in the part, so the lock holds
which value feeds which instruction and not which register number the allocator
chose. What the compiler added, its waits and nops and its copies between
unplanned registers, is recorded on ``~`` lines: a change there is a
:class:`RegionWarning` with one line per change, since code in front of the
region can change it too; which registers such a copy uses is not compared. In a
compile that fails the lock these lines are part of the error.
``lock="literal"`` compares every register and every copy. ``lock="digest"``
keeps one line per part instead of its lines, the sha256 of what a ``lock=True``
part compares: a difference names the part, and what the compiler added is not
compared there.

``accesses`` counts the loads and stores of the kernel that reached the code
generator, per region and kind (``load.as1``). The front end counts what was
written (:func:`check_written`): a load it merged with an identical one, or
deleted because nothing reads it, is a violation in manual-mode code, as one
that LLVM removes is. ``occupancy`` holds the registers of the kernel and the
number of waves of it a SIMD holds; a lock records the registers and the waves
they allow in a comment line, and a compile whose registers allow another number
of waves fails the lock. What the LDS of one launch allows is not in the lock.
"""

import ast
import copy
import dataclasses
import difflib
import hashlib
import itertools
import json
import os
import re
import sys
import threading
import warnings
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

from ..utils import env
from ..utils.file import atomic_write
from .diagnostics import RAW_REJECTION_MARK, DSLCompileError, SourceFrame

__all__ = [
    "RegionError",
    "RegionWarning",
    "RegionInfo",
    "add_asked_waves",
    "canonical_listing",
    "check_complete",
    "check_locks",
    "check_padding",
    "check_placement_copies",
    "check_atom_calls",
    "check_lds_loads",
    "check_resources",
    "check_waves",
    "check_removed_mirs",
    "check_report",
    "check_written",
    "config_digest",
    "diff_listing",
    "diff_section",
    "enforce",
    "format_report",
    "load_report",
    "lock_file",
    "lock_key",
    "lock_lines",
    "name_refusals",
    "name_report",
    "raw_line",
    "raw_refusal",
    "raw_regions",
    "read_lock",
    "region_parts",
    "save_report",
    "section_lines",
    "warnings_last",
]

LOCK_SUFFIX = ".regions.lock"
LOCK_FORMAT = 4
# Read as well: format 3 has no digest part and no "lds_waves=", and is otherwise this format.
_LOCK_READ = (3, LOCK_FORMAT)
_PADDING_MARK = "~"
# In a printed listing only: a copy the compiler added, counted in the "copies" column.
_COPY_MARK = "c"
_PART_MARK = ":"
_PART_HEAD = re.compile(r"^part [^:]*: ")  # what diff_section puts before a change of a region of several parts
_KIND_MARK = "="
_NESTED_MARK = "@"
_LOCK_FIRST = f"# FlyDSL region lock, format {LOCK_FORMAT}"
_LOCK_FORMAT_LINE = re.compile(r"# FlyDSL region lock, format (\d+)")
_LOCK_HEADER = f"""\
{_LOCK_FIRST}. One section per locked region, one ": <part>" block per
# part of it, in the order of the part names. Checked on every compile; a
# difference is a RegionError. Rewrite with FLYDSL_REGION_LOCK=update.
# A register written <class>%<n> is one nobody planned: it stands for a value,
# numbered by first appearance in the part, so the lock holds which value feeds
# which instruction and not which register the allocator chose. Planned
# registers, and every register of a section marked "= check" or "= literal",
# are literal.
# Lines starting with "~" are what the compiler added when the lock was written:
# waits, nops and copies between unplanned registers. A change of them is a
# RegionWarning (a copy is compared without its register numbers); a change of the
# waves per SIMD that the registers of the kernel allow ("# occupancy:") is an error.
# A part of a region locked with lock="digest" is one line "= digest sha256:<hex>
# lines=<n> waits=<n> nops=<n> copies=<n>": the hash of the part's lines without
# the "~" ones, and how many "~" lines of each kind it had. A difference names the
# part; a change of the counts alone is a RegionWarning; lock=True shows the lines.
"""
# One line for the lines of a part of a lock="digest" region. A line without the counts of what the compiler
# added was written before they were kept: it is read, and its counts are not compared.
_DIGEST_LINE = re.compile(r"= digest sha256:[0-9a-f]{64} lines=(\d+)(?: waits=(\d+) nops=(\d+) copies=(\d+))?")
# A part locked as a digest that differs, with the counts of its lines then and now.
_DIGEST_CHANGE = re.compile(r"differs from the digest the lock holds \((\d+) lines locked, (\d+) now\)")
_ORDER_KINDS = (
    ("moved_out", "moved out of the region"),
    ("reordered", "reordered"),
    ("duplicated", "duplicated"),
    ("created", "created"),
)
# Arithmetic of a region written hoist=True that the compiler moved out of its loop: asked for, never a violation.
# The key is in the report only when the compile had the switch; "by" says where it went ("now in bb.3").
# A removed item with this "by" left the loop too and was merged with an identical instruction there, or deleted.
_HOISTED = "hoisted"
# Moved arithmetic that forms an address: the text of a "relocated" item names the IR opcode it was selected from,
# behind the block and, when that block holds a region, the part it holds ("in bb.6, the block of region 2 (").
_ADDRESS = re.compile(r"(?:' in bb\.\d+(?:, the block of [^(]*)?|^an instruction) \(getelementptr\b")
# A reader of a printed report meets the word nowhere else; an error head stays short.
_FENCED = " (loops that hold manual code: the compiler moves nothing out of them, except the arithmetic of a hoist=True region)"
# What the "order" column is a result of: printed under the summary table when a row has one.
_ORDER_SCOPE = (
    "order: of the instruction-level ops only; arithmetic between them is not checked and can be merged or emitted "
    "behind an op written after it"
)
# "s_wait_*" instructions that are the author's, not wait counters LLVM recomputes.
_AUTHORED_WAITS = ("s_wait_event", "s_wait_idle")
# A register token of the assembly text: v3, s[4:5], a[0:15].
_REG = re.compile(r"\b([vsa])(?:(\d+)|\[(\d+):(\d+)\])(?![\w\[])")


def _width(m: "re.Match") -> int:
    """Number of registers of a ``_REG`` match."""
    return 1 if m.group(2) else int(m.group(4)) - int(m.group(3)) + 1


# A register range of the register plan: v64-v79, s36, a0-a15.
_RANGE = re.compile(r"\b([vsa])(\d+)(?:-[vsa]?(\d+))?\b")
# A copy from one register to another, as register allocation adds and removes them.
_COPY = re.compile(r"^(?:s_mov_b32|s_mov_b64|v_mov_b32_e32|v_mov_b32_e64|v_mov_b64) (\S+), (\S+)$")
# The IR name of an instruction the author wrote as a machine instruction.
_AUTHOR_MI = "llvm.amdgcn.fly.mir"
# The "ir" of a removed record the front end adds: a pure fx.rocdl.mir that LLVM was never given.
_FRONT_MI = "rocdl.fly.mir"
# The first file and line of an MLIR location: in a call site, the line the op was written on.
_MLIR_LOC = re.compile(r'"([^"]+)":(\d+):\d+')
# The IR name of a register placement: an instruction selected for one is a copy into the place.
_PLACEMENT = "llvm.amdgcn.sched."
_RELOCATED = re.compile(r"was written in (?:part (\S+) of )?region (\d+) and is outside it")
_PART_WORDS = {"then": 0, "else": 1, "loop": 2}


class RegionError(DSLCompileError):
    """A region or a manual-mode block does not keep what the kernel source declares.

    Also what the code generator refused of a none region
    (``compiler="none"``): its text, with the line of the kernel source the
    instruction is written on.
    """

    def __init__(self, message: str, *, report: Optional[dict] = None, diagnostics: Optional[list] = None):
        super().__init__(message, diagnostics=diagnostics)
        self.report = report


class RegionWarning(RuntimeWarning):
    """The compiler needed a wait or nop that a ``compiler="check"`` region does not write; the compile goes on.

    Also what a switch (the ``region_mode`` hint, ``FLYDSL_REGION_MODE``) did
    that the kernel source does not say: it made a ``compiler="check"`` region
    ``"auto"``, or it names a region the compile does not have. And the notes
    of a region lock that ``FLYDSL_REGION_LOCK=update`` rewrote, and a change
    of only the waits, nops and copies the compiler added in a locked region.

    To make it an error: ``warnings.simplefilter("error", flydsl.RegionWarning)``
    in the script; for pytest, ``-W error::flydsl.RegionWarning`` or a
    ``filterwarnings`` entry; for a need of a ``compiler="check"`` region, also
    ``hazards="error"`` on the region. ``python -W`` and ``PYTHONWARNINGS``
    cannot name the category (they look it up before flydsl is imported, and
    ignore the option); ``error::RuntimeWarning`` there makes it an error
    together with every other ``RuntimeWarning``.
    """


_held = threading.local()


def _warn(text: str, stacklevel: int = 3) -> None:
    """Give a :class:`RegionWarning`, or keep it for the end of the :func:`warnings_last` block it is in."""
    held = getattr(_held, "texts", None)
    if held is None:
        warnings.warn(RegionWarning(text), stacklevel=stacklevel)
    else:
        held.append(text)


@contextmanager
def warnings_last():
    """Hold the :class:`RegionWarning` s of the checks in the block back to its end; none if the block raises.

    A launch may hold several kernels, and each is checked on its own. Around
    the checks of all of them, this makes the error of any kernel come before
    the warning of any other: a compile that fails gives no warning, so a
    filter that makes the warning an error cannot stand in front of an error.
    """
    outer = getattr(_held, "texts", None)
    _held.texts = texts = []
    try:
        yield
    finally:
        _held.texts = outer
    for text in texts:
        _warn(text, stacklevel=4)


@dataclass(frozen=True)
class RegionInfo:
    """What the front end knows about one region id of the report."""

    name: str
    #: ``True``: locked, unplanned registers compared as values. ``"literal"``:
    #: locked, every register and copy compared as emitted. ``"digest"``: locked
    #: as ``True`` compares, with one line per part kept in the file.
    lock: Union[bool, str] = False
    kernel_file: Optional[str] = None  # the lock lives in <kernel_file>.regions.lock
    #: The line of the region's ``with`` statement in ``kernel_file``; 0 if not known. Messages name the region
    #: with it, so it is no part of a lock key: an edit above the region moves it and keeps the lock.
    line: int = 0
    mode: str = "manual"  # "auto" or "manual"
    #: What the compiler still does in a manual region. ``"assist"``: the waits
    #: and nops it added are reported. ``"check"``: ``hazards`` says what each
    #: of them becomes, and the region is the one LLVM reports as ``"exact"``.
    #: An auto region is ``"assist"``: it has no level.
    compiler: str = "assist"
    #: What a wait or nop the compiler needed in a ``"check"`` region becomes:
    #: ``"warn"``, ``"error"`` or ``"fix"``, as the front end resolved it (not
    #: written, the default depends on the target). Not read for any other region.
    #: Whether the compiler added it is the report's to say, part by part
    #: (``compiler_adds``): under ``"fix"`` it always did.
    hazards: str = "warn"
    #: The switch, as a message names it, that sets the region to ``"auto"`` for
    #: this compile; empty if none does. A lock check that fails says so.
    switched: str = ""
    #: Identifies the specialisation of the kernel in the lock key, so two
    #: specialisations of one kernel that lock the same region do not collide:
    #: ``<signature digest>-<configuration digest>``.
    spec: str = ""
    #: The configuration the second half of ``spec`` stands for, as text for the lock file.
    config: str = ""
    #: Where each entry of the body of a ``compiler="none"`` region is written, and each of its binds and
    #: reads (``raw`` of its entry in the region table, :func:`raw_line`, :func:`_raw_value_line`): a
    #: finding and a value of the report are shown with their line.
    raw: Optional[Mapping[str, object]] = dataclasses.field(default=None, compare=False)
    #: ``{hint op: count}`` of the scheduling hints the trace dropped in the region's manual code.
    dropped_hints: Mapping[str, int] = dataclasses.field(default_factory=dict, compare=False)


def config_digest(values: Mapping[str, object]) -> Tuple[str, str]:
    """``(digest, text)`` of the plain constants a kernel was built with.

    ``values`` are the closure variables of the kernel function. Numbers,
    booleans, strings, ``None`` and tuples, lists and dicts of them count;
    anything else (a function, a tensor, a module) is not configuration. Two
    kernels made by one factory with different arguments differ here and not in
    their signature.
    """

    def plain(value):
        if value is None or isinstance(value, (bool, int, float, str, bytes)):
            return True
        if isinstance(value, (tuple, list, frozenset)):
            return all(plain(v) for v in value)
        if isinstance(value, dict):
            return all(isinstance(k, str) and plain(v) for k, v in value.items())
        return False

    items = [f"{name}={values[name]!r}" for name in sorted(values) if plain(values[name])]
    text = ", ".join(items)
    return hashlib.sha256(text.encode()).hexdigest()[:8], text


def _padding_kind(asm: str) -> Optional[str]:
    """``"wait"`` or ``"nop"`` for an instruction LLVM recomputes, else ``None``."""
    mnemonic = asm.split(None, 1)[0] if asm.strip() else ""
    if mnemonic == "s_nop":
        return "nop"
    if mnemonic.startswith("s_waitcnt") or (mnemonic.startswith("s_wait_") and mnemonic not in _AUTHORED_WAITS):
        return "wait"
    return None


def _norm(asm: str) -> str:
    return " ".join(asm.split())


# --------------------------------------------------------------------------- #
# Parts
# --------------------------------------------------------------------------- #


def _part_key(name: Optional[str]):
    """Sort key of a part name: a stretch after a nested region follows its block, then the arms."""
    key = []
    for token in (name or "0").split("."):
        number, _, stretch = token.partition("+")
        if number.isdigit():
            key.append((2, int(number)))
            if stretch.isdigit():
                key.append((0, int(stretch)))
        else:
            key.append((1, _PART_WORDS.get(token, 9)))
    return key


def region_parts(report: dict) -> Dict[int, List[dict]]:
    """The entries of every region, ``{id: [parts in the order of their names]}``."""
    parts: Dict[int, List[dict]] = {}
    for entry in report["regions"]:
        if entry.get("id") is not None:
            parts.setdefault(entry["id"], []).append(entry)
    return {rid: sorted(entries, key=lambda e: _part_key(e.get("part"))) for rid, entries in parts.items()}


# --------------------------------------------------------------------------- #
# A none region
# --------------------------------------------------------------------------- #
#
# A region declared with compiler="none" is emitted as written. It is no entry of "regions": what the code
# generator read of it is under "raw", with "mode": "manual", "compiler": "none" as the front end's words:
#
#     "raw": {"id": 1, "name": "count", "mode": "manual", "compiler": "none", "instructions": 5, "bytes": 20,
#             "launch_registers": ["s4"], "undefined_reads": [], "written": ["s5", "scc"],
#             "highest_vgpr": -1, "highest_agpr": -1, "highest_sgpr": 5,
#             "descriptor": {"vgprs": {"value": 1, "from": "code"}, ...}, "occupancy": 8,
#             "findings": [{"pass": "...", "kind": "wait", "pos": 5, "asm": "...", "would_add": "s_waitcnt vmcnt(0)",
#                           "src": "kernel.py:12"}],
#             "finding_count": 1, "finding_counts": {"wait": 1}, "not_applied": ["..."]}
#
# A finding is what a pass of the compiler would have added, a wait or a nop, and did not: it is in the report
# and nothing else, neither a warning nor an error. "finding_count" and "finding_counts" are counted here from
# "findings", whatever the kinds are. One kind is not something left out: "tail" is the code the compiler
# emitted behind a region that does not end the program, which the region runs into. "pos" numbers the
# instructions of the region from 0, and "src" is the line of the kernel source the instruction is written on.
# A key this reader does not know stays in the entry as LLVM wrote it.
#
# The none regions of a kernel with other code are a list of such objects under "raw_regions", in place of "raw".
# What describes the kernel (launch registers, undefined reads, descriptor, occupancy) is not in them, and a
# region that is left at its end has no "tail". Each can have, with "src" added to every record of the first two:
#
#     "bound": [{"reg": "s80", "value": 0, "src": "kernel.py:9"}],  "read": [{"reg": "v101", "value": 0, "src": ...}],
#     "saved": ["exec"],
#     "edge": [{"pass": "amdgpu-fly-mir-raw", "kind": "save", "where": "front", "asm": "s_mov_b64 s[90:91], exec"}]
#
# "bound" and "read" are the registers a value goes into the region in and comes out of it in; "value" numbers
# the binds, and the reads, of the region from 0. "saved" is what of exec and mode the compiler saves in front
# of the region and restores behind it, and "edge" every instruction it added at one of the two ends, in the
# order of the code; its kinds ("save", "restore") are not a closed list.

#: The key of the one object of a kernel that is one ``compiler="none"`` region, and the key of the list of
#: the objects of the none regions of a kernel with other code. A report has one of the two.
_RAW_KERNEL, _RAW_REGIONS = "raw", "raw_regions"
#: The keys of such an object that only a region inside other code has.
_RAW_BOUND, _RAW_READ, _RAW_SAVED, _RAW_EDGE = "bound", "read", "saved", "edge"


def raw_regions(report: Mapping[str, object]) -> Dict[int, dict]:
    """What the report says about each ``compiler="none"`` region, ``{region id: entry}``.

    The one reader of the two keys LLVM writes it under: one object for a
    kernel that is one such region, a list of objects for the regions of a
    kernel with other code. Both come out in one shape.
    """
    entries = []
    for key in (_RAW_KERNEL, _RAW_REGIONS):
        found = report.get(key)
        entries.extend(found if isinstance(found, list) else [found])
    return {entry["id"]: entry for entry in entries if isinstance(entry, dict) and "id" in entry}


def raw_line(table: Mapping[str, object], item: Optional[int] = None, pos: Optional[int] = None) -> Tuple[str, int]:
    """``(file, line)`` of the statement that wrote one entry of the body of a ``compiler="none"`` region.

    ``table`` is ``raw`` of the region's entry in the region table. LLVM
    numbers the body in two ways, both from 0. ``item`` counts every entry,
    labels included: a refusal made while the body is read. ``pos`` counts the
    instructions only: the report and every later refusal; a ``pos`` that is
    the number of instructions is behind the last one and gets its line.
    Without a number, or with one the table does not have, the line is the one
    of the ``with`` statement.
    """
    items = table["items"]
    where = None
    if item is not None:
        where = items[item] if 0 <= item < len(items) else None
    elif pos is not None and pos >= 0:
        labels = set(table.get("labels") or ())
        instructions = [entry for number, entry in enumerate(items) if number not in labels]
        where = instructions[min(pos, len(instructions) - 1)] if instructions else None
    file, line = where or table["region"]
    return table["files"][file], line


def _raw_value_line(table: Mapping[str, object], key: str, number: object) -> Optional[Tuple[str, int]]:
    """``(file, line)`` of the ``r.bind`` or the ``r.read`` of a ``compiler="none"`` region, ``None`` if it has none.

    ``table`` is ``raw`` of the region's entry in the region table. Under
    ``key``, ``"bound"`` or ``"read"``, it lists the binds, or the reads, of
    the region in the order they are written, each with its register and its
    line; a region without them has no such key. ``number`` counts them from
    0, as ``value`` of the report does.
    """
    entries = table.get(key) or ()
    if not isinstance(number, int) or not 0 <= number < len(entries):
        return None
    file, line = entries[number]["line"]
    return table["files"][file], line


def _finding_counts(findings: Sequence[Mapping[str, object]]) -> Dict[str, int]:
    """How many findings there are of each kind, in the order the kinds first appear. Any kind counts."""
    counts: Dict[str, int] = {}
    for finding in findings:
        kind = str(finding.get("kind", "?"))
        counts[kind] = counts.get(kind, 0) + 1
    return counts


#: The finding kind of an instruction the compiler emitted behind a none region. Every other
#: kind is something the compiler would have added and did not.
_TAIL_KIND = "tail"

# What a refusal of LLVM says about a none region: the function, the region, and the entry
# of its body or the instruction it is about (the two numberings of raw_line).
_RAW_FUNCTION = re.compile(r"\bin function (\S+) ")
_RAW_REGION = re.compile(r"\braw region (\d+)\b")
_RAW_PLACE = re.compile(r"\b(item|pos) (\d+)\b")
# A value the region binds, and the register of a read of the region.
_RAW_VALUE = re.compile(r"\bvalue (\d+)\b")
_RAW_REGISTER = r"[vsa](?:\d+|\[\d+:\d+\])"
_RAW_READ_OF = re.compile(rf"\b(?:the read of|read from) ({_RAW_REGISTER})|\b({_RAW_REGISTER}) is read twice")
# The exit of a region over which the code reaches a read at a place.
_RAW_EXIT = re.compile(r"\bexit (\d+)\b")
# A region as a text names it by its number: the one the text is about, or another region of the kernel.
_RAW_NUMBERED = re.compile(r"\b((?:raw )?region) (\d+)\b")
#: The mark of a text of LLVM about an instruction written on values that it rejected: such a text may name
#: a none region as what is in the way.
_RAW_OUTSIDE_MARK = "fly.mir: "
#: Texts of LLVM's that end without a cure, and the cure a relayed one gets. LLVM's own texts stay as they are.
_LLVM_CURES = (
    (
        "' takes no alias scopes: they are for an instruction that reads or writes LDS",
        "fix: leave alias= out of this call",
    ),
    (
        "' needs the alias scope of the LDS it writes, not only the scopes it does not alias",
        "fix: name the scope of the LDS it writes in the first list of alias=(scopes, noalias), or leave alias= out",
    ),
    (
        "' is kept as written, but no result of it is used and the instruction would be removed",
        "fix: use a result of it, or drop the call",
    ),
    ("' is kept as written but is not in the emitted code", "fix: use a result of it, or drop the call"),
)
#: The end of LLVM's text of a none region that reads m0 behind other code that writes it: a cure without "fix:".
_LLVM_M0_CURE = ": write m0 in the raw region that reads it, or take that code out of the kernel"
#: LLVM calls a region of compiler="none" a raw region.
_LLVM_RAW_WORD = re.compile(r"\braw (regions?)\b")
_NONE_WORD = re.compile(r"\bnone (regions?)\b")
#: The number a text of LLVM gives the first value a region binds: as the report and the region table, from 0.
_RAW_VALUE_BASE = 0
#: The text of LLVM for a region inside other code that ends the program, and the note for the only region of a
#: kernel that is written with ``preserves=``: that, or code outside the region, makes it a region inside other code.
_RAW_ENDS_PROGRAM = "('S_ENDPGM'): a raw region inside other code cannot end the program"
#: The note of a text about a read at a place that fits several reads: every one of them, none taken for the one.
_RAW_READS_NOTE = "the text does not say which read of {register} it is about: the one at {reads}"
#: The two shapes of a loop of regions that the compiler takes only through a block of its own, named as
#: ``tools/asm2raw_split.py`` names them where it refuses to cut a kernel so.
RAW_TWO_EXIT_BLOCKS, RAW_TWO_ENTRIES = "two exit blocks", "two entries"
# The end of a text about a read behind such a block. LLVM gives the block its name: the first one of a shape has
# the name alone, another one something behind it.
_RAW_OWN_BLOCK = re.compile(r", the block (%(loop\.exit\.guard|irr\.guard)\S*)$")
#: The note of such a text, by the name of the block: the shape of the loop the block stands for.
_RAW_OWN_BLOCK_NOTES = {
    "loop.exit.guard": (
        RAW_TWO_EXIT_BLOCKS + ": a loop of regions leaves for two places; the compiler leaves such a loop through "
        "a block of its own ({block}), and a read cannot stand behind it"
    ),
    "irr.guard": (
        RAW_TWO_ENTRIES + ": a loop of regions is entered at two of them; the compiler enters such a loop through "
        "a block of its own ({block}), and a read cannot stand behind it"
    ),
}
_RAW_PRESERVES_NOTE = (
    'region "{name}" is a region inside other code because it is written with preserves=({written}). If the '
    "region is meant to be the whole kernel, leave preserves= out and write nothing outside it; otherwise end the "
    "region in front of S_ENDPGM"
)


def _raw_bound_number(value: int) -> int:
    """The number of a bind in the report and the region table for ``value K`` of a text of LLVM."""
    return value - _RAW_VALUE_BASE


def raw_refusal(records: Sequence[object], kernels: Optional[Mapping[str, dict]], hint=None) -> "RegionError":
    """The :class:`RegionError` for what LLVM refused of a ``compiler="none"`` region.

    ``records`` are LLVM's diagnostics, which keep their text, and ``kernels``
    is the region table of the compile (``backend.region_kernels``). Each
    record gets the line of the kernel source it is about: the function LLVM
    names selects the kernel, ``raw region N`` the region, and the rest of the
    text what of the region (:func:`_raw_refusal_line`). LLVM knows a region
    by its number: a note says which region of the kernel source that is
    (:func:`_name_regions`). ``hint`` maps a text to one more line, the
    compile hint to change, or to ``None``.
    """
    name_refusals(records, kernels, hint)
    return RegionError("LLVM refused a none region", diagnostics=list(records))


def name_refusals(records: Sequence[object], kernels: Optional[Mapping[str, dict]], hint=None) -> None:
    """Give each text of LLVM that names a ``compiler="none"`` region its line and the name of the region.

    The one place that does it, for :func:`raw_refusal` and for the error of
    any other text: one about other code (:data:`_RAW_OUTSIDE_MARK`) that says
    ``raw region N`` gets the name and, if it came without a place, the line
    of the ``with`` statement of that region. A text about a read behind a
    block the compiler makes for a loop (:data:`_RAW_OWN_BLOCK`) gets a note
    that names the shape of the loop. Every other record is left as it came.
    """
    for record in records:
        mark = next((mark for mark in (RAW_REJECTION_MARK, _RAW_OUTSIDE_MARK) if mark in record.message), None)
        if mark is None:
            continue  # another diagnostic of the same run: it keeps the place it came with
        # A record relayed before is read as it came, so that it gets no note twice.
        record.message = _llvm_word(record.message)
        record.notes = [_llvm_word(note) for note in record.notes]
        text = record.message.partition(mark)[2]
        function = _RAW_FUNCTION.search(record.message)
        entries = _raw_entries(kernels or {}, function and function.group(1))
        tables = {rid: entry["raw"] for rid, entry in entries.items() if entry.get("raw")}
        region = _RAW_REGION.search(text)
        reads = []
        if mark != RAW_REJECTION_MARK:
            table = tables.get(int(region.group(1))) if region else None
            if table is None:
                continue  # about other code alone
            record.chain = record.chain or [SourceFrame(*raw_line(table))]
        else:
            # Without a number the text is about the kernel: its region, if it has one such region.
            table = tables.get(int(region.group(1))) if region else next(iter(tables.values()), None)
            kernel = _raw_kernel(kernels or {}, function and function.group(1))
            reads = _place_reads(kernel or {}, int(region.group(1)) if region else None, text)
            if len(reads) == 1:
                record.chain = [SourceFrame(*reads[0][1:])]
            elif table is not None and (region or len(tables) == 1):
                # Also for a text that fits several reads at places: the region that leads to them.
                record.chain = [SourceFrame(*_raw_refusal_line(table, text))]
        # The names first: the other notes are about the regions they name.
        record.notes[:0] = [name for name in _name_regions(text, entries) if name not in record.notes]
        own = _RAW_OWN_BLOCK.search(text) if mark == RAW_REJECTION_MARK else None
        if own:
            shape = _RAW_OWN_BLOCK_NOTES[own.group(2)].format(block=own.group(1))
            if shape not in record.notes:
                record.notes.append(shape)
        if len(reads) > 1:
            listed = " or the one at ".join(f'place "{place}" ({file}:{line})' for place, file, line in reads)
            which = _RAW_READS_NOTE.format(register=_raw_read_register(text), reads=listed)
            if which not in record.notes:
                record.notes.append(which)
        # The only region of the kernel, without a bind or a read: its preserves= alone may be what keeps it
        # from being the whole kernel (the table does not say whether the kernel has other statements: the note
        # names both).
        alone = table and len(entries) == 1 and not table.get("bound") and not table.get("read")
        if alone and table.get("preserves") and _RAW_ENDS_PROGRAM in text:
            (entry,) = entries.values()
            names = [f'"{name}"' for name in table["preserves"]]
            written = ", ".join(names) + ("," if len(names) == 1 else "")
            because = _RAW_PRESERVES_NOTE.format(name=entry["name"], written=written)
            if because not in record.notes:
                record.notes.append(because)
        note = hint(record.message) if hint and mark == RAW_REJECTION_MARK else None
        if note and note not in record.notes:
            record.notes.append(note)
    _relay_cures(records)


def _relay_cures(records: Sequence[object]) -> None:
    """Each text of LLVM in ``records`` in the words of the front end, with a cure where LLVM gives none.

    Last, as the texts are read above in LLVM's words. A record of another
    diagnostic is left as it came.
    """
    for record in records:
        if not any(mark in record.message for mark in (RAW_REJECTION_MARK, _RAW_OUTSIDE_MARK)):
            continue
        text = record.message.rstrip()
        if _LLVM_M0_CURE in text:
            text = text.replace(
                _LLVM_M0_CURE, ". fix:" + _LLVM_M0_CURE[1:].replace(" that code", " the instruction in quotes")
            )
        cure = next((cure for said, cure in _LLVM_CURES if said in text), None)
        if cure and "fix:" not in text:
            text = f"{text.rstrip('.')}. {cure}"
        record.message = _none_word(text)
        record.notes = [_none_word(note) for note in record.notes]


def _none_word(text: str) -> str:
    """A text of LLVM's in the word of the front end: a region of compiler="none" is a none region."""
    # "code that is no none region" would not read: it is the code outside them.
    text = text.replace("code that is no raw region", "code outside the none regions")
    return _LLVM_RAW_WORD.sub(r"none \1", text)


def _llvm_word(text: str) -> str:
    """A text :func:`_none_word` relayed, back in the words of LLVM, which the reads of a text expect."""
    text = text.replace("code outside the none regions", "code that is no raw region")
    return _NONE_WORD.sub(r"raw \1", text)


def _raw_refusal_line(table: Mapping[str, object], text: str) -> Tuple[str, int]:
    """``(file, line)`` of what a refusal names of the region whose ``raw`` in the region table is ``table``.

    ``item K`` or ``pos P`` is an entry of its body (:func:`raw_line`),
    ``value K`` the bind of that value, and ``the read of R``, ``read from
    R`` or ``R is read twice`` the read of that register. A text with none of
    them, or with one the table does not have, is about the region and gets
    the line of its ``with`` statement.
    """
    place = _RAW_PLACE.search(text)
    if place:
        return raw_line(table, **{place.group(1): int(place.group(2))})
    value, read = _RAW_VALUE.search(text), _RAW_READ_OF.search(text)
    line = None
    if value:
        line = _raw_value_line(table, _RAW_BOUND, _raw_bound_number(int(value.group(1))))
    elif read:
        register = read.group(1) or read.group(2)
        numbers = [n for n, entry in enumerate(table.get(_RAW_READ) or ()) if entry.get("reg") == register]
        # Of two reads of one register the second is the one too many.
        line = _raw_value_line(table, _RAW_READ, numbers[-1] if numbers else None)
    return line or raw_line(table)


def _raw_read_register(text: str) -> Optional[str]:
    """The register of the read a text is about (``the read of R``, ``read from R``, ``R is read twice``)."""
    read = _RAW_READ_OF.search(text)
    return (read.group(1) or read.group(2)) if read else None


def _place_reads(kernel: Mapping[str, object], number: Optional[int], text: str) -> List[Tuple[str, str, int]]:
    """``(place, file, line)`` of each read at a place (``fx.place``) that a refusal may be about.

    The text names the register and, as ``number``, the region whose number
    the read carries: the first of the regions that reach its place. Where
    the text says ``exit K``, it is an exit of the region named last in front
    of it: if that exit leads to a place with such a read, the read is the
    one there. What is left is every read the text fits, in the order
    written: nothing in the text says which of them it is. A kernel without a
    place has none.
    """
    register, places = _raw_read_register(text), kernel.get("places")
    if not register or not places:
        return []
    found = places["places"]
    if number is not None:
        found = [place for place in found if place["reached"][:1] == [number]]
    found = [place for place in found if any(entry["reg"] == register for entry in place["reads"])]
    exit_ = _RAW_EXIT.search(text)
    of = _RAW_REGION.findall(text[: exit_.start()]) if exit_ else ()
    if of:
        raw = next((entry.get("raw") for entry in kernel["regions"] if entry["id"] == int(of[-1])), None) or {}
        exits = raw.get("exits") or ()
        if int(exit_.group(1)) < len(exits):
            found = [place for place in found if place["name"] == exits[int(exit_.group(1))]["place"]] or found
    return [
        (place["name"], places["files"][entry["line"][0]], entry["line"][1])
        for place in found
        for entry in place["reads"]
        if entry["reg"] == register
    ]


def _name_regions(text: str, entries: Mapping[int, Mapping[str, object]]) -> List[str]:
    """``raw region 3 is the region "tail"`` for each region a text of LLVM names by a number, each number once.

    The one place that says which region of the kernel source a number is,
    for a refusal and for a line of the check of the report. ``entries`` are
    the regions of the kernel the text is about, each with its ``name``: a
    number that is none of them gets no line.
    """
    notes: Dict[int, str] = {}
    for words, number in _RAW_NUMBERED.findall(text):
        entry = entries.get(int(number))
        if entry is not None:
            notes.setdefault(int(number), f'{words} {number} is the region "{entry["name"]}"')
    return list(notes.values())


def _raw_entries(kernels: Mapping[str, dict], function: Optional[str]) -> Dict[int, Mapping[str, object]]:
    """``{region id: its table entry}`` for the regions of the kernel a refusal is about.

    The kernel is the function LLVM names. A text that names none, or one that
    is not a kernel of the compile, is about the only kernel that has such a
    region; with several of them nothing says which, and there is no line.
    """

    kernel = _raw_kernel(kernels, function)
    return {entry["id"]: entry for entry in kernel["regions"]} if kernel else {}


def _raw_kernel(kernels: Mapping[str, dict], function: Optional[str]) -> Optional[dict]:
    """The kernel a refusal is about, as :func:`_raw_entries` says which, or ``None``."""
    if function in kernels:
        return kernels[function]
    found = [kernel for kernel in kernels.values() if any(entry.get("raw") for entry in kernel["regions"])]
    return found[0] if len(found) == 1 else None


# --------------------------------------------------------------------------- #
# Registers
# --------------------------------------------------------------------------- #


def _units(token: str) -> Optional[Tuple[str, int, int]]:
    """``(class, first, last)`` of a register token such as ``v3`` or ``s[4:5]``."""
    m = _REG.fullmatch(token)
    if not m:
        return None
    cls, one, lo, hi = m.groups()
    return (cls, int(one), int(one)) if one is not None else (cls, int(lo), int(hi))


def _planned(report: dict) -> frozenset:
    """The registers the kernel's register plan placed, as ``(class, number)``: what a pin wants and what it got."""
    planned = set()
    plans = [report.get("plan") or [], *(region.get("plan") or [] for region in report["regions"])]
    for item in (item for plan in plans for item in plan):
        if item.get("kind") != "pin":
            continue
        # A pin inside a wider register places that whole register.
        merged = item.get("merged") if isinstance(item.get("merged"), dict) else {}
        for text in (item.get("want"), item.get("got"), merged.get("want"), merged.get("got")):
            for cls, lo, hi in _RANGE.findall(text if isinstance(text, str) else ""):
                planned.update((cls, n) for n in range(int(lo), int(hi or lo) + 1))
    return frozenset(planned)


def _ranges(registers) -> List[str]:
    """``{("v", 0), ("v", 1), ("s", 4)}`` as ``["s4", "v0-v1"]``."""
    out = []
    by_class: Dict[str, List[int]] = {}
    for cls, n in registers:
        by_class.setdefault(cls, []).append(n)
    for cls in sorted(by_class):
        numbers = sorted(set(by_class[cls]))
        start = prev = numbers[0]
        for n in numbers[1:] + [None]:
            if n is not None and n == prev + 1:
                prev = n
                continue
            out.append(f"{cls}{start}" if start == prev else f"{cls}{start}-{cls}{prev}")
            if n is not None:
                start = prev = n
    return out


class _Value:
    """A value of a part. It gets its number when a compared line first shows it."""

    __slots__ = ("number",)

    def __init__(self):
        self.number = None


def _is_copy(rec: dict, asm: str, planned: frozenset) -> Optional[Tuple[tuple, tuple]]:
    """``(destination, source)`` if the instruction is a copy between two unplanned registers that the
    author did not write as a machine instruction."""
    m = _COPY.match(asm)
    if not m or str(rec.get("ir") or "").startswith(_AUTHOR_MI):
        return None
    dst, src = _units(m.group(1)), _units(m.group(2))
    if not dst or not src or dst[2] - dst[1] != src[2] - src[1]:
        return None
    for cls, lo, hi in (dst, src):
        if any((cls, n) in planned for n in range(lo, hi + 1)):
            return None
    return dst, src


def _emitted(region: dict) -> List[Tuple[Optional[dict], str, Optional[str]]]:
    """``(listing record or None, asm, padding origin or None)`` in emitted order.

    The origin is ``"author"`` or ``"compiler"`` for a wait or a nop and ``None``
    for any other instruction. A wait or nop without a stated origin is the
    compiler's.
    """
    items = []
    for seq, rec in enumerate(region.get("listing") or []):
        asm = _norm(rec.get("asm", ""))
        origin = (rec.get("origin") or "compiler") if _padding_kind(asm) else None
        items.append((rec.get("pos", seq), 0, seq, rec, asm, origin))
    for seq, rec in enumerate(region.get("added_lines") or []):
        items.append(
            (rec.get("after_pos", -1), 1, seq, None, _norm(rec.get("asm", "")), rec.get("origin") or "compiler")
        )
    return [(rec, asm, origin) for _pos, _kind, _seq, rec, asm, origin in sorted(items, key=lambda i: i[:3])]


# The M0 copy the compiler puts in front of an LDS load: its IR is the load, not a write the author made.
# A constant it sets there (``s_movk_i32 m0, K``) is the LDS address of the load, so that line stays compared.
_M0_COPY = re.compile(r"s_mov_b32 m0, s\d+")


def _is_m0_copy(rec: dict, asm: str) -> bool:
    return bool(_M0_COPY.fullmatch(asm)) and ".load.lds" in str(rec.get("ir") or "")


def _part_lines(region: dict, planned: frozenset = frozenset(), kind: str = "values") -> List[Tuple[str, str]]:
    """``(lock line, emitted text)`` of one part, in emitted order.

    ``kind`` is ``"values"`` (unplanned registers are written as values, copies
    between them are ``~`` lines) or ``"literal"`` / ``"check"`` (every
    instruction as emitted). The waits and nops the compiler added are ``~``
    lines for every kind, and so is the M0 copy in front of an LDS load.
    """
    values: Dict[Tuple[str, int], _Value] = {}
    counter: Dict[str, int] = {}

    def value(cls, n):
        return values.setdefault((cls, n), _Value())  # one not yet seen enters the part from outside

    def show(cls, lo, hi):
        ids = []
        for n in range(lo, hi + 1):
            v = value(cls, n)
            if v.number is None:
                v.number = counter[cls] = counter.get(cls, -1) + 1
            ids.append(v.number)
        if ids == list(range(ids[0], ids[0] + len(ids))):
            return f"{cls}%{ids[0]}" if len(ids) == 1 else f"{cls}%[{ids[0]}:{ids[-1]}]"
        return cls + "%{" + ",".join(map(str, ids)) + "}"

    def is_planned(cls, lo, hi):
        return all((cls, n) in planned for n in range(lo, hi + 1))

    out = []
    for rec, asm, origin in _emitted(region):
        if origin == "compiler" or (rec is not None and _is_m0_copy(rec, asm)):
            out.append((f"{_PADDING_MARK} {asm}", asm))
            continue
        if rec is None or kind != "values" or _padding_kind(asm):
            out.append((asm, asm))
            continue
        copy = _is_copy(rec, asm, planned)
        if copy:
            (dcls, dlo, dhi), (scls, slo, _shi) = copy
            sources = [value(scls, slo + i) for i in range(dhi - dlo + 1)]
            for i, source in enumerate(sources):
                values[(dcls, dlo + i)] = source
            out.append((f"{_PADDING_MARK} {asm}", asm))
            continue
        # The first occurrence of a register the instruction writes is the write; it is named after the reads.
        pending = [u for u in map(_units, rec.get("defs") or []) if u]
        pieces, writes, last = [], [], 0
        for m in _REG.finditer(asm):
            cls, lo, hi = _units(m.group(0))
            pieces.append(asm[last : m.start()])
            last = m.end()
            if is_planned(cls, lo, hi):
                pieces.append(m.group(0))
            elif (cls, lo, hi) in pending:
                pending.remove((cls, lo, hi))
                writes.append((len(pieces), cls, lo, hi))
                pieces.append("")
            else:
                pieces.append(show(cls, lo, hi))
        pieces.append(asm[last:])
        for index, cls, lo, hi in writes:
            for n in range(lo, hi + 1):
                values[(cls, n)] = _Value()
            pieces[index] = show(cls, lo, hi)
        # A write that is not in the text (an implicit one) still ends the value.
        for cls, lo, hi in pending:
            for n in range(lo, hi + 1):
                values[(cls, n)] = _Value()
        out.append(("".join(pieces), asm))
    return out


def _part_registers(region: dict, planned: frozenset) -> Tuple[List[str], int]:
    """The unplanned registers a part uses, as ranges, and the number of copies between unplanned registers in it."""
    unplanned, copies = set(), 0
    for rec, asm, origin in _emitted(region):
        if rec is None or origin is not None:
            continue
        copies += _is_copy(rec, asm, planned) is not None
        for m in _REG.finditer(asm):
            cls, lo, hi = _units(m.group(0))
            unplanned.update((cls, n) for n in range(lo, hi + 1) if (cls, n) not in planned)
    return _ranges(unplanned), copies


# --------------------------------------------------------------------------- #
# Reading and naming
# --------------------------------------------------------------------------- #


def load_report(path) -> dict:
    """Read the report of one kernel, in the front end's words. An unreadable report is a :class:`RegionError`.

    LLVM writes one word for a region's mode and compiler level
    (:func:`_reported_mode`); here it becomes ``mode`` and ``compiler`` of the
    entry. An entry that has both, of a report a compile kept, is left as it is.
    """
    try:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RegionError(
            f"cannot read the region report {path}: {exc}. fix: pass a *.regions.json file, or the folder "
            "that holds them: the folder FLYDSL_REGION_REPORT names, or `regions` in the folder a run wrote"
        ) from exc
    cure = (
        "fix: pass a *.regions.json file as a compile wrote it (the folder FLYDSL_REGION_REPORT names keeps one "
        "for every compile), not one that was edited or written by something else"
    )
    if not isinstance(report, dict) or not isinstance(report.get("regions"), list):
        raise RegionError(f"malformed region report {path}: expected one object with a 'regions' list. {cure}")
    words = {_reported_mode(mode, compiler): (mode, compiler) for mode, compiler in _LEVELS}
    for region in report["regions"]:
        if not isinstance(region, dict) or "status" not in region:
            raise RegionError(f"malformed region report {path}: a region entry has no 'status'. {cure}")
        _added_lines_key(region)
        if "mode" in region and "compiler" not in region:
            if region["mode"] not in words:
                raise RegionError(
                    f"malformed region report {path}: a region entry has the mode {region['mode']!r}, "
                    f"expected one of {', '.join(words)}. {cure}"
                )
            region["mode"], region["compiler"] = words[region["mode"]]
    for raw in raw_regions(report).values():
        # LLVM has no word for the level of such a region: the key it is under says it.
        raw["mode"], raw["compiler"] = _RAW_LEVEL
        findings = raw.get("findings", [])
        if not isinstance(findings, list) or not all(isinstance(finding, dict) for finding in findings):
            raise RegionError(
                f"malformed region report {path}: 'findings' of a none region is not a list of objects. {cure}"
            )
        raw["finding_counts"] = _finding_counts(findings)
        raw["finding_count"] = len(findings)
    return report


#: LLVM's key for the waits and nops of a part; the report a user reads has them under ``added_lines``.
_LLVM_ADDED_LINES = "padding"


def _added_lines_key(region: dict) -> None:
    """Move LLVM's key to ``added_lines``; also for a report stored with an artifact cached before the name."""
    if _LLVM_ADDED_LINES in region and "added_lines" not in region:
        region["added_lines"] = region.pop(_LLVM_ADDED_LINES)


#: The mode and compiler level a region can have that LLVM has a word for (:func:`_reported_mode`).
_LEVELS = (("auto", "assist"), ("manual", "assist"), ("manual", "check"))
#: The mode and compiler level of a none region: an entry of ``"raw"``, not of ``"regions"``.
_RAW_LEVEL = ("manual", "none")


def _reported_mode(mode: str, compiler: str = "assist") -> str:
    """The word LLVM writes into the report for a region of this mode and compiler level.

    The one place where the front end's ``(mode, compiler)`` meets LLVM's name
    for it: a manual region with ``compiler="check"`` is ``"exact"`` there.
    """
    return "exact" if compiler == "check" else mode


def _level(region: Mapping[str, object]) -> str:
    """The word for an entry in a heading, the table and a message: its compiler level if it has one, else its mode."""
    compiler = region.get("compiler")
    return str(compiler) if compiler in ("check", "none") else str(region.get("mode", "?"))


def _lock_kind(info: Optional[RegionInfo], region: dict) -> str:
    if (info.compiler if info else region.get("compiler")) == "check":
        return "check"
    return "literal" if info and info.lock == "literal" else "values"


def name_report(
    report: dict,
    regions: Optional[Mapping[int, RegionInfo]] = None,
    tags: Optional[Mapping[int, str]] = None,
) -> dict:
    """Write the front end's names for region ids and value tags into ``report``, and what follows from them.

    Per entry: ``name``; ``parts``, the number of parts of its region; ``relocated``,
    the arithmetic written in it that was emitted elsewhere; ``added``, the waits,
    nops and copies the compiler added; ``needed``, in a part the compiler adds
    no wait and no nop to, the ones it needs there (one wait to write in place of
    written ones is one); ``unplanned_registers``; and
    for a locked region ``lock_key`` and ``lock_kind``, so that a kept report can
    be compared with a lock file. Then :func:`mark_actions`.
    """
    regions = regions or {}
    tags = tags or {}
    planned = _planned(report)
    parts = region_parts(report)
    plans = [report.get("plan") or []]
    for region in report["regions"]:
        _added_lines_key(region)
        rid = region.get("id")
        info = regions.get(rid)
        # Kept with a cached artifact: the place is the one of this compile's source, or none.
        region.pop("src", None)
        if info is not None:
            region["name"] = info.name
            if info.kernel_file and info.line:
                region["src"] = f"{os.path.basename(info.kernel_file)}:{info.line}"
            if info.compiler == "check":
                # The value the compile ran with, so a report read on its own says it, written or a default.
                region["hazards"] = info.hazards
            if info.lock:
                region["lock_key"] = lock_key(report, region, info.spec)
                region["lock_kind"] = _lock_kind(info, region)
            # Counted by this compile only: a dropped hint leaves no trace in the IR, so a cached report of the
            # same IR may hold the count of hints that are gone from the source.
            region.pop("dropped_hints", None)
            # Counted for the region, so kept on its first part.
            if info.dropped_hints and rid is not None and region is parts[rid][0]:
                region["dropped_hints"] = dict(info.dropped_hints)
        if rid is not None:
            region["parts"] = len(parts[rid])
        # What a lock check adds is that check's: a report stored with a cached artifact is checked again.
        region.pop("locked", None)
        region.pop("added_changes", None)
        region["relocated"] = []
        kinds = [_padding_kind(_norm(rec.get("asm", ""))) for rec in region.get("added_lines") or []]
        compiler = [(rec.get("origin") or "compiler") == "compiler" for rec in region.get("added_lines") or []]
        ranges, copies = _part_registers(region, planned)
        region["added"] = {
            "waits": sum(1 for kind, ours in zip(kinds, compiler) if ours and kind == "wait"),
            "nops": sum(1 for kind, ours in zip(kinds, compiler) if ours and kind == "nop"),
            "copies": copies,
        }
        if region.get("compiler_adds") is False:
            # Counted by instruction, as what is added is; the one wait in place of written ones is one.
            needs = [_padding_kind(asm) for rec in region.get("findings") or [] for asm in _needs(rec)]
            region["needed"] = {"waits": needs.count("wait"), "nops": needs.count("nop")}
        region["unplanned_registers"] = ranges
        plans.append(region.get("plan") or [])
    for rid, raw in raw_regions(report).items():
        info = regions.get(rid)
        if info is None:
            continue
        raw["name"] = info.name
        if info.kernel_file and info.line:
            raw["src"] = f"{os.path.basename(info.kernel_file)}:{info.line}"
        if info.raw:
            # Every record that has a pos, in a key this version knows or not, is shown with its line.
            for records in raw.values():
                for record in records if isinstance(records, list) else ():
                    if isinstance(record, dict) and isinstance(record.get("pos"), int):
                        file, line = raw_line(info.raw, pos=record["pos"])
                        record["src"] = f"{file}:{line}"
            # A register a value is bound to or read from, with the line of its bind or its read.
            for key in (_RAW_BOUND, _RAW_READ):
                records = raw.get(key)
                for record in records if isinstance(records, list) else ():
                    where = _raw_value_line(info.raw, key, record.get("value")) if isinstance(record, dict) else None
                    if where:
                        record["src"] = f"{where[0]}:{where[1]}"
    for text in report.get("relocated") or []:
        m = _RELOCATED.search(text)
        if not m:
            continue
        for region in parts.get(int(m.group(2)), []):
            if m.group(1) is None or region.get("part") == m.group(1):
                region["relocated"].append(text)
                break
    for plan in plans:
        for item in plan:
            if item.get("tag") in tags:
                item["name"] = tags[item["tag"]]
            if "tags" in item:
                item["names"] = [tags.get(t, f"#{t}") for t in item["tags"]]
            # A group of the register plan lists its members with the registers each was seen in.
            for member in item.get("members") or []:
                if member.get("tag") in tags:
                    member["name"] = tags[member["tag"]]
    return mark_actions(report, regions)


#: ``regions[].action``: ``"edit"``, the source has to change (a violation, a placement nothing verified in a
#: kernel that has a ``compiler="check"`` region, a wait or nop the code was built without); ``"switch"``, a
#: finding whose cure may also be a switch (a wait or nop the compiler added in a ``compiler="check"`` region);
#: ``"none"``, nothing to do.
_ACTIONS = ("none", "switch", "edit")


def mark_actions(report: dict, regions: Optional[Mapping[int, RegionInfo]] = None) -> dict:
    """Write ``action`` into every entry of ``report["regions"]`` and ``action_needed`` into the report.

    ``action_needed`` is true when an entry's action is not ``"none"``, or the kernel's own status or plan
    asks for a change. The keys are added; no other key of the report changes.
    """
    regions = regions or {}
    strict = any(region.get("compiler") == "check" for region in report["regions"])
    unchecked = lambda plan: any(item.get("result") == _PLAN_UNCHECKED for item in plan or [])  # noqa: E731
    arch = str(report.get("arch", ""))
    for rid, entries in region_parts(report).items():
        info = regions.get(rid)
        for index, region in enumerate(entries):
            action = "none"
            if info is not None and info.compiler == "check" and info.hazards != "fix":
                # Copies: the lines must not write entry_padding twice, and the report keeps what enforce writes.
                probe = copy.deepcopy(region)
                reported = probe.get("compiler_adds") is False
                lines = _needed_lines(probe, arch, index > 0) if reported else _added_lines(probe, arch)
                if any(needed for _, needed, _ in lines):
                    action = "edit"
                elif lines:
                    action = "switch"
            if region["status"] != "ok" or (strict and unchecked(region.get("plan"))):
                action = "edit"
            region["action"] = action
    for region in report["regions"]:
        region.setdefault("action", "edit" if region["status"] != "ok" else "none")
    kernel = report.get("status", "ok") != "ok" or (strict and unchecked(report.get("plan")))
    report["action_needed"] = kernel or any(region["action"] != "none" for region in report["regions"])
    return report


def save_report(report: dict, directory) -> Path:
    """Keep ``report`` as ``<directory>/<kernel>.<arch>.regions.json`` and return the path."""
    path = Path(directory) / f"{report.get('kernel', 'kernel')}.{report.get('arch', 'unknown')}.regions.json"
    with atomic_write(path, mode="w", encoding="utf-8") as out:
        json.dump(report, out, indent=1)
        out.write("\n")
    return path


def _label(region: dict) -> str:
    """``region "body" (gemm.py:120) part 1.loop.1``: the name, the line of its ``with`` and the part."""
    part = f" part {region['part']}" if region.get("part") and region.get("parts", 2) > 1 else ""
    # The part numbers come from the compiled blocks; the line of the with is what a reader can find in the source.
    place = f" ({region['src']})" if region.get("src") else ""
    if region.get("name"):
        return f'region "{region["name"]}"{place}{part}'
    if region.get("id") is not None:
        return f"region #{region['id']}{place}{part}"
    return f"block {region.get('block', '?')}"


def _kernel_line(report: dict, explain: bool = False) -> str:
    parts = [f"kernel {report.get('kernel', '?')}", f"arch {report.get('arch', '?')}"]
    if report.get("llvm"):
        parts.append(f"llvm {report['llvm']}")
    # The kernel's own mode, not a region's: a kernel in mode auto can hold manual regions, and each region's
    # line names its own mode.
    parts.append(f"kernel mode {report.get('kernel_mode', '?')}")
    parts.append(f"VGPR budget {report.get('vgpr_budget', '?')}")
    if report.get("fenced_loops"):
        parts.append("fenced loops " + ", ".join(report["fenced_loops"]) + (_FENCED if explain else ""))
    return "  ".join(parts)


# --------------------------------------------------------------------------- #
# Violations
# --------------------------------------------------------------------------- #


def _where(item: dict) -> str:
    """``pos 17 (k 5): v_mov_b32 v40, v12 [by allocation]`` for an instruction record."""
    if "pos" not in item and item.get("asm"):
        text = _norm(item["asm"])
    else:
        text = f"pos {item.get('pos', '?')}"
        if item.get("k") is not None:
            text += f" (k {item['k']})"
        if item.get("asm"):
            text += f": {_norm(item['asm'])}"
    if item.get("by"):
        text += f" [by {item['by']}]"
    if item.get("src"):
        text += f" ({item['src']})"
    return text


#: Results of a plan item that passed. "shared" / "not shared": share is a preference, its outcome is
#: only reported.
_PLAN_OK = ("honoured", "ok", "shared", "not shared")
#: The result of a plan item nothing verified: LLVM writes it for a pin whose value has no register after
#: allocation, and for a group nobody checked. Not passed, and a violation only by the rule of check_report.
_PLAN_UNCHECKED = "unchecked"


def _plan_subject(item: dict) -> str:
    kind = item.get("kind", "?")
    if "members" in item:
        names = [m.get("name") or f"#{m.get('tag')}" for m in item["members"]]
        return f"{kind} group {item.get('group', '?')} [{', '.join(names)}]"
    if kind == "pin" and "tag" not in item:
        # Before the checker puts the original locations back, a location is the tag's own.
        loc = item.get("loc") or ""
        return f"pin of {item.get('register') or '?'}" + (f" ({loc})" if loc and not loc.startswith("<fly-") else "")
    if "tag" in item:
        return f"{kind} {item.get('name') or '#' + str(item['tag'])}"
    if "tags" in item:
        return f"{kind} [{', '.join(item.get('names') or ['#' + str(t) for t in item['tags']])}]"
    limits = [f"{key}={item[key]}" for key in ("vgprs", "agprs", "sgprs") if key in item]
    return f"{kind} {' '.join(limits)}".rstrip()


def _plan_got(item: dict) -> str:
    if "members" in item:
        # A fragment is seen in many registers over a kernel: the first few, and how many.
        parts = []
        for member in item["members"]:
            got = member.get("got") or ["-"]
            parts.append(", ".join(got[:3]) + (f" ... ({len(got)} in all)" if len(got) > 3 else ""))
        return "; ".join(parts)
    got = item.get("got", item.get("peak"))
    if got is None:
        return "-"
    if isinstance(got, list):
        return ", ".join(str(g) for g in got)
    return f"peak {got}" if "peak" in item else str(got)


# The pinned value read as a part of a wider one: ``%15.sub0:vreg_64_align2``.
_FUSED_READ = re.compile(r"=\s*\S+\s+(%\d+)\.sub(\d+)\S*:(\w+)")
# ``v0-v3`` or ``s8``: where a pin put its value.
_REGISTER_RANGE = re.compile(r"(?P<file>[sva])(?P<lo>\d+)(?:-[sva](?P<hi>\d+))?$")


def _fused_pin(item: dict, plan: Sequence[dict]) -> str:
    """For a pin whose value is a part of a wider value: what it was fused into, and how to keep it apart.

    Two neighbouring loads become one wide load before registers are given out, so the value pinned has
    no register of its own and nothing can verify the pin. ``""`` for any other pin.
    """
    found = _FUSED_READ.search(str(item.get("inst") or ""))
    if item.get("kind") != "pin" or not found:
        return ""
    wide, word, _ = found.groups()
    # The whole value has a pin of its own that holds: the word is wherever that pin puts it, and a second
    # placement of the word (a placed fragment the region also reads whole) adds nothing to check.
    placed = [
        _REGISTER_RANGE.match(str(other.get("got") or ""))
        for other in plan
        if other is not item
        and other.get("kind") == "pin"
        and other.get("register") == wide
        and other.get("result") in _PLAN_OK
        # Not the pin the compiler made of the fused words: one the code wrote for the whole value.
        and "merged" not in other and other.get("inst") != item.get("inst")
    ]
    placed = [found for found in placed if found]
    if placed:
        # The word as wide as its own pin: ``.sub2_sub3`` read for ``v2-v3`` starts at word 2 and is two wide.
        want = _REGISTER_RANGE.match(str(item.get("want") or ""))
        width = int(want["hi"]) - int(want["lo"]) + 1 if want and want["hi"] else 1
        first, file = int(placed[0]["lo"]) + int(word), placed[0]["file"]
        at = f"{file}{first}" + (f"-{file}{first + width - 1}" if width > 1 else "")
        got = placed[0].group(0)
        words = f"word {word}" if width == 1 else f"words {word}-{int(word) + width - 1}"
        verb = "is" if width == 1 else "are"
        drop = f"fix: drop the placement of the {'word' if width == 1 else 'words'} (for a fragment, its `reg.register_place`)"
        if at == str(item.get("want")):
            return (
                f"; the value is {words} of {wide}, which a pin of its own places at {got}, so the "
                f"{words.split()[0]} {verb} at {at} already. {drop}; the pin of the whole value places "
                + ("it." if width == 1 else "them.")
            )
        return (
            f"; the value is {words} of {wide}, which a pin of its own places at {got}, so the "
            f"{words.split()[0]} {verb} at {at}. {drop}, or place the whole value so that {words} {verb} at "
            f"{item.get('want')}."
        )
    sgpr = str(item.get("want") or "").startswith("s")
    merged = [
        other["merged"]
        for other in plan
        if other is not item and other.get("inst") == item.get("inst") and isinstance(other.get("merged"), dict)
    ]
    size = f"{merged[0]['bits']}-bit " if merged and merged[0].get("bits") else ""
    got = f", which got {merged[0]['got']}" if merged and merged[0].get("got") else ""
    if sgpr:
        # Scalar words are fused by the compiler whatever is written; only the whole value can be placed.
        words = merged[0]["bits"] // 32 if merged and merged[0].get("bits") else 2
        # A 64-bit scalar register starts at an even SGPR, every wider one at a multiple of 4.
        align = 2 if words <= 2 else 4
        return (
            f"; the value is word {word} of {wide}, a {size}value made by fusing it with a neighbouring "
            f"one{got}. fix: place the whole value instead of each word: `reg.rocdl.SGPR32[n:n + {words}](value)`, "
            f"with n a multiple of {align}."
        )
    return (
        f"; the value is word {word} of {wide}, a {size}value made by fusing its access with a neighbouring "
        f"one{got}. fix: place the access through an anchor, which keeps it a load of its own: "
        f"`reg.rocdl.VGPR32[n](reg.anchor(A[i], reg.rocdl.VGPR32))`."
    )


#: What to do about each kind of finding of the region check: one sentence that starts with its class,
#: ``fix:`` (what to write, move or drop) or ``accept:`` (the switch that turns the check off). A message
#: gives it once per kind, behind the first line of that kind.
_KIND_CURES = {
    "moved out": "fix: write the op inside the `if` that reads its value; for a buffer resource, make the buffer tensor before the region instead.",
    "reordered": "fix: end the region in front of the instruction this line names, or write it as `fx.rocdl.mir`, whose place is kept.",
    "duplicated": "fix: compute the value once in front of the region and read that value in the region.",
    "created": "fix: the compiler made the constant for an op written in the region (an expansion such as `fx.math.exp`); write the op from instructions that read a constant placed in front of the region, as `fx.math.exp2(x * c)` with `c = reg.rocdl.SGPR32[n](fx.Float32(k))`.",
    "removed": "fix: write the access once and use its value, or write the one wide access the compiler made of neighbouring ones.",
    "unassigned": "fix: give the instruction a register, `out=reg.rocdl.VGPR32[n]`, or compute the value in front of the region.",
    "past-budget": "fix: place the value below the budget this line names, or launch a smaller work-group.",
    "unchecked": "fix: leave the placement out, or place a value that an instruction of the kernel defines in a register.",
    "bad-start": "fix: ask for a place at which the whole register that holds the value starts at a multiple of its size in words, or place that whole value.",
    "overlap": "fix: give the two values places that share no register, or end the last read of one before the other is written.",
    "not one instruction": "fix: compute the value in front of the region and read it there, or keep its parts in registers of their own (`reg.rocdl.SGPR32[n]`, `reg.rocdl.VGPR32[n]`) and read the parts in the region, not a value built of them.",
    "past-file": "fix: place the value at a register inside the register file this line names.",
    "reserved": "fix: ask for a register that this line does not name as reserved.",
    "two-places": "fix: place the wide value once and leave its words unplaced; to put one word in another register, write the copy as `fx.rocdl.mir`.",
    "pin-not-met": "fix: place the value that holds the register (this line names it) somewhere else and use only the placed one, or ask for another register.",
    "shape": "fix: end the region in front of the control flow it cannot hold (a loop with a second exit, a switch) and begin a new region behind it.",
    "one-block": "fix: use an LLVM that has the fly-region-spans extension and do not turn its switch off.",
}
# Which kind a line of the region check is, by how it begins.
_KIND_OF_LINE = (
    ("moved out", re.compile(r"order: moved out of the region: ")),
    ("reordered", re.compile(r"order: reordered: ")),
    ("duplicated", re.compile(r"order: duplicated: ")),
    ("created", re.compile(r"order: created: ")),
    ("removed", re.compile(r"removed: ")),
    ("unassigned", re.compile(r"unassigned: ")),
    ("past-budget", re.compile(r"plan: .*: past-budget\b")),
    ("unchecked", re.compile(r"plan: .*: unchecked: ")),
    ("bad-start", re.compile(r"plan: .*: bad-start: ")),
    ("overlap", re.compile(r"plan: .*: overlap: ")),
    ("not one instruction", re.compile(r"(?:exact|check): .* is not an instruction-level op")),
    ("past-file", re.compile(r"plan: .*: past-file\b")),
    ("reserved", re.compile(r"plan: .*: reserved: ")),
    ("two-places", re.compile(r"plan: .*: two-places\b")),
    ("pin-not-met", re.compile(r"plan: .*: pin-not-met\b")),
    ("shape", re.compile(r"shape: ")),
    ("one-block", re.compile(r"one-block: ")),
)
# The code generator's lines name a compiler="check" region "exact"; the report uses the level's name.
_EXACT_HEAD = re.compile(r"^(\s*)exact: (.* is not an instruction-level op: )an exact region ")
# ``s8-s9 was asked for a 64-bit value, which the compiler holds as words 2-3 of the 128-bit register``, or
# ``s45-s48 is not a place for a 128-bit value``; then ``... starts at a multiple of 4``.
_BAD_START = re.compile(
    r"bad-start: (?P<file>[sv])(?P<lo>\d+)(?:-[sv](?P<hi>\d+))? (?:was asked for|is not a place for) a "
    r"(?P<bits>\d+)-bit value(?:, which the compiler holds as words? (?P<word>\d+)(?:-\d+)? of the "
    r"(?P<wide>\d+)-bit register)?"
)
_MULTIPLE = re.compile(r"starts at a multiple of (\d+)")


# ``... [v166-v167 was asked for a 64-bit value, which the compiler holds as words 2-3 of the 128-bit register %504
# (...), so the whole register is asked to be at v164-v167]``: the place of a part that LLVM widened to its register.
_WIDENED = re.compile(
    r"\[(?P<asked>(?P<file>[sv])\d+(?:-[sv]\d+)?) was asked for a (?P<bits>\d+)-bit value, which the compiler holds as "
    r"words? (?P<word>\d+(?:-\d+)?) of the (?P<wide>\d+)-bit register %\d+ .*?so the whole register is asked to be at "
    r"(?P<whole>[sv](?P<wlo>\d+)(?:-[sv](?P<whi>\d+))?)\]"
)
_OVERLAP_RANGES = re.compile(r"overlap: (\S+) and (\S+) share a register")
_ASKED_RANGE = re.compile(r"([sv])(\d+)(?:-[sv](\d+))?$")


def _registers(text: str) -> set:
    found = _ASKED_RANGE.match(text)
    if not found:
        return set()
    lo = int(found.group(2))
    return {(found.group(1), r) for r in range(lo, int(found.group(3) or lo) + 1)}


def _widened_overlap_cure(line: str) -> Optional[str]:
    """The cure of an overlap that only the widened place of a part makes. The places asked for share no register,
    so moving them apart does not end it, and two parts widened to one place read like two values of one variable."""
    ranges = _OVERLAP_RANGES.search(line)
    parts = list(_WIDENED.finditer(line))
    if not ranges or not parts:
        return None
    asked, left = [], list(ranges.groups())
    for part in parts[:2]:
        if part["whole"] in left:
            left.remove(part["whole"])
        asked.append(part["asked"])
    asked += left
    if len(asked) != 2 or _registers(asked[0]) & _registers(asked[1]):
        return None
    found, other = parts[0], asked[1]
    cls = "SGPR32" if found["file"] == "s" else "VGPR32"
    lo = int(found["wlo"])
    hi = int(found["whi"] or lo)
    count = int(found["wide"]) // int(found["bits"])
    names = ", ".join("abcd"[:count]) if count <= 4 else "a, b, ..."
    reads = ", ".join(f"w[{i}]" for i in range(count)) if count <= 4 else "w[0], w[1], ..."
    word, wide, whole = found["word"], found["wide"], found["whole"]
    return (
        f"fix: {found['asked']} is {'words' if '-' in word else 'word'} {word} of a {wide}-bit register that the "
        f"compiler keeps whole at {whole}, and that register, not the place asked for, shares a register with "
        f"{other}. Make what the region reads at {whole} one {wide}-bit value and place it whole "
        f"(`w = reg.rocdl.{cls}[{lo}:{hi + 1}](fx.Vector.from_elements([{names}]))`, the parts in the order of "
        f"their registers), then read {reads} where the parts were read; or place the {wide}-bit value the part "
        f"comes from whole at a place that shares no register with {other}."
    )


def _overlap_cure(line: str) -> str:
    """The cure of an ``overlap`` line: LLVM's text says which of its cases it is."""
    widened = _widened_overlap_cure(line)
    if widened:
        return widened
    cls = "SGPR32" if re.search(r"overlap: s\d", line) else "VGPR32"
    if "two values of one placed variable" in line:
        # A placed variable that is advanced: the pin of its old value is read after the new one is made.
        return (
            f"fix: place the variable's value where it is read and again where it is written, rebinding the name "
            f"(`x = reg.rocdl.{cls}[n](x)` before the reads, `x = reg.rocdl.{cls}[n](x + 16)` to advance it), so "
            "that nothing reads the old value after the new one is made; or give one of the two a register of its own."
        )
    if "the value this pin was made from" in line:
        return (
            f"fix: after `y = reg.rocdl.{cls}[n](x)`, read y and not x: the value a pin was made from is not read "
            "after the pin."
        )
    return _KIND_CURES["overlap"]


def _bad_start_cure(line: str) -> str:
    """The cure of a ``bad-start`` line with the two nearest places that fit, or the general cure."""
    found, multiple = _BAD_START.search(line), _MULTIPLE.search(line)
    if not found or not multiple:
        return _KIND_CURES["bad-start"]
    file, lo, step = found["file"], int(found["lo"]), int(multiple.group(1))
    count = int(found["bits"]) // 32
    word = int(found["word"] or 0)
    start = (lo - word) // step * step + word  # the place of the value when its whole register starts aligned
    places = [p for p in (start, start + step) if p - word >= 0 and p != lo]
    if not places:
        return _KIND_CURES["bad-start"]
    named = " or ".join(f"{file}{p}" + (f"-{file}{p + count - 1}" if count > 1 else "") for p in places)
    if not found["wide"]:
        return f"fix: ask for {named}, where the register starts at a multiple of {step}, or place that whole value."
    # A part of a wider value, such as two words of a buffer resource: placing the part asks for the whole
    # register at a place the part fixes, which is usually not where the author placed the whole one.
    words, cls = int(found["wide"]) // 32, "SGPR32" if file == "s" else "VGPR32"
    return (
        f"fix: place the whole {found['wide']}-bit value this one is a part of "
        f"(`reg.rocdl.{cls}[n:n + {words}](whole)`, n a multiple of {step}) and leave the part unplaced, so its "
        f"words are where the whole value puts them; or ask for {named}, where the {found['wide']}-bit register "
        f"that holds the value starts at a multiple of {step}."
    )


# A line that already says what to do: a cure sentence in it.
_HAS_CURE = re.compile(r"(?:^|[.!?;] )(?:fix|accept):")


def _cured(lines: Sequence[str], seen: set) -> List[str]:
    """``lines`` with the cure of its kind behind the first line of each kind that ``seen`` does not hold yet."""
    out = []
    for line in lines:
        line = _EXACT_HEAD.sub(r'\1check: \2a compiler="check" region ', line)
        kind = next((kind for kind, start in _KIND_OF_LINE if start.match(line.lstrip())), None)
        if kind and kind not in seen and not _HAS_CURE.search(line):
            seen.add(kind)
            cure = {"bad-start": _bad_start_cure, "overlap": _overlap_cure}.get(kind, lambda _: _KIND_CURES[kind])(line)
            line = f"{line.rstrip('.')}. {cure}"
        out.append(line)
    return out


def _plan_problems(plan: Sequence[dict], unchecked: bool = False, whole: Optional[Sequence[dict]] = None) -> List[str]:
    """One finding per plan item that failed; with ``unchecked`` also per item that nothing verified.

    ``whole`` is the plan ``plan`` was taken from, where the other items of a fused value are.
    """
    out = []
    for item in plan:
        unverified = item.get("result") == _PLAN_UNCHECKED
        if item.get("result") in _PLAN_OK or (unverified and not unchecked):
            continue
        text = f"plan: {_plan_subject(item)}"
        if "want" in item:
            text += f" wants {item['want']}"
        if _plan_got(item) != "-":
            text += f", got {_plan_got(item)}"
        if unverified:
            text += ': unchecked: nothing verified the placement, and the kernel has a compiler="check" region'
            text += _fused_pin(item, plan if whole is None else whole)
        else:
            text += f": {item.get('why') or item.get('result', 'no result')}"
        out.append(text)
        out.extend(f"    at {_where(at)}" for at in item.get("at") or [])
    return out


def _hoisted_where(item: dict) -> str:
    """``s_mov_b32 s12, 0x4000 (k 7) (k.py:9) now in bb.3``: a hoisted instruction has no position in its region."""
    text = _norm(item.get("asm") or "?")
    if item.get("k") is not None:
        text += f" (k {item['k']})"
    if item.get("src"):
        text += f" ({item['src']})"
    return f"{text} {item['by']}" if item.get("by") else text


def _left_the_loop(region: Mapping[str, object]) -> int:
    """Instructions of the part that ``hoist=True`` took out of its loop: listed, and merged or deleted there."""
    order = region.get("order") or {}
    # Placement markers are not listed under the table, so they are not counted either.
    gone = [
        item
        for item in order.get("removed") or []
        if item.get("by") == _HOISTED and not str(item.get("ir") or "").startswith(_PLACEMENT)
    ]
    return len(order.get(_HOISTED) or []) + len(gone)


def _relocated_lines(texts: Sequence[str]) -> Tuple[int, List[str]]:
    """``(number of addresses, one line per text)``: an address is named as one, where it was emitted is the text's."""
    lines = [f"  address: {text}" if _ADDRESS.search(text) else f"  {text}" for text in texts]
    return sum(1 for text in texts if _ADDRESS.search(text)), lines


def _violation_lines(items: Sequence[object]) -> List[str]:
    out = []
    for item in items:
        if isinstance(item, dict):
            head = f"{item.get('check', 'check')}: {item.get('message') or item.get('why') or 'failed'}"
            out.append(head + (f": {_where(item)}" if "pos" in item or "asm" in item else ""))
        else:
            out.append(str(item))
    return out


def _region_problems(region: dict, unchecked: bool = False) -> List[str]:
    """One line per failed item of a region, each naming its instruction or value."""
    out = []
    order = region.get("order") or {}
    if order.get("result", "ok") != "ok":
        found = False
        for key, verb in _ORDER_KINDS:
            for item in order.get(key) or []:
                if key == "created" and item.get("by") == _HOISTED:
                    continue  # the copy of a hoisted instruction in a manual kernel: asked for
                found = True
                out.append(f"order: {verb}: {_where(item)}")
        # The result is "violated" for any violation of the region; say so only if nothing else explains it.
        if not found and not (region.get("violations") or region.get("plan")):
            out.append(f"order: {order['result']}")
    out.extend(_plan_problems(region.get("plan") or [], unchecked))
    out.extend(_violation_lines(region.get("violations") or []))
    return out


def check_report(report: dict) -> None:
    """Raise :class:`RegionError` if the kernel, a region or a manual-mode block has a violation.

    A plan item whose result is ``"unchecked"`` is one in a kernel that has a
    ``compiler="check"`` region, whatever ``status`` says: nothing verified
    the placement. A plan item names no region, so the rule is the kernel's.
    In any other kernel such an item is listed by :func:`format_report`.
    """
    # A report as LLVM wrote it, not read with :func:`load_report`, names a check region by the mode alone.
    exact = _reported_mode("manual", "check")
    strict = any(region.get("compiler") == "check" or region.get("mode") == exact for region in report["regions"])

    def unverified(plan):
        return _plan_problems([item for item in plan if item.get("result") == _PLAN_UNCHECKED], strict, plan)

    blocks = []
    if report.get("status", "ok") != "ok":
        problems = _plan_problems(report.get("plan") or [], strict) + _violation_lines(report.get("violations") or [])
        blocks.append(("kernel", problems))
    elif unverified(report.get("plan") or []):
        blocks.append(("kernel", unverified(report.get("plan") or [])))
    for region in report["regions"]:
        where = f"{_label(region)} ({_level(region)}, {region.get('block', '?')})"
        if region["status"] != "ok":
            blocks.append((where, _region_problems(region, strict)))
        elif unverified(region.get("plan") or []):
            blocks.append((where, unverified(region.get("plan") or [])))
    if not blocks:
        return
    named = {rid: raw for rid, raw in raw_regions(report).items() if "name" in raw}
    lines = [f"region check failed: {_kernel_line(report)}"]
    seen: set = set()
    for where, problems in blocks:
        lines.append(f"{where}:")
        # Fail closed: a violation the report does not explain is still a violation.
        unnamed = (
            "status is not 'ok', but the report names no failed check. fix: keep the region report with "
            "FLYDSL_REGION_REPORT=<folder> and read the item of the kernel or of a region whose result is not 'ok'"
        )
        for problem in _cured(problems, seen) or [unnamed]:
            lines.append(f"  {_none_word(problem)}")
            # LLVM knows a none region that is in the way by its number: a line says which region that is.
            lines.extend(f"    {_none_word(name)}" for name in _name_regions(problem, named))
    raise RegionError("\n".join(lines), report=report)


def _is_removed_mir(item: dict) -> bool:
    ir_name = str(item.get("ir") or "")
    return ir_name == _FRONT_MI or ir_name.startswith(_AUTHOR_MI + ".")


def _removed_mir_line(region: dict, item: dict) -> str:
    if item.get("ir") == _FRONT_MI:
        at = f" at {item['src']}" if item.get("src") else ""
        return (
            f'{_label(region)}: removed: the fx.rocdl.mir("{item.get("asm")}"){at} is in no emitted instruction: '
            "nothing read its result, so the compiler deleted it before code generation, or it was identical to one "
            "written before it and became that one. fix: use its result in code that is kept, such as a store; "
            "write two identical ones once and use the value twice"
        )
    return (
        f"{_label(region)}: removed: the fx.rocdl.mir at {_where(item)} ({item['ir']}) is in no emitted "
        "instruction: nothing that is kept read its result, so it was deleted as dead code, with what only it "
        "read. fix: use its result in code that is kept, such as a store"
    )


def _add_lost_mirs(report: dict, written: Optional[Sequence[tuple]], given: Optional[Sequence[tuple]]) -> None:
    """Record each pure ``fx.rocdl.mir`` of a manual region that LLVM was not given in ``order.removed``.

    ``written`` and ``given`` are ``[(region id, opcode, location), ...]`` of the
    kernel as traced and as handed to LLVM. The passes in between delete one
    whose result nothing reads and merge two identical ones; LLVM's own report
    names only what it was given. How many of an opcode are gone is the
    difference of the counts; the locations say which. An auto region is the
    compiler's to change and gets no record.
    """
    if written is None or given is None:
        return
    gone = Counter(opcode for _rid, opcode, _loc in written)
    gone.subtract(Counter(opcode for _rid, opcode, _loc in given))
    left = Counter((opcode, loc) for _rid, opcode, loc in given)
    unmatched = []
    for rid, opcode, loc in written:
        if left[(opcode, loc)] > 0:
            left[(opcode, loc)] -= 1
        else:
            unmatched.append((rid, opcode, loc))
    parts = region_parts(report)
    for rid, opcode, loc in unmatched:
        # A location a pass rewrote matches nothing; the count of the opcode bounds what is named.
        if gone[opcode] <= 0:
            continue
        gone[opcode] -= 1
        entries = parts.get(rid) or []
        if not entries or entries[0].get("mode") != "manual":
            continue
        record = {"pos": -1, "asm": opcode, "ir": _FRONT_MI}
        m = _MLIR_LOC.search(loc)
        if m:
            record["src"] = f"{os.path.basename(m.group(1))}:{m.group(2)}"
        entries[0].setdefault("order", {}).setdefault("removed", []).append(record)


def _removed_mir_findings(report: dict) -> Tuple[str, str]:
    """``(warning, error)`` for the ``fx.rocdl.mir`` of manual regions that are in no emitted instruction."""
    found: Dict[str, List[str]] = {"assist": [], "check": []}
    for region in report["regions"]:
        if region.get("mode") != "manual":
            continue
        for item in (region.get("order") or {}).get("removed") or []:
            # What hoist=True took out of the loop and merged there is allowed: the report lists it apart.
            if item.get("by") != _HOISTED and _is_removed_mir(item):
                level = "check" if region.get("compiler") == "check" else "assist"
                found[level].append(f"  {_removed_mir_line(region, item)}")
    warning = error = ""
    if found["assist"]:
        warning = "\n".join(
            [f"a fx.rocdl.mir written in a manual region is in no emitted instruction: {_kernel_line(report)}"]
            + found["assist"]
        )
    if found["check"]:
        error = "\n".join([f"region check failed: {_kernel_line(report)}"] + found["check"])
    return warning, error


def check_removed_mirs(report: dict) -> None:
    """A ``fx.rocdl.mir`` of a manual region that is in no emitted instruction.

    In a ``compiler="check"`` region a :class:`RegionError`; in an
    ``"assist"`` region a :class:`RegionWarning` (the error first, as
    :func:`check_padding`). The author named the instruction, so its absence
    is not a fold to allow.
    """
    warning, error = _removed_mir_findings(report)
    if error:
        raise RegionError(error, report=report)
    if warning:
        _warn(warning)


_ATOM_CURES = {
    "fx.copy": (
        "fix: write one fx.copy per atom, on slices that hold the values of one atom (`src[None, i]`, "
        "`dst[None, i]`), and place each one"
    ),
    "fx.gemm": (
        "fix: write one fx.gemm per atom, on rank-1 slices of the fragments (`d[None, m, n]`, `a[None, m, k]`, "
        "`b[None, n, k]`, `c[None, m, n]`), and place each one"
    ),
}


def _add_atom_calls(report: dict, traced: Optional[Sequence[tuple]], expanded: Optional[Sequence[tuple]]) -> None:
    """Record on the first part of a manual region each source line whose ``fx.copy`` / ``fx.gemm`` became more
    atom calls than there are ops (``regions[].atom_calls``).

    ``traced`` and ``expanded`` are ``[(region id, "fx.copy" | "fx.gemm", location, is atom call), ...]`` of the
    kernel as traced and behind the pass that expands the ops into atom calls. An atom call written as one is in
    both and counts for no op.
    """
    if traced is None or expanded is None:
        return
    ops = Counter((rid, op, loc) for rid, op, loc, call in traced if not call)
    called = Counter((rid, op, loc) for rid, op, loc, call in traced if call)
    calls = Counter((rid, op, loc) for rid, op, loc, call in expanded if call)
    parts = region_parts(report)
    for (rid, op, loc), count in ops.items():
        made = calls[(rid, op, loc)] - called[(rid, op, loc)]
        entries = parts.get(rid) or []
        if made <= count or not entries or entries[0].get("mode") != "manual":
            continue
        m = _MLIR_LOC.search(loc)
        src = f"{os.path.basename(m.group(1))}:{m.group(2)}" if m else ""
        entries[0].setdefault("atom_calls", []).append({"op": op, "src": src, "ops": count, "calls": made})


def _atom_call_line(region: dict, item: dict) -> str:
    at = f" at {item['src']}" if item.get("src") else ""
    what = f"{item['ops']} {item['op']}{at} are" if item.get("ops", 1) > 1 else f"the {item['op']}{at} is"
    return (
        f"{_label(region)}: {what} {item['calls']} atom calls, emitted in the order the expansion takes, which "
        f"the region does not place. {_ATOM_CURES.get(item['op'], _ATOM_CURES['fx.copy'])}"
    )


def _atom_call_findings(report: dict) -> Tuple[str, str]:
    """``(warning, error)`` for the ``fx.copy`` / ``fx.gemm`` of manual regions that are several atom calls."""
    found: Dict[str, List[str]] = {"assist": [], "check": []}
    for region in report["regions"]:
        if region.get("mode") != "manual":
            continue
        for item in region.get("atom_calls") or []:
            level = "check" if region.get("compiler") == "check" else "assist"
            found[level].append(f"  {_atom_call_line(region, item)}")
    warning = error = ""
    if found["assist"]:
        warning = "\n".join(
            [f"a fx.copy or fx.gemm in a manual region is several atom calls: {_kernel_line(report)}"] + found["assist"]
        )
    if found["check"]:
        error = "\n".join([f"region check failed: {_kernel_line(report)}"] + found["check"])
    return warning, error


def check_atom_calls(report: dict) -> None:
    """A ``fx.copy`` / ``fx.gemm`` of a manual region that is several atom calls (``regions[].atom_calls``).

    In a ``compiler="check"`` region a :class:`RegionError`; in an
    ``"assist"`` region a :class:`RegionWarning`. The region places what is
    written, and one op written is several instructions in an order it does
    not show.
    """
    warning, error = _atom_call_findings(report)
    if error:
        raise RegionError(error, report=report)
    if warning:
        _warn(warning)


def _add_lds_loads(report: dict, found: Optional[Mapping]) -> None:
    """Record on the first part of a manual region each source line whose loads into LDS have no alias scope
    (``regions[].unscoped_lds_loads``), in a kernel with two or more LDS variables.

    ``found`` is ``{"lds_variables": n, "loads": [(region id, location, cause), ...]}`` of the kernel
    (``backend.region_lds_loads``, ``backend.region_lds_variables``; ``cause`` ``None`` for a load with a
    scope). With one LDS variable LLVM gives no access a scope, so every read waits.
    """
    if not found or found.get("lds_variables", 0) < 2:
        return
    lines = Counter((rid, loc, cause) for rid, loc, cause in found.get("loads") or [] if cause)
    parts = region_parts(report)
    for (rid, loc, cause), count in lines.items():
        entries = parts.get(rid) or []
        if not entries or entries[0].get("mode") != "manual":
            continue
        entries[0].setdefault("unscoped_lds_loads", []).append(
            {"src": _loc_src(loc), "loads": count, "lds_variables": found["lds_variables"], "cause": cause}
        )


#: Why a load into LDS has no alias scope (``regions[].unscoped_lds_loads[].cause``). A load that takes its
#: address from ``fx.rocdl.write_m0`` has no cure but its author's wait, and is told without a warning.
_LDS_LOAD_CAUSES = {"integer": "address made from an integer"}


def _lds_load_line(region: dict, item: dict) -> str:
    at = f" at {item['src']}" if item.get("src") else ""
    n = item.get("loads", 1)
    what = f"{n} loads into LDS{at} have" if n > 1 else f"1 load into LDS{at} has"
    them = "them" if n > 1 else "it"
    return (
        f"{_label(region)}: {what} no alias scope ({_LDS_LOAD_CAUSES.get(item.get('cause'), 'no scope given')}), "
        f"in a kernel with {item.get('lds_variables', 2)} LDS variables: an LDS read that has a scope, as LLVM "
        f"gives each LDS variable, does not wait for {them}"
    )


def _lds_m0_line(report: dict) -> str:
    """The loads into LDS of the manual regions that take their address from ``fx.rocdl.write_m0``, or ``""``."""
    items = [
        item
        for region in report["regions"]
        if region.get("mode") == "manual"
        for item in region.get("unscoped_lds_loads") or []
        if item.get("cause") == "m0"
    ]
    if not items:
        return ""
    n = sum(item.get("loads", 1) for item in items)
    loads = f"{n} loads into LDS take" if n > 1 else "1 load into LDS takes"
    return (
        f"{loads} the address of fx.rocdl.write_m0 (fx.copy(m0=)), in a kernel with "
        f"{items[0].get('lds_variables', 2)} LDS variables: the compiler adds no wait for a later LDS read of "
        f"{'them' if n > 1 else 'it'}; that wait is the kernel's to write (s_waitcnt vmcnt)"
    )


def check_lds_loads(report: dict) -> None:
    """A load into LDS of a manual region with no alias scope, in a kernel with two or more LDS variables.

    A :class:`RegionWarning` in an ``"assist"`` and in a ``"check"`` region:
    the compiler adds the wait for a load into LDS only in front of an access
    that may depend on it, and a read that has a scope (LLVM gives one to each
    LDS variable) is not taken to depend on a load that has none. The region
    report shows the waits the compiler added, so it cannot show this one.
    """
    found = "\n".join(
        f"  {_lds_load_line(region, item)}"
        for region in report["regions"]
        if region.get("mode") == "manual"
        for item in region.get("unscoped_lds_loads") or []
        if item.get("cause") in _LDS_LOAD_CAUSES
    )
    if found:
        _warn(
            f"a load into LDS written in a manual region has no alias scope: {_kernel_line(report)}\n{found}\n"
            "fix: give the load a scope: make its LDS address an offset of its variable (fx.add_offset on the "
            "variable's pointer, not inttoptr); the compiler then adds the wait a read needs, and none where your "
            "own s_waitcnt vmcnt already covers it"
        )


def _add_resources(report: dict, found: Optional[Sequence[tuple]]) -> None:
    """Record on the first part of a manual region each source line whose machine instructions read a buffer
    resource without a bound (``regions[].unbounded_resources``).

    ``found`` is ``[(region id, location of the instruction, location where the resource was made), ...]`` of
    the kernel (``backend.region_resources``).
    """
    lines = Counter((rid, _loc_src(loc), _loc_src(made)) for rid, loc, made in found or [])
    parts = region_parts(report)
    for (rid, src, made), count in lines.items():
        entries = parts.get(rid) or []
        if entries and entries[0].get("mode") == "manual":
            entries[0].setdefault("unbounded_resources", []).append({"src": src, "made": made, "uses": count})


def _loc_src(loc: str) -> str:
    m = _MLIR_LOC.search(loc)
    return f"{os.path.basename(m.group(1))}:{m.group(2)}" if m else ""


def _resource_line(region: dict, item: dict) -> str:
    n = item.get("uses", 1)
    at = f" at {item['src']}" if item.get("src") else ""
    made = f" made at {item['made']}" if item.get("made") else ""
    reads = f"{n} instructions{at} read" if n > 1 else f"1 instruction{at} reads"
    return (
        f"{_label(region)}: {reads} the resource{made} with no bound (num_records 0xFFFFFFFF): the hardware does "
        "not drop an access past the end of the buffer"
    )


def check_resources(report: dict) -> None:
    """A buffer resource without a bound that a machine instruction of a manual region reads.

    A :class:`RegionWarning`: without a bound the hardware does not drop a
    load or store past the end of the buffer, so a wrong offset in written
    code reads or writes another allocation. Only a resource made in the
    traced kernel is seen (``backend.region_resources``).
    """
    found = "\n".join(
        f"  {_resource_line(region, item)}"
        for region in report["regions"]
        if region.get("mode") == "manual"
        for item in region.get("unbounded_resources") or []
    )
    if found:
        _warn(
            "a buffer resource that a machine instruction of a manual region reads has no bound: "
            f"{_kernel_line(report)}\n{found}\n"
            "fix: make the resource with the size of its buffer: num_records_bytes=<bytes> on "
            "fx.rocdl.make_buffer_ptr, fx.rocdl.make_buffer_tensor or fx.rocdl.cdna3.make_buffer_rsrc (cdna4 the "
            "same); a bound covers the resource, not the address arithmetic"
        )


def add_asked_waves(report: dict, asked: Optional[int]) -> None:
    """Record ``waves_asked``: the lower bound of the kernel's ``rocdl.waves_per_eu``, 0 when it has none.

    ``None`` means the caller did not read it, and leaves a report as it is: a
    report without the key prints and checks as before it was read.
    """
    if asked is not None:
        report["waves_asked"] = asked


def check_waves(report: dict) -> None:
    """The kernel asked for more waves per SIMD (``waves_per_eu``) than the registers it ended with allow.

    A :class:`RegionWarning`: every check passes at the lower number, and
    without it nothing tells the author that the kernel runs with fewer waves
    than it asked for. Registers written in the kernel source (a register
    plan, the values a manual region keeps) can need more than the budget the
    asked number gives. A number above what a SIMD of the target holds is not
    applied at all (the VGPR budget is then that of a kernel without it), so
    the cure names both. A report without ``occupancy`` has nothing to compare.
    """
    asked = report.get("waves_asked") or 0
    occupancy = report.get("occupancy") or {}
    allowed = occupancy.get("waves_by_registers")
    if not asked or allowed is None or allowed >= asked:
        return
    by_lds = occupancy.get("waves_by_lds")
    # Fewer registers alone do not reach the asked number when the LDS of the compile allows fewer waves too.
    lds = f" (the static LDS of this compile allows {by_lds})" if by_lds is not None and by_lds < asked else ""
    _warn(
        f"kernel {report.get('kernel', '?')} ({report.get('arch', '?')}): waves_per_eu asks for at least {asked} "
        f"waves per SIMD, and the registers of the compiled kernel ({occupancy.get('vgprs', '?')} VGPRs, "
        f"{occupancy.get('agprs', '?')} AGPRs) allow {allowed}: the compile passed every check, and the kernel "
        f"runs with fewer waves than it asked for. fix: ask for what the registers allow with "
        f"waves_per_eu={allowed}, or hold fewer registers in the kernel (the register plan, the values its manual "
        f"regions keep) until {asked} waves fit, if a SIMD of this target holds {asked} waves at all{lds}"
    )


def check_written(report: dict, written: Optional[Mapping[int, Mapping[str, int]]]) -> None:
    """Raise :class:`RegionError` if a load or store written in manual-mode code did not reach the code generator.

    ``written`` is ``{region id: {kind: count}}`` as the front end counted it
    behind its conversion to ROCDL (region 0: outside every region), and the
    report's ``accesses`` is what the code generator was given. The passes in
    between merge two identical loads and delete a load nothing reads, before
    any instruction has a tag, so the report cannot name them. A report without
    ``accesses`` (an LLVM without the count) is not checked.
    """
    if not written or "accesses" not in report:
        return
    reached: Dict[Tuple[int, str], int] = {}
    for item in report["accesses"]:
        key = (item["region"], item["kind"])
        reached[key] = reached.get(key, 0) + item["count"]
    parts = region_parts(report)
    lines = []
    for rid in sorted(written):
        if rid == 0:
            manual, where = report.get("kernel_mode") == "manual", "manual-mode code outside regions"
        else:
            entry = parts[rid][0] if rid in parts else {}
            manual = entry.get("mode") == "manual"
            where = f'region "{entry.get("name") or rid}"'
        if not manual:
            continue
        for kind in sorted(written[rid]):
            wrote, got = written[rid][kind], reached.get((rid, kind), 0)
            if wrote > got:
                lines.append(
                    f"  removed: '{kind}': {wrote} written in {where}, {got} reached code generation: the front end "
                    "merged two into one (two stores in the arms of an if / else become one behind the branch, at a "
                    "selected address and with a selected value; two identical accesses become one), or deleted one "
                    "whose value nothing reads. fix: write a merged access once (behind the branch for the arms of "
                    "an if / else); use the value of a deleted one, or leave that access out."
                )
    if lines:
        raise RegionError("\n".join([f"region check failed: {_kernel_line(report)}", *lines]), report=report)


def check_complete(report: dict, regions: Mapping[int, RegionInfo], kernel_mode: Optional[str] = None) -> None:
    """The report is the proof that the checked path of LLVM ran on this kernel.

    Every region the front end declared must be in it with the declared mode
    and compiler level, and the kernel's default mode must be the declared one. A report that lacks
    them was written for other code, or the region markers were lost. So was one
    that has a ``compiler="none"`` region nobody declared.
    """
    kernel = report.get("kernel", "?")
    cure = (
        "fix: compile with the LLVM build that goes with this FlyDSL (the region pass of another build writes a "
        "report for other code), and keep the report with FLYDSL_REGION_REPORT=<folder> to see what it holds"
    )
    if kernel_mode is not None and report.get("kernel_mode") != kernel_mode:
        raise RegionError(
            f"the region report of {kernel} says kernel mode {report.get('kernel_mode')!r}, "
            f"the kernel was traced with {kernel_mode!r}. {cure}",
            report=report,
        )
    parts = region_parts(report)
    raw = raw_regions(report)
    # The key a message names: the list of a kernel with other code if the report has it, else the one object.
    under = _RAW_REGIONS if _RAW_REGIONS in report else _RAW_KERNEL
    for rid, info in regions.items():
        if info.compiler == "none":
            # Such a region is no entry of "regions": what LLVM says about it is under "raw" or "raw_regions".
            if rid not in raw:
                raise RegionError(
                    f'region "{info.name}" (id {rid}) was declared compiler="none", but the region report of '
                    f"{kernel} has no such region under {under!r}. {cure}",
                    report=report,
                )
            continue
        if rid not in parts:
            raise RegionError(
                f'region "{info.name}" (id {rid}) was declared, but the region report of {kernel} has no such region. '
                f"{cure}",
                report=report,
            )
        declared = _level({"mode": info.mode, "compiler": info.compiler})
        for part in parts[rid]:
            if _level(part) != declared:
                raise RegionError(
                    f'region "{info.name}" was declared {declared!r}, the region report of {kernel} '
                    f"says {_level(part)!r}. {cure}",
                    report=report,
                )
        if info.compiler == "check" and len(parts[rid]) > 1:
            names = ", ".join(str(part.get("part")) for part in parts[rid])
            raise RegionError(
                f'region "{info.name}" is compiler="check" and has {len(parts[rid])} parts ({names}): '
                "such a region is straight-line code in one block, without a branch, a loop or a region inside. "
                'fix: end the region in front of the branch or loop, or write compiler="assist" on it, which may '
                "hold them",
                report=report,
            )
    for rid in raw:
        # The other way round: an object for a region the kernel does not have was written for other code.
        if rid not in regions:
            raise RegionError(
                f'the region report of {kernel} has a compiler="none" region (id {rid}) under {under!r}, but no '
                f"such region was declared. {cure}",
                report=report,
            )


# A counter of an ``s_waitcnt`` as the assembly text names it: ``vmcnt(0)``.
_WAIT_COUNTER = re.compile(r"(vmcnt|lgkmcnt|expcnt)\((\d+)\)")
# A target with split counters waits on one per instruction, ``s_wait_loadcnt 0x0``; these are the
# counters ``fx.rocdl.wait`` takes by name there.
_SPLIT_WAIT = re.compile(r"s_wait_(loadcnt|storecnt|dscnt|kmcnt|xcnt|asynccnt|tensorcnt)$")


def _call_to_write(asm: str, arch: str) -> Optional[str]:
    """``fx.rocdl.wait(vmcnt=0)`` for ``s_waitcnt vmcnt(0)``: the call that writes a wait or a nop.

    The counters keep the target's names, so the call writes the same instruction. For the
    ``s_waitcnt`` and ``s_nop`` of a gfx9 target and the one-counter waits of a target with split
    counters; ``None`` for anything else, which no call writes.
    """
    mnemonic, _, rest = asm.partition(" ")
    split = _SPLIT_WAIT.match(mnemonic)
    if split and re.fullmatch(r"(0x[0-9a-fA-F]+|\d+)", rest.strip()):
        return f"fx.rocdl.wait({split.group(1)}={int(rest.strip(), 0)})"
    if not arch.startswith("gfx9"):
        return None
    if mnemonic == "s_nop" and rest.isdigit():
        return f"fx.rocdl.s_nop({rest})"
    counters = _WAIT_COUNTER.findall(rest)
    if mnemonic == "s_waitcnt" and counters and len(counters) == len(rest.split()):
        return f"fx.rocdl.wait({', '.join(f'{name}={count}' for name, count in counters)})"
    return None


def _no_call(arch: str) -> str:
    """The end of a line about a wait or nop that no call writes: only the compiler can add it."""
    return f'; no call writes it on {arch or "this target"}: write hazards="fix"'


#: What the compiler did with a wait or nop it needs and nobody wrote, by the ``origin`` of its ``added_lines``
#: record in the report. The one place that has the word.
_COMPILER_DID = {"compiler": "added"}
#: The same for a record of ``findings``, in a part the compiler adds nothing to: the word in front of what
#: it needs and the words behind the instruction it needs it for.
_COMPILER_DID_NOT = ("needs", "not added")
#: For a record of ``findings`` that names the waits written in front of its instruction: the compiler
#: needs one wait where they stand and left them as written. The words behind the written waits in the
#: line of the finding, and between the wait and the written ones in the report as text.
_COMPILER_KEPT = ("not changed", "in place of")
#: Ends a warning with such a line: the binary of the compile is the region as written.
_BUILT_WITHOUT = "The code was built without them: on the device it can read a value before it has arrived."


def _would_add(finding: dict) -> List[str]:
    """The instructions of one record of ``findings``: ``"s_nop 15; s_nop 2"`` is two."""
    return [_norm(asm) for asm in str(finding.get("would_add") or "").split(";") if asm.strip()]


def _in_place(finding: dict) -> Optional[Tuple[str, List[str]]]:
    """``(merged, written)`` of a record of ``findings`` about waits the author wrote, ``None`` for any other.

    ``written`` are the waits that stand directly in front of the instruction and are too weak for it,
    ``merged`` the one wait to write in their place.
    """
    written = [_norm(asm) for asm in finding.get("written") or []]
    merged = _norm(str(finding.get("merged") or ""))
    return (merged, written) if written and merged else None


def _needs(finding: dict) -> List[str]:
    """What one record of ``findings`` needs written: the one wait in place of the written ones, or each
    instruction of ``would_add``."""
    place = _in_place(finding)
    return [place[0]] if place else _would_add(finding)


def _added_lines(region: dict, arch: str) -> List[Tuple[bool, bool, str]]:
    """``(front, needed, line)`` for every wait and nop the compiler added in a part, from its ``added_lines``.

    ``front``: it is in front of the first instruction of straight-line code. Such a part gets
    ``entry_added_lines``. ``needed`` is false for each: they are in the code.
    """
    listing = {rec.get("pos"): rec for rec in region.get("listing") or []}
    added = [rec for rec in region.get("added_lines") or [] if (rec.get("origin") or "compiler") in _COMPILER_DID]
    before = "in a block that branches back to itself: paid on every iteration"
    if added and not region.get("loop_block"):
        before = "for the code before the region"
        entry = [_norm(rec.get("asm", "")) for rec in added if rec.get("after_pos", -1) < 0]
        if entry:
            region["entry_added_lines"] = entry
    lines = []
    for rec in added:
        asm = _norm(rec.get("asm", ""))
        text = f"  the compiler {_COMPILER_DID[rec.get('origin') or 'compiler']} '{asm}'"
        cause = listing.get(rec.get("for_pos"))
        text += f" for {_where(cause)}" if cause else f" after pos {rec.get('after_pos', '?')}"
        if rec.get("after_pos", -1) < 0:
            text += f" (in front of the first instruction of the region, {before})"
        call = _call_to_write(asm, arch)
        front = rec.get("after_pos", -1) < 0 and not region.get("loop_block")
        lines.append((front, False, f"{text}; write {call} to own it" if call else text + _no_call(arch)))
    return lines


def _needed_lines(region: dict, arch: str, later: bool) -> List[Tuple[bool, bool, str]]:
    """``(front, needed, line)`` for a part the compiler adds nothing to, from ``entry_added`` and ``findings``.

    What the compiler added in front of the begin marker for the first instruction is in the code
    (``needed`` false). In straight-line code it is ``front``, and the part gets it as ``entry_added_lines``.
    In a block that branches back to itself it is paid on every iteration of the author's loop: not
    ``front``, and no entry of the part. What an instruction of the part needs and did not get is
    ``needed`` and never ``front``; for the first instruction of a part that begins such a block it is
    pending from the end of the same block. A need that waits written in front of the instruction do not
    meet is one line: it names them and the one wait to write in their place, and what the compiler would
    add beside them is no line of its own. ``later``: the part is not the first one of its region.
    """
    records = region.get("listing") or []
    listing = {rec.get("pos"): rec for rec in records}
    entry = [_norm(rec.get("asm", "")) for rec in region.get("entry_added") or []]
    front = not region.get("loop_block")
    if entry and front:
        region["entry_added_lines"] = entry
    where = "between the parts of the region" if later else "in front of the region, for the code before the region"
    if not front:
        where = "in front of the region (in a block that branches back to itself: paid on every iteration)"
    lines = []
    for asm in entry:
        call = _call_to_write(asm, arch)
        # Written as the first instruction of the region, the wait is the author's and nothing is added.
        own = f"; write {call} first in the region to own it" if call else _no_call(arch)
        lines.append((front, False, f"  the compiler {_COMPILER_DID['compiler']} '{asm}' {where}{own}"))
    needs, not_added = _COMPILER_DID_NOT
    for rec in region.get("findings") or []:
        cause = listing.get(rec.get("pos"))
        where = f"for {_where(cause)}" if cause else "behind the last instruction of the region"
        if cause is not None and cause is records[0] and region.get("loop_block"):
            where += " (pending from the end of the same block, on every iteration)"
        place = _in_place(rec)
        if place:
            merged, written = place
            quoted = [f"'{asm}'" for asm in written]
            many = len(quoted) > 1
            waits = f"{', '.join(quoted[:-1])} and {quoted[-1]} are" if many else f"{quoted[0]} is"
            text = f"  the compiler {needs} '{merged}' {where} where {waits} written, {_COMPILER_KEPT[0]}"
            call = _call_to_write(merged, arch)
            if call:
                text += f"; write {call} in {'their' if many else 'its'} place to own it"
            else:
                text += _no_call(arch)
            lines.append((False, True, text))
            continue
        for asm in _would_add(rec):
            text = f"  the compiler {needs} '{asm}' {where}, {not_added}"
            call = _call_to_write(asm, arch)
            lines.append((False, True, f"{text}; write {call} to own it" if call else text + _no_call(arch)))
    return lines


def _padding_findings(report: dict, regions: Mapping[int, RegionInfo]) -> Tuple[str, str]:
    """``(warning, error)``: the two texts of :func:`check_padding`, each empty when it has no finding."""
    parts = region_parts(report)
    arch = str(report.get("arch", ""))
    found = {"warn": [], "error": [], "fix": []}
    unbuilt = False
    for rid, info in regions.items():
        if info.compiler != "check":
            continue
        for index, region in enumerate(parts.get(rid, [])):
            # A compiler that adds nothing in the part says so in it. From any other the part has what was added.
            reported = region.get("compiler_adds") is False
            lines = _needed_lines(region, arch, index > 0) if reported else _added_lines(region, arch)
            heading = f'{_label(dict(region, name=info.name))} ({_level(region)}, {region.get("block", "?")}):'
            headed = set()
            for front, needed, text in lines:
                # In front of the region in straight-line code: the code before it is not the author's to order.
                becomes = "warn" if front and info.hazards == "error" else info.hazards
                if becomes not in headed:
                    headed.add(becomes)
                    found[becomes].append(heading)
                found[becomes].append(text)
                unbuilt = unbuilt or (needed and becomes == "warn")
    head = f'a compiler="check" region needs a wait or nop that is not written: {_kernel_line(report)}'
    tail = (
        "fix: write the call each line names in the region, or change the order or the registers so that none is "
        'needed; or accept: write hazards="fix" on the region, and the compiler adds them.'
    )
    # The one place that decides what the findings become. Those of hazards="fix" are in the report, no more.
    texts = ["\n".join([head, *found[becomes], tail]) if found[becomes] else "" for becomes in ("warn", "error")]
    if unbuilt:
        # Only the warning comes with a binary, and only one with a need that was not added is without a wait.
        texts[0] += f"\n{_BUILT_WITHOUT}"
    return tuple(texts)


def check_padding(report: dict, regions: Mapping[int, RegionInfo]) -> None:
    """What the waits and nops the compiler needed in a ``compiler="check"`` region become: ``hazards`` of the region.

    ``"warn"``: one :class:`RegionWarning` for the kernel, with a line for
    each. ``"error"``: a :class:`RegionError` with the same lines, but for
    what is in front of the first instruction in straight-line code
    (``entry_added_lines``): that is pending from code the author of the region
    did not order, and stays in the warning. ``"fix"``:
    nothing, they are in the report. The error comes first: a check that
    fails does not warn, so a filter that makes the warning an error cannot
    hide it. The author of such a region either writes
    the wait (then it is the author's, and part of a lock), or changes the
    order or the registers so that none is needed. Each line names the
    instruction the wait is for and, where there is one call that writes it,
    that call.

    A line says what the compiler did. In a part whose report has
    ``"compiler_adds": false`` it added nothing: the line of a need says so,
    and a warning with such a line ends with what that means for the binary
    the compile goes on with. A need that waits written in front of the
    instruction do not meet is one line, with the written waits and the one
    wait to write in their place. In any other part it added the wait or nop,
    and the line says that; written waits it merged or tightened there
    (``rewritten``) are in the report and no finding.

    What the compiler needs in front of the first instruction of the region
    depends on the code before the region (a load still in flight, a hazard with
    the instruction in front): the same region behind other code does not get
    it. The compiler adds it under every value of ``hazards``, the line says
    so, and the report has it as ``entry_added_lines``. In a block that branches
    back to itself (``loop_block``) the code before the region is the author's
    loop: what the compiler adds for the first instruction, in the region or
    in front of it, is paid on every iteration, follows ``hazards`` like any
    other line and is no ``entry_added_lines``. Where the region begins the block
    and the compiler adds nothing to the part, the need of the first
    instruction is pending from the end of the same block and is not added.
    """
    warning, error = _padding_findings(report, regions)
    if error:
        raise RegionError(error, report=report)
    if warning:
        _warn(warning)


def check_placement_copies(report: dict) -> None:
    """Raise :class:`RegionError` for a copy the register plan added inside a ``compiler="check"`` region.

    Placing a value that is used again where it was made costs a copy at the
    placement. Outside such a region that is reported with the plan
    (``copy_of``). In one it is an instruction nobody wrote.
    """
    copies = {str(item.get("got")): item.get("copy_of") for item in report.get("plan") or [] if item.get("copy_of")}
    lines = []
    for region in report["regions"]:
        if region.get("compiler") != "check":
            continue
        found = [rec for rec in region.get("listing") or [] if str(rec.get("ir") or "").startswith(_PLACEMENT)]
        if not found:
            continue
        lines.append(f"{_label(region)} ({_level(region)}, {region.get('block', '?')}):")
        for rec in found:
            asm = _norm(rec.get("asm", ""))
            source = next(
                (src for got, src in copies.items() if re.search(rf"\b{re.escape(got.split('-')[0])}\b", asm)), None
            )
            lines.append(
                f"  check: '{asm}' at pos {rec.get('pos', '?')} is a copy the register plan added to put a value in "
                "its place" + (f" (from {source})" if source else "") + ": the value is used again where it was made. "
                'A compiler="check" region holds only the instructions that are written: place the value where it '
                "is made "
                "(out=), or before the region"
            )
    if lines:
        raise RegionError("\n".join([f"region check failed: {_kernel_line(report)}", *lines]), report=report)


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #


def _table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> List[str]:
    cells = [[str(c) for c in row] for row in [headers, *rows]]
    widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]
    return ["  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip() for row in cells]


def _count(region: dict, key: str) -> str:
    """``4+58 (lock 23)``: written by the author + added by the compiler, and what the lock holds if it differs."""
    total = region.get(f"{key}s")
    added = (region.get("added") or {}).get(f"{key}s")
    if total is None or added is None:
        return "-" if total is None else str(total)
    text = f"{total - added}+{added}"
    locked = (region.get("locked") or {}).get(f"{key}s")
    return text if locked is None or locked == added else f"{text} (lock {locked})"


def _copies(region: dict) -> str:
    copies = (region.get("added") or {}).get("copies")
    if copies is None:
        return "-"
    locked = (region.get("locked") or {}).get("copies")
    return str(copies) if locked is None or locked == copies else f"{copies} (lock {locked})"


def _plan_rows(plan: Sequence[dict]) -> List[List[str]]:
    rows = []
    for item in plan:
        result = item.get("result", "?")
        why = item.get("why", "")
        at = "; ".join(_where(a) for a in item.get("at") or [])
        rows.append(
            [
                _plan_subject(item),
                item.get("want", "-"),
                _plan_got(item),
                result if result in (*_PLAN_OK, _PLAN_UNCHECKED) else result.upper(),
                "; ".join(t for t in (why, at) if t),
            ]
        )
    return rows


def _raw_finding(finding: Mapping[str, object], did: str = "would add") -> str:
    """``pos 5: v_add_u32_e64 v2, v1, v1 (kernel.py:12): would add 's_waitcnt vmcnt(0)' [wait, si-insert-waitcnts]``."""
    text = _where(finding)
    if finding.get("would_add"):
        text += f": {did} '{finding['would_add']}'"
    said = [str(finding[key]) for key in ("kind", "hazard", "pass") if finding.get(key)]
    return text + (f" [{', '.join(said)}]" if said else "")


def _raw_value(record: Mapping[str, object], arrow: str) -> str:
    """``s80 <- value 0 (kernel.py:9)`` for a record of ``bound``; a record of ``read`` has the arrow ``->``."""
    text = f"{record.get('reg', '?')} {arrow} value {record.get('value', '?')}"
    return text + (f" ({record['src']})" if record.get("src") else "")


#: Where the compiler added an instruction at a ``compiler="none"`` region, by ``where`` of its ``edge`` record.
_RAW_EDGE_WHERE = {"front": "in front of", "behind": "behind"}


def _raw_blocks(report: Mapping[str, object], listing: bool, after_table: bool) -> List[str]:
    """What :func:`format_report` prints for the ``compiler="none"`` regions of the report, a block for each.

    Such a region is no row of the table of regions, which a kernel that is
    one such region does not have: the blocks are then all there is.
    """
    lines = []
    for raw in raw_regions(report).values():
        if lines or after_table:
            lines.append("")
        lines.extend(_raw_lines(raw, listing))
    return lines


def _raw_lines(raw: Mapping[str, object], listing: bool) -> List[str]:
    """The block of one ``compiler="none"`` region, an entry of :func:`raw_regions`.

    What the code generator read of it, then its findings as a count per kind;
    with ``listing`` each finding, with the line it is written on. A finding
    of the kind ``tail`` is not a thing left out but an instruction that was
    emitted, and is counted apart. A region inside other code also has the
    registers a value is bound to and read from, with ``listing`` each value;
    what the compiler saves around it; and each instruction the compiler
    added at its two ends. A line is printed for what the entry has.
    """

    def registers(key):
        return " ".join(str(reg) for reg in raw.get(key) or []) or "none"

    def of_the_kernel(key, line):
        # What describes the kernel is in the entry of a kernel that is one region, not in a region's.
        return [line] if key in raw else []

    def values(key, words, arrow):
        records = [record for record in raw.get(key) or [] if isinstance(record, dict)]
        if not records:
            return []
        head = f"  registers a value is {words}: {' '.join(str(record.get('reg', '?')) for record in records)}"
        return [head, *(f"    {_raw_value(record, arrow)}" for record in records if listing)]

    def highest(key):
        number = raw.get(key)
        return "-" if not isinstance(number, int) or number < 0 else str(number)

    def declared(key, word):
        count = (raw.get("descriptor") or {}).get(key) or {}
        # LLVM names its own source of a count, a function attribute: the front end sets it from a compile hint.
        source = "hint" if count.get("from") == "attribute" else count.get("from", "?")
        return f"{count.get('value', '?')} {word} (from the {source})"

    findings = [finding for finding in raw.get("findings") or [] if isinstance(finding, dict)]
    # An instruction behind the region is emitted; every other finding is something that was not added.
    tail = [finding for finding in findings if finding.get("kind") == _TAIL_KIND]
    missing = [finding for finding in findings if finding.get("kind") != _TAIL_KIND]
    lines = [
        f"{_label(raw)}: {_level(raw)}, {raw.get('instructions', '?')} instructions, {raw.get('bytes', '?')} bytes, "
        "emitted as written" + (", and it runs into code of the compiler behind it" if tail else ""),
        *of_the_kernel("launch_registers", f"  launch registers: {registers('launch_registers')}"),
        *of_the_kernel("undefined_reads", f"  undefined reads: {registers('undefined_reads')}"),
        *values(_RAW_BOUND, "bound to", "<-"),
        *values(_RAW_READ, "read from", "->"),
        f"  registers written: {registers('written')}",
        f"  highest register: VGPR {highest('highest_vgpr')}, AGPR {highest('highest_agpr')}, "
        f"SGPR {highest('highest_sgpr')}",
        *of_the_kernel(
            "descriptor",
            f"  descriptor: {declared('vgprs', 'VGPRs')}, {declared('agprs', 'AGPRs')}, {declared('sgprs', 'SGPRs')}",
        ),
        *of_the_kernel("occupancy", f"  occupancy: {raw.get('occupancy', '?')} waves per SIMD"),
        f"  not applied: {registers('not_applied')}",
    ]
    counts = ", ".join(f"{kind} {count}" for kind, count in _finding_counts(missing).items())
    lines.append(
        f"  findings, what the compiler would have added and did not: {len(missing)}"
        + (f" ({counts})" if counts else "")
    )
    if listing:
        lines.extend(f"    {_raw_finding(finding)}" for finding in missing)
    if tail:
        lines.append(f"  emitted by the compiler behind the region ({_TAIL_KIND}): {len(tail)}")
        if listing:
            lines.extend(f"    {_raw_finding(finding, 'emitted')}" for finding in tail)
    indexed = [record for record in raw.get("indexed") or [] if isinstance(record, dict)]
    if indexed:
        lines.append(f"  instructions with an operand the index mode may index (indexed): {len(indexed)}")
        if listing:
            lines.extend(f"    {_where(record)}" for record in indexed)
    if raw.get(_RAW_SAVED):
        lines.append(f"  saved in front of the region and restored behind it: {registers(_RAW_SAVED)}")
    # These instructions are in the code object and not in the source: each is a line, with or without listing.
    for record in raw.get(_RAW_EDGE) or []:
        if isinstance(record, dict):
            side = _RAW_EDGE_WHERE.get(record.get("where"), f"at the {record.get('where', '?')} of")
            lines.append(f"  added by the compiler {side} the region: {_raw_finding(record)}")
    return lines


def _allowed_lines(report: dict, listing: bool) -> List[str]:
    """The ``allowed, no action:`` block: what the compiler did to written code that the checks allow.

    Kept apart from the findings so that a clean report does not read like a failed one; each line names its
    region, and a region id in the compiler's text becomes the region's name.
    """
    names = {region["id"]: region["name"] for region in report["regions"] if region.get("name")}

    def named(text):
        return re.sub(
            r"\bregion (\d+)\b",
            lambda m: f'region "{names[int(m.group(1))]}"' if int(m.group(1)) in names else m.group(0),
            text,
        )

    def moved(head, texts):
        addresses, rows = _relocated_lines([named(text) for text in texts])
        tail = f"; {addresses} of the {len(texts)} form an address:" if addresses else ":"
        return [f"  {head}{tail}", *(f"  {row}" for row in rows)]

    out, dead = [], []
    unplaced = [text for text in report.get("relocated") or [] if not _RELOCATED.search(text)]
    if unplaced:
        out.extend(moved("arithmetic emitted in another place than it was written", unplaced))
    for region in report["regions"]:
        order = region.get("order") or {}
        # A register placement is a marker in the IR, not an instruction that was folded away.
        removed = [item for item in order.get("removed") or [] if not str(item.get("ir") or "").startswith(_PLACEMENT)]
        # What the hoist took out of the loop and was merged there is the hoist's: said apart from the rest.
        hoisted = [item for item in removed if item.get("by") == _HOISTED]
        folded = [item for item in removed if item.get("by") != _HOISTED]
        # A written machine instruction is one the author asked for by name: its deletion is not a fold to allow.
        mirs = [item for item in folded if _is_removed_mir(item)]
        folded = [item for item in folded if item not in mirs]
        dead.extend(_removed_mir_line(region, item) for item in mirs)
        dead.extend(_atom_call_line(region, item) for item in region.get("atom_calls") or [])
        unscoped = region.get("unscoped_lds_loads") or []
        dead.extend(_lds_load_line(region, item) for item in unscoped if item.get("cause") in _LDS_LOAD_CAUSES)
        dead.extend(_resource_line(region, item) for item in region.get("unbounded_resources") or [])
        for items, what in (
            (folded, "folded or merged away"),
            (hoisted, "taken out of the loop by hoist=True, then merged with an identical one or deleted there"),
        ):
            if not items:
                continue
            kinds: Dict[str, int] = {}
            for item in items:
                kinds[item.get("ir") or "?"] = kinds.get(item.get("ir") or "?", 0) + 1
            text = ", ".join(f"{kind} {n}" for kind, n in sorted(kinds.items(), key=lambda kv: (-kv[1], kv[0])))
            out.append(f"  {_label(region)}: {len(items)} instructions {what}: {text}")
            if listing:
                out.extend(f"    {_where(item)}" for item in items)
        if region.get("relocated"):
            out.extend(moved(f"{_label(region)}: arithmetic written here and emitted outside it", region["relocated"]))
    m0 = _lds_m0_line(report)
    if m0:
        dead.append(m0)
    return (["", *dead] if dead else []) + (["", "allowed, no action:", *out] if out else [])


def _dropped_hints_text(counts: Mapping[str, int]) -> str:
    each = ", ".join(f"{op} {n}" for op, n in sorted(counts.items(), key=lambda item: (-item[1], item[0])))
    return f"hints dropped in manual code: {sum(counts.values())} ({each})"


def format_report(report: dict, *, listing: bool = False, plan: bool = False) -> str:
    """The report as text tables: one summary row per part, then what was found in each.

    ``waits`` and ``nops`` are ``written+added``: by the kernel source, and by
    the compiler; the ones a part needs and the compiler did not add are a line
    of that part below the table, and each run of written waits the compiler
    merged or tightened is another. ``copies`` are the compiler's copies between
    unplanned registers; ``relocated`` is the arithmetic written in the part and
    emitted outside it, and a line below names each, an address as one.
    ``hoisted``, in a compile with the hoist switch, counts what ``hoist=True``
    took out of the loop: the ``hoisted`` items, and the ``removed`` items
    ``by`` ``"hoisted"`` (merged or deleted there), which get their own line.
    ``listing`` adds the instructions and every removed
    instruction; ``plan`` adds every placement of the kernel's register plan
    (the ones that were not met, and the ones nothing verified, are always
    printed).
    """
    lines = [_kernel_line(report, explain=True)]
    occupancy = report.get("occupancy")
    if occupancy:
        # The LDS a launch adds (dynamic LDS) is not in the code object: the count is of the static LDS only.
        limits = f"registers allow {occupancy['waves_by_registers']}, LDS allows {occupancy['waves_by_lds']}"
        # The number the kernel asked for, beside the one its registers allow: check_waves warns when it is lower.
        if "waves_asked" in report:
            asked = report["waves_asked"]
            limits += f"; waves_per_eu asks for {asked}" if asked else "; waves_per_eu not set"
        lines.append(
            f"registers {occupancy['vgprs']} VGPRs, {occupancy['agprs']} AGPRs, {occupancy['sgprs']} SGPRs, LDS "
            f"{occupancy['lds_bytes']} bytes (static LDS only): {occupancy['waves_per_simd']} waves per SIMD ({limits})"
        )
    lines.append("")
    rows = []
    for region in report["regions"]:
        status = "ok" if region["status"] == "ok" else str(region["status"]).upper()
        counts = [region.get("instructions", "-"), _count(region, "wait"), _count(region, "nop"), _copies(region)]
        feet = [region.get(k, "-") for k in ("vgpr_footprint", "agpr_footprint")]
        order = (region.get("order") or {}).get("result", "-")
        relocated = len(region["relocated"]) if "relocated" in region else "-"
        rows.append(
            [_label(region), _level(region), region.get("block", "?"), status, *counts, *feet, relocated, order]
        )
    headers = ["region", "level", "block", "status", "insts", "waits", "nops", "copies", "vgprs", "agprs", "relocated"]
    # Only a compile with the hoist switch has the key: any other report prints as before.
    if any(_HOISTED in (region.get("order") or {}) for region in report["regions"]):
        headers.append(_HOISTED)
        for row, region in zip(rows, report["regions"]):
            order = region.get("order") or {}
            row.insert(-1, _left_the_loop(region) if _HOISTED in order else "-")
    if rows or not raw_regions(report):
        lines.extend(_table([*headers, "order"], rows))
    if any(row[-1] != "-" for row in rows):
        lines.append(_ORDER_SCOPE)
    hazards = [
        f"{_label({'id': rid, 'name': entries[0].get('name')})}: hazards=\"{entries[0]['hazards']}\""
        for rid, entries in region_parts(report).items()
        if "hazards" in entries[0]
    ]
    if hazards:
        lines.extend(["", *hazards])
    lines.extend(_raw_blocks(report, listing, after_table=bool(rows)))

    kernel_plan = report.get("plan") or []
    if kernel_plan:
        results: Dict[str, int] = {}
        for item in kernel_plan:
            results[item.get("result", "?")] = results.get(item.get("result", "?"), 0) + 1
        summary = ", ".join(f"{n} {result}" for result, n in sorted(results.items()))
        # A placed value that had to be copied into its place costs an instruction: always shown.
        copies = [item for item in kernel_plan if item.get("copy_of")]
        if copies:
            summary += f"; {len(copies)} placed by a copy"
        lines.extend(["", f"register plan of the kernel: {len(kernel_plan)} items ({summary})"])
        shown = [item for item in kernel_plan if plan or item.get("result") not in _PLAN_OK or item.get("copy_of")]
        if shown:
            lines.extend(_table(["constraint", "want", "got", "result", "why"], _plan_rows(shown)))
    lines.extend(_allowed_lines(report, listing))

    for region in report["regions"]:
        order = region.get("order") or {}
        rows = [[key, _where(item)] for key in dict(_ORDER_KINDS) for item in order.get(key) or []]
        rows += [[_HOISTED, _hoisted_where(item)] for item in order.get(_HOISTED) or []]
        if rows:
            lines.extend(["", f"{_label(region)}: order"])
            lines.extend(_table(["finding", "instruction"], rows))
        if region.get("unplanned_registers"):
            lines.extend(["", f"{_label(region)}: registers nobody planned: {' '.join(region['unplanned_registers'])}"])
        if region.get("dropped_hints"):
            lines.extend(["", f"{_label(region)}: {_dropped_hints_text(region['dropped_hints'])}"])
        m0 = region.get("m0") or {}
        # Counts of nothing say nothing: the line is for a region that writes M0 or has it copied.
        if m0.get("written") or m0.get("recopied"):
            lines.extend(
                [
                    "",
                    f"{_label(region)}: m0: {m0.get('written', 0)} written by write_m0(), "
                    f"{m0.get('recopied', 0)} copied again by the compiler",
                ]
            )
        if region.get("added_changes"):
            lines.extend(["", f"{_label(region)}: added by the compiler, against the lock:"])
            lines.extend(f"  {text}" for text in region["added_changes"])
        if region.get("entry_added_lines"):
            text = ", ".join(region["entry_added_lines"])
            lines.extend(
                ["", f"{_label(region)}: added in front of its first instruction, for the code before it: {text}"]
            )
        needs = []
        for rec in region.get("findings") or []:
            place = _in_place(rec)
            needs.extend([f"{place[0]} {_COMPILER_KEPT[1]} {' + '.join(place[1])}"] if place else _would_add(rec))
        if needs and region.get("compiler_adds") is False:
            lines.extend(["", f"{_label(region)}: {', '.join(_COMPILER_DID_NOT)}: {', '.join(needs)}"])
        # A record without an emitted line: nothing of the written waits is left in the part.
        rewritten = [
            f"{' + '.join(_norm(asm) for asm in rec.get('written') or [])} -> "
            f"{_norm(rec.get('emitted') or '') or 'nothing left in this part'}"
            for rec in region.get("rewritten") or []
        ]
        if rewritten:
            lines.append("")
            lines.extend(f"{_label(region)}: waits you wrote, changed by the compiler: {text}" for text in rewritten)
        region_plan = region.get("plan") or []
        if region_plan:
            lines.extend(["", f"{_label(region)}: register plan (VGPR budget {report.get('vgpr_budget', '?')})"])
            lines.extend(_table(["constraint", "want", "got", "result", "why"], _plan_rows(region_plan)))
        if listing:
            marks = f"'{_PADDING_MARK}' marks waits and nops the compiler added, '{_COPY_MARK}' a copy it added"
            lines.extend(["", f"{_label(region)}: listing ({marks})"])
            rows = []
            planned = _planned(report)
            for rec, asm, origin in _emitted(region):
                if origin == "compiler":
                    rows.append([_PADDING_MARK, "", asm, "", ""])
                elif rec is not None and (_is_copy(rec, asm, planned) is not None or _is_m0_copy(rec, asm)):
                    rows.append([_COPY_MARK, rec.get("k", ""), asm, rec.get("src", ""), rec.get("ir", "")])
                elif rec is None:
                    rows.append(["", "", asm, "", "written wait or nop"])
                else:
                    rows.append([rec.get("pos", ""), rec.get("k", ""), asm, rec.get("src", ""), rec.get("ir", "")])
            lines.extend(_table(["pos", "k", "asm", "src", "ir"], rows))
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Region lock
# --------------------------------------------------------------------------- #


def lock_lines(region: dict, planned: frozenset = frozenset(), kind: str = "values") -> List[str]:
    """The lock lines of one part, in emitted order.

    Instructions, and the waits and nops the author wrote, are plain lines;
    what the compiler added is on ``~`` lines. ``planned`` are the registers the
    register plan placed, as ``(class, number)``: they stay literal, the other
    ones are written as values unless ``kind`` is ``"literal"`` or ``"check"``.
    """
    return [line for line, _asm in _part_lines(region, planned, kind)]


def _compared(lines: Sequence[str]) -> List[str]:
    return [line for line in lines if not line.startswith(_PADDING_MARK)]


def canonical_listing(region: dict, planned: frozenset = frozenset(), kind: str = "values") -> List[str]:
    """What the lock compares of one part: its lines without those the compiler added."""
    return _compared(lock_lines(region, planned, kind))


def section_lines(report: dict, rid: int, kind: Optional[str] = None) -> List[str]:
    """The lock section of region ``rid``: its kind if not ``"values"``, then every part under ``: <name>``.

    A region nested in a part is marked ``@ <name>`` at the place it sits.
    """
    parts = region_parts(report)[rid]
    kind = kind or parts[0].get("lock_kind") or _lock_kind(None, parts[0])
    planned = _planned(report)
    # The regions nested in this one, by the part they follow in emitted order.
    nested: Dict[int, List[str]] = {}
    current = None
    seen = set()
    for entry in report["regions"]:
        if entry.get("id") == rid:
            current = id(entry)
        elif entry.get("parent") == rid and entry.get("id") not in seen and current is not None:
            seen.add(entry["id"])
            nested.setdefault(current, []).append(str(entry.get("name") or entry["id"]))
    lines = [] if kind == "values" else [f"{_KIND_MARK} {kind}"]
    for part in parts:
        lines.append(f"{_PART_MARK} {part.get('part') or '0'}")
        lines.extend(lock_lines(part, planned, kind))
        lines.extend(f"{_NESTED_MARK} {name}" for name in nested.get(id(part), []))
    return lines


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def lock_file(kernel_file) -> Path:
    """``<kernel file>.regions.lock``, beside the kernel."""
    return Path(str(kernel_file) + LOCK_SUFFIX)


def lock_key(report: dict, region: dict, spec: str = "") -> str:
    """Section name of a region in a lock file: ``<kernel>/<region name>@<arch>[#<specialisation>]``."""
    key = f"{report.get('kernel', '?')}/{region.get('name') or region.get('id')}@{report.get('arch', '?')}"
    return f"{key}#{spec}" if spec else key


#: A value of a constant longer than this is named without its values in a change of the key.
_SHORT_VALUE = 40


def _key_parts(key: str) -> Tuple[str, str, str, str]:
    """``(kernel/region, arch, signature digest, constants digest)`` of a lock key; a missing part is ``""``."""
    head, _, spec = key.partition("#")
    region, _, arch = head.rpartition("@")
    signature, _, constants = spec.partition("-")
    return region, arch, signature, constants


def _constant_values(config: str) -> Optional[Dict[str, str]]:
    """``{name: value}`` of a configuration text (:func:`config_digest`), ``None`` where it cannot be read."""
    source = f"f({config})"
    try:
        call = ast.parse(source, mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(call, ast.Call) or call.args or any(item.arg is None for item in call.keywords):
        return None
    return {item.arg: ast.get_source_segment(source, item.value) or "" for item in call.keywords}


def _locked_config(comments: Sequence[str]) -> str:
    return next((line for line in comments if not line.startswith(_OCCUPANCY)), "")


def _nearest_key(key: str, others: Sequence[str]) -> str:
    """The section of ``others`` nearest to ``key``: the same arch first, then the same signature, then the key."""
    want = _key_parts(key)
    return min(others, key=lambda other: [a != b for a, b in zip(_key_parts(other)[1:], want[1:])] + [other])


def _key_changes(key: str, other: str, locked_config: str, config: str) -> List[str]:
    """What makes ``key`` another key than ``other``: each input of the key that changed, old and new if short.

    A key holds the kernel, the region, the arch, a digest of the kernel's signature and one of its constants
    (the closure constants :func:`config_digest` reads); a lock keeps the text of the constants beside each
    section, so a changed constant is named with its values. The source of the region, the compile hints and
    the compiler are no part of it.
    """
    _, arch, signature, constants = _key_parts(key)
    _, was_arch, was_signature, was_constants = _key_parts(other)
    changes = []
    if arch != was_arch:
        changes.append(f"the arch (locked {was_arch}, now {arch})")
    if signature != was_signature:
        changes.append(f"the kernel's signature (digest locked {was_signature}, now {signature})")
    if constants == was_constants:
        return changes
    was = _constant_values(locked_config) if locked_config or not was_constants else None
    now = _constant_values(config) if config or not constants else None
    named = []
    if was is not None and now is not None:
        for name in sorted(set(was) | set(now)):
            old, new = was.get(name), now.get(name)
            short = all(value is None or len(value) <= _SHORT_VALUE for value in (old, new))
            if old is None:
                named.append(f"a new constant {name}={new}" if short else f"a new constant {name}")
            elif new is None:
                named.append(f"the constant {name} is gone (locked {old})" if short else f"the constant {name} is gone")
            elif old != new:
                named.append(f"the constant {name} (locked {old}, now {new})" if short else f"the constant {name}")
    # Without the text of the locked constants (a lock written by hand, a value with no readable text) the digest
    # is all there is to say.
    changes.extend(named or [f"the constants (digest locked {was_constants or 'none'}, now {constants or 'none'})"])
    return changes


def _changed_key_text(key: str, others: Sequence[str], locked: Mapping[str, Sequence[str]], now: Mapping[str, str]):
    other = _nearest_key(key, others)
    config = _locked_config(now.get(key, "").split("\n"))
    return "; ".join(_key_changes(key, other, _locked_config(locked.get(other) or []), config))


#: Under a section that no longer matches: what the key holds did not change, so the code did.
_SAME_KEY = (
    "  the key is the same (signature, constants and arch did not change), so the difference comes from the "
    "region's source, the compile hints or the compiler"
)


def _read_lock(path) -> Tuple[int, Dict[str, List[str]]]:
    """``(format, sections)`` of a lock file; ``(LOCK_FORMAT, {})`` when it does not exist or is empty."""
    sections: Dict[str, List[str]] = {}
    current: Optional[List[str]] = None
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return LOCK_FORMAT, sections
    except (OSError, ValueError) as exc:
        raise RegionError(
            f"cannot read the region lock {path}: {exc}. fix: make the file readable and compile again, or delete "
            "it and write it again with FLYDSL_REGION_LOCK=update"
        ) from exc
    if not text.strip():
        return LOCK_FORMAT, sections
    first = _LOCK_FORMAT_LINE.match(text.lstrip())
    fmt = int(first.group(1)) if first else 1  # the first format did not say which it was
    for raw in text.splitlines():
        line = _norm(raw)
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = sections.setdefault(line[1:-1], [])
        elif current is None:
            raise RegionError(
                f"malformed region lock {path}: {line!r} is outside a section. fix: delete the lines in front of the "
                "first [section] header, or delete the file and write it again with FLYDSL_REGION_LOCK=update"
            )
        else:
            current.append(line)
    return fmt, sections


def read_lock(path) -> Dict[str, List[str]]:
    """Sections of a lock file, ``{}`` when it does not exist.

    A file of another format cannot be compared with what this version
    writes: it is a :class:`RegionError` that says how to rewrite it. Format 1
    was written before a lock compared unplanned registers as values, format 2
    before the section of a ``compiler="check"`` region was marked ``= check``.
    A file of a later format was written by a newer build, and the error says
    that instead. Format 3 is read: it is format 4 without digest parts.
    """
    fmt, sections = _read_lock(path)
    if fmt > LOCK_FORMAT:
        raise RegionError(
            f"{path} is a region lock of format {fmt}: it was written by a newer build of FlyDSL than this one, "
            f"which reads and writes format {LOCK_FORMAT}. Compile with the build that wrote it; "
            f"FLYDSL_REGION_LOCK=update with this one would rewrite the file in format {LOCK_FORMAT}"
        )
    if fmt not in _LOCK_READ:
        raise RegionError(
            f"{path} is a region lock of format {fmt}; rewrite it with FLYDSL_REGION_LOCK=update "
            f"(format {LOCK_FORMAT} compares the registers nobody planned as values, not by number, and marks "
            'the section of a compiler="check" region "= check")'
        )
    return sections


def _read_comments(path) -> Dict[str, List[str]]:
    """The comment lines of every section of a lock file: the configuration text and the occupancy."""
    comments: Dict[str, List[str]] = {}
    current: Optional[List[str]] = None
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return comments
    except (OSError, ValueError) as exc:
        raise RegionError(
            f"cannot read the region lock {path}: {exc}. fix: make the file readable and compile again, or delete "
            "it and write it again with FLYDSL_REGION_LOCK=update"
        ) from exc
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("[") and line.endswith("]"):
            current = comments.setdefault(line[1:-1], [])
        elif line.startswith("#") and current is not None:
            current.append(line[1:].strip())
    return comments


_OCCUPANCY = "occupancy:"
_LDS_WAVES = re.compile(r" lds_waves=\d+")


def _occupancy_text(occupancy: Optional[Mapping[str, int]]) -> str:
    """The comment line a lock keeps for the registers of the kernel and the waves per SIMD they allow.

    Empty without an occupancy. The waves a SIMD holds in one launch also follow from the LDS of its
    work-group size; ``lds_waves=`` is what the LDS of the compile that wrote the lock allowed, and it
    is not compared: the same kernel is launched with more than one work-group size.
    """
    if not occupancy:
        return ""
    fields = (("vgprs", "vgprs"), ("agprs", "agprs"), ("sgprs", "sgprs"), ("lds", "lds_bytes"))
    counts = " ".join(f"{name}={occupancy.get(key, 0)}" for name, key in fields)
    text = f"{_OCCUPANCY} {counts} waves={occupancy.get('waves_by_registers', 0)}"
    # What the LDS of the launch the lock was written with allows: kept beside, never compared.
    return text + (f" lds_waves={occupancy['waves_by_lds']}" if "waves_by_lds" in occupancy else "")


def _locked_occupancy(comments: Sequence[str]) -> Dict[str, int]:
    """``{"vgprs": .., "agprs": .., "sgprs": .., "lds": .., "waves": ..}`` of a section's comments; empty if none."""
    for line in comments:
        if line.startswith(_OCCUPANCY):
            pairs = (field.split("=", 1) for field in line[len(_OCCUPANCY) :].split() if "=" in field)
            return {name: int(value) for name, value in pairs if value.isdigit()}
    return {}


def _write_lock(path: Path, sections: Mapping[str, Sequence[str]], comments: Mapping[str, str]) -> None:
    text = _LOCK_HEADER
    for key in sorted(sections):
        text += f"\n[{key}]\n"
        text += "".join(f"# {line}\n" for line in (comments.get(key) or "").split("\n") if line)
        text += "".join(f"{line}\n" for line in sections[key])
    with atomic_write(path, mode="w", encoding="utf-8") as out:
        out.write(text)


_VALUE_REF = re.compile(r"\b([a-z]+)%(?:(\d+)|\[(\d+):(\d+)\]|\{([\d,]+)\})")


def _renumber(
    line: str,
    numbers: Dict[Tuple[str, int], int],
    counts: Dict[str, int],
    named: Optional[Mapping[Tuple[str, int], Tuple[int, int]]] = None,
    before: int = 0,
) -> str:
    """``line`` with each value numbered by ``numbers``; a value it names first gets the next number of its class.

    ``named`` is ``{value: (number, line)}`` of a numbering of the lines in front: a value it names in front
    of line ``before`` keeps that number.
    """

    def renumber(m):
        cls = m.group(1)
        if m.group(2) is not None:
            words = [int(m.group(2))]
        elif m.group(3) is not None:
            words = list(range(int(m.group(3)), int(m.group(4)) + 1))
        else:
            words = [int(w) for w in m.group(5).split(",")]
        ids = []
        for w in words:
            known = named.get((cls, w)) if named and (cls, w) not in numbers else None
            if known is not None and known[1] < before:
                ids.append(known[0])
                continue
            if (cls, w) not in numbers:
                numbers[(cls, w)] = counts.get(cls, 0)
                counts[cls] = numbers[(cls, w)] + 1
            ids.append(numbers[(cls, w)])
        return f"{cls}%{{{','.join(map(str, ids))}}}"

    return _VALUE_REF.sub(renumber, line)


def _renumbered(lines: Sequence[str]) -> List[str]:
    """``lines`` with every value numbered anew in the order the text first names it.

    Two listings equal after this differ only in how their values are numbered.
    """
    numbers: Dict[Tuple[str, int], int] = {}
    counts: Dict[str, int] = {}
    return [_renumber(line, numbers, counts) for line in lines]


def _mnemonic(line: str) -> str:
    return line.split(" ", 1)[0]


def _single_swap(locked: List[str], current: List[str]) -> Optional[int]:
    """``i`` when ``current`` is ``locked`` with the instructions at ``i`` and ``i + 1`` swapped, else ``None``.

    The values of a lock are numbered in the order they are first used, so a swap of two instructions
    that write values renumbers every line behind them: compared line by line, the swap reads as many
    changed operands. A listing whose lines differ so little that no try fails early is left to that
    comparison: the search stops after a few passes over it.
    """
    if len(locked) != len(current) or locked == current:
        return None
    # Two instructions of one kind can swap without a change of their own lines: the first line that differs is
    # then a reader behind them, so the pair is looked for up to it, nearest to it first.
    first = next(k for k, (a, b) in enumerate(zip(locked, current)) if a != b)
    kinds = [k for k, (a, b) in enumerate(zip(locked, current)) if _mnemonic(a) != _mnemonic(b)]
    if kinds and (len(kinds) != 2 or kinds[1] != kinds[0] + 1):
        return None  # a swap of two kinds changes the kind at both places of the pair, and nowhere else
    want = _renumbered(locked)
    # In front of line ``first`` the lines are the lock's: each try starts from their numbering.
    named: Dict[Tuple[str, int], Tuple[int, int]] = {}
    numbers: Dict[Tuple[str, int], int] = {}
    counts: Dict[str, int] = {}
    counts_before = []
    for k, line in enumerate(current[: first + 1]):
        counts_before.append(dict(counts))
        size = len(numbers)
        _renumber(line, numbers, counts)
        for key in itertools.islice(reversed(numbers), len(numbers) - size):
            named[key] = (numbers[key], k)
    budget = 8 * len(current)
    for i in range(min(first, len(current) - 2), -1, -1):
        a, b = current[i], current[i + 1]
        if a == b or _mnemonic(a) != _mnemonic(locked[i + 1]) or _mnemonic(b) != _mnemonic(locked[i]):
            continue
        if kinds and kinds[0] != i:
            continue
        trial: Dict[Tuple[str, int], int] = {}
        trial_counts = dict(counts_before[i])
        lines = itertools.chain((b, a), itertools.islice(current, i + 2, None))
        for line, w in zip(lines, itertools.islice(want, i, None)):
            budget -= 1
            if budget < 0:
                return None
            if _renumber(line, trial, trial_counts, named, i) != w:
                break
        else:
            return i
    return None


def diff_listing(locked: Sequence[str], current: Sequence[str], emitted: Optional[Sequence[str]] = None) -> List[str]:
    """Differences between two listings, one line each naming the instruction; empty when equal.

    Both are lock lines (:func:`lock_lines`); their ``~`` lines are not compared.
    ``emitted``, parallel to ``current``, is the assembly text of each line:
    where a line names values, the finding shows the registers too. A swap of
    two neighbouring instructions that changes nothing else is one line.
    """
    shown = dict(zip(current, emitted or []))
    locked, current = _compared(locked), _compared(current)
    i = _single_swap(locked, current)
    if i is not None:
        swap = f"swapped: positions {i} and {i + 1}: '{locked[i]}' and '{locked[i + 1]}'"
        if [*current[:i], current[i + 1], current[i], *current[i + 2 :]] != locked:
            swap += (
                "; nothing else changed: the lines behind them name the same values, numbered anew in the order "
                "they are first used"
            )
        return [swap]

    def now(text):
        return f"'{text}'" + (f" (emitted as '{shown[text]}')" if shown.get(text, text) != text else "")

    out: List[str] = []
    removed: List[Tuple[int, str]] = []
    added: List[Tuple[int, str]] = []
    matcher = difflib.SequenceMatcher(a=locked, b=current, autojunk=False)
    for op, a0, a1, b0, b1 in matcher.get_opcodes():
        if op == "equal":
            continue
        paired = min(a1 - a0, b1 - b0) if op == "replace" and a1 - a0 == b1 - b0 else 0
        for i in range(paired):
            was, new = locked[a0 + i], current[b0 + i]
            if was.split(None, 1)[0] == new.split(None, 1)[0]:
                out.append(f"position {a0 + i}: operands changed: locked '{was}', now {now(new)}")
            else:
                removed.append((a0 + i, was))
                added.append((b0 + i, new))
        removed.extend((i, locked[i]) for i in range(a0 + paired, a1))
        added.extend((j, current[j]) for j in range(b0 + paired, b1))
    for i, text in removed:
        j = next((j for j, other in added if other == text), None)
        if j is None:
            out.append(f"removed: position {i} '{text}' is locked but was not emitted")
            continue
        added.remove((j, text))
        if abs(i - j) == 1 and locked[j] == current[i]:
            first, second = sorted((i, j))
            out.append(f"swapped: positions {first} and {second}: '{locked[first]}' and '{locked[second]}'")
        elif i != j:
            out.append(f"moved: '{text}' from position {i} to position {j}")
        else:
            # The same line at the same position of both listings: its neighbours changed, and they are named.
            out.append(f"position {i}: '{text}' is where it was, between instructions that changed")
    out.extend(f"added: position {j} {now(text)} was emitted but is not locked" for j, text in added)
    return out


def _split_section(lines: Sequence[str]) -> Tuple[str, Dict[str, List[str]]]:
    """``(kind, {part name: lines})`` of a lock section."""
    kind, parts, current = "values", {}, None
    for line in lines:
        if line.startswith(_KIND_MARK + " ") and not _DIGEST_LINE.fullmatch(line):
            kind = line[len(_KIND_MARK) :].strip()
        elif line.startswith(_PART_MARK + " "):
            current = parts.setdefault(line[len(_PART_MARK) :].strip(), [])
        else:
            if current is None:
                current = parts.setdefault("0", [])
            current.append(line)
    return kind, parts


def _kind_words(kind: str, mode: str = "") -> str:
    """A lock kind in the words of ``fx.region``; ``mode`` is the mode of the region, where it is known."""
    if kind == "check":
        return 'a compiler="check" region'
    if kind == "literal":
        return 'a lock="literal" region'
    if kind != "values":
        return repr(kind)  # not a kind this format writes
    words = {"auto": 'an "auto" region', "manual": 'a "manual" region with compiler="assist"'}
    return words.get(mode, 'a lock=True region that is not compiler="check"')


def _is_digest(part_lines: Sequence[str]) -> bool:
    return len(part_lines) == 1 and bool(_DIGEST_LINE.fullmatch(part_lines[0]))


def _digest_line(part_lines: Sequence[str]) -> str:
    """The one line a ``lock="digest"`` region keeps of a part: the sha256 of its compared lines."""
    if _is_digest(part_lines):
        return part_lines[0]
    compared = _compared(part_lines)
    digest = hashlib.sha256("\n".join(compared).encode("utf-8")).hexdigest()
    counts = " ".join(f"{name}={number}" for name, number in _part_added_counts(part_lines).items())
    return f"{_KIND_MARK} digest sha256:{digest} lines={len(compared)} {counts}"


def _digest_hash(line: str) -> str:
    """What a digest line compares as an error: the hash and the number of lines, not the counts."""
    return line.split(" waits=", 1)[0]


def _part_added_counts(part_lines: Sequence[str]) -> Optional[Dict[str, int]]:
    """The waits, nops and copies the compiler added to a part; ``None`` for a digest line that keeps none."""
    if _is_digest(part_lines):
        found = _DIGEST_LINE.fullmatch(part_lines[0])
        return dict(zip(("waits", "nops", "copies"), map(int, found.groups()[1:]))) if found[2] else None
    return _added_counts(
        [(0, line[len(_PADDING_MARK) :].strip()) for line in part_lines if line.startswith(_PADDING_MARK)]
    )


def _locked_counts(lines: Sequence[str]) -> Dict[str, Dict[str, int]]:
    """``{part: counts}`` of what the compiler added, as a lock section holds it, digest parts too."""
    counts = {part: _part_added_counts(part_lines) for part, part_lines in _split_section(lines)[1].items()}
    return {part: found for part, found in counts.items() if found is not None}


def _lost_lines(change: str) -> bool:
    """Whether a change of :func:`diff_section` is a locked line that is missing: one that may have left its loop."""
    change = _PART_HEAD.sub("", change)
    counts = _DIGEST_CHANGE.match(change)
    return change.startswith("removed: ") or bool(counts and int(counts[2]) < int(counts[1]))


def _any_digest(*sections: Sequence[str]) -> bool:
    return any(_is_digest(part) for lines in sections for part in _split_section(lines)[1].values())


def digest_section(lines: Sequence[str]) -> List[str]:
    """A lock section (:func:`section_lines`) as ``lock="digest"`` writes it: one line per part."""
    kind, parts = _split_section(lines)
    out = [] if kind == "values" else [f"{_KIND_MARK} {kind}"]
    for part, part_lines in parts.items():
        out.extend([f"{_PART_MARK} {part}", _digest_line(part_lines)])
    return out


def _as_locked(locked: Sequence[str], current: Sequence[str]) -> List[str]:
    """``current`` with its parts written as digests when ``locked`` keeps any, for a diff of the text.

    Every part, not only the ones the lock keeps as digests: a part the lock lacks would otherwise be printed
    in full in an error that says a digest keeps no lines.
    """
    if not _any_digest(locked):
        return list(current)
    out, part, held = [], None, []

    def flush():
        # A part of no lines is a digest too: the lock keeps one for it, and the text would show none.
        if part is not None:
            out.append(_digest_line(held))
        else:
            out.extend(held)

    for line in current:
        if line.startswith(_PART_MARK + " "):
            flush()
            part, held = line[len(_PART_MARK) :].strip(), []
            out.append(line)
        elif part is None:
            out.append(line)
        else:
            held.append(line)
    flush()
    return out


def diff_section(
    locked: Sequence[str], current: Sequence[str], emitted: Optional[Sequence[str]] = None, *, mode: str = ""
) -> List[str]:
    """Differences between two lock sections (:func:`section_lines`), part by part; empty when equal.

    ``mode`` is the mode of the region that ``current`` was written for, for the line about its kind.
    """
    was_kind, was = _split_section(locked)
    now_kind, now = _split_section(current)
    shown = dict(zip(current, emitted or []))
    out = []
    if was_kind != now_kind:
        out.append(f"the lock was written for {_kind_words(was_kind)}, the region is now {_kind_words(now_kind, mode)}")
    many = len(was) > 1 or len(now) > 1
    for part in sorted(set(was) | set(now), key=_part_key):
        head = f"part {part}: " if many else ""
        if part not in now:
            out.append(
                f"{head}is locked ({_plural(len(_compared(was[part])), 'line')}) but the region has no such part now"
            )
        elif part not in was:
            out.append(f"{head}is new: the lock has no such part ({_plural(len(_compared(now[part])), 'line')})")
        elif _is_digest(was[part]) or _is_digest(now[part]):
            locked_line, line = _digest_line(was[part]), _digest_line(now[part])
            if _digest_hash(locked_line) != _digest_hash(line):
                counts = (_DIGEST_LINE.fullmatch(text).group(1) for text in (locked_line, line))
                out.append(
                    f"part {part}: differs from the digest the lock holds ({' lines locked, '.join(counts)} now), "
                    "and a digest keeps no lines. fix: to see the lines, lock the region with lock=True and "
                    "rewrite the lock with FLYDSL_REGION_LOCK=update"
                )
        else:
            lines = now[part]
            out.extend(
                head + change for change in diff_listing(was[part], lines, [shown.get(line, line) for line in lines])
            )
    return out


def _added_by_compiler(lines: Sequence[str]) -> Dict[str, List[Tuple[int, str]]]:
    """``{part: [(index of the compared line it follows, text)]}`` of the ``~`` lines of a section.

    A part a digest stands for is not in it.
    """
    out: Dict[str, List[Tuple[int, str]]] = {}
    for part, part_lines in _split_section(lines)[1].items():
        if _is_digest(part_lines):
            continue  # a digest keeps nothing of what the compiler added
        index, items = -1, []
        for line in part_lines:
            if line.startswith(_PADDING_MARK):
                items.append((index, line[len(_PADDING_MARK) :].strip()))
            else:
                index += 1
        out[part] = items
    return out


def _added_counts(items: Sequence[Tuple[int, str]]) -> Dict[str, int]:
    counts = {"waits": 0, "nops": 0, "copies": 0}
    for _index, asm in items:
        counts[{"wait": "waits", "nop": "nops"}.get(_padding_kind(asm), "copies")] += 1
    return counts


def _padding_changes(locked: Sequence[str], current: Sequence[str]) -> Dict[str, List[str]]:
    """What the compiler added now and not when the lock was written, and the other way round: ``{part: lines}``."""
    was, now = _added_by_compiler(locked), _added_by_compiler(current)
    # Not compared in a part either side keeps as a digest.
    digests = {
        part
        for lines in (locked, current)
        for part, part_lines in _split_section(lines)[1].items()
        if _is_digest(part_lines)
    }
    was = {part: items for part, items in was.items() if part not in digests}
    now = {part: items for part, items in now.items() if part not in digests}
    was_lines = {part: _compared(lines) for part, lines in _split_section(locked)[1].items()}
    now_lines = {part: _compared(lines) for part, lines in _split_section(current)[1].items()}

    changes: Dict[str, List[str]] = {}
    for part in sorted(set(was) | set(now), key=_part_key):
        old, new = was.get(part, []), now.get(part, [])
        before, behind = was_lines.get(part, []), now_lines.get(part, [])
        # A position is the same instruction in the lock and now only while the part has the locked
        # instructions, whatever their operands. Where it has others, what was added is compared without
        # its place: a line that names a place that only moved would be a false one.
        placed = [line.split()[0] for line in before] == [line.split()[0] for line in behind]

        def same(item, placed=placed):
            # A copy between unplanned registers (only a values lock has one as a "~" line): which registers
            # the allocator chose is not compared, as for the instructions. The value it copies is in the
            # compared lines that read it.
            index, asm = item
            if not _padding_kind(asm):
                asm = _REG.sub(lambda m: m.group(1) if m.group(2) else f"{m.group(1)}[{_width(m)}]", asm)
            return (index if placed else None), asm

        def after(index, lines):
            return f" after position {index}" + (f" ('{lines[index]}')" if 0 <= index < len(lines) else "")

        gone = Counter(map(same, old)) - Counter(map(same, new))
        came = Counter(map(same, new)) - Counter(map(same, old))
        lines = []
        for mark, items, left, source in (("-", old, gone, before), ("+", new, came, behind)):
            for item in items:
                if left[same(item)] > 0:
                    left[same(item)] -= 1
                    lines.append(f"{mark} {item[1]}" + (after(item[0], source) if placed else ""))
        if lines:
            changes[part] = lines
    # A digest keeps no "~" lines, only their counts: a changed count is told without lines.
    was_counts, now_counts = _locked_counts(locked), _locked_counts(current)
    for part in digests & set(was_counts) & set(now_counts):
        old, new = was_counts[part], now_counts[part]
        lines = [f"{name}: {old[name]} locked, {new[name]} now" for name in old if old[name] != new[name]]
        if lines:
            changes[part] = lines
    return {part: changes[part] for part in sorted(changes, key=_part_key)}


def check_locks(
    report: dict,
    regions: Mapping[int, RegionInfo],
    *,
    update: Optional[bool] = None,
) -> List[str]:
    """Compare every locked region of ``report`` with its lock file.

    A difference in what the lock compares raises :class:`RegionError` with the
    instructions named and a diff. So does a change of the waves per SIMD that
    the registers of the kernel allow against the locked occupancy. A change of
    what the compiler added (waits, nops, copies between unplanned registers),
    one line per change and also kept in the report (``added_changes``,
    ``locked``), is a :class:`RegionWarning`, whatever ``hazards=`` of the region
    says; when the check fails it is part of the error. With ``update``
    (default: the ``FLYDSL_REGION_LOCK=update`` switch) nothing is compared and
    the lock files are rewritten instead; a file that would not change is left
    untouched. Returns the notes, which only an update has: each is a
    :class:`RegionWarning` too. A lock file that does not exist is written as
    an update would, with one line on stderr, and nothing is compared. A file
    that lacks a section of this build takes it, with one line on stderr; the
    sections it holds are compared. With ``FLYDSL_REGION_LOCK=compare`` (and
    no ``update``) nothing is written: a missing file or section is an error.
    """
    if update is None:
        update = env.region.lock == "update"
    # A build that must not change the source tree, such as a CI run: what is not locked yet is a failure.
    compare = not update and env.region.lock == "compare"
    for entry in report["regions"]:
        if entry.get("id") in regions:
            entry.setdefault("name", regions[entry["id"]].name)  # a nested region is marked by its name
    parts = region_parts(report)
    kernel, arch = report.get("kernel", "?"), report.get("arch", "?")
    wanted: Dict[Path, Dict[str, List[str]]] = {}
    emitted: Dict[str, List[str]] = {}
    full: Dict[str, List[str]] = {}
    comments: Dict[str, str] = {}
    region_of: Dict[str, int] = {}
    owned: Dict[Path, set] = {}
    for rid, info in regions.items():
        if not info.lock:
            continue
        if rid not in parts:
            raise RegionError(
                f'region "{info.name}" (id {rid}) is locked, but the region report of {kernel} has no such region',
                report=report,
            )
        if not info.kernel_file:
            raise RegionError(f'region "{info.name}" is locked, but no kernel file is known for its lock')
        key = lock_key(report, dict(parts[rid][0], name=info.name), info.spec)
        path = lock_file(info.kernel_file)
        kind = _lock_kind(info, parts[rid][0])
        planned = _planned(report)
        lines = section_lines(report, rid, kind)
        full[key] = lines
        # What the file holds: a region locked with lock="digest" keeps one line per part.
        wanted.setdefault(path, {})[key] = digest_section(lines) if info.lock == "digest" else lines
        # The assembly text behind every line, for the findings.
        texts = iter([asm for part in parts[rid] for _line, asm in _part_lines(part, planned, kind)])
        emitted[key] = [line if line[:1] in (_KIND_MARK, _PART_MARK, _NESTED_MARK) else next(texts) for line in lines]
        # Kept with the section and not compared: the configuration, and what decides the occupancy.
        comments[key] = "\n".join(text for text in (info.config, _occupancy_text(report.get("occupancy"))) if text)
        region_of[key] = rid
        # Sections this kernel, arch and specialisation owns: the other ones are stale on update.
        owned.setdefault(path, set()).add((f"{kernel}/", f"@{arch}#{info.spec}" if info.spec else f"@{arch}"))

    notes: List[str] = []
    errors: List[str] = []
    # Each with its place among the errors: when the compile fails it is part of the one error, in order.
    added: List[Tuple[int, str]] = []
    for path, current in wanted.items():
        if compare and not path.exists():
            errors.extend(
                f"[{key}] has no section in {path}: the file does not exist, and FLYDSL_REGION_LOCK=compare writes "
                f"none ({len(_compared(full[key]))} lines to lock). fix: write it with a build without "
                "FLYDSL_REGION_LOCK=compare, and keep it with the source"
                for key in current
            )
            continue
        # The first build of a locked region: the file is written and the build goes on.
        new = not update and not path.exists()
        if update or new:
            fmt, stored = _read_lock(path)
            if fmt not in _LOCK_READ and stored:
                # Its sections cannot be turned into this format: only a compile of their kernel can write them.
                dropped = sorted(key for key in stored if key not in current)
                if dropped:
                    notes.append(
                        f"{path} was a region lock of format {fmt}; rewritten in format {LOCK_FORMAT}. "
                        f"{len(dropped)} sections of other kernels or configurations were dropped and have to be "
                        "written again by a compile of theirs: " + ", ".join(dropped)
                    )
                stored = {}
            kept = {
                key: lines
                for key, lines in stored.items()
                if not any(key.startswith(head) and key.endswith(tail) for head, tail in owned[path])
            }
            for key, lines in current.items():
                changes = diff_section(stored[key], lines) if key in stored else []
                # The same code locked with lock=True and now with lock="digest", or the other way, is no change.
                if (
                    key in stored
                    and _compared(stored[key]) != _compared(lines)
                    and (changes or not _any_digest(stored[key], lines))
                ):
                    count = len(changes) or 1
                    notes.append(f"[{key}] rewritten in {path}: {count} differences from what was locked")
                # What the compiler added, as the section written here holds it: kept in the report.
                locked_counts = _locked_counts(lines)
                for part in parts[region_of[key]]:
                    name = part.get("part") or "0"
                    if name in locked_counts:
                        part["locked"] = locked_counts[name]
            kept.update(current)
            # The comments of the sections that stay as they are stay with them.
            was = {key: "\n".join(lines) for key, lines in _read_comments(path).items()}
            now = {**was, **{key: comments[key] for key in current}}
            # What the LDS of one launch allows is no reason to write: another launch of the kernel differs there.
            changed = any(_LDS_WAVES.sub("", now[k]) != _LDS_WAVES.sub("", was.get(k, "")) for k in current)
            if kept != stored or fmt != LOCK_FORMAT or not path.exists() or changed:
                _write_lock(path, kept, now)
            if new:
                total = sum(len(lines) for lines in current.values())
                print(
                    f"region lock: {path} did not exist; wrote it with {_plural(total, 'line')} for "
                    f"{_plural(len(current), 'region')}. Later builds are compared with it.",
                    file=sys.stderr,
                )
            continue
        stored = read_lock(path)
        locked_comments = _read_comments(path)
        # A section not written yet is a first build of it, as a file not written yet is: a new arch, shape or
        # configuration of a locked kernel is no edit of a locked region.
        lacking = [] if compare else [key for key in current if key not in stored]
        if lacking:
            elsewhere = {}
            for key in lacking:
                base = key.split("#", 1)[0]
                others = sorted(other for other in stored if other.split("#", 1)[0] == base)
                if others:
                    elsewhere[key] = others
            stored.update((key, current[key]) for key in lacking)
            locked_comments.update((key, comments[key].split("\n")) for key in lacking)
            _write_lock(path, stored, {key: "\n".join(lines) for key, lines in locked_comments.items()})
            total = sum(len(current[key]) for key in lacking)
            text = (
                f"region lock: {path} had no section for {_plural(len(lacking), 'region')} of this build; added "
                f"{_plural(total, 'line')}. Later builds are compared with it."
            )
            if elsewhere:
                # Most often a constant of the factory changed: each value adds a section, and none is compared.
                text += (
                    "".join(
                        f" [{key}]: the file locks this region for other signatures or configurations: "
                        f"{', '.join(others)}. what changed in the key: "
                        f"{_changed_key_text(key, others, locked_comments, comments)}."
                        for key, others in elsewhere.items()
                    )
                    + " The key of a section ends with a digest of the kernel's signature and of the plain "
                    "constants the kernel function reads from the function that makes it, such as an argument of "
                    "a factory, so a change of one of them is another section. fix: read a value that changes from "
                    "build to build, such as an instruction order, from a module-level table, which is not part "
                    "of the key; FLYDSL_REGION_LOCK=compare refuses a missing section"
                )
            print(text, file=sys.stderr)
        for key in current:
            lines = full[key]
            if key not in stored:
                base = key.split("#", 1)[0]
                others = sorted(other for other in stored if other.split("#", 1)[0] == base)
                arches = sorted(other for other in stored if _key_parts(other)[0] == _key_parts(key)[0])
                if not others and arches:
                    errors.append(
                        f"[{key}] has no section in {path} ({len(_compared(lines))} lines to lock); the file locks "
                        f"this region for other arches: {', '.join(arches)}. what changed in the key: "
                        f"{_changed_key_text(key, arches, locked_comments, comments)}. fix: write it with "
                        "FLYDSL_REGION_LOCK=update"
                    )
                    continue
                if not others:
                    errors.append(
                        f"[{key}] has no section in {path}; write it with FLYDSL_REGION_LOCK=update "
                        f"({len(_compared(lines))} lines to lock)"
                    )
                    continue
                # The region is locked under another key: most often a constant of the factory changed, and
                # an update would only add a section per value instead of comparing the code.
                errors.append(
                    f"[{key}] has no section in {path} ({len(_compared(lines))} lines to lock); the file locks this "
                    f"region for other signatures or configurations: {', '.join(others)}. what changed in the key: "
                    f"{_changed_key_text(key, others, locked_comments, comments)}. The key of a section "
                    "ends with a digest of the kernel's signature and of the plain constants (numbers, strings, "
                    "booleans, None, and tuples, lists and dicts of them) the kernel function reads from the "
                    "function that makes it, such as an argument of a factory, so a change of one of them is "
                    "another section. fix: read a value that changes from build to build, such as an instruction "
                    "order, from a module-level table, which is not part of the key; or, if this is a new "
                    "configuration to lock, write it with FLYDSL_REGION_LOCK=update"
                )
                continue
            info = regions[region_of[key]]
            changes = diff_section(stored[key], lines, emitted[key], mode=info.mode)
            left = sum(_left_the_loop(part) for part in parts[region_of[key]])
            if left and any(_lost_lines(change) for change in changes):
                # Only a locked instruction that is missing can be one that left the loop; the lock does not record
                # whether it was written with hoist=True, so the line is a condition.
                changes.insert(
                    0,
                    f"hoist=True took {_plural(left, 'instruction')} of the region out of its loop (the hoisted "
                    "column of the report); if the lock was written without hoist=True, "
                    + ("it is" if left == 1 else "they are")
                    + " among the changes below",
                )
            if changes and _any_digest(stored[key]) and not any(_DIGEST_CHANGE.search(c) for c in changes):
                # A part the lock lacks or no longer has is shown as a digest too; the change says where the text is.
                changes.append(
                    "a digest lock keeps no lines, so the parts are shown as digests. fix: to see the lines, lock "
                    "the region with lock=True and rewrite the lock with FLYDSL_REGION_LOCK=update"
                )
            if changes:
                was, now = _compared(stored[key]), _compared(_as_locked(stored[key], lines))
                diff = difflib.unified_diff(was, now, "locked", "compiled", lineterm="", n=2)
                errors.append(
                    "\n".join(
                        [
                            f"[{key}] no longer matches {path}:",
                            _SAME_KEY,
                            *(f"  {c}" for c in changes),
                            *diff,
                        ]
                    )
                )
            # The number of waves a SIMD can hold follows from the registers of the whole kernel: a change
            # is a change of throughput that no line of the region shows. What the LDS of one launch allows
            # is not compared: the same kernel is launched with more than one work-group size.
            was_occupancy, occupancy = _locked_occupancy(locked_comments.get(key, [])), report.get("occupancy") or {}
            allowed = occupancy.get("waves_by_registers")
            if was_occupancy.get("waves") and allowed and was_occupancy["waves"] != allowed:
                # Without lds_waves=, which is not what differs here.
                now_text = _LDS_WAVES.sub("", _occupancy_text(occupancy)[len(_OCCUPANCY) :]).strip()
                was_text = " ".join(f"{name}={value}" for name, value in was_occupancy.items() if name != "lds_waves")
                errors.append(
                    f"[{key}] the registers of the kernel now allow {allowed} waves per SIMD, the lock was written "
                    f"at {was_occupancy['waves']} (locked: {was_text}; now: {now_text})"
                )
            # What the compiler added, against the lock: kept in the report, and a change is told.
            locked_counts = _locked_counts(stored[key])
            changed = _padding_changes(stored[key], lines)
            for part in parts[region_of[key]]:
                name = part.get("part") or "0"
                if name in locked_counts:
                    part["locked"] = locked_counts[name]
                if name in changed:
                    part["added_changes"] = changed[name]
            if changed:
                many = len(parts[region_of[key]]) > 1
                lines_out = [(f"part {name}: " if many else "") + line for name in changed for line in changed[name]]
                was_n = sum(sum(counts.values()) for counts in locked_counts.values())
                # A digest written before the counts were kept counts on neither side.
                uncounted = {p for p, held in _split_section(stored[key])[1].items() if _is_digest(held)} - set(
                    locked_counts
                )
                now_n = sum(sum(c.values()) for p, c in _locked_counts(lines).items() if p not in uncounted)
                added.append(
                    (
                        len(errors),
                        f"[{key}] what the compiler added changed ({was_n} locked, {now_n} now):\n"
                        + "\n".join(f"  {line}" for line in lines_out),
                    )
                )
    # Errors arise only without update and notes only with it: a compile has one kind or the other.
    if errors:
        for at, text in reversed(added):
            errors.insert(at, text)
        errors.append("If the change is intended, rewrite the lock with FLYDSL_REGION_LOCK=update.")
        raise RegionError("region lock check failed\n" + "\n".join(errors), report=report)
    if added:
        # What the compiler adds follows from code the author did not write in the region too: a load left
        # pending by code in front of it is waited for at its first use inside. The binary is the region as
        # locked with those waits, so the change is told, and the compile goes on.
        _warn(
            "region lock: what the compiler added changed; the instructions, their order and the waves per SIMD "
            "are as locked\n"
            + "\n".join(text for _at, text in added)
            + "\nCode in front of a region can change what the compiler adds inside it: for example, a load it "
            "leaves pending is waited for at its first use in the region. A wait written in front of the region, or of its loop, keeps "
            "that out of the region. If the change is intended, rewrite the lock with FLYDSL_REGION_LOCK=update."
        )
    for note in notes:
        _warn(f"region lock: {note}")
    return notes


def enforce(
    report_path,
    regions: Optional[Mapping[int, RegionInfo]] = None,
    tags: Optional[Mapping[int, str]] = None,
    *,
    kernel_mode: Optional[str] = None,
    written: Optional[Mapping[int, Mapping[str, int]]] = None,
    mirs: Optional[Tuple[Optional[Sequence[tuple]], Optional[Sequence[tuple]]]] = None,
    atoms: Optional[Tuple[Optional[Sequence[tuple]], Optional[Sequence[tuple]]]] = None,
    lds_loads: Optional[Mapping] = None,
    resources: Optional[Sequence[tuple]] = None,
    waves_asked: Optional[int] = None,
) -> dict:
    """What a compile does with its region report; raises :class:`RegionError` or returns the report.

    Reads and names the report, keeps a copy when ``FLYDSL_REGION_REPORT`` names a
    directory, then checks that it covers what was declared, the violations, the
    waits and nops the compiler needed in a ``compiler="check"`` region (a
    :class:`RegionWarning`, given last and only when nothing is wrong: a compile
    that fails, also on its locks, gives the error and no warning), the
    ``fx.rocdl.mir`` of a manual region that is in no emitted instruction
    (:func:`check_removed_mirs`; ``mirs`` is what the front end found traced and
    handed to LLVM, :func:`_add_lost_mirs`), the ``fx.copy`` / ``fx.gemm`` of a
    manual region that is several atom calls (:func:`check_atom_calls`; ``atoms``
    is what the front end found traced and expanded, :func:`_add_atom_calls`),
    the loads into LDS of a manual region that have no alias scope (:func:`check_lds_loads`; ``lds_loads``
    is what the front end found, :func:`_add_lds_loads`), the buffer resources without a bound that a machine
    instruction of a manual region reads (:func:`check_resources`; ``resources``, :func:`_add_resources`), the
    waves per SIMD the kernel asked for and its registers do not allow (:func:`check_waves`; ``waves_asked`` is
    the lower bound of its ``rocdl.waves_per_eu``, 0 for none, :func:`add_asked_waves`), and the locks.
    The caller must not return or cache the binary when this raises.
    """
    report = name_report(load_report(report_path), regions, tags)
    if mirs is not None:
        _add_lost_mirs(report, *mirs)
    if atoms is not None:
        _add_atom_calls(report, *atoms)
    _add_lds_loads(report, lds_loads)
    _add_resources(report, resources)
    add_asked_waves(report, waves_asked)
    if env.region.report:
        save_report(report, os.path.expanduser(env.region.report))
    check_complete(report, regions or {}, kernel_mode)
    # One error with everything that is wrong, so that one compile tells the author all of it.
    problems = []
    checks = (check_report, lambda rep: check_written(rep, written), check_placement_copies)
    for check in checks:
        try:
            check(report)
        except RegionError as exc:
            problems.append(str(exc))
    warning, error = _padding_findings(report, regions or {})
    mir_warning, mir_error = _removed_mir_findings(report)
    atom_warning, atom_error = _atom_call_findings(report)
    problems.extend(text for text in (error, mir_error, atom_error) if text)
    if problems:
        raise RegionError("\n".join(problems), report=report)
    try:
        check_locks(report, regions or {})
    finally:
        # With what the lock check added: the counts of the lock and what changed against it.
        if env.region.report:
            save_report(report, os.path.expanduser(env.region.report))
    # Last, behind the lock check too: a compile that fails gives no warning.
    for text in (warning, mir_warning, atom_warning):
        if text:
            _warn(text)
    check_lds_loads(report)
    check_resources(report)
    check_waves(report)
    return report
