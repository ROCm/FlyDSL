# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Region report.

The region checker in LLVM never fails a compile. It writes one JSON report per
kernel; this module reads it, raises :class:`RegionError` for a region or a
manual-mode block that does not keep what the kernel source declares, and prints
the report as tables.

Report, one object per kernel::

    {"kernel": "gemm_kernel_0", "arch": "gfx942", "llvm": "...", "kernel_mode": "auto",
     "fenced_loops": ["bb.5"], "status": "ok", "violations": [],
     "relocated": ["'s_add_u32 ...' in bb.2 (getelementptr) was written in region 3 and is outside it"],
     "regions": [{"id": 3, "part": "0.then.0", "parent": 2, "mode": "manual", "block": "bb.5",
                  "status": "ok" | "violation",
                  "order": {"result": "ok", "removed": [], "moved_out": [], "reordered": [],
                            "duplicated": [], "created": [{"pos": 17, "asm": "...", "by": "allocation"}]},
                  "violations": [{"check": "one-block", "message": "..."}],
                  "listing": [{"pos": 0, "k": 7, "asm": "ds_read_b128 v[30:33], v2", "defs": ["v[30:33]"],
                               "src": "...", "ir": "..."}],
                  "added_lines": [{"after_pos": 9, "asm": "s_waitcnt lgkmcnt(0)", "origin": "compiler", "for_pos": 10}],
                  "atom_calls": [{"op": "fx.copy", "src": "k.py:41", "ops": 1, "calls": 8}],
                  "unscoped_lds_loads": [{"src": "k.py:52", "loads": 4, "lds_variables": 2, "cause": "integer"}]}]}

``mode`` of an entry is ``"auto"`` or ``"manual"``.

``status`` decides: any value but ``"ok"`` is a violation, and the items whose
``result`` is not ``"ok"`` say why. A manual-mode block of a kernel without
regions is an entry without ``id``. Ids are integers; the front end owns their
names and passes them in (:class:`RegionInfo`).

A region that holds a branch, a loop or another region is reported as its
**parts**, one entry per part with the same ``id``: a part is a stretch of one
basic block, named by its place in the control structure the kernel source wrote
(``0``, ``1``, ``0.then.0``, ``0.else.0``, ``1.loop.0``, ``0+1`` for the stretch
after a nested region). A nested region has entries of its own, with ``parent``.

``added_lines`` holds the waits and nops of a part. ``origin`` is ``"author"`` for
one the kernel source wrote and ``"compiler"`` for one LLVM added for the
instruction at ``for_pos``. LLVM recomputes its own for the final order and
registers; nothing here removes or weakens one.

``accesses`` counts the loads and stores through a pointer that reached the code
generator, per region and kind (``load.as<address space>``,
``store.as<address space>``); a read or write through a buffer resource is not
counted. The front end counts what was
written (:func:`check_written`): a load it merged with an identical one, or
deleted because nothing reads it, is a violation in manual-mode code, as one
that LLVM removes is. ``occupancy`` holds the registers of the kernel and the
number of waves of it a SIMD holds.
"""

import dataclasses
import json
import os
import re
import threading
import warnings
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from ..utils import env
from ..utils.file import atomic_write
from .diagnostics import DSLCompileError

__all__ = [
    "RegionError",
    "RegionWarning",
    "RegionInfo",
    "add_asked_waves",
    "check_complete",
    "check_atom_calls",
    "check_lds_loads",
    "check_waves",
    "check_report",
    "check_written",
    "enforce",
    "format_report",
    "load_report",
    "name_report",
    "region_parts",
    "save_report",
    "warnings_last",
]

# Marks of a printed listing: a wait or nop the compiler added, and a copy it added (the "copies" column).
_PADDING_MARK = "~"
_COPY_MARK = "c"
# What the order check of a region finds: the key of the report's order item and how a message names it.
_ORDER_KINDS = (
    ("moved_out", "moved out of the region"),
    ("reordered", "reordered"),
    ("duplicated", "duplicated"),
)
# The key of the instructions the compiler made in a region (a register copy, a constant): the tables list
# them, and they fail no check.
_ORDER_CREATED = "created"
# Moved arithmetic that forms an address: the text of a "relocated" item names the IR opcode it was selected from,
# behind the block and, when that block holds a region, the part it holds ("in bb.6, the block of region 2 (").
_ADDRESS = re.compile(r"(?:' in bb\.\d+(?:, the block of [^(]*)?|^an instruction) \(getelementptr\b")
# A reader of a printed report meets the word nowhere else; an error head stays short.
_FENCED = " (loops that hold manual code: the compiler moves nothing out of them)"
# What the "order" column is a result of: printed under the summary table when a row has one.
_ORDER_SCOPE = (
    "order: of the instruction-level ops only; arithmetic between them is not checked and can be merged or emitted "
    "behind an op written after it"
)
# "s_wait_*" instructions that are the author's, not wait counters LLVM recomputes.
_AUTHORED_WAITS = ("s_wait_event", "s_wait_idle")
# A register token of the assembly text: v3, s[4:5], a[0:15].
_REG = re.compile(r"\b([vsa])(?:(\d+)|\[(\d+):(\d+)\])(?![\w\[])")


# A copy from one register to another, as register allocation adds and removes them.
_COPY = re.compile(r"^(?:s_mov_b32|s_mov_b64|v_mov_b32_e32|v_mov_b32_e64|v_mov_b64) (\S+), (\S+)$")
# The first file and line of an MLIR location: in a call site, the line the op was written on.
_MLIR_LOC = re.compile(r'"([^"]+)":(\d+):\d+')
# The IR name of a register placement: an instruction selected for one is a copy into the place.
_PLACEMENT = "llvm.amdgcn.sched."
_RELOCATED = re.compile(r"was written in (?:part (\S+) of )?region (\d+) and is outside it")
_PART_WORDS = {"then": 0, "else": 1, "loop": 2}


class RegionError(DSLCompileError):
    """A region or a manual-mode block does not keep what the kernel source declares."""

    def __init__(self, message: str, *, report: Optional[dict] = None, diagnostics: Optional[list] = None):
        super().__init__(message, diagnostics=diagnostics)
        self.report = report


class RegionWarning(RuntimeWarning):
    """Something the compile went on with that the author of the kernel should know.

    In manual code: a ``fx.copy`` / ``fx.gemm`` that is several atom calls, a
    load into LDS without an alias scope, an unroll request on a loop. For
    the kernel: fewer waves per SIMD than it asked for. For a switch: a name
    in ``FLYDSL_REGION_MODE`` that no region of the compile has.

    To make it an error: ``warnings.simplefilter("error", flydsl.RegionWarning)``
    in the script; for pytest, ``-W error::flydsl.RegionWarning`` or a
    ``filterwarnings`` entry. ``python -W`` and ``PYTHONWARNINGS``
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
    kernel_file: Optional[str] = None  # the file that holds the region's ``with`` statement
    #: The line of the region's ``with`` statement in ``kernel_file``; 0 if not known. Messages name the region
    #: with it.
    line: int = 0
    mode: str = "manual"  # "auto" or "manual"
    #: ``{hint op: count}`` of the scheduling hints the trace dropped in the region's manual code.
    dropped_hints: Mapping[str, int] = dataclasses.field(default_factory=dict, compare=False)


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
# Registers
# --------------------------------------------------------------------------- #


def _units(token: str) -> Optional[Tuple[str, int, int]]:
    """``(class, first, last)`` of a register token such as ``v3`` or ``s[4:5]``."""
    m = _REG.fullmatch(token)
    if not m:
        return None
    cls, one, lo, hi = m.groups()
    return (cls, int(one), int(one)) if one is not None else (cls, int(lo), int(hi))


def _is_copy(rec: dict, asm: str) -> Optional[Tuple[tuple, tuple]]:
    """``(destination, source)`` if the instruction is a copy from one register to another of the same size."""
    m = _COPY.match(asm)
    if not m:
        return None
    dst, src = _units(m.group(1)), _units(m.group(2))
    if not dst or not src or dst[2] - dst[1] != src[2] - src[1]:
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


# The M0 copy the compiler puts in front of an LDS load: its IR is the load. A constant it sets there
# (``s_movk_i32 m0, K``) is the LDS address of the load and no copy.
_M0_COPY = re.compile(r"s_mov_b32 m0, s\d+")


def _is_m0_copy(rec: dict, asm: str) -> bool:
    return bool(_M0_COPY.fullmatch(asm)) and ".load.lds" in str(rec.get("ir") or "")


def _part_copies(region: dict) -> int:
    """The number of copies from one register to another in a part."""
    return sum(
        _is_copy(rec, asm) is not None for rec, asm, origin in _emitted(region) if rec is not None and origin is None
    )


# --------------------------------------------------------------------------- #
# Reading and naming
# --------------------------------------------------------------------------- #


def load_report(path) -> dict:
    """Read the report of one kernel. An unreadable report is a :class:`RegionError`."""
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
    for region in report["regions"]:
        if not isinstance(region, dict) or "status" not in region:
            raise RegionError(f"malformed region report {path}: a region entry has no 'status'. {cure}")
        _added_lines_key(region)
        if "mode" in region and region["mode"] not in _MODES:
            raise RegionError(
                f"malformed region report {path}: a region entry has the mode {region['mode']!r}, "
                f"expected one of {', '.join(_MODES)}. {cure}"
            )
    return report


#: LLVM's key for the waits and nops of a part; the report a user reads has them under ``added_lines``.
_LLVM_ADDED_LINES = "padding"


def _added_lines_key(region: dict) -> None:
    """Move LLVM's key to ``added_lines``; also for a report stored with an artifact cached before the name."""
    if _LLVM_ADDED_LINES in region and "added_lines" not in region:
        region["added_lines"] = region.pop(_LLVM_ADDED_LINES)


#: The modes a region entry of a report can have.
_MODES = ("auto", "manual")


def name_report(
    report: dict,
    regions: Optional[Mapping[int, RegionInfo]] = None,
) -> dict:
    """Write the front end's names for region ids into ``report``, and what follows from them.

    Per entry: ``name``; ``parts``, the number of parts of its region; ``relocated``,
    the arithmetic written in it that was emitted elsewhere; ``added``, the waits,
    nops and copies the compiler added. Then :func:`mark_actions`.
    """
    regions = regions or {}
    parts = region_parts(report)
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
            # Counted by this compile only: a dropped hint leaves no trace in the IR, so a cached report of the
            # same IR may hold the count of hints that are gone from the source.
            region.pop("dropped_hints", None)
            # Counted for the region, so kept on its first part.
            if info.dropped_hints and rid is not None and region is parts[rid][0]:
                region["dropped_hints"] = dict(info.dropped_hints)
        if rid is not None:
            region["parts"] = len(parts[rid])
        region["relocated"] = []
        kinds = [_padding_kind(_norm(rec.get("asm", ""))) for rec in region.get("added_lines") or []]
        compiler = [(rec.get("origin") or "compiler") == "compiler" for rec in region.get("added_lines") or []]
        region["added"] = {
            "waits": sum(1 for kind, ours in zip(kinds, compiler) if ours and kind == "wait"),
            "nops": sum(1 for kind, ours in zip(kinds, compiler) if ours and kind == "nop"),
            "copies": _part_copies(region),
        }
    for text in report.get("relocated") or []:
        m = _RELOCATED.search(text)
        if not m:
            continue
        for region in parts.get(int(m.group(2)), []):
            if m.group(1) is None or region.get("part") == m.group(1):
                region["relocated"].append(text)
                break
    return mark_actions(report)


def mark_actions(report: dict) -> dict:
    """Write ``action`` into every entry of ``report["regions"]`` and ``action_needed`` into the report.

    ``action`` is ``"edit"`` for an entry whose status is not ``"ok"``: the source has to change. Else it is
    ``"none"``. ``action_needed`` is true when an entry's action is not ``"none"``, or the kernel's own status
    is not ``"ok"``. The keys are added; no other key of the report changes.
    """
    for region in report["regions"]:
        region["action"] = "edit" if region["status"] != "ok" else "none"
    kernel = report.get("status", "ok") != "ok"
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


#: What to do about each kind of finding of the region check: one sentence that starts with its class,
#: ``fix:`` (what to write, move or drop) or ``accept:`` (the switch that turns the check off). A message
#: gives it once per kind, behind the first line of that kind.
_KIND_CURES = {
    "moved out": "fix: write the op inside the `if` that reads its value; for a buffer resource, make the buffer tensor before the region instead.",
    "reordered": "fix: end the region in front of the instruction this line names.",
    "duplicated": "fix: compute the value once in front of the region and read that value in the region.",
    "removed": "fix: write the access once and use its value, or write the one wide access the compiler made of neighbouring ones.",
    "shape": "fix: end the region in front of the control flow it cannot hold (a loop with a second exit, a switch) and begin a new region behind it.",
    "one-block": "fix: write an op that the compiler turns into a loop of its own (such as reading the element of a vector at an index that is not a constant) in front of the region or behind it, and end a region inside the region around it.",
}
# Which kind a line of the region check is, by how it begins.
_KIND_OF_LINE = (
    ("moved out", re.compile(r"order: moved out of the region: ")),
    ("reordered", re.compile(r"order: reordered: ")),
    ("duplicated", re.compile(r"order: duplicated: ")),
    ("removed", re.compile(r"removed: ")),
    ("shape", re.compile(r"shape: ")),
    ("one-block", re.compile(r"one-block: ")),
)
# A line that already says what to do: a cure sentence in it.
_HAS_CURE = re.compile(r"(?:^|[.!?;] )(?:fix|accept):")


def _cured(lines: Sequence[str], seen: set) -> List[str]:
    """``lines`` with the cure of its kind behind the first line of each kind that ``seen`` does not hold yet."""
    out = []
    for line in lines:
        kind = next((kind for kind, start in _KIND_OF_LINE if start.match(line.lstrip())), None)
        if kind and kind not in seen and not _HAS_CURE.search(line):
            seen.add(kind)
            line = f"{line.rstrip('.')}. {_KIND_CURES[kind]}"
        out.append(line)
    return out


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


def _region_problems(region: dict) -> List[str]:
    """One line per failed item of a region, each naming its instruction or value."""
    out = []
    order = region.get("order") or {}
    if order.get("result", "ok") != "ok":
        found = False
        for key, verb in _ORDER_KINDS:
            for item in order.get(key) or []:
                found = True
                out.append(f"order: {verb}: {_where(item)}")
        # The result is "violated" for any violation of the region; say so only if nothing else explains it.
        if not found and not region.get("violations"):
            out.append(f"order: {order['result']}")
    out.extend(_violation_lines(region.get("violations") or []))
    return out


def check_report(report: dict) -> None:
    """Raise :class:`RegionError` if the kernel, a region or a manual-mode block has a violation."""
    blocks = []
    if report.get("status", "ok") != "ok":
        blocks.append(("kernel", _violation_lines(report.get("violations") or [])))
    for region in report["regions"]:
        if region["status"] != "ok":
            where = f"{_label(region)} ({region.get('mode', '?')}, {region.get('block', '?')})"
            blocks.append((where, _region_problems(region)))
    if not blocks:
        return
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
            lines.append(f"  {problem}")
    raise RegionError("\n".join(lines), report=report)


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


def _atom_call_warning(report: dict) -> str:
    """The text of :func:`check_atom_calls`; empty when no ``fx.copy`` / ``fx.gemm`` of a manual region is several
    atom calls."""
    found = [
        f"  {_atom_call_line(region, item)}"
        for region in report["regions"]
        if region.get("mode") == "manual"
        for item in region.get("atom_calls") or []
    ]
    if not found:
        return ""
    return "\n".join([f"a fx.copy or fx.gemm in a manual region is several atom calls: {_kernel_line(report)}"] + found)


def check_atom_calls(report: dict) -> None:
    """A ``fx.copy`` / ``fx.gemm`` of a manual region that is several atom calls (``regions[].atom_calls``).

    A :class:`RegionWarning`: the region places what is written, and one op
    written is several instructions in an order it does not show.
    """
    warning = _atom_call_warning(report)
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


#: Why a load into LDS has no alias scope (``regions[].unscoped_lds_loads[].cause``).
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


def check_lds_loads(report: dict) -> None:
    """A load into LDS of a manual region with no alias scope, in a kernel with two or more LDS variables.

    A :class:`RegionWarning`: the compiler adds the wait for a load into LDS only in front of an access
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


def _loc_src(loc: str) -> str:
    m = _MLIR_LOC.search(loc)
    return f"{os.path.basename(m.group(1))}:{m.group(2)}" if m else ""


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
    than it asked for. Registers written in the kernel source (placements,
    the values a manual region keeps) can need more than the budget the
    asked number gives. A number above what a SIMD of the target holds is not
    applied at all (the kernel then gets the registers of a kernel without it), so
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
        f"waves_per_eu={allowed}, or hold fewer registers in the kernel (its placements, the values its manual "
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

    Every region the front end declared must be in it with the declared mode,
    and the kernel's default mode must be the declared one. A report that lacks
    them was written for other code, or the region markers were lost.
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
    for rid, info in regions.items():
        if rid not in parts:
            raise RegionError(
                f'region "{info.name}" (id {rid}) was declared, but the region report of {kernel} has no such region. '
                f"{cure}",
                report=report,
            )
        for part in parts[rid]:
            mode = str(part.get("mode", "?"))
            if mode != info.mode:
                raise RegionError(
                    f'region "{info.name}" was declared {info.mode!r}, the region report of {kernel} '
                    f"says {mode!r}. {cure}",
                    report=report,
                )


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #


def _table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> List[str]:
    cells = [[str(c) for c in row] for row in [headers, *rows]]
    widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]
    return ["  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip() for row in cells]


def _count(region: dict, key: str) -> str:
    """``4+58``: written by the author + added by the compiler."""
    total = region.get(f"{key}s")
    added = (region.get("added") or {}).get(f"{key}s")
    if total is None or added is None:
        return "-" if total is None else str(total)
    return f"{total - added}+{added}"


def _copies(region: dict) -> str:
    copies = (region.get("added") or {}).get("copies")
    return "-" if copies is None else str(copies)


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
        dead.extend(_atom_call_line(region, item) for item in region.get("atom_calls") or [])
        unscoped = region.get("unscoped_lds_loads") or []
        dead.extend(_lds_load_line(region, item) for item in unscoped if item.get("cause") in _LDS_LOAD_CAUSES)
        if removed:
            kinds: Dict[str, int] = {}
            for item in removed:
                kinds[item.get("ir") or "?"] = kinds.get(item.get("ir") or "?", 0) + 1
            text = ", ".join(f"{kind} {n}" for kind, n in sorted(kinds.items(), key=lambda kv: (-kv[1], kv[0])))
            out.append(f"  {_label(region)}: {len(removed)} instructions folded or merged away: {text}")
            if listing:
                out.extend(f"    {_where(item)}" for item in removed)
        if region.get("relocated"):
            out.extend(moved(f"{_label(region)}: arithmetic written here and emitted outside it", region["relocated"]))
    return (["", *dead] if dead else []) + (["", "allowed, no action:", *out] if out else [])


def _dropped_hints_text(counts: Mapping[str, int]) -> str:
    each = ", ".join(f"{op} {n}" for op, n in sorted(counts.items(), key=lambda item: (-item[1], item[0])))
    return f"hints dropped in manual code: {sum(counts.values())} ({each})"


def format_report(report: dict, *, listing: bool = False) -> str:
    """The report as text tables: one summary row per part, then what was found in each.

    ``waits`` and ``nops`` are ``written+added``: by the kernel source, and by
    the compiler. ``copies`` are the copies from one register
    to another in the part; ``relocated`` is the arithmetic written in the part
    and emitted outside it, and a line below names each, an address as one.
    ``listing`` adds the instructions and every removed instruction.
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
        mode = region.get("mode", "?")
        rows.append([_label(region), mode, region.get("block", "?"), status, *counts, *feet, relocated, order])
    headers = ["region", "mode", "block", "status", "insts", "waits", "nops", "copies", "vgprs", "agprs", "relocated"]
    lines.extend(_table([*headers, "order"], rows))
    if any(row[-1] != "-" for row in rows):
        lines.append(_ORDER_SCOPE)

    lines.extend(_allowed_lines(report, listing))

    for region in report["regions"]:
        order = region.get("order") or {}
        keys = [*dict(_ORDER_KINDS), _ORDER_CREATED]
        rows = [[key, _where(item)] for key in keys for item in order.get(key) or []]
        if rows:
            lines.extend(["", f"{_label(region)}: order"])
            lines.extend(_table(["finding", "instruction"], rows))
        if region.get("dropped_hints"):
            lines.extend(["", f"{_label(region)}: {_dropped_hints_text(region['dropped_hints'])}"])
        if listing:
            marks = f"'{_PADDING_MARK}' marks waits and nops the compiler added, '{_COPY_MARK}' a copy it added"
            lines.extend(["", f"{_label(region)}: listing ({marks})"])
            rows = []
            for rec, asm, origin in _emitted(region):
                if origin == "compiler":
                    rows.append([_PADDING_MARK, "", asm, "", ""])
                elif rec is not None and (_is_copy(rec, asm) is not None or _is_m0_copy(rec, asm)):
                    rows.append([_COPY_MARK, rec.get("k", ""), asm, rec.get("src", ""), rec.get("ir", "")])
                elif rec is None:
                    rows.append(["", "", asm, "", "written wait or nop"])
                else:
                    rows.append([rec.get("pos", ""), rec.get("k", ""), asm, rec.get("src", ""), rec.get("ir", "")])
            lines.extend(_table(["pos", "k", "asm", "src", "ir"], rows))
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# What a compile does with its report
# --------------------------------------------------------------------------- #


def enforce(
    report_path,
    regions: Optional[Mapping[int, RegionInfo]] = None,
    *,
    kernel_mode: Optional[str] = None,
    written: Optional[Mapping[int, Mapping[str, int]]] = None,
    atoms: Optional[Tuple[Optional[Sequence[tuple]], Optional[Sequence[tuple]]]] = None,
    lds_loads: Optional[Mapping] = None,
    waves_asked: Optional[int] = None,
) -> dict:
    """What a compile does with its region report; raises :class:`RegionError` or returns the report.

    Reads and names the report, keeps a copy when ``FLYDSL_REGION_REPORT`` names a
    directory, then checks that it covers what was declared, the violations, the
    ``fx.copy`` / ``fx.gemm`` of a manual region that is several atom calls (a
    :class:`RegionWarning`, given last and only when nothing is wrong: a compile
    that fails gives the error and no warning; :func:`check_atom_calls`; ``atoms``
    is what the front end found traced and expanded, :func:`_add_atom_calls`),
    the loads into LDS of a manual region that have no alias scope (:func:`check_lds_loads`; ``lds_loads``
    is what the front end found, :func:`_add_lds_loads`), and
    the waves per SIMD the kernel asked for and its registers do not allow (:func:`check_waves`; ``waves_asked``
    is the lower bound of its ``rocdl.waves_per_eu``, 0 for none, :func:`add_asked_waves`).
    The caller must not return or cache the binary when this raises.
    """
    report = name_report(load_report(report_path), regions)
    if atoms is not None:
        _add_atom_calls(report, *atoms)
    _add_lds_loads(report, lds_loads)
    add_asked_waves(report, waves_asked)
    if env.region.report:
        save_report(report, os.path.expanduser(env.region.report))
    check_complete(report, regions or {}, kernel_mode)
    # One error with everything that is wrong, so that one compile tells the author all of it.
    problems = []
    checks = (check_report, lambda rep: check_written(rep, written))
    for check in checks:
        try:
            check(report)
        except RegionError as exc:
            problems.append(str(exc))
    if problems:
        raise RegionError("\n".join(problems), report=report)
    # Last: a compile that fails gives no warning.
    check_atom_calls(report)
    check_lds_loads(report)
    check_waves(report)
    return report
