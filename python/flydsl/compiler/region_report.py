# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Region report.

The region checker in LLVM never fails a compile. It writes one JSON report per
kernel; this module reads it, raises :class:`RegionError` for a region or a
manual-mode block that does not keep what the kernel source declares, and prints
the report as tables. The JSON fields: ``docs/experimental/region_modes.md``,
section "The JSON".
"""

import hashlib
import json
import os
import re
import warnings
from collections import Counter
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
    "check_complete",
    "check_lds_loads",
    "check_report",
    "enforce",
    "format_report",
    "load_report",
    "name_report",
    "region_parts",
    "save_report",
]

_PADDING_MARK = "~"
# What the order check of a region finds: the key of the report's order item and how a message names it.
_ORDER_KINDS = (
    ("moved_out", "moved out of the region"),
    ("reordered", "reordered"),
    ("duplicated", "duplicated"),
)
# The key of the instructions the compiler made in a region (a register copy, a constant): the tables list
# them, and they fail no check.
_ORDER_CREATED = "created"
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

    What warns, and how to make it an error: ``docs/experimental/region_modes.md``,
    section "Warnings".
    """


@dataclass(frozen=True)
class RegionInfo:
    """What the front end knows about one region id of the report."""

    name: str
    kernel_file: Optional[str] = None  # the file that holds the region's ``with`` statement
    #: The line of the region's ``with`` statement in ``kernel_file``; 0 if not known. Messages name the region
    #: with it.
    line: int = 0
    mode: str = "manual"  # "auto" or "manual"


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


def _is_copy(asm: str) -> bool:
    """Whether a move copies between registers of equal width."""
    m = _COPY.match(asm)
    if not m:
        return False
    dst, src = _units(m.group(1)), _units(m.group(2))
    return bool(dst and src and dst[2] - dst[1] == src[2] - src[1])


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


def _part_copies(region: dict) -> int:
    """The number of copies from one register to another in a part."""
    return sum(_is_copy(_norm(rec.get("asm", ""))) for rec in region.get("listing") or [])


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
    nops and copies the compiler added.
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
    return report


def _kept_path(report: dict, directory) -> Path:
    return Path(directory) / f"{report.get('kernel', 'kernel')}.{report.get('arch', 'unknown')}.regions.json"


def _report_bytes(report: dict) -> bytes:
    return (json.dumps(report, indent=1) + "\n").encode("utf-8")


def save_report(report: dict, directory) -> Path:
    """Keep ``report`` as ``<directory>/<kernel>.<arch>.regions.json`` and return the path."""
    path = _kept_path(report, directory)
    with atomic_write(path, mode="wb") as out:
        out.write(_report_bytes(report))
    return path


def is_kept(report: dict, directory, digests: Dict[str, bytes]) -> bool:
    """Check the actual bytes, even if the file's size and timestamp are unchanged."""
    path = _kept_path(report, directory)
    # Only a memory hit with report export enabled needs the expected digest.
    # Derive it from the checked report, never from a file another build can replace.
    if path.name not in digests:
        digests[path.name] = hashlib.sha256(_report_bytes(report)).digest()
    try:
        return hashlib.sha256(path.read_bytes()).digest() == digests[path.name]
    except OSError:
        return False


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
    for region in report["regions"]:
        if region["status"] != "ok" or region.get("violations"):
            where = f"{_label(region)} ({region.get('mode', '?')}, {region.get('block', '?')})"
            blocks.append((where, _region_problems(region)))
    # A failed region already explains the aggregate status.
    if report.get("violations") or (not blocks and report.get("status", "ok") != "ok"):
        blocks.insert(0, ("kernel", _violation_lines(report.get("violations") or [])))
    if not blocks:
        return
    report["status"] = "violation"
    lines = [f"region check failed: {_kernel_line(report)}"]
    for where, problems in blocks:
        lines.append(f"{where}:")
        # Fail closed: a violation the report does not explain is still a violation.
        unnamed = (
            "status is not 'ok', but the report names no failed check. fix: keep the region report with "
            "FLYDSL_REGION_REPORT=<folder> and read the item of the kernel or of a region whose result is not 'ok'"
        )
        for problem in problems or [unnamed]:
            lines.append(f"  {problem}")
    raise RegionError("\n".join(lines), report=report)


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
    # The collector uses 0 outside named regions. LLVM leaves these blocks unnamed.
    if report.get("kernel_mode") == "manual":
        parts[0] = [r for r in report["regions"] if r.get("id") is None and r.get("mode") == "manual"]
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
        warnings.warn(
            RegionWarning(
                f"a load into LDS written in a manual region has no alias scope: {_kernel_line(report)}\n{found}\n"
                "fix: give the load a scope: make its LDS address an offset of its variable (fx.add_offset on the "
                "variable's pointer, not inttoptr); the compiler then adds the wait a read needs, and none where your "
                "own s_waitcnt vmcnt already covers it"
            ),
            stacklevel=2,
        )


def _loc_src(loc: str) -> str:
    m = _MLIR_LOC.search(loc)
    return f"{os.path.basename(m.group(1))}:{m.group(2)}" if m else ""


def _written_problems(report: dict, written, handed) -> None:
    """Record ``removed`` for each access written in manual-mode code that did not reach the code generator.

    ``written`` is ``{region id: {kind: count}}`` as the front end counted it
    behind its conversion to ROCDL (region 0: outside every region), plus, for
    a target read, what the passes ahead of the conversion lost; the report's
    ``accesses`` is what the code generator was given. The passes in
    between merge two identical loads and delete a load nothing reads, before
    any instruction has a tag, so the report cannot name them. The report
    counts pointer accesses only: for a target read (a kind ``rocdl.*``)
    ``handed``, the front end's count of the module handed to LLVM, stands in.
    A report without ``accesses`` (an LLVM without the count) is not checked.
    """
    if not written or "accesses" not in report:
        return
    reached: Counter = Counter()
    for item in report["accesses"]:
        reached[(item["region"], item["kind"])] += item["count"]
    for rid, kinds in (handed or {}).items():
        reached.update({(rid, kind): count for kind, count in kinds.items() if kind.startswith("rocdl.")})
    parts = region_parts(report)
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
            # Without ``handed`` a target read cannot be followed to the code generator.
            if wrote > got and (handed is not None or not kind.startswith("rocdl.")):
                _record_violation(
                    report if rid == 0 else entry,
                    "removed",
                    f"'{kind}': {wrote} written in {where}, {got} reached code generation: the front end merged two "
                    "into one (two accesses in the arms of an if / else become one behind the branch, at a selected "
                    "address and, for a store, with a selected value; two identical accesses become one), or deleted "
                    "one whose value nothing reads. fix: write a merged access once (behind the branch for the arms "
                    "of an if / else); use the value of a deleted one, or leave that access out.",
                )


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
    """Summarize permitted changes. Keep the full instruction details in the listing."""
    out = []
    for region in report["regions"]:
        removed = [
            item
            for item in (region.get("order") or {}).get("removed") or []
            if not str(item.get("ir") or "").startswith(_PLACEMENT)
        ]
        if removed:
            out.append(f"  {_label(region)}: {len(removed)} instructions folded or merged away")
            if listing:
                out.extend(f"    {_where(item)}" for item in removed)
    out.extend(f"  {text}" for text in report.get("relocated") or [])
    return ["", "allowed, no action:", *out] if out else []


def format_report(report: dict, *, listing: bool = False) -> str:
    """The report as text tables: one summary row per part, then what was found in each.

    ``waits`` and ``nops`` are ``written+added``: by the kernel source, and by
    the compiler. ``copies`` are the copies from one register
    to another in the part; ``relocated`` is the arithmetic written in the part
    and emitted outside it.
    ``violations`` names each failed check of the kernel and of each part.
    ``listing`` adds the instructions and every removed instruction.
    """
    lines = [_kernel_line(report, explain=True)]
    occupancy = report.get("occupancy")
    if occupancy:
        # The LDS a launch adds (dynamic LDS) is not in the code object: the count is of the static LDS only.
        limits = f"registers allow {occupancy['waves_by_registers']}, LDS allows {occupancy['waves_by_lds']}"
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

    for region in report["regions"]:
        for item in region.get("unscoped_lds_loads") or []:
            if item.get("cause") in _LDS_LOAD_CAUSES:
                lines.append(_lds_load_line(region, item))
    lines.extend(_allowed_lines(report, listing))
    failed = [
        f"  {where}: {line}"
        for where, entry in [("kernel", report), *((_label(region), region) for region in report["regions"])]
        for line in _violation_lines(entry.get("violations") or [])
    ]
    if failed:
        lines.extend(["", "violations:", *failed])

    for region in report["regions"]:
        order = region.get("order") or {}
        keys = [*dict(_ORDER_KINDS), _ORDER_CREATED]
        rows = [[key, _where(item)] for key in keys for item in order.get(key) or []]
        if rows:
            lines.extend(["", f"{_label(region)}: order"])
            lines.extend(_table(["finding", "instruction"], rows))
        if listing:
            lines.extend(["", f"{_label(region)}: listing ('{_PADDING_MARK}' marks compiler waits and nops)"])
            rows = []
            for rec, asm, origin in _emitted(region):
                if origin == "compiler":
                    rows.append([_PADDING_MARK, "", asm, "", ""])
                elif rec is None:
                    rows.append(["", "", asm, "", "written wait or nop"])
                else:
                    rows.append([rec.get("pos", ""), rec.get("k", ""), asm, rec.get("src", ""), rec.get("ir", "")])
            lines.extend(_table(["pos", "k", "asm", "src", "ir"], rows))
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# What a compile does with its report
# --------------------------------------------------------------------------- #


def _record_violation(entry: dict, check: str, message: str) -> None:
    """Add a failed check to the report or to a part of a region, with the keys the code generator writes."""
    entry.setdefault("violations", []).append({"check": check, "message": message})
    entry["status"] = "violation"


def enforce(
    report_path,
    regions: Optional[Mapping[int, RegionInfo]] = None,
    *,
    kernel_mode: Optional[str] = None,
    written: Optional[Mapping[int, Mapping[str, int]]] = None,
    lds_loads: Optional[Mapping] = None,
    handed: Optional[Mapping[int, Mapping[str, int]]] = None,
    warn_lds: bool = True,
) -> dict:
    """Read, annotate and validate a kernel report before its binary can be used.

    For multi-kernel compilations the JIT runs check_lds_loads after all reports pass.
    """
    report = name_report(load_report(report_path), regions)
    _add_lds_loads(report, lds_loads)
    _written_problems(report, written, handed)
    try:
        check_complete(report, regions or {}, kernel_mode)
    except RegionError as exc:
        _record_violation(report, "complete", str(exc))
        raise
    else:
        check_report(report)
    finally:
        if env.region.report:
            save_report(report, os.path.expanduser(env.region.report))
    if warn_lds:
        check_lds_loads(report)
    return report
