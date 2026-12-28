#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Print LLVM or FlyDSL region reports without importing FlyDSL.

Use region_check.py to replay a dump and check losses during lowering.
This reader can only inspect findings recorded in the input JSON.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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


_PLACEMENT = "llvm.amdgcn.sched."
_RELOCATED = re.compile(r"was written in (?:part (\S+) of )?region (\d+) and is outside it")
_PART_WORDS = {"then": 0, "else": 1, "loop": 2}


class RegionError(ValueError):
    """The report cannot be read or checked."""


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


def load_report(path):
    try:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RegionError(f"cannot read {path}: {exc}") from exc
    if not isinstance(report, dict) or not isinstance(report.get("regions"), list) or "status" not in report:
        raise RegionError(f"{path}: expected a kernel status and a regions list")
    for region in report["regions"]:
        if not isinstance(region, dict) or "status" not in region:
            raise RegionError(f"{path}: missing region status")
        if "padding" in region:
            region["added_lines"] = region.pop("padding")
    return report


def failed(report):
    for item in (report, *report["regions"]):
        if item.get("status") != "ok" or item.get("violations"):
            return True
        order = item.get("order") or {}
        if order.get("result") not in (None, "ok", "unchecked"):
            return True
    return False


def summarize(report):
    """Derive per-part copy counts and split wait counts from LLVM's listing."""
    parts = region_parts(report)
    for region in report["regions"]:
        rid = region.get("id")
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


def _label(region: dict) -> str:
    """``region "body" (gemm.py:120) part 1.loop.1``: the name, the line of its ``with`` and the part."""
    part = f" part {region['part']}" if region.get("part") and region.get("parts", 2) > 1 else ""
    # The part numbers come from the compiled blocks; the line of the with is what a reader can find in the source.
    place = f" ({region['src']})" if region.get("src") else ""
    if region.get("name"):
        number = f" #{region['id']}" if region.get("id") is not None else ""
        return f'region{number} "{region["name"]}"{place}{part}'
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
        for location in region.get("ignored_unroll", []):
            lines.append(f"{_label(region)}: manual scheduling ignores the loop unroll request at {location}")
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


def _reports(paths):
    for path in map(Path, paths):
        if not path.is_dir():
            yield path
            continue
        files = sorted(path.glob("*.regions.json"))
        if not files:
            raise RegionError(f"{path}: no *.regions.json files")
        yield from files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", help="report files or directories")
    parser.add_argument("--listing", action="store_true", help="print instructions and source locations")
    args = parser.parse_args(argv)
    status = 0
    try:
        for path in _reports(args.reports):
            report = summarize(load_report(path))
            print(f"== {path}")
            print(format_report(report, listing=args.listing), end="")
            if failed(report):
                status = 1
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f"region_report: {exc}", file=sys.stderr)
        return 1
    return status


if __name__ == "__main__":
    sys.exit(main())
