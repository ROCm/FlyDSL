"""Bridge FlyDSL KTRACE annotations into the rocprofv3 ATT report.

Use ``from kperf import ktrace`` in the profiled script. The annotation API is
forwarded to FlyDSL; capture additionally saves raw GPU reference-clock records
from the ATT pass. FlyDSL's Perfetto export subtracts its first timestamp, so it
cannot be aligned precisely with ATT after the fact.

FlyDSL KTRACE is experimental. Its Capture._snapshot/_names fields are currently
the only way to access raw timestamped events without modifying FlyDSL itself.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import sys
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

REFERENCE_HZ = 100_000_000
MAX_REPORT_EVENTS = 20_000
SIDECAR_VERSION = "flydsl-ktrace-raw-v1"
_RECORD_FIELDS = (
    "ts",
    "event_id",
    "kind",
    "slot",
    "start_slot",
    "payload",
    "queue_id",
    "dispatch_id",
    "block",
    "wave_id",
    "xcc_id",
    "se",
    "sh",
    "cu",
    "simd",
    "wave",
)
_SITES_LOCK = threading.RLock()
_ACTIVE_SITES: dict[tuple[str, str], set[tuple[str, int]]] | None = None
_MAX_SOURCE_BYTES = 2_000_000


def __getattr__(name: str):
    """Keep the familiar FlyDSL annotation API under ``kperf.ktrace``."""
    from flydsl.expr import ktrace as flydsl_ktrace

    return getattr(flydsl_ktrace, name)


def _record_site(name: str, kind: str) -> None:
    """Record the Python call site executed while FlyDSL traces an annotation.

    The GPU record contains an event name ID, but no source position. Only a
    name/kind that resolves to exactly one observed call site is safe to link.
    """
    with _SITES_LOCK:
        if _ACTIVE_SITES is None or not isinstance(name, str):
            return
        frame = sys._getframe(2)  # _record_site -> public wrapper -> user code
        filename = frame.f_code.co_filename
        line = frame.f_lineno
        if filename and not filename.startswith("<") and line > 0:
            path = Path(filename).resolve()
            if path.is_file():
                _ACTIVE_SITES.setdefault((name, kind), set()).add((str(path), line))


def mark(event_name: str, payload=None) -> None:
    """FlyDSL mark, with its executed source position retained for the report."""
    from flydsl.expr import ktrace as flydsl_ktrace

    flydsl_ktrace.mark(event_name, payload)
    _record_site(event_name, "mark")


def range(event_name: str, payload=None):
    """FlyDSL range, with the opening source position retained for the report."""
    from flydsl.expr import ktrace as flydsl_ktrace

    scope = flydsl_ktrace.range(event_name, payload)
    _record_site(event_name, "range")
    return scope


def range_push(event_name: str, payload=None) -> None:
    from flydsl.expr import ktrace as flydsl_ktrace

    flydsl_ktrace.range_push(event_name, payload)
    _record_site(event_name, "range")


def range_start(event_name: str, payload=None):
    from flydsl.expr import ktrace as flydsl_ktrace

    token = flydsl_ktrace.range_start(event_name, payload)
    _record_site(event_name, "range")
    return token


@contextmanager
def capture(kernel: str = "kernel", *, blocks=None, out_dir=None):
    """FlyDSL capture, with a raw sidecar for the kperf ATT pass.

    The yielded object is FlyDSL's Capture, so ``summary()`` and ``export()``
    continue to work. The sidecar is written only when kperf sets
    KPERF_KTRACE_DIR for the ATT pass.
    """
    from flydsl.expr import ktrace as flydsl_ktrace

    output = os.environ.get("KPERF_KTRACE_DIR")
    global _ACTIVE_SITES
    sites = None
    with flydsl_ktrace.capture(kernel, blocks=blocks, out_dir=out_dir) as trace:
        if output:
            with _SITES_LOCK:
                _ACTIVE_SITES = {}
        try:
            yield trace
        finally:
            if output:
                with _SITES_LOCK:
                    sites, _ACTIVE_SITES = _ACTIVE_SITES, None
    if output:
        save_raw(trace, Path(output), source_sites=sites)


def _safe_value(value):
    if isinstance(value, int) and abs(value) > (1 << 53) - 1:
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_safe_value(item) for item in value]
    return value


def _source_metadata(source_sites: dict | None) -> tuple[list[dict], dict[str, list[str]]]:
    sites = []
    sources = {}
    for (name, kind), locations in sorted((source_sites or {}).items()):
        if len(locations) != 1:
            continue
        filename, line = next(iter(locations))
        try:
            path = Path(filename)
            if path.stat().st_size > _MAX_SOURCE_BYTES:
                continue
            source = path.read_text(encoding="utf-8", errors="replace").split("\n")
            if line > len(source):
                continue
        except OSError:
            continue
        sites.append({"name": name, "kind": kind, "file": filename, "line": line})
        sources[filename] = source
    return sites, sources


def save_raw(trace, directory: Path, *, source_sites: dict | None = None) -> Path | None:
    """Save a FlyDSL Capture's absolute GPU ticks and event names for kperf."""
    records = trace._snapshot()  # FlyDSL's public export discards the absolute clock origin.
    if not records:
        return None
    names = getattr(trace, "_names", None)
    if names is None:
        raise RuntimeError("FlyDSL KTRACE did not expose event names for the raw kperf sidecar")
    sites, sources = _source_metadata(source_sites)
    data = {
        "format": SIDECAR_VERSION,
        "capture": trace.kernel,
        "reference_hz": REFERENCE_HZ,
        "names": {str(k): int(v) for k, v in names.items()},
        "sites": sites,
        "sources": sources,
        "records": [
            {
                key: _safe_value(record[key]) if key == "payload" else record[key]
                for key in _RECORD_FIELDS
                if key in record
            }
            for record in records
        ],
    }
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"capture-{os.getpid()}-{time.time_ns()}.json.gz"
    part = path.with_name(path.name + ".part")
    with gzip.open(part, "wt", encoding="utf-8") as stream:
        json.dump(data, stream, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    part.replace(path)
    return path


def _wave_key(record: dict) -> tuple:
    return (
        record.get("queue_id"),
        record.get("dispatch_id"),
        tuple(record.get("block") or ()),
        record.get("wave_id"),
        record.get("xcc_id"),
        record.get("se"),
        record.get("sh"),
        record.get("cu"),
        record.get("simd"),
        record.get("wave"),
    )


def _location(record: dict) -> dict:
    return {
        "xcc": record.get("xcc_id"),
        "se": record.get("se"),
        "sh": record.get("sh"),
        "cu": record.get("cu"),
        "simd": record.get("simd"),
        "slot": record.get("wave"),
        "block": record.get("block"),
        "wave": record.get("wave_id"),
    }


def _events(records: list[dict], names: dict[str, int], sites: list[dict] | None = None) -> list[dict]:
    """Pair FlyDSL stack/token ranges within each recorded wave."""
    labels = {int(ident): name for name, ident in names.items()}
    source_by_name = {}
    for site in sites or []:
        if not (
            isinstance(site, dict)
            and isinstance(site.get("name"), str)
            and site.get("kind") in ("mark", "range")
            and isinstance(site.get("file"), str)
            and isinstance(site.get("line"), int)
            and site["line"] > 0
        ):
            continue
        key = (site["name"], site["kind"])
        source_by_name.setdefault(key, set()).add((site["file"], site["line"]))
    waves: dict[tuple, list[dict]] = defaultdict(list)
    for record in records:
        if isinstance(record.get("ts"), int) and isinstance(record.get("kind"), int):
            waves[_wave_key(record)].append(record)
    events = []
    for group in waves.values():
        group.sort(key=lambda record: (record["ts"], record.get("slot", 0)))
        stack: list[dict] = []
        tokens: dict[int, dict] = {}
        for record in group:
            kind = record["kind"]
            if kind == 0:  # mark
                events.append((record, None))
            elif kind == 1:  # range_push
                stack.append(record)
            elif kind == 2 and stack:  # range_pop
                events.append((stack.pop(), record))
            elif kind == 3:  # range_start
                tokens[record.get("slot")] = record
            elif kind == 4:  # range_stop
                start = tokens.pop(record.get("start_slot"), None)
                if start is not None:
                    events.append((start, record))
    result = [
        {
            "name": labels.get(start.get("event_id"), f"event{start.get('event_id', '?')}"),
            "kind": "range" if end is not None else "mark",
            "start_tick": start["ts"],
            "end_tick": end["ts"] if end is not None else None,
            "payload": start.get("payload"),
            "location": _location(start),
            "queue_id": start.get("queue_id"),
            "dispatch_id": start.get("dispatch_id"),
        }
        for start, end in events
    ]
    for event in result:
        sources = source_by_name.get((event["name"], event["kind"]), set())
        if len(sources) == 1:
            filename, line = next(iter(sources))
            event["source"] = {"file": filename, "line": line}
    return result


def _time_window(ui_dir: Path, run: dict) -> dict | None:
    try:
        real = json.loads((ui_dir / "realtime.json").read_text())
    except (OSError, ValueError):
        return None
    ref = run.get("ref_se")
    samples = real.get(f"SE{ref}") or []
    if not run.get("freq") or not samples:
        return None
    pairs = [
        pair
        for key, val in real.items()
        if key.startswith("SE") and isinstance(val, list)
        for pair in val
        if isinstance(pair, list) and len(pair) >= 2
    ]
    if not pairs:
        return None
    hz = (real.get("metadata") or {}).get("frequency") or REFERENCE_HZ
    return {
        "first": min(pair[1] for pair in pairs),
        "last": max(pair[1] for pair in pairs),
        "origin": samples[0][1],
        "hz": hz,
        "freq": run["freq"],
    }


def _match_wave(event: dict, run: dict, payloads: dict, se_per_xcc: int) -> None:
    """Annotate an ATT wave only when hardware slot and lifetime identify one."""
    loc = event["location"]
    # ROCm ATT names SEs globally; KTRACE's HW_ID SE field is local to an XCD.
    # The CU encoding of a nonzero SH has not been validated against ATT.
    if loc.get("xcc") is None or loc.get("se") is None or loc.get("sh") != 0:
        return
    global_se = loc["xcc"] * se_per_xcc + loc["se"]
    candidates = []
    last = event.get("end", event["start"])
    for view in run.get("views") or []:
        if view["se"] != global_se:
            continue
        if loc.get("cu") != view["cu"]:
            continue
        for index, wave in enumerate((payloads.get(view["key"]) or {}).get("waves") or []):
            if (
                wave["simd"] == loc.get("simd")
                and wave["slot"] == loc.get("slot")
                and wave["b"] <= event["start"] <= last <= wave["e"]
            ):
                candidates.append((view["key"], index))
    if len(candidates) == 1:
        event["view_key"], event["wave"] = candidates[0]


def attach(
    runs: list[dict], ui_dirs: dict[int, Path], att_pass: Path, payloads: dict | None = None, se_per_xcc: int = 4
) -> list[str]:
    """Attach marks/ranges from the same ATT pass to unambiguous dispatches.

    Output times are shader cycles relative to each run's ATT clock origin. An
    event is shown only when its absolute reference ticks fit exactly one ATT
    dispatch window. A target wave is linked only with a unique hardware-slot
    and lifetime match; other events retain their raw KTRACE location.
    """
    directory = att_pass / "ktrace"
    files = sorted(directory.glob("capture-*.json.gz")) if directory.is_dir() else []
    if not files:
        return []
    notes = []
    raw_events = []
    source_snapshots = {}
    for path in files:
        try:
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                data = json.load(stream)
            if data.get("format") != SIDECAR_VERSION or data.get("reference_hz") != REFERENCE_HZ:
                raise ValueError("unsupported KTRACE sidecar format or reference clock")
            raw_events.extend(_events(data.get("records") or [], data.get("names") or {}, data.get("sites")))
            snapshots = data.get("sources") or {}
            if not isinstance(snapshots, dict):
                raise ValueError("invalid KTRACE source snapshots")
            for filename, lines in snapshots.items():
                if (
                    isinstance(filename, str)
                    and isinstance(lines, list)
                    and all(isinstance(line, str) for line in lines)
                ):
                    source_snapshots[filename] = lines
        except (OSError, ValueError, TypeError, KeyError) as exc:
            notes.append(f"FlyDSL KTRACE sidecar {path.name} could not be read: {exc}")
    if not raw_events:
        return notes
    windows = {run["index"]: _time_window(ui_dirs[run["dispatch"]], run) for run in runs if run["dispatch"] in ui_dirs}
    unmatched = 0
    grouped: dict[int, list[dict]] = defaultdict(list)
    launches: dict[tuple, list[dict]] = defaultdict(list)
    for event in raw_events:
        launches[event["queue_id"], event["dispatch_id"]].append(event)
    for group in launches.values():
        first = min(event["start_tick"] for event in group)
        last = max(event["end_tick"] or event["start_tick"] for event in group)
        choices = [
            run
            for run in runs
            if (window := windows.get(run["index"])) and window["first"] <= first <= last <= window["last"]
        ]
        if len(choices) != 1:
            unmatched += len(group)
            continue
        run = choices[0]
        window = windows[run["index"]]
        for event in group:
            start, end = event["start_tick"], event["end_tick"]
            cycle = lambda tick: round((tick - window["origin"]) * window["freq"] / window["hz"])
            item = {key: event[key] for key in ("name", "kind", "payload", "location", "queue_id", "dispatch_id")}
            if event.get("source"):
                item["source"] = event["source"]
            item["start"] = cycle(start)
            if end is not None:
                item["end"] = cycle(end)
                item["cycles"] = (end - start) * window["freq"] / window["hz"]
                item["ns"] = (end - start) * 1e9 / REFERENCE_HZ
            if payloads:
                _match_wave(item, run, payloads, se_per_xcc)
            grouped[run["index"]].append(item)
    for run in runs:
        events = sorted(grouped.get(run["index"], []), key=lambda item: item["start"])
        if events:
            dropped = max(0, len(events) - MAX_REPORT_EVENTS)
            run["ktrace"] = {
                "events": events[:MAX_REPORT_EVENTS],
                "total": len(events),
                "dropped": dropped,
                "source": "FlyDSL KTRACE (same ATT pass)",
                "note": "A KTRACE event is linked to an ATT wave only when its hardware slot and time match uniquely.",
            }
            used_files = {event["source"]["file"] for event in events[:MAX_REPORT_EVENTS] if event.get("source")}
            run["ktrace"]["sources"] = {
                filename: source_snapshots[filename] for filename in used_files if filename in source_snapshots
            }
            if dropped:
                notes.append(
                    f"FlyDSL KTRACE: {dropped} events omitted from dispatch {run['dispatch']} report; "
                    "use capture(blocks=...) to reduce the recorded waves."
                )
    if unmatched:
        notes.append(
            f"FlyDSL KTRACE: {unmatched} events could not be matched to exactly one ATT dispatch and were omitted."
        )
    return notes
