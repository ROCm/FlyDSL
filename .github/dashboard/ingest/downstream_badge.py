#!/usr/bin/env python3
"""Render the README's Downstream badge from main's latest downstream job results.

One shields-style badge: a "Downstream" label, then an ATOM, an SGLang and a vLLM
segment, each coloured by its project's job in the newest nightly (or manually
dispatched) run of ``flydsl.yaml`` on main that ran it to a result. Cancelled
jobs do not count.

Usage::

    python downstream_badge.py --repo ROCm/FlyDSL --out downstream.svg
"""

from __future__ import annotations

import argparse
import base64
import os
import sys
from xml.sax.saxutils import escape

from ingest import list_runs, run_jobs

_HERE = os.path.dirname(os.path.abspath(__file__))


def _svg_icon(path: str) -> str:
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path fill="#fff" d="{path}"/></svg>'
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def _png_icon(name: str) -> str:
    with open(os.path.join(_HERE, name), "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


# Material Design Icons paths (Apache-2.0): a sitemap for the label and an atom for ATOM.
SITEMAP = (
    "M9,2V8H11V11H5C3.89,11 3,11.89 3,13V16H1V22H7V16H5V13H11V16H9V22H15V16H13V13H19V16H17V22H23V16H21V13"
    "C21,11.89 20.11,11 19,11H13V8H15V2H9Z"
)
ATOM = (
    "M12,11A1,1 0 0,1 13,12A1,1 0 0,1 12,13A1,1 0 0,1 11,12A1,1 0 0,1 12,11M4.22,4.22C5.65,2.79 8.75,3.43"
    " 12,5.56C15.25,3.43 18.35,2.79 19.78,4.22C21.21,5.65 20.57,8.75 18.44,12C20.57,15.25 21.21,18.35 19."
    "78,19.78C18.35,21.21 15.25,20.57 12,18.44C8.75,20.57 5.65,21.21 4.22,19.78C2.79,18.35 3.43,15.25 5.5"
    "6,12C3.43,8.75 2.79,5.65 4.22,4.22M15.54,8.46C16.15,9.08 16.71,9.71 17.23,10.34C18.61,8.21 19.11,6.3"
    "8 18.36,5.64C17.62,4.89 15.79,5.39 13.66,6.77C14.29,7.29 14.92,7.85 15.54,8.46M8.46,15.54C7.85,14.92"
    " 7.29,14.29 6.77,13.66C5.39,15.79 4.89,17.62 5.64,18.36C6.38,19.11 8.21,18.61 10.34,17.23C9.71,16.71"
    " 9.08,16.15 8.46,15.54M5.64,5.64C4.89,6.38 5.39,8.21 6.77,10.34C7.29,9.71 7.85,9.08 8.46,8.46C9.08,7"
    ".85 9.71,7.29 10.34,6.77C8.21,5.39 6.38,4.89 5.64,5.64M9.88,14.12C10.58,14.82 11.3,15.46 12,16.03C12"
    ".7,15.46 13.42,14.82 14.12,14.12C14.82,13.42 15.46,12.7 16.03,12C15.46,11.3 14.82,10.58 14.12,9.88C1"
    "3.42,9.18 12.7,8.54 12,7.97C11.3,8.54 10.58,9.18 9.88,9.88C9.18,10.58 8.54,11.3 7.97,12C8.54,12.7 9."
    "18,13.42 9.88,14.12M18.36,18.36C19.11,17.62 18.61,15.79 17.23,13.66C16.71,14.29 16.15,14.92 15.54,15"
    ".54C14.92,16.15 14.29,16.71 13.66,17.23C15.79,18.61 17.62,19.11 18.36,18.36Z"
)
# simple-icons path (CC0). SGLang has none, so sglang.png is its logo in white.
VLLM = "m23.6 0-8.721 4.59L9.829 24h7.41zM9.83 24V5.142H.4Z"

# (job name, segment text, its width in shields' Verdana 11px metrics at 10x, icon)
PROJECTS = [
    ("atom-mono unit tests", "ATOM", 330, lambda: _svg_icon(ATOM)),
    ("sgl-amd-mono unit tests", "SGLang", 430, lambda: _png_icon("sglang.png")),
    ("vllm unit tests", "vLLM", 290, lambda: _svg_icon(VLLM)),
]
LABEL = ("Downstream", 690)
COLORS = {"success": "#4c1", "failure": "#e05d44", "timed_out": "#e05d44"}
UNKNOWN = "#9f9f9f"
RESULTS = {"success": "passing", "failure": "failing", "timed_out": "timed out"}


def latest_conclusions(repo: str, max_runs: int) -> dict[str, str]:
    """Job name -> conclusion, from the newest nightly or dispatched main run that ran each job."""
    names = {p[0] for p in PROJECTS}
    found: dict[str, str] = {}
    for run in list_runs(repo, "flydsl.yaml", max_runs, branch="main"):
        if run.get("event") not in ("schedule", "workflow_dispatch") or run.get("status") != "completed":
            continue
        for job in run_jobs(repo, run["id"]):
            name, conclusion = job.get("name"), job.get("conclusion")
            if name in names and name not in found and conclusion in COLORS:
                found[name] = conclusion
        if len(found) == len(names):
            break
    return found


def _text(x10: int, length: int, text: str) -> str:
    t = escape(text)
    return (
        f'<text x="{x10}" y="150" fill="#010101" fill-opacity=".3" textLength="{length}">{t}</text>'
        f'<text x="{x10}" y="140" textLength="{length}">{t}</text>'
    )


def render(conclusions: dict[str, str]) -> str:
    """A flat shields-style badge: 5px pad, 14px icon, 3px gap, text, 5px pad per segment."""
    label, label_len = LABEL
    rects, icons, texts, titles = [], [], [], []
    x = 0
    segments = [(label, label_len, _svg_icon(SITEMAP), "#555")]
    for job, text, length, icon in PROJECTS:
        conclusion = conclusions.get(job)
        segments.append((text, length, icon(), COLORS.get(conclusion, UNKNOWN)))
        titles.append(f"{text}: {RESULTS.get(conclusion, 'unknown')}")
    for i, (text, length, icon, color) in enumerate(segments):
        width = 27 + round(length / 10)
        rects.append(f'<rect x="{x}" width="{width}" height="20" fill="{color}"/>')
        if i > 1:
            rects.append(f'<rect x="{x}" width="1" height="20" fill="#000" fill-opacity=".15"/>')
        icons.append(f'<image x="{x + 5}" y="3" width="14" height="14" href="{icon}"/>')
        texts.append(_text(10 * (x + 22) + length // 2, length, text))
        x += width
    title = escape("Downstream: " + ", ".join(titles))
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{x}" height="20" role="img" aria-label="{title}">'
        f"<title>{title}</title>"
        '<linearGradient id="s" x2="0" y2="100%"><stop offset="0" stop-color="#bbb" stop-opacity=".1"/>'
        '<stop offset="1" stop-opacity=".1"/></linearGradient>'
        f'<clipPath id="r"><rect width="{x}" height="20" rx="3"/></clipPath>'
        f'<g clip-path="url(#r)">{"".join(rects)}<rect width="{x}" height="20" fill="url(#s)"/></g>'
        '<g fill="#fff" text-anchor="middle" font-family="Verdana,Geneva,DejaVu Sans,sans-serif" '
        f'text-rendering="geometricPrecision" font-size="110">{"".join(icons)}'
        f'<g transform="scale(.1)">{"".join(texts)}</g></g></svg>\n'
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-runs", type=int, default=30)
    args = ap.parse_args(argv)
    conclusions = latest_conclusions(args.repo, args.max_runs)
    print(f"downstream: {conclusions}")
    with open(args.out, "w") as f:
        f.write(render(conclusions))
    return 0


if __name__ == "__main__":
    sys.exit(main())
