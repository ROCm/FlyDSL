#!/usr/bin/env python3
"""Render the README's Downstream badge from main's latest downstream job results.

One shields-style badge: a "Downstream" label, then an ATOM, an SGLang and a vLLM
segment, each coloured by its project's job in the newest push-to-main run of
``flydsl.yaml`` that ran it to a result. Runs that skipped the downstream jobs
(docs-only commits) or cancelled them do not count.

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


# simple-icons paths (CC0); SGLang has none, so sglang.png is its logo in white.
PYTEST = (
    "M2.6152 0v.8867h3.8399V0zm5.0215 0v.8867h3.8418V0zm4.957 0v.8867h3.8418V0zm4.9356 0v.8867h3.8418V0zM"
    "2.4473 1.8945a.935.935 0 0 0-.9356.9356c0 .517.4185.9375.9356.9375h19.1054c.5171 0 .9356-.4204.9356-"
    ".9375a.935.935 0 0 0-.9356-.9356zm.168 2.8477V24H6.455V4.7422zm5.0214 0V20.543h3.8418V4.7422zm4.957 "
    "0V15.291h3.8497V4.7422zm4.9356 0v6.4941h3.8418V4.7422z"
)
AMD = (
    "M18.324 9.137l1.559 1.56h2.556v2.557L24 14.814V9.137zM2 9.52l-2 4.96h1.309l.37-.982H3.9l.408.982h1.338"
    "L3.432 9.52zm4.209 0v4.955h1.238v-3.092l1.338 1.562h.188l1.338-1.556v3.091h1.238V9.52H10.47l-1.592 "
    "1.845L7.287 9.52zm6.283 0v4.96h2.057c1.979 0 2.88-1.046 2.88-2.472 0-1.36-.937-2.488-2.747-2.488zm1.237"
    ".91h.792c1.17 0 1.63.711 1.63 1.57 0 .728-.372 1.572-1.616 1.572h-.806zm-10.985.273l.791 1.932H2.008zm"
    "17.137.307l-1.604 1.603v2.25h2.246l1.604-1.607h-2.246z"
)
VLLM = "m23.6 0-8.721 4.59L9.829 24h7.41zM9.83 24V5.142H.4Z"

# (job name, segment text, its width in shields' Verdana 11px metrics at 10x, icon)
PROJECTS = [
    ("atom-mono unit tests", "ATOM", 330, lambda: _svg_icon(AMD)),
    ("sgl-amd-mono unit tests", "SGLang", 430, lambda: _png_icon("sglang.png")),
    ("vllm unit tests", "vLLM", 290, lambda: _svg_icon(VLLM)),
]
LABEL = ("Downstream", 690)
COLORS = {"success": "#4c1", "failure": "#e05d44", "timed_out": "#e05d44"}
UNKNOWN = "#9f9f9f"
RESULTS = {"success": "passing", "failure": "failing", "timed_out": "timed out"}


def latest_conclusions(repo: str, max_runs: int) -> dict[str, str]:
    """Job name -> conclusion, from the newest main push run that ran each job."""
    names = {p[0] for p in PROJECTS}
    found: dict[str, str] = {}
    for run in list_runs(repo, "flydsl.yaml", max_runs, branch="main"):
        if run.get("event") != "push" or run.get("status") != "completed":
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
    segments = [(label, label_len, _svg_icon(PYTEST), "#555")]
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
