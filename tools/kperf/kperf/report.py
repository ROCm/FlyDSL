"""Write the HTML report.

report.html holds the viewer, the model and the heavy per-view data ("payloads": instruction
arrays, wave states, dependency edges) of as many views as fit in EMBED_BUDGET bytes, each in
its own <script type="application/json"> element that is parsed only when the view is shown.
The payloads beyond the budget go to report_data/<key>.js next to the report and are loaded on
demand with a <script> tag, which works from a web server and from file:// alike.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

TEMPLATE = Path(__file__).with_name("viewer.html")
VIEWER_SCRIPT = Path(__file__).with_name("viewer.js")
FORMULA_SCRIPT = Path(__file__).with_name("viewer_formulas.js")
I18N_SCRIPT = Path(__file__).with_name("viewer_i18n.js")
EMBED_BUDGET = 40 << 20


def _script_safe(data: str) -> str:
    # the JSON sits in a <script> element: nothing in it may close the element
    return data.replace("</", "<\\/").replace("<!--", "<\\!--")


def write(model: dict, payloads: dict, out_html: Path, title: str) -> Path:
    side = out_html.with_name(out_html.stem + "_data")
    if side.exists():
        shutil.rmtree(side)
    embedded = []
    external = []
    used = 0
    # the first view of every run first, then the others
    order = sorted(payloads, key=lambda k: (not k.endswith("v0"), k))
    for key in order:
        data = json.dumps(payloads[key], separators=(",", ":"))
        if used + len(data) <= EMBED_BUDGET or not embedded:
            embedded.append(
                f'<script type="application/json" class="kperf-payload" data-key="{key}">{_script_safe(data)}</script>'
            )
            used += len(data)
        else:
            side.mkdir(exist_ok=True)
            (side / f"{key}.js").write_text(f"KPERF_PAYLOAD({json.dumps(key)},{data});\n", encoding="utf-8")
            external.append(key)
    model["external"] = {"dir": side.name, "keys": external}  # also for model.json, written by the caller
    data = _script_safe(json.dumps(model, separators=(",", ":"), ensure_ascii=False))
    html = TEMPLATE.read_text(encoding="utf-8")
    html = (
        html.replace("__KPERF_TITLE__", _escape(title))
        .replace("__KPERF_PAYLOADS__", "\n".join(embedded))
        .replace("__KPERF_DATA__", data)
        .replace("__KPERF_FORMULAS__", FORMULA_SCRIPT.read_text(encoding="utf-8"))
        .replace("__KPERF_I18N__", I18N_SCRIPT.read_text(encoding="utf-8"))
        .replace("__KPERF_VIEWER__", VIEWER_SCRIPT.read_text(encoding="utf-8"))
    )
    out_html.write_text(html, encoding="utf-8")
    return out_html


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
