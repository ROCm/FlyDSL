"""Pack the ATT data decoded by rocprofv3 into a directory that the ATT viewer bundled with ROCm can open.

The only goal is to let the same trace be viewed both in kperf's report and in the official viewer,
for comparison. Not a single byte of data is changed; only two compatibility fixes are made
(the viewer bundled with ROCm 7.1.1 is still from the v2 era):
  * code.json's column order changed (v3 inserted Source/Codeobj/Vaddr after LineNumber); the viewer
    reads row[4] as the line number, but that column is Codeobj in v3. Here a copy is rearranged to
    the viewer's old layout, with all values carried over verbatim.
  * The viewer also needs top_n (top 10 rows by Latency), live.json, and graph_options.json.
    top_n follows the official trace_view.py:get_top_n algorithm, with Latency taken from code.json.
index.html's INST_TYPE gains categories 10/11/12 (added later by the decoder; the old table stops at 9
    and throws on the first one it meets). The wave json gains an empty loop_count (v3 has no such
    field; without it the viewer throws).
The viewer's image panels (timeline.png / counters.png) have no corresponding data in v3 output and stay empty.
"""

from __future__ import annotations

import json
import shutil
import tarfile
from pathlib import Path

VIEWER_DIR = Path("/opt/rocm/libexec/rocprofiler/att/ui")
VIEWER_FILES = ("index.html", "styles.css", "logo.svg", "httpserver.py")
TOP_N = 10


def legacy_code(code: list[list]) -> dict:
    """v3 code.json → the old layout the viewer understands.
    v3: [ISA, _, LineNumber, Source, Codeobj, Vaddr, Hit, Latency, Stall, Idle]
    old: [ISA, _, LineNumber, Source, row index, Vaddr, Hit, Latency]"""
    rows = [[r[0], r[1], r[2], r[3], i, r[5], r[6], r[7]] for i, r in enumerate(code)]
    top = sorted(rows, key=lambda r: r[7], reverse=True)[:TOP_N]
    return {"code": rows, "top_n": [(r[4], r[6], 0, r[7]) for r in top]}


def build(ui_dir: Path, out_dir: Path, viewer_dir: Path = VIEWER_DIR) -> Path:
    missing = [f for f in VIEWER_FILES if not (viewer_dir / f).exists()]
    if missing:
        raise SystemExit(f"kperf: {viewer_dir} is missing {missing}; the installed ROCm does not ship the ATT viewer")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    for p in sorted(ui_dir.iterdir()):
        if p.is_file() and p.suffix == ".json":
            shutil.copy2(p, out_dir / p.name)
    _add_loop_count(out_dir)
    for f in VIEWER_FILES:
        shutil.copy2(viewer_dir / f, out_dir / f)
    _patch_inst_types(out_dir / "index.html")
    _patch_line_offset(out_dir / "index.html")

    code = json.loads((ui_dir / "code.json").read_text())
    (out_dir / "code.json").write_text(json.dumps(legacy_code(code["code"])))
    (out_dir / "code_rocprofv3.json").write_text((ui_dir / "code.json").read_text())
    (out_dir / "live.json").write_text('{"live": 0}')
    if not (out_dir / "graph_options.json").exists():
        (out_dir / "graph_options.json").write_text("{}")
    (out_dir / "README.txt").write_text(
        "The ATT viewer bundled with ROCm plus this dispatch's rocprofv3 decoded data.\n"
        "To view locally: python3 httpserver.py 8000, then open http://127.0.0.1:8000/index.html in a browser.\n"
        "(It must be served over http: double-clicking index.html is blocked by the browser's file:// restrictions, and the page needs network access to fetch d3.)\n"
        "Pick a wave in the four dropdowns at the top left (Shader / SIMD / WaveSlot / WaveID) to draw anything.\n"
        "code.json has been rearranged to the old viewer's column layout; the rocprofv3 original is in code_rocprofv3.json.\n"
        "index.html differs from the copy in /opt/rocm in two places: INST_TYPE gained categories 10/11/12 (the old table stops at 9,\n"
        "and a single hit throws, so the timeline never renders); the cycles lookup for source lines changed from ins[4]-1 to ins[4]\n"
        "(row 0 of v3 code.json is the function-name comment and instruction line numbers are 1-based, so without the fix every line is off by one). Nothing else was changed.\n"
    )
    return out_dir


# The decoder's category table (rocprofiler_thread_trace_decoder_inst_category_t) later gained 10..12,
# but the INST_TYPE table of the viewer shipped with ROCm stops at 9; one MESSAGE entry throws and the timeline never renders.
_EXTRA_TYPES = """						10: ["CONTEXT", "#c0a0ff"],
						11: ["MESSAGE", "#ff9ec4"],
						12: ["BVH", "#a0e0c0"],
"""


def _patch_inst_types(index: Path) -> None:
    s = index.read_text()
    anchor = '						9: ["IMMED", "#ffffff"],\n'
    if anchor in s and '"MESSAGE"' not in s:
        index.write_text(s.replace(anchor, anchor + _EXTRA_TYPES, 1))


def _patch_line_offset(index: Path) -> None:
    """The viewer treats the line numbers recorded for instructions as 0-based (`ins[4]-1`), but row 0 of
    v3 code.json is the function-name comment and instruction line numbers are 1-based — ins[4] itself
    is the right index. Without the fix, the cycles attached to source lines are all off by one
    (the s_waitcnt line shows the count of the next instruction). Measured: code.json's Hit column only
    agrees under 1-based indexing."""
    s = index.read_text()
    old = "const line_num = ins[4]-1"
    if old in s:
        index.write_text(s.replace(old, "const line_num = ins[4]   /* kperf: was ins[4]-1, off by one */", 1))


def _add_loop_count(out_dir: Path) -> None:
    """The viewer marks "loop: N times" on source lines, read from loop_count in the wave json.
    The v3 decoder does not emit this field; without it the viewer throws and the timeline never renders.
    Here we only add an empty dict (= no loops marked); every other field is left untouched."""
    for p in out_dir.glob("se*_sm*_sl*_wv*.json"):
        d = json.loads(p.read_text())
        if "loop_count" not in d:
            d["loop_count"] = {}
            p.write_text(json.dumps(d))


def pack(out_dir: Path) -> Path:
    tar = out_dir.with_suffix(".tar.gz")
    with tarfile.open(tar, "w:gz") as tf:
        tf.add(out_dir, arcname=out_dir.name)
    return tar
