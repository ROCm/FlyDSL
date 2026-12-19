#!/usr/bin/env python3
"""Read-only web service: browse the kperf directory (reports, traces, logs) in a browser.

    python3 serve.py                              # default: listen on 127.0.0.1:8308 only, no password (meant for port forwarding)
    KPERF_WEB_BIND=0.0.0.0 python3 serve.py       # listen on all interfaces: every request then requires a password

When bound to anything other than 127.0.0.1, anyone on the same network can connect, so in that case
every request requires HTTP Basic authentication (credentials live in .auth next to this file,
generated on first use, mode 600, format user:password).
Bound to 127.0.0.1, only the local machine and your own port forwards can reach it, so no password.
KPERF_WEB_AUTH=1 / 0 forces authentication on / off.

Reports run from a few MB to tens of MB: when the browser accepts gzip, html / js / json are sent
compressed (about 1/4 the size), with the results cached in memory by file mtime. Standard library only.
"""

from __future__ import annotations

import base64
import gzip
import hmac
import html
import io
import os
import secrets
import sys
import urllib.parse
from datetime import datetime
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("KPERF_WEB_ROOT", HERE.parent)).resolve()
AUTH_FILE = HERE / ".auth"
HIDDEN = {".auth", "__pycache__", ".xdg"}  # neither listed nor served
TITLE = os.environ.get("KPERF_WEB_TITLE", "") or ROOT.name
GZIP_TYPES = (".html", ".js", ".json", ".csv", ".txt", ".log", ".md")
GZIP_MIN = 64 << 10
_gz_cache: dict[str, tuple[float, bytes]] = {}


def load_auth() -> str:
    if not AUTH_FILE.exists():
        fd = os.open(AUTH_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(f"kperf:{secrets.token_urlsafe(9)}\n")
    os.chmod(AUTH_FILE, 0o600)
    cred = AUTH_FILE.read_text().strip()
    if ":" not in cred or not cred.split(":", 1)[1]:
        sys.exit(f"{AUTH_FILE} must have the format user:password")
    return cred


BIND = os.environ.get("KPERF_WEB_BIND", "127.0.0.1")
LOOPBACK = BIND in ("127.0.0.1", "localhost", "::1")
# auth: required by default only when bound beyond loopback; KPERF_WEB_AUTH=1/0 forces it
AUTH = {"1": True, "0": False}.get(os.environ.get("KPERF_WEB_AUTH", ""), not LOOPBACK)
CRED = load_auth() if AUTH else ""


def size_text(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return ""


def run_summary(run: Path) -> str:
    """One line about a run for the front page, from its summary.txt."""
    try:
        lines = (run / "summary.txt").read_text(errors="replace").splitlines()
    except OSError:
        return ""
    kernels = [ln.strip("─ ").strip() for ln in lines if ln.startswith("──")]
    times = [
        ln.split("with thread trace", 1)[1].split("in counter passes")[0].strip()
        for ln in lines
        if "with thread trace" in ln
    ]
    out = "; ".join(f"{k}: {t}" for k, t in zip(kernels, times))
    return out[:200]


class Handler(SimpleHTTPRequestHandler):
    server_version = "kperf-web"
    protocol_version = "HTTP/1.1"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    # ---- auth --------------------------------------------------------------------------
    def authorized(self) -> bool:
        if not AUTH:
            return True
        header = self.headers.get("Authorization", "")
        if not header.startswith("Basic "):
            return False
        try:
            given = base64.b64decode(header[6:], validate=True).decode("utf-8", "replace")
        except ValueError:
            return False
        return hmac.compare_digest(given.encode(), CRED.encode())

    def deny(self) -> None:
        body = "Username and password required (see web/.auth on the server)".encode()
        self.send_response(HTTPStatus.UNAUTHORIZED)
        self.send_header("WWW-Authenticate", f'Basic realm="{TITLE}", charset="UTF-8"')
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_GET(self):
        if not self.authorized():
            return self.deny()
        if self.blocked():
            return self.send_error(HTTPStatus.NOT_FOUND)
        if self.send_gzipped():
            return None
        super().do_GET()

    def do_HEAD(self):
        if not self.authorized():
            return self.deny()
        if self.blocked():
            return self.send_error(HTTPStatus.NOT_FOUND)
        super().do_HEAD()

    def blocked(self) -> bool:
        """Hidden files, and paths that resolve outside ROOT (symlinks)."""
        path = Path(self.translate_path(self.path))
        try:
            rel = path.resolve().relative_to(ROOT)
        except ValueError:
            return True
        return any(part in HIDDEN for part in rel.parts)

    # ---- compress large files before sending -------------------------------------------
    def send_gzipped(self) -> bool:
        path = Path(self.translate_path(self.path))
        if not path.is_file() or not path.name.lower().endswith(GZIP_TYPES):
            return False
        if "gzip" not in self.headers.get("Accept-Encoding", "") or self.headers.get("Range"):
            return False
        try:
            st = path.stat()
        except OSError:
            return False
        if st.st_size < GZIP_MIN:
            return False
        since = self.headers.get("If-Modified-Since")
        if since:
            try:
                from email.utils import parsedate_to_datetime

                if int(st.st_mtime) <= parsedate_to_datetime(since).timestamp():
                    self.send_response(HTTPStatus.NOT_MODIFIED)
                    self.end_headers()
                    return True
            except (TypeError, ValueError, OverflowError):
                pass
        key = str(path)
        hit = _gz_cache.get(key)
        if hit is None or hit[0] != st.st_mtime:
            body = gzip.compress(path.read_bytes(), compresslevel=5)
            if len(_gz_cache) > 24:
                _gz_cache.clear()
            _gz_cache[key] = (st.st_mtime, body)
        else:
            body = hit[1]
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", self.guess_type(str(path)))
        self.send_header("Content-Encoding", "gzip")
        self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Last-Modified", self.date_time_string(st.st_mtime))
        self.end_headers()
        self.wfile.write(body)
        return True

    # ---- response headers: reports get regenerated; never let the browser reuse old ones
    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Robots-Tag", "noindex, nofollow")
        super().end_headers()

    def guess_type(self, path):
        kind = super().guess_type(path)
        name = str(path).lower()
        if name.endswith((".log", ".sh", ".py", ".md", ".txt", ".csv", ".conf", ".toml", ".yaml", ".att")):
            return "text/plain; charset=utf-8"
        if kind.startswith("text/") or kind in ("application/json", "application/javascript"):
            return kind.split(";")[0] + "; charset=utf-8"
        return kind

    # ---- directory page ----------------------------------------------------------------
    def list_directory(self, path):
        try:
            entries = [e for e in os.scandir(path) if e.name not in HIDDEN]
        except OSError:
            self.send_error(HTTPStatus.NOT_FOUND, "Cannot read directory")
            return None
        entries.sort(key=lambda e: (not e.is_dir(), e.name.lower()))
        here = Path(path).resolve()
        rel = here.relative_to(ROOT)

        crumbs = [f'<a href="/">{html.escape(TITLE)}</a>']
        acc = "/"
        for part in rel.parts:
            acc += urllib.parse.quote(part) + "/"
            crumbs.append(f'<a href="{acc}">{html.escape(part)}</a>')

        rows = []
        if rel.parts:
            rows.append('<tr><td><a href="../">⬆ Parent directory</a></td><td></td><td></td></tr>')
        for e in entries:
            try:
                st = e.stat()
            except OSError:
                continue
            is_dir = e.is_dir()
            name = e.name + ("/" if is_dir else "")
            link = urllib.parse.quote(e.name) + ("/" if is_dir else "")
            mark = ""
            if is_dir and (Path(e.path) / "report.html").is_file():
                mark = f' <a class="rep" href="{link}report.html">Open report</a>'
            elif e.name == "report.html":
                mark = ' <span class="tag">perf report</span>'
            rows.append(
                f'<tr><td><a class="{"d" if is_dir else "f"}" href="{link}">{html.escape(name)}</a>{mark}</td>'
                f'<td class="r">{"" if is_dir else size_text(st.st_size)}</td>'
                f'<td class="r">{datetime.fromtimestamp(st.st_mtime):%Y-%m-%d %H:%M}</td></tr>'
            )

        reports = ""
        if not rel.parts:  # front page: list all reports
            found = sorted((ROOT / "runs").glob("*/report.html"), key=lambda p: -p.stat().st_mtime)
            if found:
                items = "".join(
                    f'<li><a href="/runs/{urllib.parse.quote(p.parent.name)}/report.html">{html.escape(p.parent.name)}</a>'
                    f' <span class="dim">{datetime.fromtimestamp(p.stat().st_mtime):%Y-%m-%d %H:%M} · {size_text(p.stat().st_size)}'
                    f'{" · " + html.escape(run_summary(p.parent)) if run_summary(p.parent) else ""}</span>'
                    f' <a class="sm" href="/runs/{urllib.parse.quote(p.parent.name)}/summary.txt">summary</a></li>'
                    for p in found
                )
                reports = f"<h2>Performance reports</h2><ul class='reports'>{items}</ul>"
            docs = "".join(
                f'<li><a href="/{n}">{n}</a></li>' for n in ("GUIDE.html", "README.md") if (ROOT / n).is_file()
            )
            if docs:
                reports += f"<h2>Docs</h2><ul class='reports'>{docs}</ul>"
            reports += "<h2>All files</h2>"

        page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="robots" content="noindex,nofollow"><title>{html.escape(str(rel) if rel.parts else TITLE)}</title>
<style>
body{{margin:0;background:#14171c;color:#d7dce4;font:14px/1.5 system-ui,"PingFang SC","Microsoft YaHei",sans-serif}}
.wrap{{max-width:1180px;margin:0 auto;padding:16px 20px 40px}}
h1{{font-size:15px;font-weight:600;margin:0 0 10px}} h1 a{{color:#4da3ff}} h2{{font-size:13px;color:#fff;margin:18px 0 6px}}
a{{color:#9ecbff;text-decoration:none}} a:hover{{text-decoration:underline}} a.d{{color:#ffd479;font-weight:600}}
table{{border-collapse:collapse;width:100%;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:13px}}
td{{padding:3px 10px;border-bottom:1px solid #232832}} tr:hover td{{background:#ffffff0c}} .r{{text-align:right;color:#8a93a2;white-space:nowrap}}
.rep,.tag{{font-family:system-ui;font-size:12px;margin-left:10px;padding:0 8px;border-radius:9px;border:1px solid #4da3ff;color:#fff;background:#27456b}}
.reports li{{margin:3px 0}} .reports a{{font-weight:600;color:#fff}} .reports a.sm{{font-weight:400;color:#9ecbff;font-size:12px;margin-left:6px}} .dim{{color:#8a93a2;font-size:12px}}
</style></head><body><div class="wrap">
<h1>{" / ".join(crumbs)}</h1>{reports}
<table>{"".join(rows)}</table></div></body></html>"""
        data = page.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        return io.BytesIO(data)

    def log_message(self, fmt, *args):
        sys.stderr.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {self.address_string()} {fmt % args}\n")


def main() -> int:
    port = int(os.environ.get("KPERF_WEB_PORT", "8308"))
    try:
        server = ThreadingHTTPServer((BIND, port), Handler)
    except OSError as exc:
        sys.exit(f"kperf-web: cannot bind {BIND}:{port}: {exc}")
    server.daemon_threads = True
    sys.stderr.write(
        f"{datetime.now():%Y-%m-%d %H:%M:%S} kperf-web: http://{BIND}:{port}/  root {ROOT}  "
        f"{'password required (' + str(AUTH_FILE) + ')' if AUTH else 'no password'}\n"
    )
    if not AUTH and not LOOPBACK:
        sys.stderr.write(
            "kperf-web: warning: bound beyond loopback without a password; anyone on the network can see this directory.\n"
        )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
