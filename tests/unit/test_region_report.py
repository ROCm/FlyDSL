# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""The offline report reader works without an installed FlyDSL package."""

import json
import subprocess
import sys
from pathlib import Path


def test_standalone_region_report(tmp_path):
    tool = Path(__file__).resolve().parents[2] / "tools" / "region_report.py"
    path = tmp_path / "kernel.gfx942.regions.json"
    region = {
        "id": 1,
        "name": "hot",
        "mode": "manual",
        "status": "ok",
        "order": {"result": "ok"},
        "waits": 2,
        "padding": [
            {"origin": "author", "asm": "s_waitcnt vmcnt(0)"},
            {"origin": "compiler", "asm": "s_waitcnt lgkmcnt(0)"},
        ],
    }

    def run():
        path.write_text(json.dumps({"status": "ok", "regions": [region]}))
        return subprocess.run(
            [sys.executable, "-I", "-S", str(tool), str(tmp_path), "--listing"], text=True, capture_output=True
        )

    success = run()
    assert success.returncode == 0, success.stderr
    assert 'region #1 "hot"' in success.stdout
    assert "1+1" in success.stdout and "lgkmcnt(0)" in success.stdout
    region["violations"] = [{"check": "removed", "message": "missing load"}]
    failure = run()
    assert failure.returncode == 1 and "missing load" in failure.stdout
