"""Where things live on this machine. Every value can be overridden by an environment variable
of the same name (KPERF_*), or by kperf.local.json next to the kperf launcher.

Nothing here is tied to the directory the tool sits in: move the whole directory and it still
works (runs/ and state/ move with it).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

HARNESS_ROOT = Path(__file__).resolve().parent.parent

_DEFAULTS = {
    # ROCm installation: <rocm>/bin/rocprofv3, <rocm>/bin/rocprofv3-avail,
    # <rocm>/share/rocprofiler-sdk/counter_defs.yaml
    "KPERF_ROCM": "/opt/rocm",
    # Directory holding librocprof-trace-decoder.so (rocprofv3 --att-library-path).
    # Install the external decoder here, or override KPERF_DECODER_DIR.
    "KPERF_DECODER_DIR": str(HARNESS_ROOT / "deps" / "lib"),
    # Where runs are written
    "KPERF_RUNS": str(HARNESS_ROOT / "runs"),
    # A shell script that is sourced before the profiled command (e.g. the FlyDSL environment:
    # PYTHONPATH / LD_LIBRARY_PATH). Empty: the command runs in the caller's environment.
    "KPERF_SETUP": "",
}


@dataclass(frozen=True)
class Config:
    rocm: Path
    decoder_dir: Path
    runs: Path
    setup: str

    @property
    def rocprofv3(self) -> Path:
        return self.rocm / "bin" / "rocprofv3"

    @property
    def avail(self) -> Path:
        return self.rocm / "bin" / "rocprofv3-avail"

    @property
    def counter_defs(self) -> Path:
        return self.rocm / "share" / "rocprofiler-sdk" / "counter_defs.yaml"

    @property
    def decoder(self) -> Path:
        return self.decoder_dir / "librocprof-trace-decoder.so"

    @property
    def state(self) -> Path:
        return HARNESS_ROOT / "state"

    def rocm_version(self) -> str:
        try:
            return (self.rocm / ".info" / "version").read_text().strip()
        except OSError:
            return ""

    def check(self) -> list[str]:
        problems = []
        need = {
            "rocprofv3": self.rocprofv3,
            "rocprofv3-avail": self.avail,
            "counter definitions (counter_defs.yaml)": self.counter_defs,
            "trace decoder (librocprof-trace-decoder.so; from github.com/ROCm/rocprof-trace-decoder releases)": self.decoder,
        }
        for what, path in need.items():
            if not path.exists():
                problems.append(f"{what}: {path} does not exist")
        if self.setup and not Path(self.setup).is_file():
            problems.append(f"setup script: {self.setup} does not exist")
        try:
            import yaml  # noqa: F401
        except ImportError:
            problems.append(
                "python module 'yaml' (PyYAML) is missing in the python that runs kperf "
                "(set KPERF_PYTHON to one that has it)"
            )
        return problems


def load() -> Config:
    values = dict(_DEFAULTS)
    local = HARNESS_ROOT / "kperf.local.json"
    if local.is_file():
        values.update({k: str(v) for k, v in json.loads(local.read_text()).items()})
    for key in values:
        if os.environ.get(key) is not None and os.environ.get(key) != "":
            values[key] = os.environ[key]
    return Config(
        rocm=Path(values["KPERF_ROCM"]),
        decoder_dir=Path(values["KPERF_DECODER_DIR"]),
        runs=Path(values["KPERF_RUNS"]),
        setup=values["KPERF_SETUP"],
    )
