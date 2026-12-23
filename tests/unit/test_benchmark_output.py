# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""Check the benchmark table consumed by CI without running GPU kernels."""

import csv
import os
import subprocess
import sys
from pathlib import Path


def test_benchmark_shape_survives_csv_conversion(tmp_path):
    root = Path(__file__).resolve().parents[2]
    # Stub only the device query and the kernel runs. Use the real log parser.
    python = tmp_path / "python3"
    python.write_text("""#!/bin/sh
case "$1" in
    -c) echo gfx950 ;;
    tests/kernels/*) echo "Throughput: 100 TFLOPS, BW: 2 TB/s" ;;
    *) exec "$REAL_PYTHON" "$@" ;;
esac
""")
    python.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "REAL_PYTHON": sys.executable,
        "HIP_VISIBLE_DEVICES": "0",
        "BENCH_OUTPUT_CSV": "",
        "BENCH_LOG_DIR": str(tmp_path / "logs"),
        "HGEMM_SHAPES": (
            "bf16,8192,8192,8192,256,256,64,2,1,2,4,1,true "
            "bf16,8192,8192,8192,128,256,128,2,1,2,4,1 "
            "bf16,8192,8192,8192,128,256,128,2,1,2,4,1,true"
        ),
    }
    table = tmp_path / "bench.out"
    output = tmp_path / "bench.csv"
    with table.open("w") as log:
        subprocess.run(["bash", "scripts/run_benchmark.sh", "gemm"], check=True, cwd=root, env=env, stdout=log)
    subprocess.run([sys.executable, "scripts/benchmark_output_to_csv.py", table, output], cwd=root, check=True)
    with output.open(newline="") as f:
        shapes = [row["shape"] for row in csv.DictReader(f) if row["op"] == "hgemm"]
    assert shapes == [
        "8192x8192x8192_tile256x256x64_sk1_hti",
        "8192x8192x8192_tile128x256x128_sk1",
        "8192x8192x8192_tile128x256x128_sk1_hti",
    ]
