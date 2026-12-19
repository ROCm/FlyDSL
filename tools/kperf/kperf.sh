#!/usr/bin/env bash
# AMD GPU kernel performance harness. See README.md.
#   ./kperf.sh run --quick -- python examples/ktrace_demo.py --all-blocks
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
py="${KPERF_PYTHON:-}"
if [ -z "$py" ]; then
  # a python >= 3.11 with PyYAML: the container's venv first, then whatever is on PATH
  for cand in /opt/venv/bin/python python3; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys, yaml, tomllib' >/dev/null 2>&1; then py="$cand"; break; fi
  done
fi
if [ -z "$py" ]; then echo "kperf: no python >= 3.11 with PyYAML found (set KPERF_PYTHON to point to one)" >&2; exit 2; fi
exec env PYTHONPATH="$here${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1 "$py" -m kperf "$@"
