#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
#
# run.sh <timeout seconds> '<command>'
#
# Runs a command against this checkout's build with a fresh, empty JIT cache, under `timeout`.
# Inside the command: $REPO = the repository root, $TOOLS = this directory (also on PYTHONPATH),
# $PWD = the directory the wrapper was called from. Write the command in single quotes so that these
# expand inside the wrapper:
#
#     run.sh 600 'python3 $TOOLS/run_arm.py --case file:$PWD/case.py --out $PWD/try1'
#
# Parameters, from the environment:
#   REGION_BUILD     the build directory, absolute or relative to the repository   default build-fly
#   REGION_GPU       unset: the devices are what the environment gives (no check)
#                    <n>:   the command sees GPU n alone (HIP_VISIBLE_DEVICES=n); with rocm-smi on PATH
#                           the wrapper first checks that GPU n shows 0 % use and 0 % VRAM
#                    none:  no device is visible, COMPILE_ONLY=1, FLYDSL_GPU_ARCH defaults to gfx942
#   REGION_BUSY_OK   1: run although the selected GPU is not idle (timings are then worthless)
#   REGION_SCRATCH   where the fresh JIT caches go                                  default $PWD/.region-run
#
# The JIT cache directory is never the caller's: FLYDSL_RUNTIME_CACHE_DIR is replaced by a new, empty
# directory on every call (run_arm.py makes its own per run on top of that). A warm cache compiles
# nothing and hands back an older binary. Everything else of the caller's environment is kept
# (FLYDSL_REGION_*, FLYDSL_GPU_ARCH, FLYDSL_DUMP_IR, ...). That holds only for what reaches this script: a
# variable set in front of a wrapper around it (`K=v other.sh ...`) is lost silently if that wrapper does not
# pass it on, as `docker exec` does not by itself. Set it inside the quotes and it reaches the command always:
#
#     run.sh 600 'FLYDSL_REGION_MODE=tile=auto python3 $TOOLS/run_arm.py --case file:$PWD/case.py'
#
# Exit status: the command's; 124 on timeout; 2 bad set-up; 3 the selected GPU is busy.
set -uo pipefail
TOOLS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$TOOLS/../../../.." && pwd)
BUILD=${REGION_BUILD:-build-fly}
case "$BUILD" in /*) ;; *) BUILD=$REPO/$BUILD ;; esac
PK=$BUILD/python_packages
SCR=${REGION_SCRATCH:-$PWD/.region-run}
GPU=${REGION_GPU:-}

[ $# -ge 2 ] || { echo "usage: run.sh <timeout seconds> '<command>'" >&2; exit 2; }
T=$1; shift
case "$T" in '' | *[!0-9]*) echo "[run] the first argument is the timeout in seconds, got '$T'" >&2; exit 2 ;; esac
[ -d "$PK/flydsl" ] || { echo "[run] no FlyDSL build at $PK (build it, or set REGION_BUILD)" >&2; exit 2; }

mkdir -p "$SCR" || exit 2
cache=$(mktemp -d "$SCR/cache-XXXXXX")
[ -n "$cache" ] && [ -d "$cache" ] || { echo "[run] could not make a JIT cache directory under $SCR" >&2; exit 2; }

if [ "$GPU" = "none" ]; then
  export HIP_VISIBLE_DEVICES= COMPILE_ONLY=1 FLYDSL_GPU_ARCH="${FLYDSL_GPU_ARCH:-gfx942}"
elif [ -n "$GPU" ]; then
  if command -v rocm-smi > /dev/null 2>&1; then
    # rocm-smi still shows 1 % for a few seconds after the previous process has gone: ask up to 8 times.
    idle=1
    for _ in 1 2 3 4 5 6 7 8; do
      out=$(rocm-smi --showuse --showmemuse 2> /dev/null | grep -E "^GPU\[$GPU\]")
      use=$(echo "$out" | sed -n 's/.*GPU use (%): *//p')
      mem=$(echo "$out" | sed -n 's/.*GPU Memory Allocated (VRAM%): *//p')
      if [ "$use" = "0" ] && [ "$mem" = "0" ]; then idle=0; break; fi
      sleep 4
    done
    echo "[run] GPU $GPU use=${use:-?}% vram=${mem:-?}%; build $BUILD" >&2
    if [ $idle -ne 0 ] && [ "${REGION_BUSY_OK:-0}" != "1" ]; then
      echo "[run] GPU $GPU is busy (or not there): nothing was run. fix: run again later (another user's run ends), or" \
        "give an idle GPU with REGION_GPU=<n>; or accept: REGION_BUSY_OK=1 runs on the busy GPU, and its timings" \
        "do not compare with those of an idle one" >&2
      exit 3
    fi
  else
    echo "[run] no rocm-smi: GPU $GPU was not checked for other users; build $BUILD" >&2
  fi
  export HIP_VISIBLE_DEVICES="$GPU"
fi

# The LLVM the build was made with: its llvm-objdump reads the code objects (hotloop.py).
if [ -z "${REF_LLVM:-}" ]; then
  REF_LLVM=$(sed -n 's|^LLVM_DIR:[A-Z]*=\(.*\)/lib/cmake/llvm$|\1|p' "$BUILD/CMakeCache.txt" 2> /dev/null | head -1)
fi

export REPO TOOLS REF_LLVM
export FLY_BUILD_DIR="$BUILD"
export FLYDSL_RUNTIME_CACHE_DIR="$cache"
export PYTHONPATH="$PK:$REPO:$TOOLS${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$PK/flydsl/_mlir/_mlir_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1
exec timeout -k 10 "$T" bash -c "$*"
