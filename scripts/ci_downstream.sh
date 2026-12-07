#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

# Helpers for the downstream jobs, which test another project's main, in that
# project's newest image, against the FlyDSL CI wheel. Such a project also
# breaks on its own (its main moves ahead of the image, or of AITER), so a
# failing test counts against the wheel only if the FlyDSL the image shipped
# passes it:
#
#   pull IMAGE  pull the image
#   save        keep the image's FlyDSL; call before installing the CI wheel
#   run         run TEST_CMD, a pytest command line; on failures, put the
#               image's FlyDSL back and rerun the failed tests
set -euo pipefail

stock=/flydsl-stock
report=/downstream/report.xml
stock_report=/downstream/report-stock.xml

case "${1:-}" in
pull)
  image="${2:?usage: ci_downstream.sh pull IMAGE}"
  bash "$(dirname "${BASH_SOURCE[0]}")/ci_wait_for_docker.sh"
  # The registry, and the runner pod's DNS, drop out now and then; a pull
  # resumes where it stopped.
  for attempt in 1 2 3; do
    if docker pull "${image}"; then
      exit 0
    fi
    if [ "${attempt}" -lt 3 ]; then
      sleep 30
    fi
  done
  exit 1
  ;;

save)
  : "${CI_CONTAINER:?CI_CONTAINER must be set}"
  docker exec -i "${CI_CONTAINER}" python3 - "${stock}" <<'PYTHON'
import importlib.metadata as metadata
import os
import shutil
import sys

try:
    files = metadata.files("flydsl")
except metadata.PackageNotFoundError:
    files = None
if not files:
    print("The image has no FlyDSL of its own to keep.")
    sys.exit(0)
for file in files:
    # Resolved, so that restoring never has to write through a symlinked directory.
    src = os.path.realpath(file.locate())
    if os.path.isfile(src):
        dst = sys.argv[1] + src
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
print("Kept the image's FlyDSL", metadata.version("flydsl"))
PYTHON
  ;;

run)
  : "${CI_CONTAINER:?CI_CONTAINER must be set}"
  : "${TEST_CMD:?TEST_CMD must be set}"
  run_tests() {
    docker exec "${CI_CONTAINER}" bash -c "set -euo pipefail; ${TEST_CMD} $*"
  }

  status=0
  run_tests "--junitxml=${report}" || status=$?
  # pytest exits 1 when tests failed. Any other failure (a crash, an interrupted
  # session) left no set of failed tests to rerun.
  if [ "${status}" -ne 1 ]; then
    exit "${status}"
  fi
  if ! docker exec "${CI_CONTAINER}" test -d "${stock}"; then
    echo "::error::The image has no FlyDSL of its own to rerun the failed tests with."
    exit 1
  fi

  echo "::group::Rerun the failed tests with the image's own FlyDSL"
  docker exec "${CI_CONTAINER}" bash -c "
    set -euo pipefail
    python3 -m pip uninstall -y flydsl
    cp -a ${stock}/. /
    rm -f ${stock_report}
    python3 -c 'import flydsl; print(\"flydsl\", flydsl.__version__, flydsl.__file__)'
  "
  # Its exit status says nothing new: the reports are compared below.
  run_tests "--junitxml=${stock_report}" --last-failed --last-failed-no-failures none || true
  echo "::endgroup::"

  docker exec -i "${CI_CONTAINER}" python3 - "${report}" "${stock_report}" <<'PYTHON'
import sys
import xml.etree.ElementTree as ET


def failed(path):
    """Each failed test of a JUnit report, with the first line of its failure."""
    try:
        cases = list(ET.parse(path).iter("testcase"))
    except (OSError, ET.ParseError):
        return {}
    failures = {}
    for case in cases:
        for kind in ("failure", "error"):
            node = case.find(kind)
            if node is not None:
                test = f"{case.get('classname')}::{case.get('name')}"
                failures[test] = (node.get("message") or "").split("\n", 1)[0]
    return failures


with_wheel, with_stock = failed(sys.argv[1]), failed(sys.argv[2])
if not with_wheel:
    sys.exit("::error::pytest reported failed tests, but its JUnit report names none")
# A test the rerun did not reach, or skipped, counts against the wheel as well.
ours = sorted(set(with_wheel) - set(with_stock))
if ours:
    print(f"::error::{len(ours)} test(s) fail with the FlyDSL CI wheel and not with the image's own FlyDSL")
    print(*ours, sep="\n")
    sys.exit(1)
print(
    f"::warning::{len(with_wheel)} test(s) fail with the image's own FlyDSL too, "
    "so they are not counted against the FlyDSL CI wheel"
)
for test in sorted(with_wheel):
    print(test)
    if with_wheel[test] != with_stock[test]:
        # Not the same failure: worth a look, the wheel may break it differently.
        print(f"  with the CI wheel:         {with_wheel[test]}")
        print(f"  with the image's FlyDSL:   {with_stock[test]}")
PYTHON
  ;;

*)
  echo "usage: ci_downstream.sh pull IMAGE | save | run" >&2
  exit 2
  ;;
esac
