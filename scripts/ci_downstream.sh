#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

# For the downstream jobs, which test another project's main, in that project's
# newest image, against the FlyDSL CI wheel. Such a project also breaks on its
# own (its main moves ahead of the image, or of AITER), so a failing test counts
# against the wheel unless it fails the same way with the FlyDSL the image
# shipped:
#
#   save  keep the image's FlyDSL; call before installing the CI wheel
#   run   run TEST_CMD, a pytest command line; on failures, put the image's
#         FlyDSL back, rerun the failed tests and compare
set -euo pipefail

: "${CI_CONTAINER:?CI_CONTAINER must be set}"
stock=/flydsl-stock
report=/downstream/report.xml
stock_report=/downstream/report-stock.xml
stock_collect_report=/downstream/report-stock-collect.xml

# ci_downstream.py runs in the container, which has no FlyDSL checkout.
helper() {
  docker exec -i "${CI_CONTAINER}" python3 - "$@" <"$(dirname "${BASH_SOURCE[0]}")/ci_downstream.py"
}

case "${1:-}" in
save)
  helper save "${stock}"
  ;;

run)
  : "${TEST_CMD:?TEST_CMD must be set}"
  # Every test has to run for the comparison to mean anything: a file that
  # fails to import is one more failure, and nothing stops at the first one.
  run_tests() {
    docker exec "${CI_CONTAINER}" bash -c \
      "set -euo pipefail; ${TEST_CMD} --continue-on-collection-errors --maxfail=0 $*"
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

  echo "Tests failed; rerunning them with the image's own FlyDSL."
  docker exec "${CI_CONTAINER}" python3 -m pip uninstall -y flydsl
  helper restore "${stock}"
  docker exec "${CI_CONTAINER}" rm -f "${stock_report}" "${stock_collect_report}"
  # Only the failed tests run again. A file that failed to collect is looked up
  # in a collection of every file, as in the first run: what importing one file
  # reports can depend on the files imported before it.
  for pass in $(helper rerun-passes "${report}"); do
    case "${pass}" in
    collect) options="--junitxml=${stock_collect_report} --collect-only -qqq" ;;
    tests) options="--junitxml=${stock_report} --last-failed --last-failed-no-failures none" ;;
    esac
    rerun=0
    run_tests "${options}" || rerun=$?
    # The reports are compared below, so the status matters only when it is not
    # pytest's "all passed" or "tests failed": the rerun did not finish then.
    if [ "${rerun}" -gt 1 ]; then
      echo "::warning::The rerun with the image's own FlyDSL ended with exit status ${rerun}; a test it did not reach counts against the CI wheel."
    fi
  done
  helper compare "${report}" "${stock_report}" "${stock_collect_report}" | tee -a "${GITHUB_STEP_SUMMARY:-/dev/null}"
  ;;

*)
  echo "usage: ci_downstream.sh save | run" >&2
  exit 2
  ;;
esac
