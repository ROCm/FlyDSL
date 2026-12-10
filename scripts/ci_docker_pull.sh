#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

# Pull IMAGE on a CI runner, past the two ways a runner pod fails a job before
# it has started:
#
#   - The MI35x pods start dockerd in a sidecar, and the job can reach its
#     first docker command before the daemon listens: it has been seen still
#     down 81 s into a job. Wait for it, five minutes at most; a daemon that
#     is still down then (seen too) is not coming up in this pod.
#   - The registry, and the pod's DNS, drop out now and then. A pull resumes
#     where it stopped, so it is tried three times.
set -euo pipefail

image="${1:?usage: ci_docker_pull.sh IMAGE}"

for _ in $(seq 60); do
  if docker info >/dev/null 2>&1; then
    break
  fi
  echo "Waiting for the Docker daemon..."
  sleep 5
done
if ! docker info >/dev/null; then
  echo "::error::The Docker daemon of this runner did not come up in five minutes. That is the runner's, not the change under test: rerun the job."
  exit 1
fi

for attempt in 1 2 3; do
  if docker pull "${image}"; then
    exit 0
  fi
  if [ "${attempt}" -lt 3 ]; then
    sleep 30
  fi
done
exit 1
