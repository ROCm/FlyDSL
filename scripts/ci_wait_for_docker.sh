#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

# The MI35x runner pods start dockerd in a sidecar of the job's pod, and the
# job can reach its first docker command before the daemon listens: it has
# been seen still down 81 s into a job. Wait for it, five minutes at most.
set -euo pipefail

for _ in $(seq 60); do
  if docker info >/dev/null 2>&1; then
    exit 0
  fi
  echo "Waiting for the Docker daemon..."
  sleep 5
done
docker info >/dev/null
