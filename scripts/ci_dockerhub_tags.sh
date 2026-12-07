#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

# Print the tags of the Docker Hub REPOSITORY whose name contains FILTER, one a
# line, the most recently pushed first (the newest hundred).
#
# A downstream job asks for them some 40 s into the life of its runner pod, and
# the pod's DNS is not always up by then: the lookup is retried for three
# minutes, and says why it failed.
set -euo pipefail

repository="${1:?usage: ci_dockerhub_tags.sh REPOSITORY FILTER}"
filter="${2:?usage: ci_dockerhub_tags.sh REPOSITORY FILTER}"
url="https://hub.docker.com/v2/repositories/${repository}/tags?page_size=100&ordering=last_updated&name=${filter}"

for attempt in $(seq 18); do
  if page="$(curl -fsSL "${url}")"; then
    # No tag is not an error here: the caller says which image it missed.
    grep -oE '"name": *"[^"]+"' <<<"${page}" | cut -d'"' -f4 || true
    exit 0
  fi
  if [ "${attempt}" -lt 18 ]; then
    sleep 10
  fi
done
echo "::error::Could not list the tags of ${repository} on Docker Hub in three minutes. That is the runner's network or Docker Hub, not the change under test: rerun the job." >&2
exit 1
