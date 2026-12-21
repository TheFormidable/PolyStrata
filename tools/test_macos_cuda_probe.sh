#!/usr/bin/env bash
set -euo pipefail
script="$(cd "$(dirname "$0")" && pwd)/macos_cuda_probe.sh"
# The probe must reject non-Darwin hosts before looking for SDK/toolchain inputs.
if [[ "$(uname -s)" != Darwin ]]; then
  set +e
  output="$(bash "$script" 2>&1)"
  status=$?
  set -e
  [[ "$status" -eq 2 ]]
  grep -q "must run on macOS" <<<"$output"
  echo "PASS: non-Darwin host is rejected"
else
  echo "SKIP: run the full probe on an Intel macOS host"
fi
