#!/usr/bin/env bash
set -euo pipefail
script="$(cd "$(dirname "$0")" && pwd)/macos_cuda_probe.sh"

# Fast host-independent checks: no accidental sm_120 claim and no implicit GPU execution.
grep -q -- '--cuda-gpu-arch=sm_90' "$script"
grep -q 'XNU_NVG_RUN_GPU_TEST' "$script"
grep -q 'XNU_NVG_ROOT' "$script"
if grep -q -- '--cuda-gpu-arch=sm_120' "$script"; then
  echo "FAIL: probe must use the validated XNU-NVG sm_90/PTX-JIT route"
  exit 1
fi
echo "PASS: probe targets the validated XNU-NVG Clang/PTX toolchain"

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
  echo "SKIP: run the full compiler/link probe on Intel macOS"
fi
