#!/bin/bash
# Why gemm_w16_parity and prefill_fused_iq_test_q2n fail on Intel macOS (docs/MAC_INTEL_CUDA.md). Builds, then takes the
# GPU lock and runs both; q2n runs twice: with clang's -ffast-math (as built so far) and with NVIDIA's meaning of it.
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd); V=${XNU_NVG_VENDOR_ROOT:-$HOME/xnu-nvg/vendor-local}
A=$R/engine/build-cuda; N=$R/engine/build-cuda-nvccfm; L=$HOME/xnu-nvg-work/.gpu-lock; O=$R/engine/build-cuda/diag
STRATA_BUILD_TESTS=ON "$R/tools/macos_cuda_build.sh" gemm_w16_parity prefill_fused_iq_test
STRATA_BUILD_TESTS=ON STRATA_BUILD_DIR="$N" STRATA_CUDA_FAST_MATH=nvcc "$R/tools/macos_cuda_build.sh" prefill_fused_iq_test
ct=$(ls -d "$V"/cuda-build/cmake-*/CMake.app/Contents/bin/ctest | head -1); mkdir -p "$O"
mkdir "$L" 2>/dev/null || { echo "GPU busy: $(cat "$L/owner" 2>/dev/null)" >&2; exit 3; }
trap 'rm -rf "$L"' EXIT; echo "PolyStrata CUDA diag" > "$L/owner"
"$ct" --test-dir "$A" -R '^gemm_w16_parity$' -V > "$O/w16.log" 2>&1 || true
"$ct" --test-dir "$A" -R '^prefill_fused_iq_test_q2n$' -V > "$O/q2n-old.log" 2>&1 || true
"$ct" --test-dir "$N" -R '^prefill_fused_iq_test_q2n$' -V > "$O/q2n-nvcc.log" 2>&1 || true
grep -HE "rel RMS|FAIL|OK$|ceiling|further|differs|parity|Passed|Failed|out of memory" "$O"/*.log
