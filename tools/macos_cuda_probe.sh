#!/usr/bin/env bash
# Experimental prerequisite probe for PolyStrata on Intel macOS + XNU-NVG.
# This deliberately does not configure or build the production CUDA engine.
set -uo pipefail

fail=0
note() { printf '[%s] %s\n' "$1" "$2"; }
have() { command -v "$1" >/dev/null 2>&1; }

if [[ "$(uname -s)" != Darwin ]]; then
  note FAIL "This probe must run on macOS (Darwin)."
  exit 2
fi
arch="$(uname -m)"
if [[ "$arch" != x86_64 ]]; then
  note FAIL "Expected Intel macOS x86_64; detected $arch."
  exit 2
fi
note OK "Intel macOS x86_64 detected."

if ! have xcrun; then
  note FAIL "xcrun not found; install Xcode Command Line Tools."
  exit 2
fi
sdk="$(xcrun --sdk macosx --show-sdk-path 2>/dev/null || true)"
if [[ -z "$sdk" || ! -d "$sdk" ]]; then
  note FAIL "macOS SDK not found. Install/update Xcode Command Line Tools."
  exit 2
fi
note OK "macOS SDK: $sdk"

clangxx="${CLANGXX:-$(xcrun --find clang++ 2>/dev/null || true)}"
if [[ -z "$clangxx" || ! -x "$clangxx" ]]; then
  note FAIL "clang++ not found. Set CLANGXX to an executable Clang 19+."
  exit 2
fi
clang_version="$("$clangxx" --version | head -n 1)"
note INFO "Compiler: $clang_version"
if ! "$clangxx" --version | grep -Eq 'clang version (19|2[0-9])'; then
  note WARN "Clang 19+ is recommended; the compiler version was not recognized as 19 or newer."
  fail=1
fi

cuda_root="${XNU_NVG_CUDA_ROOT:-${CUDA_PATH:-${CUDA_HOME:-}}}"
if [[ -z "$cuda_root" ]]; then
  note FAIL "Set XNU_NVG_CUDA_ROOT to the CUDA-compatible headers/libdevice root exported by XNU-NVG."
  exit 2
fi
if [[ ! -d "$cuda_root/include" ]]; then
  note FAIL "Missing $cuda_root/include (CUDA headers)."
  exit 2
fi
if [[ ! -f "$cuda_root/include/cuda_runtime.h" ]]; then
  note FAIL "Missing cuda_runtime.h under $cuda_root/include."
  exit 2
fi
note OK "CUDA headers found under $cuda_root/include"

libdevice="$(find "$cuda_root" -name 'libdevice.10.bc' -o -name 'libdevice*.bc' 2>/dev/null | head -n 1)"
if [[ -n "$libdevice" ]]; then
  note OK "libdevice: $libdevice"
else
  note WARN "No libdevice bitcode found. Device compilation may require a driver-provided replacement."
  fail=1
fi

driver_lib="${XNU_NVG_CUDA_DRIVER:-}"
if [[ -z "$driver_lib" ]]; then
  for candidate in "$cuda_root/lib/libcuda.dylib" "$cuda_root/lib64/libcuda.dylib" /usr/local/lib/libcuda.dylib /usr/lib/libcuda.dylib; do
    if [[ -f "$candidate" ]]; then driver_lib="$candidate"; break; fi
  done
fi
if [[ -n "$driver_lib" && -f "$driver_lib" ]]; then
  note OK "CUDA driver library: $driver_lib"
else
  note WARN "No libcuda.dylib found. Set XNU_NVG_CUDA_DRIVER to the XNU-NVG driver library."
  fail=1
fi

tmp="$(mktemp -d "${TMPDIR:-/tmp}/polystrata-cuda-probe.XXXXXX")" || exit 2
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/probe.cu" <<'CU'
#include <cuda_runtime.h>
__global__ void polystrata_probe(unsigned int *out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = 0x50535452u;
}
CU

common=( -x cuda --cuda-path="$cuda_root" --cuda-gpu-arch=sm_120 -std=c++17 -I"$cuda_root/include" -isysroot "$sdk" )
note INFO "Testing Clang CUDA host compilation (no link)..."
if "$clangxx" "${common[@]}" --cuda-host-only -nocudalib -c "$tmp/probe.cu" -o "$tmp/host.o" >"$tmp/host.log" 2>&1; then
  note OK "Clang CUDA host pass compiled."
else
  note FAIL "Clang CUDA host pass failed:"
  sed -n '1,35p' "$tmp/host.log"
  fail=1
fi

note INFO "Testing Clang CUDA device compilation for sm_120 (no link)..."
if "$clangxx" "${common[@]}" --cuda-device-only -nocudalib -c "$tmp/probe.cu" -o "$tmp/device.o" >"$tmp/device.log" 2>&1; then
  note OK "Clang emitted sm_120 device object."
else
  note FAIL "Clang CUDA device pass failed:"
  sed -n '1,45p' "$tmp/device.log"
  fail=1
fi

if [[ "$fail" -eq 0 ]]; then
  note PASS "Prerequisite probe passed. This is not proof that PolyStrata's full CUDA engine links or runs."
  exit 0
fi
note BLOCKED "Prerequisites or Clang CUDA compilation are incomplete. No CPU/Metal fallback was substituted."
exit 1
