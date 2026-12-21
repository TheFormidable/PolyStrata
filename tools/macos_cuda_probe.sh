#!/usr/bin/env bash
# Probe the exact Intel macOS CUDA toolchain exported by TheFormidable/xnu-nvg.
# This is a compile/link gate, not a claim that the full PolyStrata engine works.
set -uo pipefail

fail=0
note() { printf '[%s] %s\n' "$1" "$2"; }
have() { command -v "$1" >/dev/null 2>&1; }
first_existing() { for p in "$@"; do [[ -e "$p" ]] && { printf '%s\n' "$p"; return; }; done; }

if [[ "$(uname -s)" != Darwin ]]; then
  note FAIL "This probe must run on macOS (Darwin)."
  exit 2
fi
if [[ "$(uname -m)" != x86_64 ]]; then
  note FAIL "Expected Intel macOS x86_64; detected $(uname -m)."
  exit 2
fi
note OK "Intel macOS x86_64 detected."

xnu_root="${XNU_NVG_ROOT:-$HOME/xnu-nvg}"
vendor="${XNU_NVG_VENDOR_ROOT:-$xnu_root/vendor-local}"
cuda_root="${XNU_NVG_CUDA_ROOT:-$vendor/cuda-sdk}"
driver_build="${XNU_NVG_BUILD_ROOT:-$xnu_root/build}"
clangxx="${CLANGXX:-$vendor/cuda-build/LLVM-19.1.7-macOS-X64/bin/clang++}"
driver_lib="${XNU_NVG_CUDA_DRIVER:-$driver_build/libcuda.dylib}"
compat="$cuda_root/nvg-compat/nvg_cuda_clang_fix.h"

if [[ ! -x "$clangxx" ]]; then
  if have clang++; then clangxx="$(command -v clang++)"; else
    note FAIL "Clang++ not found. Set CLANGXX or run xnu-nvg/tools/cuda-llama.sh deps."
    exit 2
  fi
fi
if [[ ! -d "$cuda_root/include" || ! -r "$cuda_root/include/cuda_runtime.h" ]]; then
  note FAIL "CUDA SDK headers missing at $cuda_root/include. Build them with xnu-nvg/tools/cuda-llama.sh deps."
  exit 2
fi
if [[ ! -r "$cuda_root/nvvm/libdevice/libdevice.10.bc" ]]; then
  note WARN "libdevice.10.bc missing under $cuda_root/nvvm/libdevice."
  fail=1
fi
if [[ ! -r "$compat" ]]; then
  note FAIL "XNU-NVG Clang compatibility header missing: $compat."
  exit 2
fi
if [[ ! -r "$driver_lib" ]]; then
  note FAIL "XNU-NVG CUDA Driver API library missing: $driver_lib. Build native/cuda/build_cuda_dylib.sh."
  exit 2
fi
if [[ ! -r "$cuda_root/lib/libcudart.dylib" ]]; then
  note FAIL "CUDA Runtime trampoline missing: $cuda_root/lib/libcudart.dylib. Build native/cuda/build_cuda_dylib.sh after tools/cuda-toolkit.sh."
  exit 2
fi
for tool in ptxas fatbinary; do
  if [[ ! -x "$cuda_root/bin/$tool" ]]; then
    note FAIL "CUDA tool $cuda_root/bin/$tool missing. Build the XNU-NVG CUDA SDK and dylib wrappers first."
    exit 2
  fi
done
if ! have xcrun; then
  note FAIL "xcrun not found; install Xcode Command Line Tools with xcode-select --install."
  exit 2
fi
sdk="$(xcrun --sdk macosx --show-sdk-path 2>/dev/null || true)"
if [[ -z "$sdk" || ! -d "$sdk" ]]; then
  note FAIL "macOS SDK not found. Install/update Xcode Command Line Tools."
  exit 2
fi

version="$("$clangxx" --version | head -n 1)"
note INFO "Compiler: $version"
if ! "$clangxx" --print-targets 2>/dev/null | grep -q nvptx64; then
  note FAIL "This Clang build has no NVPTX backend; use the LLVM 19.1.7 build from cuda-llama.sh."
  exit 2
fi
note OK "Clang NVPTX backend available."
note INFO "CUDA SDK: $cuda_root"
note INFO "CUDA driver API: $driver_lib"

tmp="$(mktemp -d "${TMPDIR:-/tmp}/polystrata-cuda-probe.XXXXXX")" || exit 2
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/probe.cu" <<'CU'
#include <cuda_runtime.h>
__global__ void polystrata_probe(unsigned int *out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = 0x50535452u;
}
int main() {
    unsigned int *device = nullptr, host = 0;
    if (cudaMalloc(&device, sizeof(host)) != cudaSuccess) return 10;
    polystrata_probe<<<1, 1>>>(device);
    if (cudaGetLastError() != cudaSuccess) return 11;
    if (cudaDeviceSynchronize() != cudaSuccess) return 12;
    if (cudaMemcpy(&host, device, sizeof(host), cudaMemcpyDeviceToHost) != cudaSuccess) return 13;
    cudaFree(device);
    return host == 0x50535452u ? 0 : 14;
}
CU

# Match the proven XNU-NVG/llama.cpp toolchain: LLVM NVPTX + PTX JIT at sm_90.
# Do not claim sm_120 native cubin generation; this path deliberately emits PTX.
common=( -x cuda --cuda-path="$cuda_root" --cuda-gpu-arch=sm_90
  -Wno-unknown-cuda-version -D_ALLOW_UNSUPPORTED_LIBCPP
  -Xclang -target-sdk-version=12.5 -std=c++17 -O2 -arch x86_64
  -isysroot "$sdk" -include "$compat" )
note INFO "Compiling host and sm_90 PTX device code..."
if "$clangxx" "${common[@]}" -c "$tmp/probe.cu" -o "$tmp/probe.o" >"$tmp/compile.log" 2>&1; then
  note OK "CUDA translation unit compiled (host + PTX device image)."
else
  note FAIL "Clang CUDA compilation failed:"
  sed -n '1,60p' "$tmp/compile.log"
  exit 1
fi

note INFO "Linking against the XNU-NVG CUDA Runtime trampoline..."
if "$clangxx" "$tmp/probe.o" -L"$cuda_root/lib" -lcudart \
    -Wl,-rpath,"$cuda_root/lib" -o "$tmp/probe" >"$tmp/link.log" 2>&1; then
  note OK "CUDA Runtime link passed."
else
  note FAIL "CUDA Runtime link failed:"
  sed -n '1,60p' "$tmp/link.log"
  exit 1
fi

if [[ "${XNU_NVG_RUN_GPU_TEST:-0}" == 1 ]]; then
  note INFO "Running allocation/copy/kernel/sync round-trip on the GPU..."
  if "$tmp/probe"; then
    note PASS "CUDA allocation, kernel launch, synchronization and D2H verification passed."
  else
    rc=$?
    note FAIL "GPU round-trip failed (exit $rc). Check XNU-NVG GPU lock, driver and runtime logs."
    exit "$rc"
  fi
else
  note OK "GPU execution not requested; set XNU_NVG_RUN_GPU_TEST=1 to run the real-device round-trip."
fi

note PASS "Intel macOS CUDA compiler/link prerequisites passed. Full PolyStrata support remains unvalidated."
