#!/bin/bash
# Intel macOS + XNU-NVG CUDA: configure and build engine/build-cuda (docs/MAC_INTEL_CUDA.md). No GPU use.
#   tools/macos_cuda_build.sh [TARGET...]     default target: strata-poly
# Needs xnu-nvg's `tools/cuda-llama.sh deps` and `build` (LLVM 19.1.7, CUDA 12.9 SDK, libcuda & co).
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
[ "$(uname -s)-$(uname -m)" = Darwin-x86_64 ] || { echo "Intel macOS only" >&2; exit 2; }
V=${XNU_NVG_VENDOR_ROOT:-$HOME/xnu-nvg/vendor-local}; S=${XNU_NVG_CUDA_ROOT:-$V/cuda-sdk}; W=$V/cuda-build
LLVM=${XNU_NVG_LLVM:-$W/LLVM-19.1.7-macOS-X64}; CM=${CMAKE:-$W/cmake-3.31.8-macos-universal/CMake.app/Contents/bin/cmake}
for f in "$LLVM/bin/clang++" "$CM" "$S/include/cuda_runtime.h" "$S/lib/libcudart.dylib" "$S/bin/ptxas"; do
  [ -e "$f" ] || { echo "missing $f (see docs/MAC_INTEL_CUDA.md)" >&2; exit 2; }
done
B=${STRATA_BUILD_DIR:-$R/engine/build-cuda}
export STRATA_CUDA_CLANG="$LLVM/bin/clang++"
sdk=$(xcrun --sdk macosx --show-sdk-path)
libs=$(cd "$(dirname "$(readlink "$S/lib/libcudart.dylib" || echo "$S/lib/libcudart.dylib")")" && pwd)
# sm_90 PTX, JIT-compiled by the driver: the newest target of this toolchain, not a native sm_120 build
cuflags="--cuda-path=$S --cuda-gpu-arch=sm_90 -Wno-unknown-cuda-version -D_ALLOW_UNSUPPORTED_LIBCPP -D__CUDA_ARCH_LIST__=900 -Xclang -target-sdk-version=12.5 -include $S/nvg-compat/nvg_cuda_clang_fix.h -include $R/tools/macos_cuda_compat.h -isysroot $sdk -nostdinc++ -isystem $S/nvg-compat -isystem $LLVM/lib/clang/19/include/cuda_wrappers -isystem $sdk/usr/include/c++/v1"
"$CM" -S "$R/engine" -B "$B" -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=x86_64 \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_POLY=ON -DSTRATA_BUILD_TESTS=${STRATA_BUILD_TESTS:-OFF} \
  -DCMAKE_CUDA_COMPILER="$R/tools/macos_cuda_clang.sh" -DCUDAToolkit_ROOT="$S" -DCMAKE_CUDA_FLAGS="$cuflags" \
  -DCMAKE_CUDA_ARCHITECTURES=90 -DSTRATA_POLY_MINIMAL_UPSTREAM=ON -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared -DCMAKE_EXE_LINKER_FLAGS="-L$S/lib -Wl,-no_fixup_chains" \
  -DCMAKE_BUILD_RPATH="$libs"
[ $# -gt 0 ] || set -- strata-poly
"$CM" --build "$B" --target "$@" -j "$(sysctl -n hw.ncpu)" -- -k
