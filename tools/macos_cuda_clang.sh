#!/bin/bash
# CMAKE_CUDA_COMPILER for Intel macOS (tools/macos_cuda_build.sh): LLVM clang, with the two nvcc flags
# engine/cmake passes translated (as xnu-nvg's llama.cpp build does). Everything else goes through untouched.
args=()
for a in "$@"; do
  case $a in
    --extended-lambda) ;;   # always on in clang
    -use_fast_math|--use_fast_math) args+=(-Xarch_device -ffast-math -Xarch_device -fno-finite-math-only) ;;   # keep inf / NaN
    *) args+=("$a") ;;
  esac
done
exec "${STRATA_CUDA_CLANG:-$HOME/xnu-nvg/vendor-local/cuda-build/LLVM-19.1.7-macOS-X64/bin/clang++}" "${args[@]}"
