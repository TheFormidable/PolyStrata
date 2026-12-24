#!/bin/bash
# CMAKE_CUDA_COMPILER for Intel macOS (tools/macos_cuda_build.sh): LLVM clang, with the two nvcc flags
# engine/cmake passes translated (as xnu-nvg's llama.cpp build does). Everything else goes through untouched.
args=()
for a in "$@"; do
  case $a in
    --extended-lambda) ;;   # always on in clang
    -use_fast_math|--use_fast_math)
      if [ "${STRATA_CUDA_FAST_MATH:-}" = nvcc ]; then   # as NVIDIA's compiler (xnu-nvg nvg-cuda-clang++): no reordered sums
        args+=(-Xarch_device -fcuda-flush-denormals-to-zero -Xarch_device -fcuda-approx-transcendentals
               -mllvm -nvptx-prec-divf32=0 -mllvm -nvptx-prec-sqrtf32=0)
        for f in expf exp10f log10f powf tanf; do args+=(-Xarch_device "-D__nv_$f=__nv_fast_$f"); done
        continue
      fi
      args+=(-Xarch_device -ffast-math -Xarch_device -fno-finite-math-only) ;;   # keep inf / NaN
    *) args+=("$a") ;;
  esac
done
exec "${STRATA_CUDA_CLANG:-$HOME/xnu-nvg/vendor-local/cuda-build/LLVM-19.1.7-macOS-X64/bin/clang++}" "${args[@]}"
