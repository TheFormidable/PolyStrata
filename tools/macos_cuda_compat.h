#pragma once
/* Force-included on CUDA compiles by tools/macos_cuda_build.sh (Intel macOS, clang instead of nvcc).
 * clang rejects `__shared__ alignas(16) T x[]` (nvcc takes it): after the GNU attribute __shared__ expands to,
 * the standard attribute stands in a type's place. The GNU spelling is accepted there. Every alignas in the engine
 * takes a number, so this covers them; no kernel source changes. */
#ifdef __CUDA__
/* libc++ itself writes alignas(Type): the headers that do are read before the macro exists */
#include <algorithm>
#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <system_error>
#include <thread>
#include <vector>
/* __ldcs / __ldcg / __stcs are cache hints the SDK declares only for nvcc: plain loads and stores, as the engine's
 * HIP build does (src/poly/inkling2.cu). cuda_fp16.hpp's own half overloads still win over these. */
template <typename T> static __attribute__((device)) __inline__ __attribute__((always_inline)) T __ldcs(const T* p) { return *p; }
template <typename T> static __attribute__((device)) __inline__ __attribute__((always_inline)) T __ldcg(const T* p) { return *p; }
template <typename T, typename V> static __attribute__((device)) __inline__ __attribute__((always_inline)) void __stcs(T* p, V v) { *p = v; }
/* prefill_q8_gemm.cu's TMA kernel needs PTX 8.6 and clang 19 writes 8.5: take its non-TMA path */
#define STRATA_CUDA_NO_TMA 1
#define alignas(n) __attribute__((aligned(n)))
#endif
