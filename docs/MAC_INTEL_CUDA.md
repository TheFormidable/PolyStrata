# Intel macOS + XNU-NVG CUDA (experimental)

**Status: experimental compiler/link path; full PolyStrata inference is not yet validated.**

The repository's Apple Silicon backend uses Metal. Intel macOS is not supported by the normal Mac installer. This track targets the user's Intel Hackintosh with an RTX 5050 through [TheFormidable/xnu-nvg](https://github.com/TheFormidable/xnu-nvg), not through Apple's Metal stack and not through NVIDIA's Linux driver.

## What XNU-NVG already provides

XNU-NVG has a working CUDA path used by llama.cpp on Intel macOS:

- LLVM 19.1.7 with the NVPTX backend (Apple Clang is not sufficient).
- NVIDIA CUDA 12.9 headers and `libdevice`, assembled as `vendor-local/cuda-sdk`.
- XNU-NVG's `libcuda.dylib` Driver API trampoline and optional CUDA Runtime/cuBLAS trampolines.
- NVIDIA's PTX compiler and fat-binary tooling behind the SDK's `bin/ptxas` and `bin/fatbinary`.
- A tested Clang CUDA compilation route that emits PTX for `sm_90`, which is JIT-compiled by the driver. This is **not** native sm_120 cubin generation.

The canonical setup/build commands and pinned dependency handling live in XNU-NVG's `tools/cuda-llama.sh` and `tools/cuda-toolkit.sh`. Do not install the Linux CUDA Toolkit or assume that a stock NVIDIA macOS toolkit exists.

## Run the prerequisite probe

From the PolyStrata checkout, after the XNU-NVG CUDA dependencies and dylibs have been built:

```sh
xcode-select --install
cd ~/xnu-nvg
tools/cuda-llama.sh deps
tools/cuda-llama.sh build
cd /path/to/PolyStrata
bash tools/macos_cuda_probe.sh
```

The probe defaults to the paths used by XNU-NVG:

- `~/xnu-nvg/vendor-local/cuda-sdk`
- `~/xnu-nvg/vendor-local/cuda-build/LLVM-19.1.7-macOS-X64/bin/clang++`
- `~/xnu-nvg/build/libcuda.dylib`

Override them when the checkout or build directories differ:

```sh
XNU_NVG_ROOT=/path/to/xnu-nvg \
XNU_NVG_CUDA_ROOT=/path/to/cuda-sdk \
XNU_NVG_BUILD_ROOT=/path/to/xnu-nvg/build \
CLANGXX=/path/to/clang++ \
  bash tools/macos_cuda_probe.sh
```

The default run compiles and links a small CUDA translation unit without using the GPU. To additionally execute a real allocation, kernel launch, synchronization, device-to-host copy and result check, run this explicitly during an approved GPU test window:

```sh
XNU_NVG_RUN_GPU_TEST=1 bash tools/macos_cuda_probe.sh
```

The real-device check can contend with other GPU work; it is deliberately opt-in.

## What this probe proves (and does not prove)

A passing compile/link probe establishes that Clang can compile host and PTX device code using the XNU-NVG SDK and link against its CUDA Runtime trampoline. The opt-in GPU round-trip additionally checks a basic runtime operation sequence.

It does **not** establish that PolyStrata's CUDA engine builds or runs. In particular, PolyStrata's current CUDA CMake path expects NVCC/CUDAToolkit, cuBLAS/cuBLASLt targets, and many CUDA translation units. The existing llama.cpp Clang adaptation is not automatically compatible with those sources.

## Remaining engineering gates

1. **CMake/compiler integration:** add a separate opt-in Clang CUDA toolchain for macOS without changing NVCC builds on Windows/Linux. CMake's CUDA compiler identification, toolkit discovery and imported library targets must be validated against the XNU-NVG SDK.
2. **Source compatibility:** audit NVCC-only flags, inline PTX, extended lambdas, device intrinsics, architecture conditionals and the CUDA 13+/Blackwell-specific kernels. The current proven XNU-NVG path emits PTX for `sm_90`; it must not be represented as a native sm_120 build.
3. **Runtime coverage:** validate Driver API and Runtime behavior used by PolyStrata, including streams/events, async copies, pinned memory, graph capture/replay, device properties, atomics and error propagation.
4. **BLAS:** provide and validate the cuBLAS/cuBLASLt symbols and semantics required by the selected PolyStrata targets. Do not silently replace missing BLAS calls with stubs.
5. **Kernel correctness:** compare quant/dequant, attention, MoE and representative prefill/decode kernels against CPU references on the RTX 5050.
6. **Inference and memory:** validate GGUF loading, 8 GB VRAM budgeting, expert streaming, KV cache, sustained generation and correctness under memory pressure.

## Metal engine on Intel (no CUDA)

`engine/metal` builds on x86_64 (x86 CPU kernels; AVX-512 files are built but picked only where the CPU has it). `setup.sh`
downloads the x86_64 Python there, and `STRATA_INTEL_MAC=1 ./setup.sh` passes the Apple Silicon check. It is meant for an
RTX 5050 behind XNU-NVG's Metal (NVGMetal); no other Intel GPU was tried. Setup still sizes models by system RAM, as on
unified memory, so pick `--model` and `--context` for the card's 8 GB yourself.

## State on 2026-12-21 (paused)

Measured on a Ryzen 5 5500 + RTX 5050 Hackintosh, macOS 15.8.3 (24H241), XNU-NVG's Metal.

- **Builds:** all of `engine/metal` on x86_64 (`strata`, `strata-poly`, `strata-q36`, tests).
- **CPU tests** (`ctest -LE gpu`, with `-DSTRATA_BUILD_TESTS=ON`): 35 of 39 pass. Some of these still open the Metal device.
  - `poly_cpu_x4_test` (twice): batched IQ2_XS / IQ3_S expert rows differ in bits from one row at a time.
    `poly_cpu_iq8_test` passes, with a relative difference near 1e-7.
  - `poly_hw_topo_test`: expects an Apple GPU in IOKit.
  - `prompt_workspace_growth`: run by hand with `SDKROOT` set, `prompt.metal` does not compile
    (`MetalPerformancePrimitives.h` is missing).
- **GPU:** `runtime_hello` passes.
- **No inference has run.** `strata-poly` on `tiny-lfm.gguf` printed no tokens in 900 s. A CPU sample showed it inside
  NVGMetal's `nvg_s3_compile_info` (the shader compile); which shader was not identified. `expert_parity` also timed out
  (300 s); the other parity tests were not run.
- **Missing:** find that shader and fix its compile in XNU-NVG; then tiny-model inference and parity. CUDA is untouched
  (see the gates above).

Resume (cmake 3.31 is the one XNU-NVG's CUDA build downloaded; metal-cpp_26 goes in `engine/third_party/metal-cpp`):

```sh
CM=$HOME/xnu-nvg/vendor-local/cuda-build/cmake-3.31.8-macos-universal/CMake.app/Contents/bin
$CM/cmake -S engine/metal -B engine/build-metal -DCMAKE_BUILD_TYPE=Release -DSTRATA_METAL_POLY=ON \
  -DSTRATA_BUILD_TESTS=ON -DMETAL_CPP_DIR=$PWD/engine/third_party/metal-cpp && make -C engine/build-metal -j10
cd engine/build-metal && ./strata-poly --model tiny-lfm.gguf --tokens 1,2,3,4,5 --max-new 8 --max-context 128 \
  --prompt-batch 32 --threads 2 --no-draft
```

## Checked without the Mac (2026-12-22, Linux x86_64, AVX2)

- The two `poly_cpu_x4_test` failures are **not Mac-specific**: they reproduce on Linux with g++ and clang++. The
  8-row IQ kernel (on by default for `iq2_xs` and `iq3_s`) rounds differently from the one-row kernel: 712 and 774 of
  2048 floats differ in bits. With `STRATA_POLY_CPU_IQ8=0` all types match. `poly_cpu_iq8_test` measured the difference
  near 1e-7. The default is left unchanged.
- Changed, not yet run on the Mac: `poly_hw_topo_test` no longer expects an Apple GPU on x86_64;
  `prompt_workspace_growth` is skipped on x86_64 before macOS 26.
- Reading the code, unconfirmed: the `strata` engine compiles `prompt.metal` unless `STRATA_METAL_PROMPT_GEMM=0`, so on
  macOS 15 it likely needs that setting.

Next on the Mac, to name the stuck shader: run the `tiny-lfm.gguf` command above with
`STRATA_METAL_TRACE_COMPILE=1`. The last `begin` line without a `done` is the one.

## Scope and safety

- This is opt-in and does not change Windows, Linux or Apple Silicon defaults.
- No CUDA API stubs are used to claim support.
- No full-engine build or inference success is claimed until it has been run on the target Mac.
- Keep proprietary NVIDIA headers/libraries in the XNU-NVG local toolchain; do not vendor them into PolyStrata.
