# Intel macOS + XNU-NVG CUDA (experimental)

**Status: prerequisite probe only; no supported PolyStrata Intel-macOS CUDA build exists yet.**

PolyStrata's current Mac backend is Apple-Silicon-only and uses Metal. Intel Macs are explicitly unsupported by the existing installer. The NVIDIA CUDA engine is a separate PC backend and currently configures through CMake's CUDA language plus `CUDAToolkit`; its build path assumes the NVIDIA CUDA toolkit/NVCC and platform libraries. Do not treat the existing `./setup.sh` Mac path as an Intel/NVIDIA path.

This experimental track is intentionally opt-in and does not change Windows, Linux, or Apple Silicon defaults. It aims to reuse the existing CUDA kernels on Intel macOS with the XNU-NVG-provided NVIDIA driver/runtime interface and Clang CUDA compilation. It is not a Metal port and does not silently fall back to CPU.

## What is implemented here

`tools/macos_cuda_probe.sh` checks the prerequisites that must exist before adapting the engine:

- Intel macOS (`x86_64`) and an installed macOS SDK;
- Clang 19 or newer;
- a CUDA-compatible include tree supplied by the XNU-NVG integration;
- `libdevice` bitcode (reported as a warning if absent);
- the XNU-NVG CUDA Driver API library (`libcuda.dylib`);
- separate Clang host and sm_120 device compilation of a tiny CUDA kernel.

Run:

```sh
chmod +x tools/macos_cuda_probe.sh
XNU_NVG_CUDA_ROOT=/path/to/xnu-nvg/cuda-root \
XNU_NVG_CUDA_DRIVER=/path/to/libcuda.dylib \
CLANGXX=/path/to/clang++ \
  ./tools/macos_cuda_probe.sh
```

`XNU_NVG_CUDA_ROOT` must contain `include/cuda_runtime.h` and the CUDA headers/bitcode that Clang expects. The exact layout must be supplied by the XNU-NVG runtime packaging; this repository does not invent or vendor proprietary NVIDIA headers or libraries.

A successful probe only proves the minimal host/device compile prerequisites. It does **not** prove that the complete PolyStrata CUDA engine can compile, link, load PTX/cubin, allocate VRAM, launch kernels, synchronize, or run inference on XNU. Those are separate gates.

## Required implementation gates

1. **Driver ABI:** establish the exact exported Driver API symbols and calling conventions from XNU-NVG. Confirm context creation, module loading, memory allocation/copy, streams/events and error reporting.
2. **Runtime layer:** provide a compatible CUDA Runtime surface (or link the existing CUDA runtime if legally and technically available). Do not fake CUDA Runtime APIs with stubs.
3. **Compiler:** validate Clang's generated device code and module format against the XNU-NVG loader. The existing CUDA source tree uses NVCC-specific intrinsics, inline assembly, templates and architecture gates; a tiny-kernel pass is not sufficient.
4. **CMake:** add a distinct opt-in compiler/toolchain path without changing the current NVCC CUDA path. Build each target in dependency order and keep unsupported targets disabled explicitly.
5. **Correctness:** test allocation, H2D/D2H, kernel launch, synchronization, error propagation, then quant/dequant and representative inference kernels against CPU references.
6. **Inference:** validate GGUF loading, VRAM budgeting for an 8 GB RTX 5050, expert streaming, KV cache and sustained generation. Do not advertise CUDA support until these pass on the target Mac.

## Why this is not a one-line CMake switch

The existing CUDA CMake path calls `enable_language(CUDA)`, discovers `CUDAToolkit`, links `CUDA::cudart` and `CUDA::cublas`, and compiles CUDA-specific targets. Replacing NVCC with Clang alone does not supply the runtime, cuBLAS, driver ABI, device libraries or all NVCC language extensions. The XNU-NVG work must expose and validate those interfaces first.

## Safety and scope

- No edits are made to the upstream Strata core or the existing CUDA/HIP/SYCL/Metal engines.
- No changes are made to default setup behavior.
- No claim of a successful build or GPU execution is made by this probe.
- If any prerequisite is missing, the probe exits non-zero and reports the missing layer.
