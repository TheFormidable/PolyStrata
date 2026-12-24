# Intel macOS + XNU-NVG CUDA (experimental)

**Status: experimental. `strata-poly` builds with CUDA and runs one real model, Qwen3.5-9B Q4_K_M (below).**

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

## Building `strata-poly` with CUDA (2026-12-22)

One command, after XNU-NVG's `tools/cuda-llama.sh deps` and `build`:

```sh
tools/macos_cuda_build.sh          # engine/build-cuda/strata-poly
```

It configures `engine/` with LLVM 19.1.7 (through `tools/macos_cuda_clang.sh`), the CUDA 12.9 SDK, `sm_90` PTX
(JIT-compiled by the driver; not a native sm_120 build) and `-DSTRATA_POLY_MINIMAL_UPSTREAM=ON`. Windows, Linux and
Apple Silicon are untouched. Source differences for this build:

- `tools/macos_cuda_compat.h` (force-included): `alignas(N)` in its GNU spelling after `__shared__`, and `__ldcs`,
  `__ldcg`, `__stcs` (cache hints the SDK declares only for nvcc) as plain loads and stores.
- `engine/src/poly/prefill_q8_gemm.cu`: `STRATA_CUDA_NO_TMA` leaves out the TMA kernel (it needs PTX 8.6, clang 19
  writes 8.5); the prompt takes the non-TMA path.

`strata` (the Qwen3.8 engine) does not build yet: `engine/src/core/pinned.cu` includes `linux/mman.h`, and nothing
past that file was tried.

Run on the RTX 5050 (driver 620.85.02), tiny synthetic GGUFs from the Metal build's fixtures, 8 tokens each, no Xid:
`tiny-lfm` (same tokens with `--prompt-batch` 32 and 1: `145,116,151,3,239,146,199,234`), `qwen35moe`, `gemma4`,
`deepseek4`, `qwen4exp` and `inkling2` generate. `tiny-q36` / `-q4` are refused while loading (the GGUF lacks
`qwen35moe.attention.layer_norm_rms_epsilon`). The tokens were **not compared with a CPU reference**, the CTest suite
was not built for CUDA, and no real model was run.

## First real model (2026-12-22)

Qwen3.5-9B Q4_K_M (Unsloth, 5.7 GB, `general.architecture` `qwen35`, dense: no experts) on the RTX 5050, temperature 0,
`--max-context 512`, `--no-draft`, no Xid:

- The first 16 tokens of one prompt match llama.cpp on the CPU.
- 48 tokens of another prompt match llama.cpp on the GPU (UVM). The CPU run leaves them part way (`.` against `;`).
- Decode 50 t/s (48 tokens, `--lookup 0`); llama.cpp on the GPU did 54 t/s on the same prompt. The engine does not
  print how many layers it put on the card.

```sh
tools/macos_cuda_ask.sh "your question"            # one question, no chat memory; MAX_NEW=256
```

### PolyStrata vs llama.cpp, decode (2026-12-22)

Same prompt ids, greedy, context 2048, 128 new tokens, no draft or lookup, five alternated pairs, all layers on the card:
`strata-poly` 50.29 ± 0.03 t/s, llama.cpp (`-ngl 99 -b 32 -ub 32`) 54.52 ± 0.06 t/s: +8.4 % (95 % CI 8.2–8.6 %,
rooflab `stats ab`). 700-token runs under NVML: both at 100 % / 98 % GPU and the 130 W limit; memory controller
88 % (PolyStrata) against 94 % (llama.cpp). `--no-graphs` changes under 1 %. So the gap is inside PolyStrata's
decode kernels (memory bandwidth reached), not the machine or launch overhead. Not yet profiled per kernel.

## Web panel

`tools/macos_cuda_gui.sh` serves `terminal/serve` (monitor only, no chat; OpenAI API on the same port) on
`http://127.0.0.1:8095` with the CUDA `strata-poly` and Qwen3.5-9B, holding the GPU lock while it runs. Checked with
the mock engine and the engine command line only; **not yet run with the real engine**.

## Desktop app (Strata.app, x86_64)

The desktop app removed from this fork on 2026-11-22 builds for Intel on branch `experimental/macos-intel-app`
(`app/desktop`, Node 24.12, stable Rust; `tauri build --bundles app`). It was built without the agent harness,
Control and engine bundles, so it cannot download or load models itself. Start `tools/macos_cuda_gui.sh` (port 8095),
open the app, add a custom OpenAI-chat connection `http://127.0.0.1:8095/v1` with model `qwen3.5-9b` and chat with
that model. Checked: the app opens, and its host chats through such a connection with the **mock** engine; not tried
with `strata-poly` on the card.

## CUDA tests (state on 2026-12-22)

466 tests. Without a card (`CUDA_VISIBLE_DEVICES=-1`) 70 % pass; the 138 failures and the skips are the 248 to run on
the card. Current code: 60 of 248 run (50 pass, 8 skip, 2 fail), no Xid. The previous build reached 76, with these
5 failures, causes not yet known: `gemm_w16_parity`, `prefill_fused_iq_test_q2n` (both also fail on the current
build), `native_dense_parity`, `native_dense_types_parity`, `poly_bell_test`. `poly_dmtp_test` and `poly_fattn_test`
do not link (`q4_seg_attend_generic`), and `split_convert_parallel_test` is Linux-only source.

Two of the failures, read in the code on 2026-12-24 (**not confirmed on the card**):
- `gemm_w16_parity`: out of memory. The output head (outside the verdict) sized Y0 and Y1 at 4.07 GB each; the head now
  stops at 512 tokens with its own stride. The 112 checked combinations are unchanged.
- `prefill_fused_iq_test_q2n`: its kernels were built with clang's `-ffast-math` (reorders sums), which is not nvcc's
  `-use_fast_math`. The other candidate is input data: libc++ draws different random numbers than the test's ceilings
  were set with. The failure message tells them apart ("int8-rounded model is further from FP32" = data, computed on the
  CPU; "fused path ..." = the kernel).

`tools/macos_cuda_diag.sh` settles both (builds, takes the GPU lock, logs to `engine/build-cuda/diag`).

```sh
STRATA_BUILD_TESTS=ON tools/macos_cuda_build.sh all
cd engine/build-cuda   # ctest: ~/xnu-nvg/vendor-local/cuda-build/cmake-*/CMake.app/Contents/bin/ctest
# take ~/xnu-nvg-work/.gpu-lock first
ctest -R '^(gemm_w16_parity|prefill_fused_iq_test_q2n|native_dense_parity|native_dense_types_parity|poly_bell_test)$' -V
```

## Metal engine on Intel (no CUDA)

`engine/metal` builds on x86_64 (x86 CPU kernels; AVX-512 files are built but picked only where the CPU has it). `setup.sh`
downloads the x86_64 Python there, and `STRATA_INTEL_MAC=1 ./setup.sh` passes the Apple Silicon check. It is meant for an
RTX 5050 behind XNU-NVG's Metal (NVGMetal); no other Intel GPU was tried. Setup still sizes models by system RAM, as on
unified memory, so pick `--model` and `--context` for the card's 8 GB yourself.

## State on 2026-12-22 (measured on the Mac)

Ryzen 5 5500 + RTX 5050 Hackintosh, macOS 15.8.3 (24H241), NVGMetal (installed bundle 0.3-3).

- **Builds:** all of `engine/metal` on x86_64. `poly_hw_topo_test` passes now; `prompt_workspace_growth` is skipped.
- **GPU tests run** (`STRATA_METAL_PROMPT_GEMM=0 STRATA_METAL_MM_BACKEND=scalar`): 5 of 9 pass (`runtime_hello`,
  `gr_parity`, `poly_basic_parity`, two tiny fixtures). The other parity tests were not run.
  - `gemv_parity` **fails with wrong numbers** (rel L2 about 0.45; a window differs from one token at a time).
  - `q36_metal_parity`, `q36_metal_protocol`, `poly_tiny_qwen35moe_protocol`: time out.
- **No inference has produced a token.** `strata` (Qwen3.8) was not run.
- **`strata-poly` hang, cause:** the first matrix pipeline, `poly_mm_m3_q4_K_64_64_32_4` (`mm_m3.metal`), never
  returns from NVGMetal's compiler (`nvg_s3_compile_info`). `STRATA_METAL_MM_BACKEND=scalar` avoids it.
- **Then, still without tokens:** these pipelines are refused by NVGMetal, one by one and slowly:
  - `poly_mul_q4_0`, `q4_1`, `q5_*`, `q8_0` (`quantized.metal`): `nvg_s3_compute_pipeline -3`, NVuc section kind
    `0x1204` not handled (`xnu-nvg/native/inproc/nvg_s3_pipeline.c`).
  - `poly_flash_256_mma_0`: `nvg_s3_compile 4 (-3)`.
- `poly_flash` and `poly_mm` libraries do not compile (Metal 4; expected on macOS 15).

These are NVGMetal compiler faults, to be fixed in xnu-nvg. To reproduce one kernel alone:

```sh
STRATA_METAL_MSL_DUMP=/tmp/msl ./strata-poly ...          # writes the MSL of each library
clang++ -fobjc-arc engine/metal/probe/pso_compile.mm -framework Metal -framework Foundation -o pso_compile
./pso_compile /tmp/msl/poly_quantized.metal poly_mul_q4_0          # refused in seconds (0x1204)
./pso_compile /tmp/msl/poly_flash_mma.metal poly_flash_256_mma_0   # nvg_s3_compile 4
./pso_compile /tmp/msl/poly_mm_m3.metal poly_mm_m3_q4_K_64_64_32_4 # hangs
```

`STRATA_METAL_TRACE_COMPILE=1` names each library and pipeline, in both runtimes.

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

## Intel Mac defaults added from the cloud (not yet run on the Mac)

On x86_64 the engine now avoids by itself what NVGMetal cannot compile yet; Apple Silicon is unchanged.

- `strata-poly`: the matrix backend `auto` stops at scalar instead of probing `mm_m3` (which never returns).
  `STRATA_METAL_MM_BACKEND=m3` tries it again after an NVGMetal fix; remove the x86 branch in `quantized.cpp` then.
- `strata`: without Metal 4, `STRATA_METAL_PROMPT=window` and `STRATA_METAL_PROMPT_GEMM=0` are set unless you set them.

Checked on the Mac at `9dbef2282` (2026-12-22, no GPU work):

- `engine/metal` builds. `ctest -LE gpu`: 36 pass, 2 skipped, 2 fail (`poly_cpu_x4_test*`, the IQ8 rounding
  described above; both pass with `STRATA_POLY_CPU_IQ8=0`).
- `test_setup_mac.py` (67) and `test_metal_poly_setup.py` (41, run with `PYTHONPATH=terminal`) pass. Other
  `test_setup_*.py` files fail on this Mac (system Python 3.9, no `jinja2`/`numpy`) exactly as they do at the fork
  point `e61f1179f`, so the Intel changes add no failure.

Left for a GPU test window: `ctest -L gpu`, tiny-model inference without any variable, `gemv_parity`.

## Scope and safety

- This is opt-in and does not change Windows, Linux or Apple Silicon defaults.
- No CUDA API stubs are used to claim support.
- No full-engine build or inference success is claimed until it has been run on the target Mac.
- Keep proprietary NVIDIA headers/libraries in the XNU-NVG local toolchain; do not vendor them into PolyStrata.

## Strata original (app 0.2.39, Qwen4-35B-A3B)

Rama `experimental/macos-intel-strata`: un comando, `tools/macos_intel_app.sh`; cambios y fallos resueltos en
`app/desktop/MAC_INTEL.md` de esa rama. El motor es `engine/` con `-DSTRATA_GEOMETRY=q4_lite` y esta misma
receta CUDA; solo hizo falta quitar `linux/mman.h` de `pinned.cu`.

## Strata frente a PolyStrata (Qwen4-35B-A3B, no cabe en 8 GB)

Mismo archivo en los dos: `AD-Uncensored-IQ2_XXS` (AtomicChat), parte 1 de 11,6 GB más la tabla PLE IQ4_NL
de 11,5 GB (la misma parte 2 que `UD-Q4_K_XL`, mismo sha256, no se baja dos veces). PolyStrata no lo lista: lo
carga con `--model` y `--ple-gguf`. Sus tipos (IQ2_XXS/XS/S, Q4-Q6) están en sus fuentes; carga sin probar.
Otra versión: `QWEN4_BUILD=UD-Q4_K_XL`.

    python3 tools/bench_strata_vs_poly.py          # --mock prueba el script sin GPU

Contexto 8192, sin drafter, temperatura 0, mismos prompts. Probado solo con `--mock` (la corrida real espera al modelo).

Primera carga de Qwen4 en Strata (RTX 5050, AD-Uncensored IQ2_XXS): unos 6 minutos ("still starting" hasta
322 s), la mayor parte compilando los kernels CUDA (PTX) una sola vez; quedan en `~/.nv/ComputeCache`.
No es un bloqueo: el arranque se rinde a los 900 s (`engine_ready_s`).

### Resultados (22-12-2026, RTX 5050 8 GB, Ryzen 5 5500, 32 GB; una sola corrida)

AD-Uncensored IQ2_XXS, contexto 8192, KV 8 bits (`int8` / `q8_0`), reserva de VRAM 512 MiB, sin drafter.

| motor | carga s | lectura tok/s (3723) | 1er token s | generación tok/s (largo / corto) | RAM pico GiB |
|---|---|---|---|---|---|
| PolyStrata `strata-poly` | 13,1 | 883 | 4,22 | 62,7 / 60,2 | 13,0 |
| Strata `strata` q4_lite | 34,1 | 2159 | 1,72 | 36,4 / 42,8 | 12,1 |

Cargas con los kernels ya compilados. VRAM sin medir (NVML no respondió). Sin Xid. Strata exige `--spec 2` con
este pack (sin drafter); `strata-poly` no admite `--kv int8` en qwen4.

## Falta probar en el Mac (22-12-2026)

Hecho: PolyStrata lista Qwen4 (mismos archivos, enlaces duros); borrar modelo (con uno de prueba); comparación de motores.

- En las dos apps, con GPU: cargar Qwen4, chat, agente con aprobación, benchmark, ajuste, parar.
- PolyStrata: volver a cargar Qwen3.5 (regresión).
- Imágenes, ajustes, descargas desde la app; VRAM (NVML no respondió).
- Clics en la ventana real. Los cuadrados negros los lleva el hilo de Metal.
