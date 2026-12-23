# Strata (original 0.2.39) en Mac Intel + XNU-NVG (CUDA)

Un solo comando: `tools/macos_intel_app.sh` (variables en su cabecera). App:
`app/desktop/src-tauri/target/release/bundle/macos/Strata.app` (no es portable).

## Cambios sobre Niko1221/Strata 4258c7b
- `engine/src/core/pinned.cu`: macOS no tiene `linux/mman.h` ni huge pages; se usa mmap normal.
- `tools/macos_cuda_*`: CUDA 12.9 + LLVM 19.1.7, PTX sm_90 que compila el driver 620.85.02; `-DSTRATA_GEOMETRY=q4_lite`.
- `terminal/setup.py`: un Mac Intel usa las rutas NVIDIA (`METAL_MAC`), GPU por `system_profiler`, AVX2 por `sysctl`.
- `terminal/tools/strata_mcp.py`, `strata_control/targets.py`: lo mismo para Control y `cuda` en `macos-x86_64`.
- Motor instalado como componente local `strata-q4-lite` (no hay binario publicado para Intel).

## Fallos resueltos
- "Metal engine needs Apple Silicon" al descargar: rutas `darwin` del instalador (`METAL_MAC`).
- Motor local ignorado: hay que fijarlo en `shapes/q4_lite/.updates/state.json` (lo hace el script).

## Estado (22-12-2026)
- Catálogo con Qwen4-35B-A3B y plan de instalación: probado. El instalador llega hasta la descarga (red cortada a propósito).
- Sin probar: descarga real, preparación, carga y chat de Qwen4 (GPU); clics en la ventana; agente en esta app.
- Compact/Balanced/Ultra: necesitan `zstandard==0.25.0` en PYENV (está en `terminal/requirements.txt`; `pip install zstandard==0.25.0`). Instalado; las tres llegan hasta la descarga.
- Qwen3.5-9B sigue en la app anterior (rama `experimental/macos-intel-app`): este Strata no trae strata-poly.

## Probado en el Mac (23-12-2026, RTX 5050)
- GPU una vez con 8 GB; catálogo con Qwen4, ajustes, parar, borrar (archivo de prueba): andan.
- Qwen4-35B AD-Uncensored IQ2_XXS: carga 52 s, chat, agente con aprobación, benchmark 10 tok/s (7 tras tune "work"), contexto 131072.
- Arreglado: `nvidia-smi` sin NVML y motor marcado como no compatible (sm_120).
- Corregido: el aviso falso "No engine for this PC" (motor solo de forma q4_lite).
- Corregido: los 10 tok/s venían de la CPU ocupada; la espera activa del pool de expertos competía con otros procesos (5 tok/s con tres procesos; 36 con `STRATA_POOL_SPIN_US=50`, ahora por defecto en macOS). Sin carga: 43-63 tok/s.
- No hay: generar imágenes, actualizar motor. Sin probar: clics en la ventana, descarga, autotune.
- `tools/install_app.sh` no se probó (descarga).
