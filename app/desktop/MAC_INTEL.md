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

## Cambios hechos desde la nube (sin probar en un Mac)
- Instalar en cualquier Mac Intel con xnu-nvg: `tools/install_app.sh`.
- La app trata la NVIDIA como CUDA (antes Metal) y tiene `nvidia-smi` propio sobre NVML (`tools/nvidia_smi_mac.py`).

Probar en el Mac: (1) `tools/install_app.sh` de principio a fin; (2) `~/Library/Application Support/Strata-CUDA*/install/bin/nvidia-smi --query-gpu=name,memory.total,memory.used,power.draw --format=csv,noheader`;
(3) Hardware y monitor muestran la RTX una sola vez y con VRAM; (4) descargar, cargar, chat, agente con aprobar, benchmark, ajuste, imágenes, parar y borrar (con un modelo de prueba).

No puede funcionar: "Actualizar" el motor (no hay binarios publicados para Intel). En 8 GB, los modelos mayores que la VRAM usan RAM y disco y van más lentos.
