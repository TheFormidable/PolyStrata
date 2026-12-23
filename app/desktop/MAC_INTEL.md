# Strata.app en Mac Intel + XNU-NVG (CUDA)

Compilar: `tauri build --bundles app`, después `scripts/stage-macos-intel.sh [modelo.gguf]`
(usa `../wt-polycuda`: strata-poly y terminal/.venv; no es portable).

| Función | Estado (22-12-2026) |
|---|---|
| Lista el Qwen3.5-9B local y reconoce el motor strata-poly | Anda |
| Cargar el modelo y chatear | Anda (probado por la API del host de la app, no con clics) |
| Chat por conexión API (servidor PolyStrata local) | Anda |
| Detectar RTX 5050, AVX2 y catálogo CUDA | Anda |
| Lista de skills, proveedores API, registro | Responden |
| Abrir la .app | Probado antes de añadir Control; no repetido después |
| Descargar modelo, descargar de memoria, importar GGUF, benchmark, ajuste, imágenes, actualizar | Sin probar |
| Catálogo | Los modelos que ofrece son de 9-180 GB; con 8 GB de VRAM irían muy lentos |
| Agente (DeepSeek Harness) con Qwen | Anda (contexto 16384): ejecutó `pwd`; antes de escribir un archivo pide aprobación. Aprobar desde la ventana: sin probar |

## Agente
Harness: github.com/deepseek-ai/deepseek-harness, commit 571902028a75 (con otro fallan los parches de `stage-harness.mjs`).
En su copia, con Node 24: `corepack pnpm install --frozen-lockfile && corepack pnpm run build:artifacts`. Después:
`STRATA_HARNESS_COMMIT=571902028a75c64c1d767f4ae5fd099485f0ddf0 node app/desktop/scripts/stage-harness.mjs --src <copia> --out app/desktop/intel-install/components/harness`

## Cambios hechos desde la nube (sin probar en un Mac)
- Instalar en cualquier Mac Intel con xnu-nvg: `tools/install_app.sh`.
- La app trata la NVIDIA como CUDA (antes Metal) y tiene `nvidia-smi` propio sobre NVML (`tools/nvidia_smi_mac.py`).

Probar en el Mac: (1) `tools/install_app.sh` de principio a fin; (2) `~/Library/Application Support/Strata-CUDA*/install/bin/nvidia-smi --query-gpu=name,memory.total,memory.used,power.draw --format=csv,noheader`;
(3) Hardware y monitor muestran la RTX una sola vez y con VRAM; (4) descargar, cargar, chat, agente con aprobar, benchmark, ajuste, imágenes, parar y borrar (con un modelo de prueba).

No puede funcionar: "Actualizar" el motor (no hay binarios publicados para Intel). En 8 GB, los modelos mayores que la VRAM usan RAM y disco y van más lentos.
