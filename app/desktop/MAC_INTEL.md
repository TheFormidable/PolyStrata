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

## Probado en el Mac (23-12-2026, RTX 5050)
- GPU una vez con 8 GB; catálogo, ajustes, parar, borrar (archivo de prueba): andan.
- Qwen3.5-9B: carga 41 s, chat ~75 tok/s, agente con aprobación, benchmark 51 tok/s, tune.
- Qwen4-35B AD-Uncensored IQ2_XXS (ya descargado, aparece como instalado, no en el catálogo de descarga): carga 46 s, chat y benchmark ~56 tok/s, agente.
- Arreglado: `nvidia-smi` sin NVML, motor marcado como no compatible (sm_120) y `--pool-workers` que strata-poly rechaza (rompía el tune).
- No hay: generar imágenes, actualizar motor. Sin probar: clics en la ventana, descarga, autotune.
- `tools/install_app.sh` no se probó (descarga motor, pip, npm).
- `STRATA_POOL_SPIN_US=50` es el valor por defecto en macOS (con la CPU ocupada: 48 -> 54 tok/s en Qwen4; una corrida por caso).
