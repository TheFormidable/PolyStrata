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
| Agente | No anda: falta el componente harness (DeepSeek Harness, hay que descargarlo) |
