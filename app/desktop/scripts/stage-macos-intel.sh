#!/bin/bash
# Intel Mac + XNU-NVG CUDA: give a built Strata.app its Control, the DeepSeek Harness and the engine of Qwen4-35B-A3B
# (shape q4_lite), built here with tools/macos_cuda_build.sh. No model is downloaded. Paths: PYENV (venv for Control),
# HARNESS (staged DeepSeek Harness), INSTALL, APP; tools/install_app.sh sets them on another Mac.
# Run after `tauri build --bundles app`.
set -euo pipefail
R=$(cd "$(dirname "$0")/../../.." && pwd)
PYENV=${PYENV:-$R/../wt-polycuda/terminal/.venv}
HARNESS=${HARNESS:-$R/../wt-app/app/desktop/intel-install/components/harness}
APP=${APP:-$R/app/desktop/src-tauri/target/release/bundle/macos/Strata.app}
B=${ENGINE:-$R/engine/build-cuda/strata}; PY=$PYENV/bin/python
for f in "$APP" "$B" "$PY" "$HARNESS"; do [ -e "$f" ] || { echo "missing $f" >&2; exit 2; }; done
C=$APP/Contents/Resources/control
rm -rf "$C"; mkdir -p "$C/python/bin"
for d in strata.py setup.py strata_cli strata_control serve tools data; do cp -R "$R/terminal/$d" "$C/$d"; done
find "$C" -name __pycache__ -type d -prune -exec rm -rf {} +
printf '#!/bin/sh\nexec "%s" "$@"\n' "$PY" > "$C/python/bin/python3"; chmod +x "$C/python/bin/python3"
V=$(sed -n 's/.*"version": *"\([^"]*\)".*/\1/p' "$R/app/desktop/src-tauri/tauri.conf.json" | head -1)
printf '{"component":"control","version":"%s","target":"darwin-x64"}\n' "$V" > "$C/BUNDLE.json"
I=${INSTALL:-$R/app/desktop/intel-install}; K=$I/components; mkdir -p "$K"
[ -d "$K/harness" ] || cp -R "$HARNESS" "$K/harness"
G=$K/shapes/q4_lite/engine/local-cuda; rm -rf "$G"; mkdir -p "$G"; cp "$B" "$G/strata"
EV=$(sed -n 's/^project(strata VERSION \([0-9.]*\).*/\1/p' "$R/engine/CMakeLists.txt")
"$PY" - "$K" "$G" "$EV" <<'PY'
import hashlib, json, sys
k, g, v = sys.argv[1:]; data = open(g + "/strata", "rb").read()
json.dump({"schema_version": 2, "id": "strata-q4-lite", "name": "strata-q4-lite", "shape": "q4_lite", "version": v, "build_id": "intel-local",
           "platform": "macos-x86_64", "backend": "cuda", "archs": ["compute_90"], "entrypoint": "strata", "local": True,
           "files": [{"path": "strata", "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}]},
          open(g + "/engine-component.json", "w"), indent=1)
import os; os.makedirs(k + "/shapes/q4_lite/.updates", exist_ok=True)
json.dump({"engine": {"pinned": "local-cuda"}}, open(k + "/shapes/q4_lite/.updates/state.json", "w"))
PY
# Intel Mac has no nvidia-smi: VRAM, telemetry, fit and benchmark ask it. Ours answers from NVIDIA's NVML.
mkdir -p "$I/bin"; cp "$R/tools/nvidia_smi_mac.py" "$I/bin/"
# xnu-nvg/build in a plain checkout; else the one `xnvg-cuda setup` linked into the CUDA SDK.
X=${XNU_NVG:-$HOME/xnu-nvg}; NVML=$X/build/libnvidia-ml.dylib
[ -e "$NVML" ] || NVML=${XNU_NVG_VENDOR_ROOT:-$X/vendor-local}/cuda-sdk/lib/libnvidia-ml.dylib
[ -e "$NVML" ] || echo "warning: no libnvidia-ml.dylib under $X: nvidia-smi will not answer" >&2
printf '#!/bin/sh\n: "${NVG_NVML:=%s}"\nexport NVG_NVML\nexec "%s" "%s" "$@"\n' "$NVML" \
  "$PY" "$I/bin/nvidia_smi_mac.py" > "$I/bin/nvidia-smi"; chmod +x "$I/bin/nvidia-smi"
P=$APP/Contents/Info.plist
/usr/libexec/PlistBuddy -c "Delete :LSEnvironment" "$P" 2>/dev/null || true
/usr/libexec/PlistBuddy -c "Add :LSEnvironment dict" -c "Add :LSEnvironment:STRATA_INSTALL_DIR string $I" \
  -c "Add :LSEnvironment:PATH string $I/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin" \
  -c "Add :LSEnvironment:STRATA_COMPONENTS_DIR string $K" -c "Add :LSEnvironment:STRATA_ENGINE_BACKEND string cuda" "$P"
codesign --force --deep --sign - "$APP"
echo "ok: $APP"
