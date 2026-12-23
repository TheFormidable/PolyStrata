#!/bin/bash
# Intel Mac + XNU-NVG CUDA: give a built Strata.app its model manager (Control) and one model on our local strata-poly.
# Paths: POLY (checkout of experimental/macos-intel-cuda), PYENV (venv for Control), INSTALL (run configs, engine,
# harness; STRATA_INSTALL_DIR in the app's Info.plist), APP. tools/install_app.sh sets them all for another Mac.
# Without a model file the app is staged with no Qwen3.5 entry. Run after `tauri build --bundles app`.
set -euo pipefail
R=$(cd "$(dirname "$0")/../../.." && pwd)
POLY=${POLY:-$R/../wt-polycuda}
M=${1:-$HOME/Downloads/Qwen3.5-9B-Q4_K_M.gguf}
APP=${APP:-$R/app/desktop/src-tauri/target/release/bundle/macos/Strata.app}
B=${ENGINE:-$POLY/engine/build-cuda/strata-poly}; PY=${PYENV:-$POLY/terminal/.venv}/bin/python
for f in "$APP" "$B" "$PY"; do [ -e "$f" ] || { echo "missing $f" >&2; exit 2; }; done
C=$APP/Contents/Resources/control
rm -rf "$C"; mkdir -p "$C/python/bin"
for d in strata.py setup.py strata_cli strata_control serve tools data; do cp -R "$POLY/terminal/$d" "$C/$d"; done
find "$C" -name __pycache__ -type d -prune -exec rm -rf {} +
printf '#!/bin/sh\nexec "%s" "$@"\n' "$PY" > "$C/python/bin/python3"; chmod +x "$C/python/bin/python3"
printf '{"component":"control","version":"0.2.20","target":"darwin-x64"}\n' > "$C/BUNDLE.json"
I=${INSTALL:-$R/app/desktop/intel-install}; mkdir -p "$I"
if [ -f "$M" ]; then
"$PY" "$POLY/terminal/tools/strata_tokenizer.py" --gguf "$M" --out "$I/qwen3.5-9b" >/dev/null
"$PY" - "$I" "$B" "$M" <<'PY'
import json, sys
i, exe, model = sys.argv[1:]
json.dump({"exe": exe, "cwd": i, "tokenizer": i + "/qwen3.5-9b/tokenizer", "arch": "qwen35", "model_name": "qwen3.5-9b", "backend": "cuda",
           "args": ["--model", model, "--max-context", "16384", "--prompt-batch", "32", "--threads", "6", "--no-draft"]},
          open(i + "/strata-qwen35.json", "w"), indent=1)
PY
fi
# Qwen4-35B-A3B downloaded by the other Strata app: a second run config on the same files (nothing is copied).
Q=${QWEN4_DIR:-$HOME/Documents/Strata/Models/qwen4-35b-a3b}
S1=$Q/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00001-of-00002.gguf; S2=$Q/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
if [ -f "$S1" ] && [ -f "$S2" ]; then
# Hard links, shard 2 under shard 1's name: no extra disk, and deleting the model here leaves Strata's copy.
H=$I/qwen4-35b-a3b; mkdir -p "$H"; N=$H/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS
ln -f "$S1" "$N-00001-of-00002.gguf"; ln -f "$S2" "$N-00002-of-00002.gguf"; S1=$N-00001-of-00002.gguf; S2=$N-00002-of-00002.gguf
"$PY" "$POLY/terminal/tools/strata_tokenizer.py" --gguf "$S1" --out "$H" >/dev/null
"$PY" - "$I" "$B" "$S1" "$S2" "$POLY/terminal/data/expert-profile-qwen4.txt" <<'PY'
import json, sys
i, exe, s1, s2, profile = sys.argv[1:]
json.dump({"exe": exe, "cwd": i, "tokenizer": i + "/qwen4-35b-a3b/tokenizer", "arch": "qwen4exp", "model_name": "qwen4-35b-a3b-ad-uncensored-iq2_xxs", "backend": "cuda",
           "args": ["--model", s1, "--expert-profile", profile, "--max-context", "16384", "--kv", "q8_0",
                    "--vram-reserve-mib", "512", "--no-draft"]}, open(i + "/strata-qwen4-35b-a3b-ad-uncensored-iq2_xxs.json", "w"), indent=1)
PY
fi
# the engine component: our local strata-poly, unsigned and marked local
K=$I/components; G=$K/engine/local-cuda; rm -rf "$K/engine"; mkdir -p "$G"; cp "$B" "$G/strata-poly"
"$PY" - "$G" <<'PY'
import hashlib, json, sys
g = sys.argv[1]; data = open(g + "/strata-poly", "rb").read()
json.dump({"schema_version": 2, "id": "strata-engine", "name": "strata-engine", "version": "0.2.20", "build_id": "intel-local",
           "platform": "macos-x86_64", "backend": "cuda", "archs": ["compute_90"], "entrypoint": "strata-poly", "local": True,
           "files": [{"path": "strata-poly", "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}]},
          open(g + "/engine-component.json", "w"), indent=1)
PY
STRATA_COMPONENTS_DIR="$K" STRATA_ENGINE_BACKEND=cuda "$PY" "$C/strata.py" components use local-cuda >/dev/null
find "$C" -name __pycache__ -type d -prune -exec rm -rf {} +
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
