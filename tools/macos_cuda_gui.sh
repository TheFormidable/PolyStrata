#!/bin/bash
# Intel macOS + XNU-NVG CUDA: PolyStrata's web panel (terminal/serve, a monitor, no chat) on strata-poly, port 8095.
#   tools/macos_cuda_gui.sh [model.gguf]     CTX=4096 PORT=8095; Ctrl-C stops the model and frees the GPU lock
# The API is on the same port (/v1/chat/completions). Python packages go into terminal/.venv only.
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
M=${1:-$HOME/Downloads/Qwen3.5-9B-Q4_K_M.gguf}
B=$R/engine/build-cuda/strata-poly
for f in "$M" "$B"; do [ -e "$f" ] || { echo "missing $f" >&2; exit 2; }; done
V=$R/terminal/.venv
if [ ! -x "$V/bin/python" ]; then
  P=${PYTHON:-$HOME/xnu-nvg/vendor-local/toolchain/env/bin/python3.12}
  [ -x "$P" ] || P=$(command -v python3)
  "$P" -c 'import sys; sys.exit(sys.version_info < (3, 10))' || { echo "Python 3.10+ needed (set PYTHON=)" >&2; exit 2; }
  "$P" -m venv "$V" && "$V/bin/pip" install -q -r "$R/terminal/requirements.txt" || { rm -rf "$V"; exit 1; }
fi
W=$V/gui/$(basename "$M" .gguf)
[ -f "$W/tokenizer/vocab.json" ] || "$V/bin/python" "$R/terminal/tools/strata_tokenizer.py" --gguf "$M" --out "$W"
"$V/bin/python" - "$W/run.json" "$B" "$M" "$R" "$W/tokenizer" "${CTX:-4096}" <<'PY'
import json, sys
out, exe, model, root, tok, ctx = sys.argv[1:]
json.dump({"exe": exe, "cwd": root, "tokenizer": tok, "arch": "qwen35", "model_name": "qwen3.5-9b",
           "args": ["--model", model, "--max-context", ctx, "--prompt-batch", "32", "--threads", "6", "--no-draft"]},
          open(out, "w"), indent=1)
PY
L=$HOME/xnu-nvg-work/.gpu-lock; mkdir -p "$(dirname "$L")"
until mkdir "$L" 2>/dev/null; do echo "GPU busy: $(cat "$L/owner" 2>/dev/null)" >&2; sleep 15; done
me="polystrata gui $$"; echo "$me" > "$L/owner"
trap '[ "$(cat "$L/owner" 2>/dev/null)" = "$me" ] && rm -rf "$L"' EXIT; trap 'exit 130' INT TERM HUP
cd "$R/terminal"
"$V/bin/python" -m serve.server --engine strata --config "$W/run.json" --port "${PORT:-8095}" --open
