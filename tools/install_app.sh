#!/bin/bash
# Intel Mac + XNU-NVG CUDA, one command on any such Mac: the PolyStrata desktop app, its engine, Python and agent.
#   tools/install_app.sh [model.gguf]
# Needs: git, Node 24, Rust (cargo) and Python 3.10+ on PATH, and a built xnu-nvg checkout (XNU_NVG, ~/xnu-nvg).
# No sudo, no model download. Everything goes to DEST (~/Library/Application Support/Strata-CUDA-Poly).
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
[ "$(uname -s)-$(uname -m)" = Darwin-x86_64 ] || { echo "Intel macOS only" >&2; exit 2; }
for c in git node npm corepack cargo python3; do command -v $c >/dev/null || { echo "missing $c on PATH" >&2; exit 2; }; done
X=${XNU_NVG:-$HOME/xnu-nvg}; D=${DEST:-$HOME/Library/Application Support/Strata-CUDA-Poly}
[ -x "$X/tools/xnvg-cuda" ] || { echo "no xnu-nvg checkout at $X (set XNU_NVG=)" >&2; exit 2; }
export XNU_NVG_VENDOR_ROOT=${XNU_NVG_VENDOR_ROOT:-$X/vendor-local}
[ -x "$XNU_NVG_VENDOR_ROOT/cuda-sdk/bin/nvg-cuda-clang++" ] || NVG_VENDOR_ROOT=$XNU_NVG_VENDOR_ROOT "$X/tools/xnvg-cuda" setup
mkdir -p "$D"
URL=$(git -C "$R" remote get-url origin); P=$D/poly-src
[ -d "$P/.git" ] || git clone --depth 1 -b experimental/macos-intel-cuda "$URL" "$P"
git -C "$P" pull -q --ff-only
"$P/tools/macos_cuda_build.sh" strata-poly
[ -x "$D/venv/bin/python" ] || python3 -m venv "$D/venv"
"$D/venv/bin/pip" install -q -r "$P/terminal/requirements.txt"
A=$R/app/desktop
mkdir -p "$A/src-tauri/resources/node" "$A/src-tauri/resources/harness"
cp "$(command -v node)" "$A/src-tauri/resources/node/node"
(cd "$R/app/host" && npm ci)
(cd "$A" && npm ci && npm run build:ui && npx --no-install tauri build --bundles app)
APPOUT=$D/Strata-PolyStrata.app
rm -rf "$APPOUT"; cp -R "$A/src-tauri/target/release/bundle/macos/Strata.app" "$APPOUT"
# the agent: DeepSeek Harness at the commit stage-harness.mjs patches
HC=571902028a75c64c1d767f4ae5fd099485f0ddf0; H=$D/harness-src
if [ ! -d "$D/install/components/harness" ]; then
  [ -d "$H/.git" ] || git clone https://github.com/deepseek-ai/deepseek-harness "$H"
  git -C "$H" checkout -q $HC
  (cd "$H" && corepack pnpm install --frozen-lockfile && corepack pnpm run build:artifacts)
  STRATA_HARNESS_COMMIT=$HC node "$A/scripts/stage-harness.mjs" --src "$H" --out "$D/install/components/harness"
fi
POLY=$P PYENV=$D/venv INSTALL=$D/install APP=$APPOUT "$A/scripts/stage-macos-intel.sh" ${1:+"$1"}
echo "open \"$APPOUT\""
