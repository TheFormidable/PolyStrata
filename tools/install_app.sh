#!/bin/bash
# Intel Mac + XNU-NVG CUDA, one command on any such Mac: the PolyStrata desktop app, its engine, Python and agent.
#   tools/install_app.sh [model.gguf]
# Needs: git, Node 24, Rust (cargo) and Python 3.10+ on PATH, and a built xnu-nvg checkout (XNU_NVG, ~/xnu-nvg).
# PREBUILT=<intel-app.tar.gz, file or URL, with <name>.sha256 beside it> (from .github/workflows/intel-app.yml): no Node
# and no Rust are needed here.
# No sudo, no model download. Everything goes to DEST (~/Library/Application Support/Strata-CUDA-Poly).
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
[ "$(uname -s)-$(uname -m)" = Darwin-x86_64 ] || { echo "Intel macOS only" >&2; exit 2; }
need="git python3"; [ -n "${PREBUILT:-}" ] || need="$need node npm corepack cargo"
for c in $need; do command -v $c >/dev/null || { echo "missing $c on PATH" >&2; exit 2; }; done
X=${XNU_NVG:-$HOME/xnu-nvg}; D=${DEST:-$HOME/Library/Application Support/Strata-CUDA-Poly}
[ -x "$X/tools/xnvg-cuda" ] || { echo "no xnu-nvg checkout at $X (set XNU_NVG=)" >&2; exit 2; }
export XNU_NVG_VENDOR_ROOT=${XNU_NVG_VENDOR_ROOT:-$X/vendor-local}
[ -x "$XNU_NVG_VENDOR_ROOT/cuda-sdk/bin/nvg-cuda-clang++" ] || NVG_VENDOR_ROOT=$XNU_NVG_VENDOR_ROOT "$X/tools/xnvg-cuda" setup
mkdir -p "$D"
URL=$(git -C "$R" remote get-url origin); P=$D/poly-src
[ -d "$P/.git" ] || git clone --depth 1 -b experimental/macos-intel-cuda "$URL" "$P"
git -C "$P" pull -q --ff-only
# The published engine when there is one (ENGINES=none compiles), checked against the release's SHA256SUMS.
E=${ENGINES:-https://github.com/TheFormidable/PolyStrata/releases/download/mac-intel-0.1}; N=strata-poly; T=$D/engine
mkdir -p "$T/run"
if [ "$E" != none ] && curl -fL --retry 3 -sS -o "$T/SHA256SUMS" "$E/SHA256SUMS" && curl -fL --retry 3 -sS -o "$T/$N.tar.gz" "$E/$N-macos-x86_64.tar.gz"; then
  want=$(awk -v f="$N-macos-x86_64.tar.gz" '{sub(/^\*/,"",$2)} $2==f{print $1}' "$T/SHA256SUMS")
  [ -n "$want" ] && [ "$(shasum -a 256 "$T/$N.tar.gz" | cut -d' ' -f1)" = "$want" ] || { echo "SHA-256 mismatch: $N" >&2; exit 1; }
  rm -rf "$T/$N"; tar -xzf "$T/$N.tar.gz" -C "$T"
  ln -sfn "$X/build" "$T/$N/cuda"   # the CUDA libraries are not redistributed: xnvg-cuda setup makes them
  printf '#!/bin/sh\nexec "%s" "$@"\n' "$T/$N/bin/$N" > "$T/run/$N"; chmod +x "$T/run/$N"
  export ENGINE=$T/run/$N   # same file name as the engine: the app tells engines apart by it
else
  echo "no published engine at $E: compiling" >&2
  "$P/tools/macos_cuda_build.sh" strata-poly
fi
[ -x "$D/venv/bin/python" ] || python3 -m venv "$D/venv"
"$D/venv/bin/pip" install -q -r "$P/terminal/requirements.txt"
A=$R/app/desktop
if [ -n "${PREBUILT:-}" ]; then
T=$D/prebuilt; rm -rf "$T"; mkdir -p "$T/run"
for x in "" .sha256; do
  case $PREBUILT in http*) curl -fL --retry 5 -sS -o "$T/intel-app.tar.gz$x" "$PREBUILT$x" ;; *) cp "$PREBUILT$x" "$T/intel-app.tar.gz$x" ;; esac
done
[ "$(shasum -a 256 "$T/intel-app.tar.gz" | cut -d' ' -f1)" = "$(cut -d' ' -f1 "$T/intel-app.tar.gz.sha256")" ] || { echo "SHA-256 mismatch" >&2; exit 1; }
tar -xzf "$T/intel-app.tar.gz" -C "$T"
APPOUT=$D/Strata-PolyStrata.app; rm -rf "$APPOUT"; mv "$T/Strata.app" "$APPOUT"
rm -rf "$D/install/components/harness"; mkdir -p "$D/install/components"; mv "$T/harness" "$D/install/components/harness"
else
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
fi
POLY=$P PYENV=$D/venv INSTALL=$D/install APP=$APPOUT "$A/scripts/stage-macos-intel.sh" ${1:+"$1"}
echo "open \"$APPOUT\""
