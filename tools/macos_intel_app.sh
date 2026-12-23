#!/bin/bash
# Intel Mac + XNU-NVG CUDA, one command: Qwen4 engine (shape q4_lite), Strata.app and its staging.
# Needs: tools/macos_cuda_build.sh's toolchain, Node 24 and Rust on PATH, NODE_BIN=<node 24 x64 binary> to ship,
# PYENV=<venv with PolyStrata's requirements>, HARNESS=<staged DeepSeek Harness> (app/desktop/MAC_INTEL.md).
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
"$R/tools/macos_cuda_build.sh"
D=$R/app/desktop
mkdir -p "$D/src-tauri/resources/node" "$D/src-tauri/resources/harness"
cp "${NODE_BIN:-$(command -v node)}" "$D/src-tauri/resources/node/node"
(cd "$R/app/host" && npm ci)
(cd "$D" && npm ci && npm run build:ui && npx --no-install tauri build --bundles app)
"$D/scripts/stage-macos-intel.sh"
