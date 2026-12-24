#!/bin/bash
# Intel macOS + XNU-NVG CUDA: one question to a GGUF on strata-poly (docs/MAC_INTEL_CUDA.md). Not a chat: no memory.
#   tools/macos_cuda_ask.sh "question" [model.gguf]        MAX_NEW=256
# llama.cpp (CPU only) turns the text into token ids; takes ~/xnu-nvg-work/.gpu-lock while it runs.
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
[ $# -ge 1 ] || { echo "usage: $0 \"question\" [model.gguf]" >&2; exit 2; }
M=${2:-$HOME/Downloads/Qwen3.5-9B-Q4_K_M.gguf}
C=${LLAMA_COMPLETION:-$HOME/xnu-nvg/vendor-local/cuda-build/llama-build/bin/llama-completion}
B=$R/engine/build-cuda/strata-poly
for f in "$M" "$C" "$B"; do [ -e "$f" ] || { echo "missing $f" >&2; exit 2; }; done
L=$HOME/xnu-nvg-work/.gpu-lock; mkdir -p "$(dirname "$L")"
until mkdir "$L" 2>/dev/null; do echo "GPU busy: $(cat "$L/owner" 2>/dev/null)" >&2; sleep 15; done
T=$(mktemp -d); trap 'rm -rf "$L" "$T"' EXIT; trap 'exit 130' INT TERM
echo "strata-poly ask $(date)" > "$L/owner"
prompt=$'<|im_start|>user\n'"$1"$'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
perl -e 'alarm shift; exec @ARGV' 120 "$C" -m "$M" -ngl 0 -dev none --no-op-offload -no-cnv -n 1 -c 2048 --verbose-prompt \
  -p "$prompt" >/dev/null 2>"$T/tok" || { tail -5 "$T/tok" >&2; exit 1; }
ids=$(sed -n "s/.* I  *\([0-9][0-9]*\) -> '.*/\1/p" "$T/tok" | paste -sd, -)
# <|im_end|> of Qwen3.5 (248046); override with EOS_ID for another model
perl -e 'alarm shift; exec @ARGV' 600 "$B" --model "$M" --tokens "$ids" --eos-ids "${EOS_ID:-248046}" \
  --max-new "${MAX_NEW:-256}" --max-context 2048 --prompt-batch 32 --threads 6 --no-draft >"$T/out" 2>"$T/err" ||
  { grep -v NVG_ "$T/err" | tail -5 >&2; exit 1; }
grep -E '^[0-9,]+$' "$T/out" | tail -1 > "$T/ids"
python3 -I - "$M" "$T/ids" <<'PY'
import struct, sys
f = open(sys.argv[1], 'rb')
u = lambda c: struct.unpack('<' + c, f.read(struct.calcsize(c)))[0]
s = lambda: f.read(u('Q'))
F = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
def v(t):
    if t == 8: return s()
    if t == 9:
        et, n = u('I'), u('Q')
        return [v(et) for _ in range(n)]
    return u(F[t])
f.read(4); u('I'); u('Q')
for _ in range(u('Q')):
    k = s(); x = v(u('I'))
    if k == b'tokenizer.ggml.tokens': break
d = {chr(c): c for c in [*range(33, 127), *range(161, 173), *range(174, 256)]}
for n, c in enumerate(c for c in range(256) if c not in set(d.values())): d[chr(256 + n)] = c
out = bytearray()
for i in open(sys.argv[2]).read().strip().split(','):
    t = x[int(i)].decode()
    if t == '<|im_end|>': break
    out += bytes(d[c] for c in t) if all(c in d for c in t) else t.encode()
print(out.decode(errors='replace'))
PY
grep 'tok/s' "$T/err" | sed 's/;.*//' >&2
