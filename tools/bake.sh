#!/bin/sh
# Rebuilds models/tinyasr-en-pt.bin from the upstream TinyASR model files (x86-64).
#   tools/bake.sh [directory with en-es-it-pt.tzf.gz and silero_vad.onnx.gz]
set -eu
cd "$(dirname "$0")/.."
UPSTREAM=https://github.com/dkaraush/tinyasr
COMMIT=39021c5
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
src=${1:-}
if [ -z "$src" ]; then
    git clone --quiet "$UPSTREAM" "$tmp/upstream"
    git -C "$tmp/upstream" checkout --quiet "$COMMIT"
    src=$tmp/upstream/models
fi
gunzip -c "$src/en-es-it-pt.tzf.gz" >"$tmp/asr.tzf"
gunzip -c "$src/silero_vad.onnx.gz" >"$tmp/vad.onnx"
cargo run --release --features bake --bin bake -- "$tmp/asr.tzf" "$tmp/vad.onnx" models/tinyasr-en-pt.bin
