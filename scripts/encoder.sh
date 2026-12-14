#!/bin/sh
set -eu
cd "${SAMESTORY_WORKDIR:-$(dirname "$0")/..}"
base=https://huggingface.co/intfloat/multilingual-e5-base
revision=d128750597153bb5987e10b1c3493a34e5a4502a
mkdir -p data/e5
for file in tokenizer.json tokenizer_config.json special_tokens_map.json config.json model.safetensors; do
    path="data/e5/$file"
    if [ ! -s "$path" ]; then
        curl -q -fsSL --retry 3 "$base/resolve/$revision/$file" -o "$path.part"
        mv "$path.part" "$path"
    fi
done
