#!/bin/sh
set -eu
cd "${SAMESTORY_WORKDIR:-$(dirname "$0")/..}"
base=https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
revision=1427fd652930e4ba29e8149678df786c240d8825
target=outputs/iteration2/reranker
mkdir -p "$target"
for file in tokenizer.json onnx/model_qint8_arm64.onnx onnx/model_quint8_avx2.onnx; do
    case "$(uname -m):$file" in
        arm64:*avx2*|aarch64:*avx2*|x86_64:*arm64*|amd64:*arm64*) continue ;;
    esac
    path="$target/$(basename "$file")"
    if [ ! -s "$path" ]; then
        curl -q -fsSL --retry 3 "$base/resolve/$revision/$file" -o "$path.part"
        mv "$path.part" "$path"
    fi
done
