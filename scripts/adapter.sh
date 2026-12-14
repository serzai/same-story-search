#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

base=https://github.com/serzai/same-story-search/releases/download/ru-adapter-v2
digest=e109e7a677bff9c0141344f4ce78256ffdf58ec9fda5dae6c3f7b0e30fd428b7
path=outputs/iteration2/ru_adapter.npz
mkdir -p outputs/iteration2

if [ -e "$path" ]; then
    echo "$digest  $path" | shasum -a 256 -c - || {
        echo "Move the existing adapter aside before installing v2." >&2
        exit 1
    }
    exit 0
fi

temp=$(mktemp "$path.XXXXXX")
trap 'rm -f "$temp"' EXIT
curl -q -fsSL --retry 3 "$base/ru_adapter.npz" -o "$temp"
echo "$digest  $temp" | shasum -a 256 -c -
chmod 644 "$temp"
mv "$temp" "$path"
