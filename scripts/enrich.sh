#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
sh scripts/raw.sh
sh scripts/download.sh --catalog-only
resources=https://github.com/serzai/same-story-search/releases/download/ru-adapter-v2
for name in titles.csv.gz freebase.csv.gz; do
    if [ ! -s "data/$name" ]; then
        curl -q -fsSL --retry 3 "$resources/$name" -o "data/$name.part"
        mv "data/$name.part" "data/$name"
    fi
done
archive=data/raw/MovieSummaries.tar.gz
if [ ! -s "$archive" ]; then
    curl -q -fsSL --retry 3 https://www.cs.cmu.edu/~ark/personas/data/MovieSummaries.tar.gz -o "$archive.part"
    mv "$archive.part" "$archive"
fi
shasum -a 256 -c <<'HASHES'
6c3bd3d42046c4b87e2267f2e2599ba6f651b8ad23a8998237c3d2bb338ac559  data/raw/MovieSummaries.tar.gz
d0760f45bcae60b416b7387f2106b74b33f946de475aa0ddb812e85acf0e239a  data/titles.csv.gz
a4334a5a129b33839da67295ea5dae9b81369334e4ea40db9e88f8a383b56e88  data/freebase.csv.gz
HASHES
python -m samestory.live --prepare .work/rebuilt
cmp reports/rated/manifest.json .work/rebuilt/manifest.json
