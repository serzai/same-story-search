#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

base=https://www.kaggle.com/api/v1/datasets/download/serzai
mkdir -p data outputs .work

for file in catalog.parquet manifest.json queries.csv qrels.csv; do
    if [ ! -s "data/$file" ]; then
        curl -q -fsSL --retry 3 -o .work/catalog-v1.zip \
            "$base/same-story-search-iteration-0?datasetVersionNumber=1"
        unzip -nq .work/catalog-v1.zip -d data
        break
    fi
done
cmp reports/manifest.json data/manifest.json
if [ "${1:-}" = --catalog-only ]; then exit 0; fi

# Individual files are available even while Kaggle prepares the full archive.
for file in encoding.json ids.npy query_ids.npy queries.npy vectors.npy; do
    if [ ! -s "outputs/$file" ]; then
        echo "Downloading $file"
        curl -q -fsSL --retry 3 -o "outputs/$file.part" \
            "$base/same-story-e5-embeddings/$file?datasetVersionNumber=1"
        mv "outputs/$file.part" "outputs/$file"
    fi
done
shasum -a 256 -c reports/embeddings.sha256
