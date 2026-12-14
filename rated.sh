#!/bin/sh
set -eu
cd "$(dirname "$0")"
root=$PWD
export PYTHONPATH="$root"
export SAMESTORY_WORKDIR="$root/.work/rated"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export MPLCONFIGDIR="$root/.work/mpl"
if [ -x .venv/bin/python ]; then
    export PATH="$root/.venv/bin:$PATH"
fi
case "${1:-}" in
    --rebuild-data) exec sh scripts/enrich.sh ;;
    ""|--demo|--prepare|--cpu) ;;
    *) echo "Usage: ./rated.sh [--demo|--prepare|--rebuild-data|--cpu]" >&2; exit 2 ;;
esac
mkdir -p "$SAMESTORY_WORKDIR" "$MPLCONFIGDIR"
cd "$SAMESTORY_WORKDIR"
mkdir -p data outputs/iteration1/artifacts outputs/iteration2 reports/iteration2
for item in web queries; do
    if [ ! -e "$item" ]; then ln -s "$root/$item" "$item"; fi
done

base=https://www.kaggle.com/api/v1/datasets/download/serzai
if [ ! -s data/manifest.json ]; then
    curl -q -fsSL --retry 3 "$base/same-story-rated-movies?datasetVersionNumber=1" -o catalog.zip
    unzip -nq catalog.zip -d data
fi
cmp "$root/reports/rated/manifest.json" data/manifest.json
mkdir -p vectors
while read -r digest name; do
    path="vectors/$name"
    if [ ! -s "$path" ]; then
        curl -q -fsSL --retry 3 --speed-limit 2048 --speed-time 30 \
            "$base/same-story-rated-e5/$name?datasetVersionNumber=1" -o "$path.part"
        echo "$digest  $path.part" | shasum -a 256 -c -
        mv "$path.part" "$path"
    fi
done < "$root/reports/rated/embeddings.sha256"
(cd vectors && shasum -a 256 -c "$root/reports/rated/embeddings.sha256")
for name in ids.npy query_ids.npy queries.npy vectors.npy encoding.json; do
    if [ ! -e "outputs/$name" ]; then ln "vectors/$name" "outputs/$name"; fi
    cmp "vectors/$name" "outputs/$name"
done
cp vectors/pca_384.npz outputs/iteration1/artifacts/
cp vectors/ru_adapter.npz outputs/iteration2/
sh "$root/scripts/encoder.sh"
sh "$root/scripts/reranker.sh"
python -m samestory.iteration2 prepare
python -m samestory.iteration2 export
case "${1:-}" in
    --demo|--prepare) python -m samestory.live --profile "${SAMESTORY_PROFILE:-rated}" ;;
    *) python -m samestory.live --profile refit ;;
esac
if [ "${1:-}" = --prepare ]; then exit 0; fi
if [ "${1:-}" = --demo ]; then
    exec python -m uvicorn samestory.service:app --host 127.0.0.1 --port 8000
fi

for method in bm25 numpy faiss rrf; do
    python -m samestory.run "$method"
done
python -m samestory.verify > reports/integrity.json
python -m samestory.iteration1 all
python -m samestory.alignment vectors/features.npz --output outputs/iteration2/retrained.npz
python -m samestory.ann_benchmark all
if [ "${1:-}" = --cpu ]; then
    python -m samestory.iteration2 auto
else
    python -m samestory.iteration2 auto --gpu-scores vectors/logits.npz
fi
python -m samestory.evaluation --auto-only
python -m samestory.iteration2 blind
python -m samestory.judging prepare --ablations
python -m samestory.serving_benchmark
