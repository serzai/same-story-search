#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

mkdir -p data outputs reports

case "${1:-}" in
    "")
        sh scripts/download.sh
        ;;
    --local)
        sh scripts/raw.sh
        python -m samestory.dataset
        cmp reports/manifest.json data/manifest.json
        ;;
    *)
        echo "Usage: ./reproduce.sh [--local]" >&2
        exit 2
        ;;
esac

python -c 'from samestory import dataset; print(dataset.check(dataset.DATA))'

if [ "${1:-}" = --local ]; then
    python -m samestory.encode
fi

for method in bm25 numpy faiss rrf; do
    python -m samestory.run "$method"
done
cp outputs/encoding.json reports/encoding.json
python -m samestory.verify > reports/integrity.json
cat reports/integrity.json
