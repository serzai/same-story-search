#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export MPLCONFIGDIR="$PWD/.work/mpl"
mkdir -p "$MPLCONFIGDIR"
if [ -x .venv/bin/python ]; then
    export PATH="$PWD/.venv/bin:$PATH"
fi

case "${1:-}" in
    --frozen)
        exec python -m samestory.evaluation --frozen ;;
    --reports)
        python -m samestory.ann_report
        python -m samestory.judging prepare --ablations
        python -m samestory.evaluation
        exec python -m samestory.plots_pilot ;;
    --demo)
        exec sh rated.sh --demo ;;
    "") ;;
    *) echo "Usage: ./reproduce2.sh [--frozen|--reports|--demo]" >&2; exit 2 ;;
esac

sh scripts/download.sh
sh scripts/encoder.sh
sh scripts/reranker.sh
python -m samestory.iteration2 prepare
python -m samestory.iteration2 export

python -m samestory.iteration2 exact
python -m samestory.ann_benchmark all
python -m samestory.iteration2 auto
python -m samestory.iteration2 blind
python -m samestory.judging prepare --ablations
python -m samestory.evaluation
python -m samestory.plots_pilot
python -m samestory.serving_benchmark
