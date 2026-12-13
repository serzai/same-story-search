#!/bin/sh
set -eu
mkdir -p data/raw
cd data/raw

if [ ! -f tmdb.csv ]; then
    curl -fsSL --retry 2 -o tmdb.zip 'https://www.kaggle.com/api/v1/datasets/download/asaniczka/tmdb-movies-dataset-2023-930k-movies?datasetVersionNumber=1120'
    unzip -p tmdb.zip TMDB_movie_dataset_v11.csv > tmdb.csv.part
    mv tmdb.csv.part tmdb.csv
fi

if [ ! -f plots.csv ]; then
    curl -fsSL --retry 2 -o plots.csv.part 'https://huggingface.co/datasets/NiklasAbraham/MoviePlotEmbeddingsDataset/resolve/3300dbea0b3c5891c48eb7c468116c1062ccb8a9/final_dataset.csv'
    mv plots.csv.part plots.csv
fi

shasum -a 256 -c <<'HASHES'
d632f142dec9dfd9e23ed58868a17b7dae3f31a99d5883ebb023f50ba1247a46  tmdb.csv
507f8e6336363f199a9fdbdf04f6c6b48e1b774c9154875f28ca9ec9fd096d32  plots.csv
HASHES
