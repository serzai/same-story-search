# SameStory, iteration 0

Private coursework snapshot. Seed 20260605. Use only for non-commercial research under the upstream terms.

- [Full TMDB Movies Dataset](https://www.kaggle.com/datasets/asaniczka/tmdb-movies-dataset-2023-930k-movies/data) by asaniczka, version 1120, TMDB_movie_dataset_v11.csv. [ODC-By](https://opendatacommons.org/licenses/by/1-0/). Data provided by [TMDB](https://www.themoviedb.org/). This product uses the TMDB API but is not endorsed or certified by TMDB.
- [Plot Twists Over Time](https://huggingface.co/datasets/NiklasAbraham/MoviePlotEmbeddingsDataset/tree/3300dbea0b3c5891c48eb7c468116c1062ccb8a9) by Ansel Cheung, Alessio Villa, Bartol Markovinović, Martín López de Ipiña and Niklas Abraham, 2026. Dataset marked [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Film metadata from Wikidata and TMDB, plot sections by Wikipedia contributors. See wikipedia_link in each record for the source article and its page history. [Wikipedia terms](https://en.wikipedia.org/wiki/Wikipedia:Copyrights). Original licenses apply.

## Data contract

The catalog contains 518,245 unique TMDB ids, sorted numerically. Retain the last row per id. Keep released, non-adult records dated through 2026-12-13 with title, genres and at least 15 whitespace-delimited words in overview. For matching normalized descriptions, prefer feature length, then known runtime, then smaller id. Left join the longest available plot by TMDB id. The plot column is optional enrichment for 75,639 rows.

Index only overview. The source movie's TMDB id is query_id in queries.csv. Do not return this movie. qrels.csv has query_id, id and grade. These are external ids, never array offsets.

For disjoint genres, consider keywords seen in 2 to 1,000 movies. Grade 2 requires at least two shared tags covering half the source tags' IDF weight or more. Grade 1 requires at least two shared tags or one tag seen in at most 50 movies. Other pairs have implicit grade zero. Sample 1,000 sources with at least two positives including a grade 2. This is weak supervision with incomplete tags. A zero need not indicate an irrelevant plot.

Verify the three files against manifest.json before using them. The file order determines the row mapping for all future vectors.
