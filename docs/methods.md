# Track Atlas — methods

## Question

Do tracks group into reproducible clusters when described only by numeric
audio features, and how do those clusters differ and relate to catalog genre?

## Data

- Source: Maharshi Pandya, *Spotify Tracks Dataset*, Kaggle.
  Page: https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset
  ZIP download endpoint:
  `https://www.kaggle.com/api/v1/datasets/download/maharshipandya/-spotify-tracks-dataset`
- Snapshot: Kaggle dataset version 1, published 2022-10-22. The downloaded CSV
  is 20,118,244 bytes (the byte size Kaggle reports for the dataset); its
  SHA-256 is recorded in `engine/artifact.json` under
  `provenance.payload_sha256`.
- Licence (per Kaggle dataset page): Database: Open Database, Contents:
  (c) Original Authors. Attribution is given in the catalog `source` field.
  Only derived aggregates and a compact held-out numeric sample are
  distributed in this repository; raw bulk data stays in the ignored
  `data/raw/` cache.
- Mirror: if the Kaggle endpoint is unavailable without Kaggle credentials,
  the build falls back to the identical file published by the same owner at
  https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset
  (`dataset.csv`). The `fetch_origin` field in the artifact records which
  origin was used. The Kaggle page remains the cited source either way.
- Columns used: `track_id`, `artists`, `track_name`, `track_genre` (metadata)
  and nine numeric features: `danceability`, `energy`, `loudness`,
  `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`,
  `tempo`. `popularity`, `explicit`, `key`, `mode`, `duration_ms`,
  `time_signature`, `album_name` are not used. No audio, lyrics, playback or
  artwork is fetched, generated or embedded anywhere.
- Validation (`engine/ingest.py`): required columns must be present;
  duplicate `track_id` rows are dropped keeping the first; rows with missing
  ids/names/genre or non-numeric features are dropped; each 0-1 feature must
  lie in [0, 1], loudness in [-60, 0] dB, tempo in [40, 250] BPM. Counts of
  every drop reason are recorded in the artifact provenance.

## Artist-disjoint split (leakage control)

A track belongs to the 20% test split iff
`int(SHA256(lower(first artist)) mod 100) < 20`; otherwise it is in train.
The hash depends only on the primary artist, so every track by the same
primary artist lands on the same side: train and test artist sets are
disjoint by construction (verified at build time and in tests). All fitted
objects below are fitted on train only; test tracks are never used to fit
anything.

## Scaling and PCA

Each feature is standardised with train statistics
(`StandardScaler`, population standard deviation):

```
z_ij = (x_ij - mean_train_j) / sd_train_j
```

PCA (2 components, full SVD) is fitted on the scaled train matrix.
`extra.pca_points` are the first two principal-component scores of held-out
sample tracks, and `extra.centroids_pca` are the train cluster centroids
projected into the same space. The explained-variance ratios are stored in
the artifact.

## Clustering

For each k in 2..8, `KMeans(n_clusters=k, random_state=0, n_init=10)` is
fitted on the scaled train matrix, minimising the usual within-cluster sum
of squared Euclidean distances in scaled feature space:

```
J = sum_i ||z_i - mu_{c(i)}||^2
```

Test tracks are assigned to their nearest train centroid. All seven models
are fitted once at build time (`python -m engine.build`); `analyze()` never
trains per request — changing k selects a different pre-fitted model.

## Held-out evaluation

- Silhouette (full test): computed on a deterministic subsample of up to
  3000 test tracks (ordered by `SHA256(track_id)`), for the train-fitted
  assignments. For point i in cluster A:

  ```
  a(i) = mean distance to other points in A
  b(i) = min over other clusters B of mean distance to points in B
  s(i) = (b(i) - a(i)) / max(a(i), b(i))
  ```

  The reported silhouette is the mean of s(i) in scaled feature space.
- Random baseline: the same silhouette recomputed after one deterministic
  permutation of the test labels (`numpy` seed 123). Random partitions score
  near 0, so the gap measures real cluster structure.
- Seed stability: a second KMeans with `random_state=42` is fitted on train
  and compared with the seed-0 partition by Adjusted Rand Index (ARI),
  1.0 for identical partitions and near 0 for chance agreement.
- Cluster sizes: full test-set assignment counts per k; the largest cluster's
  share is compared against the uniform share 100/k %.

## What analyze() returns

- `extra.points` (cap 1500): held-out sample tracks with x = selected
  x-feature value, y = selected y-feature value, `group` = cluster label for
  the chosen k, `label` = "artists — track_name (genre)" (real metadata).
- `extra.pca_points`: same tracks in PCA space.
- `chart`: for the 30 genres with most test tracks, the full-test mean of the
  selected x-feature per genre (series a) versus the overall full-test mean
  (series b), same units — a comparative profile, not a time series.
- `rows`: one profile per cluster present in the filtered held-out sample:
  track count, share, distinct artists, top genre and mean of all nine
  features.
- `metrics` (exactly four): silhouette recomputed on the filtered sample
  (capped at 800 tracks, scaled space, with its own random-label baseline),
  plus the build-time full-test silhouette of the chosen k in the detail;
  seed-stability ARI for the chosen k; largest cluster share in the filtered
  sample; number of held-out sample tracks analysed.

The held-out sample stored in the artifact holds at most 48 tracks per genre
(deterministic by `SHA256(track_id)`, globally hash-shuffled so the 1500-point
cap stays genre-mixed), with raw feature values, metadata labels, PCA scores
and its cluster assignment under every k. Per-request work is filtering and
aggregation only.

## Rebuild

```powershell
uv sync --python 3.11
uv run --locked python -m engine.build            # reuse validated cache
uv run --locked python -m engine.build --force-download
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

`python -m engine.build` rewrites `engine/artifact.json` deterministically
(all randomness is seeded; the split and sampling are hash-based). A clean
checkout reproduces the demonstration offline from the committed artifact;
only a forced rebuild needs network (and, for the direct Kaggle endpoint,
optional `KAGGLE_USERNAME`/`KAGGLE_KEY` environment credentials).

## Limitations

- The nine features are Spotify's own model estimates, not measurements made
  here; clusters describe similarity in that estimate space only.
- A track has exactly one `track_genre` label in the source; cross-genre
  similarity shows up as co-membership in feature clusters, not as
  multi-label genre membership.
- KMeans assumes roughly spherical, similarly sized clusters in scaled
  space, so silhouette values for broad audio features are expected to be
  modest; the random baseline, not an absolute threshold, is the comparison.
- Primary-artist disjointness does not remove tracks by featured/collaborating
  artists from the other split (only the first listed artist defines the key);
  album/track near-duplicates across artists are likewise not removed beyond
  exact `track_id` deduplication.
- Loudness and tempo keep their natural units after scaling; results are
  unchanged in substance if they are dropped, but their inclusion is a
  modelling choice recorded here.
- Point clouds and sample-based metrics describe the capped held-out sample;
  full-test aggregates are used wherever the chart or model detail needs the
  whole test set.

## Measured results

From the committed artifact (payload SHA-256 begins `b202fa49909b2d5c...`):

- 114,000 raw rows; 24,259 duplicate `track_id` rows dropped; 243 rows
  dropped by range/missing checks; 89,498 tracks used across 113 genres.
- Artist-disjoint split: train 72,370 tracks / 14,167 primary artists,
  test 17,128 tracks / 3,451 primary artists, overlap 0. Held-out sample:
  5,255 tracks (at most 48 per genre).
- PCA on scaled train features: PC1 explains 32.4% and PC2 15.8% of variance.
- Held-out silhouette by k (full test subsample of 3,000 vs random-label
  baseline, and seed-0/42 stability on train):

  | k | silhouette | random | seed ARI | test cluster sizes |
  |---|-----------|--------|----------|--------------------|
  | 2 | 0.2444 | 0.0007 | 0.9982 | 3867, 13261 |
  | 3 | 0.1597 | -0.0105 | 0.9904 | 3292, 7730, 6106 |
  | 4 | 0.1648 | -0.0128 | 0.9907 | 7086, 3111, 1484, 5447 |
  | 5 | 0.1580 | -0.0283 | 0.9959 | 3573, 1059, 6151, 1423, 4922 |
  | 6 | 0.1789 | -0.0138 | 1.0000 | 6109, 1054, 4859, 3540, 273, 1293 |
  | 7 | 0.1899 | -0.0392 | 0.9997 | 4057, 3264, 1963, 972, 5373, 273, 1226 |
  | 8 | 0.1698 | -0.0247 | 0.9794 | 3085, 1914, 2486, 2843, 270, 1186, 4390, 954 |

  Every k beats its random baseline by a wide margin and every partition is
  essentially reproduced under the second seed (ARI >= 0.979); k=2 has the
  highest silhouette but the most unequal split, so the default k=4 is a
  balance, not an optimum claim.
- Strongest test-set feature correlations (EDA): energy/loudness 0.73,
  energy/acousticness -0.70, loudness/acousticness -0.56,
  danceability/valence 0.49. Full per-feature stats and the top-10 genre
  counts are in the artifact `eda` section.
