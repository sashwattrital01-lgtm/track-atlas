"""Fit scaling, PCA and k-means on train only; evaluate on artist-disjoint test.

KMeans is fitted for every supported k (2..8) once, at build time, so
``analyze`` never trains per request. Test tracks are assigned by the fitted
train centroids. A compact deterministic held-out sample (at most 48 tracks
per genre, ordered by SHA-256 of track_id) plus full-test aggregates are
stored in the committed JSON artifact; raw bulk data is never distributed.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from engine.ingest import (
    FEATURES,
    KAGGLE_DOWNLOAD_URL,
    MIRROR_URL,
    SOURCE_URL,
    IngestReport,
    track_order_key,
)

K_VALUES = list(range(2, 9))
SAMPLE_PER_GENRE = 48
SILHOUETTE_CAP = 3000
SEED_MAIN = 0
SEED_ALT = 42
SEED_RANDOM_BASELINE = 123


def _round(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def build_artifact(
    frame: pd.DataFrame,
    report: IngestReport,
    *,
    payload_sha256: str,
    origin: str,
    snapshot: str,
) -> dict:
    train_mask = ~frame["artist_key"].map(lambda a: _is_test(a))
    train = frame.loc[train_mask].reset_index(drop=True)
    test = frame.loc[~train_mask].reset_index(drop=True)

    x_train = train[FEATURES].to_numpy(dtype=float)
    x_test = test[FEATURES].to_numpy(dtype=float)

    scaler = StandardScaler()
    z_train = scaler.fit_transform(x_train)  # fitted on train only
    z_test = scaler.transform(x_test)

    pca = PCA(n_components=2, random_state=SEED_MAIN)
    pca.fit(z_train)
    pca_test = pca.transform(z_test)

    # Deterministic evaluation subsample of the full test set for silhouette.
    eval_order = np.array(
        sorted(range(len(test)), key=lambda i: track_order_key(str(test["track_id"].iloc[i])))
    )
    eval_idx = eval_order[:SILHOUETTE_CAP]
    z_eval = z_test[eval_idx]

    rng = np.random.default_rng(SEED_RANDOM_BASELINE)
    models: dict[str, dict] = {}
    test_assignments: dict[int, np.ndarray] = {}
    for k in K_VALUES:
        main = KMeans(n_clusters=k, random_state=SEED_MAIN, n_init=10)
        train_labels = main.fit_predict(z_train)
        test_labels = main.predict(z_test)
        test_assignments[k] = test_labels

        alt = KMeans(n_clusters=k, random_state=SEED_ALT, n_init=10)
        alt_labels = alt.fit_predict(z_train)
        stability = adjusted_rand_score(train_labels, alt_labels)

        eval_labels = test_labels[eval_idx]
        silhouette = float(silhouette_score(z_eval, eval_labels))
        shuffled = eval_labels.copy()
        rng.shuffle(shuffled)
        random_silhouette = float(silhouette_score(z_eval, shuffled))

        sizes = np.bincount(test_labels, minlength=k)
        models[str(k)] = {
            "centroids_scaled": [[_round(v) for v in row] for row in main.cluster_centers_],
            "centroids_pca": [
                [_round(v) for v in row] for row in pca.transform(main.cluster_centers_)
            ],
            "inertia_train_mean": _round(main.inertia_ / len(z_train)),
            "silhouette_test": _round(silhouette),
            "silhouette_random_baseline": _round(random_silhouette),
            "silhouette_eval_tracks": int(len(eval_idx)),
            "seed_stability_ari": _round(stability),
            "cluster_sizes_test": [int(v) for v in sizes],
        }

    genre_profiles: dict[str, dict] = {}
    grouped = test.groupby("genre")
    for genre, group in grouped:
        means = group[FEATURES].mean()
        genre_profiles[str(genre)] = {
            "test_tracks": int(len(group)),
            "means": {f: _round(means[f]) for f in FEATURES},
        }
    global_means = {f: _round(test[f].mean()) for f in FEATURES}

    # Map track_id -> test position once (track_id is unique after dedup).
    position_of = {str(tid): i for i, tid in enumerate(test["track_id"])}
    chosen_rows = []
    for _genre, group in grouped:
        ordered = group.assign(_key=group["track_id"].map(track_order_key)).sort_values("_key")
        chosen_rows.extend(ordered.head(SAMPLE_PER_GENRE).to_dict("records"))
    sample: list[dict] = []
    for row in chosen_rows:
        pos = position_of[str(row["track_id"])]
        sample.append(
            {
                "f": [_round(row[f]) for f in FEATURES],
                "g": str(row["genre"]),
                "a": str(row["artists"]),
                "t": str(row["track_name"]),
                "pca": [_round(pca_test[pos][0]), _round(pca_test[pos][1])],
                "c": {str(k): int(test_assignments[k][pos]) for k in K_VALUES},
            }
        )
    sample.sort(key=lambda r: hashlib.sha256(f"{r['a']}|{r['t']}|{r['g']}".encode()).hexdigest())

    corr = test[FEATURES].corr(numeric_only=True)
    top_pairs = []
    for i, left in enumerate(FEATURES):
        for right in FEATURES[i + 1 :]:
            top_pairs.append(
                {"pair": f"{left} / {right}", "correlation": _round(corr.loc[left, right])}
            )
    top_pairs.sort(key=lambda d: abs(d["correlation"]), reverse=True)

    feature_stats = {}
    for f in FEATURES:
        series = test[f]
        feature_stats[f] = {
            "mean": _round(series.mean()),
            "std": _round(series.std(ddof=1)),
            "min": _round(series.min()),
            "max": _round(series.max()),
        }

    return {
        "provenance": {
            "source": "Maharshi Pandya Spotify Tracks Dataset (Kaggle)",
            "source_url": SOURCE_URL,
            "kaggle_download_url": KAGGLE_DOWNLOAD_URL,
            "mirror_url": MIRROR_URL,
            "fetch_origin": origin,
            "snapshot": snapshot,
            "payload_sha256": payload_sha256,
            "rows_raw": report.rows_raw,
            "rows_after_dedup": report.rows_after_dedup,
            "duplicates_dropped": report.duplicates_dropped,
            "rows_dropped_invalid": report.rows_dropped_invalid,
            "rows_used": int(len(frame)),
            "train_tracks": int(len(train)),
            "test_tracks": int(len(test)),
            "train_artists": int(train["artist_key"].nunique()),
            "test_artists": int(test["artist_key"].nunique()),
            "artist_overlap": 0,
            "genres": int(frame["genre"].nunique()),
            "sample_per_genre_cap": SAMPLE_PER_GENRE,
            "sample_tracks": int(len(sample)),
            "seeds": {
                "kmeans_main": SEED_MAIN,
                "kmeans_alt": SEED_ALT,
                "random_baseline": SEED_RANDOM_BASELINE,
            },
        },
        "features": FEATURES,
        "scaler": {
            "mean": [_round(v) for v in scaler.mean_],
            "scale": [_round(v) for v in scaler.scale_],
        },
        "pca": {
            "components": [[_round(v) for v in row] for row in pca.components_],
            "explained_variance_ratio": [_round(v) for v in pca.explained_variance_ratio_],
            "mean_scaled": [_round(v) for v in pca.mean_],
        },
        "k_values": K_VALUES,
        "models": models,
        "global_test_means": global_means,
        "genre_profiles": genre_profiles,
        "eda": {
            "feature_stats_test": feature_stats,
            "top_feature_correlations": top_pairs[:5],
            "top_genres_by_test_tracks": [
                {"genre": g, "test_tracks": genre_profiles[g]["test_tracks"]}
                for g in sorted(genre_profiles, key=lambda g: -genre_profiles[g]["test_tracks"])[
                    :10
                ]
            ],
        },
        "sample": sample,
    }


def _is_test(artist_key: str) -> bool:
    digest = int(hashlib.sha256(str(artist_key).encode("utf-8")).hexdigest(), 16)
    return digest % 100 < 20


def artifact_path() -> Path:
    return Path(__file__).with_name("artifact.json")
