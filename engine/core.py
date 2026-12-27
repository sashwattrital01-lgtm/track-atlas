"""catalog() and analyze() over the committed derived artifact.

No network access and no model training happen here: clustering was fitted
on the training split at build time. ``analyze`` only filters the stored
artist-disjoint held-out sample, aggregates it, and recomputes a silhouette
score on at most 800 of those held-out tracks.
"""

from __future__ import annotations

import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.metrics import silhouette_score

from engine.ingest import FEATURES, SOURCE_URL

ARTIFACT_PATH = Path(__file__).with_name("artifact.json")
DEFAULTS = {
    "genre": "all",
    "cluster_count": 4,
    "x_feature": "danceability",
    "y_feature": "energy",
}
UNITS = {
    "loudness": "dB",
    "tempo": "BPM",
}
POINTS_CAP = 1500
SILHOUETTE_CAP = 800
CHART_GENRES = 30


@lru_cache(maxsize=1)
def _load_artifact() -> dict:
    if not ARTIFACT_PATH.exists():
        raise RuntimeError("engine/artifact.json missing; rebuild with: python -m engine.build")
    return json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))


def _genres(artifact: dict) -> list[str]:
    return sorted(artifact["genre_profiles"].keys())


def _feature_options() -> list[dict]:
    labels = {
        "danceability": "Danceability (0-1)",
        "energy": "Energy (0-1)",
        "loudness": "Loudness (dB)",
        "speechiness": "Speechiness (0-1)",
        "acousticness": "Acousticness (0-1)",
        "instrumentalness": "Instrumentalness (0-1)",
        "liveness": "Liveness (0-1)",
        "valence": "Valence (0-1)",
        "tempo": "Tempo (BPM)",
    }
    return [{"value": f, "label": labels[f]} for f in FEATURES]


def catalog() -> dict:
    artifact = _load_artifact()
    prov = artifact["provenance"]
    genre_options = [{"value": "all", "label": "All genres"}] + [
        {"value": g, "label": g} for g in _genres(artifact)
    ]
    return {
        "title": "Track Atlas — music pattern clusters from numeric features",
        "description": (
            "K-means clusters of tracks from nine numeric Spotify audio features "
            "(danceability, energy, loudness, speechiness, acousticness, "
            "instrumentalness, liveness, valence, tempo), fitted on a training "
            "split and evaluated on an artist-disjoint held-out set. Track "
            "attributes only: no audio, lyrics, playback or artwork. Popularity "
            "is excluded from the features."
        ),
        "source": (
            "Maharshi Pandya, Spotify Tracks Dataset (Kaggle), public tabular "
            "snapshot; numeric features and catalog metadata only."
        ),
        "source_url": SOURCE_URL,
        "snapshot": (
            f"Kaggle dataset version 1 published 2022-10-22; "
            f"{prov['rows_used']} validated tracks after deduplication and "
            f"range checks from {prov['rows_raw']} raw rows, "
            f"{prov['genres']} genres; train {prov['train_tracks']} tracks / "
            f"{prov['train_artists']} artists, artist-disjoint test "
            f"{prov['test_tracks']} tracks / {prov['test_artists']} artists."
        ),
        "methods": [
            "Deduplicate by track_id; drop rows with missing metadata or features "
            "outside documented ranges; popularity never used as a feature.",
            "Artist-disjoint split: a track is in the 20% test set when "
            "SHA-256(primary artist) mod 100 < 20, so no artist appears in both "
            "train and test.",
            "StandardScaler, PCA and KMeans (k=2..8, seed 0, n_init=10) are fitted "
            "on train only; test tracks take their nearest train centroid.",
            "Quality is measured on held-out tracks: silhouette versus a "
            "random-label baseline, seed stability (ARI between seeds 0 and 42 "
            "on train), and cluster sizes.",
            "Points and cluster profiles come from a deterministic held-out sample "
            "of at most 48 tracks per genre, capped at 1500 points; the "
            "genre-profile chart uses full test-set means.",
        ],
        "controls": [
            {
                "key": "genre",
                "label": "Genre filter (held-out sample)",
                "type": "select",
                "default": DEFAULTS["genre"],
                "options": genre_options,
            },
            {
                "key": "cluster_count",
                "label": "Clusters (k)",
                "type": "range",
                "default": DEFAULTS["cluster_count"],
                "min": 2,
                "max": 8,
                "step": 1,
                "unit": "clusters",
            },
            {
                "key": "x_feature",
                "label": "Horizontal feature / chart profile feature",
                "type": "select",
                "default": DEFAULTS["x_feature"],
                "options": _feature_options(),
            },
            {
                "key": "y_feature",
                "label": "Vertical feature",
                "type": "select",
                "default": DEFAULTS["y_feature"],
                "options": _feature_options(),
            },
        ],
    }


def _validate(params: dict | None) -> dict:
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise ValueError("params must be a dict")
    merged = dict(DEFAULTS)
    for key in DEFAULTS:
        if key in params and params[key] is not None:
            merged[key] = params[key]

    artifact = _load_artifact()
    genre = merged["genre"]
    if not isinstance(genre, str) or (genre != "all" and genre not in artifact["genre_profiles"]):
        raise ValueError(f"unknown genre: {genre!r}")

    for key in ("x_feature", "y_feature"):
        if merged[key] not in FEATURES:
            raise ValueError(f"unknown feature for {key}: {merged[key]!r}")
    if merged["x_feature"] == merged["y_feature"]:
        raise ValueError("x_feature and y_feature must be different features")

    raw_k = merged["cluster_count"]
    if isinstance(raw_k, bool) or not isinstance(raw_k, (int, float)):
        raise ValueError(f"cluster_count must be a number, got {raw_k!r}")
    if float(raw_k) != int(raw_k):
        raise ValueError(f"cluster_count must be an integer, got {raw_k!r}")
    k = int(raw_k)
    if not 2 <= k <= 8:
        raise ValueError(f"cluster_count must be between 2 and 8, got {k}")
    merged["cluster_count"] = k
    return merged


def _finite(value: float | None, digits: int = 4) -> float | None:
    if value is None or not np.isfinite(value):
        return None
    return round(float(value), digits)


def _silhouette(sample: list[dict], k: int, artifact: dict) -> tuple[float | None, float | None]:
    rows = sample[:SILHOUETTE_CAP]
    if len(rows) < 10:
        return None, None
    labels = np.array([r["c"][str(k)] for r in rows], dtype=int)
    present, counts = np.unique(labels, return_counts=True)
    if len(present) < 2 or int(counts.min()) < 2:
        return None, None
    means = np.array(artifact["scaler"]["mean"], dtype=float)
    scales = np.array(artifact["scaler"]["scale"], dtype=float)
    matrix = (np.array([r["f"] for r in rows], dtype=float) - means) / scales
    score = float(silhouette_score(matrix, labels))
    shuffled = labels.copy()
    np.random.default_rng(123).shuffle(shuffled)
    baseline = float(silhouette_score(matrix, shuffled))
    return _finite(score), _finite(baseline)


def analyze(params: dict | None = None) -> dict:
    cfg = _validate(params)
    artifact = _load_artifact()
    prov = artifact["provenance"]
    models = artifact["models"]
    k = cfg["cluster_count"]
    model = models[str(k)]
    genre = cfg["genre"]
    x_feature, y_feature = cfg["x_feature"], cfg["y_feature"]
    xi, yi = FEATURES.index(x_feature), FEATURES.index(y_feature)
    unit = UNITS.get(x_feature, "index 0-1")

    sample = artifact["sample"]
    subset = sample if genre == "all" else [r for r in sample if r["g"] == genre]
    shown = subset[:POINTS_CAP]

    def label_of(r: dict) -> str:
        suffix = f" ({r['g']})"
        text = f"{r['a']} — {r['t']}{suffix}"
        if len(text) <= 90:
            return text
        head = f"{r['a']} — {r['t']}"
        return head[: 90 - len(suffix)] + suffix

    points = [
        {
            "x": _finite(r["f"][xi]),
            "y": _finite(r["f"][yi]),
            "group": f"C{int(r['c'][str(k)]) + 1}",
            "label": label_of(r),
        }
        for r in shown
    ]
    pca_points = [
        {
            "x": _finite(r["pca"][0]),
            "y": _finite(r["pca"][1]),
            "group": f"C{int(r['c'][str(k)]) + 1}",
            "label": label_of(r),
        }
        for r in shown
    ]

    # Cluster profile rows over the filtered held-out sample.
    rows: list[dict] = []
    clusters_present = sorted({int(r["c"][str(k)]) for r in subset})
    for c in clusters_present:
        members = [r for r in subset if int(r["c"][str(k)]) == c]
        matrix = np.array([r["f"] for r in members], dtype=float)
        means = matrix.mean(axis=0)
        top_genre = Counter(r["g"] for r in members).most_common(1)[0][0]
        row = {
            "Cluster": f"C{c + 1}",
            "Tracks (held-out sample)": len(members),
            "Share %": _finite(100.0 * len(members) / len(subset), 2) if subset else None,
            "Artists": len({r["a"] for r in members}),
            "Top genre": top_genre,
        }
        for j, feature in enumerate(FEATURES):
            row[f"Mean {feature}"] = _finite(means[j])
        rows.append(row)

    # Comparative genre profiles: genre mean of x_feature vs overall test mean.
    top_genres = sorted(
        artifact["genre_profiles"].items(),
        key=lambda item: -item[1]["test_tracks"],
    )[:CHART_GENRES]
    overall = float(artifact["global_test_means"][x_feature])
    chart_points = [
        {
            "x": g,
            "a": _finite(info["means"][x_feature]),
            "b": _finite(overall),
        }
        for g, info in top_genres
    ]
    chart = {
        "title": f"Mean {x_feature} by genre vs overall test mean",
        "unit": unit,
        "a": f"Mean {x_feature} by genre (full test set)",
        "b": "Overall mean (full test set)",
        "points": chart_points,
    }

    silhouette, random_baseline = _silhouette(subset, k, artifact)
    largest_share = None
    if rows:
        largest = max(rows, key=lambda r: r["Tracks (held-out sample)"])
        largest_share = largest["Share %"]
    metrics = [
        {
            "label": "Silhouette (held-out sample)",
            "value": silhouette,
            "unit": "score",
            "detail": (
                f"Random-label baseline on the same sample: {random_baseline}; "
                f"full artist-disjoint test silhouette {model['silhouette_test']} "
                f"vs random {model['silhouette_random_baseline']} "
                f"(k={k}, computed on {model['silhouette_eval_tracks']} test tracks)."
                if silhouette is not None
                else "Undefined: fewer than two clusters with at least two tracks in this subset."
            ),
        },
        {
            "label": "Seed stability (ARI)",
            "value": _finite(model["seed_stability_ari"]),
            "unit": "ARI",
            "detail": (
                "Adjusted Rand index between KMeans seeds 0 and 42 fitted on the "
                f"training split ({prov['train_tracks']} tracks); 1.0 means identical "
                "partitions. Random partitions score near 0."
            ),
        },
        {
            "label": "Largest cluster share",
            "value": _finite(largest_share, 2),
            "unit": "%",
            "detail": (
                f"In the filtered held-out sample; equal clusters would each hold "
                f"{100.0 / k:.1f}%. Full test largest cluster share: "
                f"{100.0 * max(model['cluster_sizes_test']) / prov['test_tracks']:.1f}%."
                if largest_share is not None
                else "Undefined: no held-out sample tracks for this selection."
            ),
        },
        {
            "label": "Held-out tracks analysed",
            "value": len(subset),
            "unit": "tracks",
            "detail": (
                f"Deterministic artist-disjoint held-out sample (at most "
                f"{prov['sample_per_genre_cap']} per genre) from the full test set of "
                f"{prov['test_tracks']} tracks by {prov['test_artists']} artists who "
                f"never appear in training; {len(points)} points shown (cap {POINTS_CAP})."
            ),
        },
    ]

    note = (
        "Numeric Spotify features and catalog metadata only; popularity, audio, "
        "lyrics and artwork are excluded throughout. Points/profiles use the "
        "artist-disjoint held-out sample (silhouette capped at 800 tracks); the "
        f"chart uses full test-set genre means for {x_feature} (unit: {unit}). "
        "Clusters are geometric groups in scaled feature space, not genres."
        if subset
        else "No held-out sample tracks match this selection; chart still shows "
        "full test-set genre profiles."
    )

    return {
        "metrics": metrics,
        "chart": chart,
        "rows": rows,
        "note": note,
        "extra": {
            "points": points,
            "pca_points": pca_points,
            "centroids_pca": [
                {
                    "x": _finite(c[0]),
                    "y": _finite(c[1]),
                    "group": f"C{i + 1}",
                    "label": f"Cluster C{i + 1} centroid (train fit, PCA space)",
                }
                for i, c in enumerate(model["centroids_pca"])
            ],
            "model": {
                "k": k,
                "features": FEATURES,
                "pca_explained_variance_ratio": artifact["pca"]["explained_variance_ratio"],
                "silhouette_test_full": model["silhouette_test"],
                "silhouette_random_baseline_full": model["silhouette_random_baseline"],
                "seed_stability_ari": model["seed_stability_ari"],
                "cluster_sizes_test": model["cluster_sizes_test"],
                "inertia_train_mean": model["inertia_train_mean"],
            },
            "genre_filter": genre,
            "x_feature": x_feature,
            "y_feature": y_feature,
            "sample_tracks": len(subset),
        },
    }
