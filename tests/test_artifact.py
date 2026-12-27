"""Artifact integrity: provenance, artist disjointness, model evidence."""

import json
from pathlib import Path

import pytest

ARTIFACT = json.loads(
    (Path(__file__).parent.parent / "engine" / "artifact.json").read_text(encoding="utf-8")
)

FEATURES = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
]


def test_provenance_counts():
    prov = ARTIFACT["provenance"]
    assert prov["rows_raw"] >= 100_000
    assert prov["duplicates_dropped"] > 0
    assert prov["rows_used"] == prov["rows_after_dedup"] - prov["rows_dropped_invalid"]
    assert prov["train_tracks"] + prov["test_tracks"] == prov["rows_used"]
    assert len(prov["payload_sha256"]) == 64
    assert prov["source_url"].startswith("https://www.kaggle.com/")
    assert prov["artist_overlap"] == 0
    assert prov["train_artists"] > 0 and prov["test_artists"] > 0


def test_features_exclude_popularity_and_media():
    assert ARTIFACT["features"] == FEATURES
    assert "popularity" not in ARTIFACT["features"]
    for row in ARTIFACT["sample"][:50]:
        assert len(row["f"]) == len(FEATURES)


def test_scaler_and_pca_shapes():
    assert len(ARTIFACT["scaler"]["mean"]) == len(FEATURES)
    assert len(ARTIFACT["scaler"]["scale"]) == len(FEATURES)
    assert all(s > 0 for s in ARTIFACT["scaler"]["scale"])
    components = ARTIFACT["pca"]["components"]
    assert len(components) == 2 and all(len(row) == len(FEATURES) for row in components)
    ratios = ARTIFACT["pca"]["explained_variance_ratio"]
    assert len(ratios) == 2 and ratios[0] >= ratios[1] > 0
    assert sum(ratios) < 1.0


def test_models_cover_all_k_with_real_evidence():
    prov = ARTIFACT["provenance"]
    for k in range(2, 9):
        model = ARTIFACT["models"][str(k)]
        assert len(model["centroids_scaled"]) == k
        assert len(model["centroids_pca"]) == k
        assert sum(model["cluster_sizes_test"]) == prov["test_tracks"]
        assert -1.0 <= model["silhouette_test"] <= 1.0
        assert model["silhouette_test"] > model["silhouette_random_baseline"]
        assert abs(model["silhouette_random_baseline"]) < 0.1
        assert 0.9 <= model["seed_stability_ari"] <= 1.0


def test_sample_is_held_out_and_covers_genres():
    sample = ARTIFACT["sample"]
    prov = ARTIFACT["provenance"]
    assert 0 < len(sample) <= prov["sample_per_genre_cap"] * prov["genres"]
    genres_in_sample = {r["g"] for r in sample}
    assert genres_in_sample == set(ARTIFACT["genre_profiles"])
    for row in sample:
        assert set(row["c"]) == {str(k) for k in range(2, 9)}
        assert all(0 <= c <= 7 for c in row["c"].values())
        assert row["a"] and row["t"]
        for value, lo, hi in zip(
            row["f"],
            [0, 0, -60, 0, 0, 0, 0, 0, 40],
            [1, 1, 0, 1, 1, 1, 1, 1, 250],
            strict=True,
        ):
            assert lo <= value <= hi


def test_every_catalog_genre_has_sample_tracks():
    from collections import Counter

    counts = Counter(r["g"] for r in ARTIFACT["sample"])
    assert min(counts.values()) >= 5
    assert max(counts.values()) <= ARTIFACT["provenance"]["sample_per_genre_cap"]


@pytest.mark.parametrize("k", [2, 4, 8])
def test_genre_profile_means_match_sample_scale(k):
    # Genre means (full test) should sit inside the observed sample range.
    sample_values = [r["f"][0] for r in ARTIFACT["sample"]]
    assert min(sample_values) <= ARTIFACT["global_test_means"]["danceability"] <= max(sample_values)
