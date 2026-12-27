"""Repeatable build: python -m engine.build [--force-download]

Downloads (Kaggle ZIP, then the identical public mirror) or reuses the
validated cache in data/raw/, validates and deduplicates the table, refits
scaling/PCA/KMeans on the training split, evaluates on the artist-disjoint
test split, and writes the compact derived artifact to engine/artifact.json.
Raw CSV data stays in the ignored data/raw/ directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from engine.ingest import fetch_raw_csv, load_tracks, split_by_artist
from engine.train import FEATURES, K_VALUES, artifact_path, build_artifact

SNAPSHOT = "Kaggle dataset version 1, published 2022-10-22 (Maharshi Pandya)"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    raw_path = Path("data/raw/dataset.csv")
    payload, origin = fetch_raw_csv(raw_path, force=args.force_download)
    digest = hashlib.sha256(payload).hexdigest()
    print(f"source: {origin} ({len(payload)} bytes, sha256 {digest[:16]}...)")

    frame, report = load_tracks(payload)
    print(
        f"rows raw={report.rows_raw} after_dedup={report.rows_after_dedup} "
        f"duplicates_dropped={report.duplicates_dropped} "
        f"invalid_dropped={report.rows_dropped_invalid} used={len(frame)}"
    )
    train, test = split_by_artist(frame)
    print(
        f"artist-disjoint split: train={len(train)} tracks "
        f"({train['artist_key'].nunique()} artists), test={len(test)} tracks "
        f"({test['artist_key'].nunique()} artists), "
        f"overlap={len(set(train['artist_key']) & set(test['artist_key']))}"
    )

    artifact = build_artifact(
        frame, report, payload_sha256=digest, origin=origin, snapshot=SNAPSHOT
    )
    out = artifact_path()
    out.write_text(json.dumps(artifact, ensure_ascii=False), encoding="utf-8")
    prov = artifact["provenance"]
    print(
        f"artifact: {out} ({out.stat().st_size / 1e6:.2f} MB), "
        f"sample={prov['sample_tracks']} tracks, genres={prov['genres']}"
    )
    print(f"features: {', '.join(FEATURES)}")
    print(
        "PCA explained variance (train): "
        + ", ".join(str(v) for v in artifact["pca"]["explained_variance_ratio"])
    )
    for k in K_VALUES:
        m = artifact["models"][str(k)]
        print(
            f"k={k}: silhouette_test={m['silhouette_test']} "
            f"random={m['silhouette_random_baseline']} "
            f"seed_ARI={m['seed_stability_ari']} sizes={m['cluster_sizes_test']}"
        )
    print("top feature correlations (test):")
    for pair in artifact["eda"]["top_feature_correlations"]:
        print(f"  {pair['pair']}: {pair['correlation']}")


if __name__ == "__main__":
    main()
