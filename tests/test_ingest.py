"""Ingestion validation on a small synthetic CSV (no network in tests)."""

import pandas as pd
import pytest

from engine.ingest import (
    FEATURES,
    extract_csv_from_zip,
    is_test_artist,
    load_tracks,
    split_by_artist,
    validate_csv_bytes,
)

HEADER = "track_id,artists,track_name,track_genre," + ",".join(FEATURES)


def row(track_id="t1", artists="Artist A", name="Song", genre="rock", **overrides):
    values = {
        "danceability": 0.5,
        "energy": 0.6,
        "loudness": -5.0,
        "speechiness": 0.1,
        "acousticness": 0.2,
        "instrumentalness": 0.0,
        "liveness": 0.1,
        "valence": 0.7,
        "tempo": 120.0,
    }
    values.update(overrides)
    fields = [track_id, artists, name, genre] + [str(values[f]) for f in FEATURES]
    return ",".join(fields)


def payload(*rows):
    return ("\n".join([HEADER, *rows]) + "\n").encode()


def test_dedup_and_invalid_rows_dropped():
    data = payload(
        row("t1"),
        row("t1", name="Duplicate id kept out"),
        row("t2", danceability=1.5),  # outside documented 0-1 range
        row("t3", tempo=""),  # missing feature
        row("t4", genre=""),
        row("t5"),
    )
    frame, report = load_tracks(data)
    assert report.rows_raw == 6
    assert report.duplicates_dropped == 1
    assert report.rows_dropped_invalid == 3
    assert list(frame["track_id"]) == ["t1", "t5"]
    assert frame.iloc[0]["track_name"] == "Song"


def test_missing_column_rejected():
    with pytest.raises(ValueError):
        load_tracks(b"track_id,artists\nt1,A\n")


def test_header_validation():
    validate_csv_bytes(payload(row("t1")) + b"x" * 2_000_000)
    with pytest.raises(ValueError):
        validate_csv_bytes(b"too,small\n")


def test_zip_extraction_picks_largest_csv():
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("small.csv", "a,b\n1,2\n")
        archive.writestr("big.csv", payload(row("t9")))
    extracted = extract_csv_from_zip(buffer.getvalue())
    assert b"t9" in extracted


def test_artist_split_is_disjoint_and_deterministic():
    frame = pd.DataFrame(
        {
            "artist_key": ["alpha", "alpha", "beta", "gamma", "delta", "epsilon"] * 20,
        }
    )
    train, test = split_by_artist(frame.assign(track_id=range(len(frame))))
    assert not (set(train["artist_key"]) & set(test["artist_key"]))
    assert len(train) + len(test) == len(frame)
    again_train, again_test = split_by_artist(frame.assign(track_id=range(len(frame))))
    assert list(again_train["artist_key"]) == list(train["artist_key"])
    assert list(again_test["artist_key"]) == list(test["artist_key"])


def test_artist_hash_split_roughly_20_percent():
    fraction = sum(is_test_artist(f"artist-{i}") for i in range(2000)) / 2000
    assert 0.12 < fraction < 0.28
