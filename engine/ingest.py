"""Public tabular ingestion for the Spotify tracks attributes dataset.

Only numeric audio features and catalog metadata are used. No audio, lyrics,
playback or artwork is fetched. The Kaggle ZIP is tried first (with optional
KAGGLE_USERNAME / KAGGLE_KEY basic auth from the environment); the identical
public mirror file published by the same dataset owner on Hugging Face is the
unauthenticated fallback. Downloads use short timeouts, bounded retries and a
validate-before-replace cache under data/raw/ so a partial download can never
clobber a good cached file.
"""

from __future__ import annotations

import hashlib
import io
import os
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import httpx
import pandas as pd

SOURCE_URL = "https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset"
KAGGLE_DOWNLOAD_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/maharshipandya/-spotify-tracks-dataset"
)
MIRROR_URL = (
    "https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/main/dataset.csv"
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
UNIT_FEATURES = {"loudness", "tempo"}
REQUIRED_COLUMNS = [
    "track_id",
    "artists",
    "track_name",
    "track_genre",
    *FEATURES,
]
# Spotify documents 0-1 for these seven; loudness is dB and tempo is BPM.
BOUNDS = {
    "danceability": (0.0, 1.0),
    "energy": (0.0, 1.0),
    "loudness": (-60.0, 0.0),
    "speechiness": (0.0, 1.0),
    "acousticness": (0.0, 1.0),
    "instrumentalness": (0.0, 1.0),
    "liveness": (0.0, 1.0),
    "valence": (0.0, 1.0),
    "tempo": (40.0, 250.0),
}


@dataclass
class IngestReport:
    rows_raw: int
    rows_after_dedup: int
    rows_dropped_invalid: int
    duplicates_dropped: int


def _auth() -> httpx.Auth | None:
    username = os.environ.get("KAGGLE_USERNAME", "")
    key = os.environ.get("KAGGLE_KEY", "")
    if username and key:
        return httpx.BasicAuth(username, key)
    return None


def _get_with_retry(url: str, *, attempts: int = 3) -> bytes:
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            with httpx.Client(
                timeout=httpx.Timeout(60.0),
                follow_redirects=True,
                auth=_auth(),
            ) as client:
                response = client.get(url)
                response.raise_for_status()
                return response.content
        except (httpx.HTTPError, OSError) as exc:  # network, timeout, connect
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(2**attempt)
    assert last_error is not None
    raise RuntimeError(f"download failed after retries: {url}") from last_error


def extract_csv_from_zip(payload: bytes) -> bytes:
    try:
        archive = zipfile.ZipFile(io.BytesIO(payload))
    except zipfile.BadZipFile as exc:
        raise ValueError("Kaggle payload is not a ZIP archive") from exc
    candidates = [n for n in archive.namelist() if n.lower().endswith(".csv")]
    if not candidates:
        raise ValueError("Kaggle ZIP contains no CSV member")
    name = max(candidates, key=lambda n: archive.getinfo(n).file_size)
    return archive.read(name)


def validate_csv_bytes(payload: bytes) -> None:
    if len(payload) < 1_000_000:
        raise ValueError(f"CSV payload suspiciously small: {len(payload)} bytes")
    head = payload[:4096].decode("utf-8", errors="ignore")
    first_line = head.splitlines()[0] if head.splitlines() else ""
    missing = [c for c in REQUIRED_COLUMNS if c not in first_line]
    if missing:
        raise ValueError(f"CSV header missing required columns: {missing}")


def fetch_raw_csv(cache_path: Path, *, force: bool = False) -> tuple[bytes, str]:
    """Return (csv_bytes, origin_url), reusing a validated cache when present."""
    if not force and cache_path.exists():
        try:
            payload = cache_path.read_bytes()
            validate_csv_bytes(payload)
            return payload, "cache"
        except (OSError, ValueError):
            pass  # corrupt cache: refetch rather than fail the build

    payload: bytes | None = None
    origin = ""
    last_error: Exception | None = None
    try:
        payload = extract_csv_from_zip(_get_with_retry(KAGGLE_DOWNLOAD_URL))
        origin = KAGGLE_DOWNLOAD_URL
    except (RuntimeError, ValueError) as exc:
        last_error = exc
    if payload is None:
        payload = _get_with_retry(MIRROR_URL)
        origin = MIRROR_URL
    validate_csv_bytes(payload)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".part")
    tmp_path.write_bytes(payload)
    tmp_path.replace(cache_path)
    if last_error is not None and origin == MIRROR_URL:
        print(f"note: Kaggle download unavailable ({last_error}); used public mirror")
    return payload, origin


def load_tracks(payload: bytes) -> tuple[pd.DataFrame, IngestReport]:
    frame = pd.read_csv(io.BytesIO(payload))
    rows_raw = len(frame)
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"dataset missing required columns: {missing}")

    before_dedup = len(frame)
    frame = frame.drop_duplicates(subset="track_id", keep="first")
    duplicates_dropped = before_dedup - len(frame)
    rows_after_dedup = len(frame)

    for col in ("track_id", "artists", "track_name", "track_genre"):
        frame[col] = frame[col].astype("string").str.strip()
    for col in FEATURES:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")

    valid = frame["track_id"].notna() & (frame["track_id"] != "")
    valid &= frame["artists"].notna() & (frame["artists"] != "")
    valid &= frame["track_name"].notna() & (frame["track_name"] != "")
    valid &= frame["track_genre"].notna() & (frame["track_genre"] != "")
    for col in FEATURES:
        lo, hi = BOUNDS[col]
        valid &= frame[col].notna() & frame[col].between(lo, hi)
    dropped_invalid = int((~valid).sum())
    frame = frame.loc[valid].reset_index(drop=True)
    frame["genre"] = frame["track_genre"]
    frame["artist_key"] = frame["artists"].str.split(";").str[0].str.strip().str.lower()
    return frame, IngestReport(
        rows_raw=rows_raw,
        rows_after_dedup=rows_after_dedup,
        rows_dropped_invalid=dropped_invalid,
        duplicates_dropped=int(duplicates_dropped),
    )


def is_test_artist(artist_key: str, test_pct: int = 20) -> bool:
    """Deterministic artist-level split: same primary artist, same side."""
    digest = int(hashlib.sha256(artist_key.encode("utf-8")).hexdigest(), 16)
    return digest % 100 < test_pct


def split_by_artist(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    mask = frame["artist_key"].map(is_test_artist)
    train = frame.loc[~mask].reset_index(drop=True)
    test = frame.loc[mask].reset_index(drop=True)
    overlap = set(train["artist_key"]) & set(test["artist_key"])
    if overlap:
        raise AssertionError(f"artist leakage across split: {sorted(overlap)[:5]}")
    return train, test


def track_order_key(track_id: str) -> str:
    return hashlib.sha256(track_id.encode("utf-8")).hexdigest()
