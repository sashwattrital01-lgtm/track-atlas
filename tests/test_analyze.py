import math

import pytest

import engine


def assert_finite(obj):
    if isinstance(obj, float):
        assert math.isfinite(obj)
    elif isinstance(obj, dict):
        for value in obj.values():
            assert_finite(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            assert_finite(value)


def test_analyze_default_schema():
    result = engine.analyze({})
    assert set(result) == {"metrics", "chart", "rows", "note", "extra"}
    assert_finite(result)

    assert len(result["metrics"]) == 4
    for metric in result["metrics"]:
        assert set(metric) == {"label", "value", "unit", "detail"}
        assert isinstance(metric["label"], str)
        assert isinstance(metric["unit"], str)
        assert isinstance(metric["detail"], str) and metric["detail"]
        assert metric["value"] is None or isinstance(metric["value"], (int, float))

    chart = result["chart"]
    assert set(chart) == {"title", "unit", "a", "b", "points"}
    assert 12 <= len(chart["points"]) <= 500
    for point in chart["points"]:
        assert set(point) == {"x", "a", "b"}
        assert isinstance(point["x"], str)

    assert isinstance(result["rows"], list) and result["rows"]
    row_keys = set(result["rows"][0])
    for row in result["rows"]:
        assert set(row) == row_keys
        assert all(isinstance(v, (str, int, float)) or v is None for v in row.values())

    assert isinstance(result["note"], str) and "popularity" in result["note"]

    extra = result["extra"]
    assert len(extra["points"]) == 1500  # capped, filled from the real sample
    for point in extra["points"]:
        assert set(point) == {"x", "y", "group", "label"}
        assert isinstance(point["group"], str) and point["group"].startswith("C")
        assert isinstance(point["label"], str) and point["label"]


def test_analyze_is_deterministic():
    assert engine.analyze({}) == engine.analyze({})
    params = {"genre": "rock", "cluster_count": 3, "x_feature": "valence", "y_feature": "tempo"}
    assert engine.analyze(params) == engine.analyze(params)


def test_controls_change_outcome():
    base = engine.analyze({})
    by_k = engine.analyze({"cluster_count": 6})
    assert len(by_k["rows"]) == 6
    assert by_k["extra"]["model"]["k"] == 6
    assert by_k["metrics"][1]["value"] != base["metrics"][1]["value"] or len(by_k["rows"]) != len(
        base["rows"]
    )

    by_genre = engine.analyze({"genre": "rock"})
    assert by_genre["extra"]["sample_tracks"] < base["extra"]["sample_tracks"]
    assert all(p["label"].endswith("(rock)") for p in by_genre["extra"]["points"])

    by_feature = engine.analyze({"x_feature": "tempo", "y_feature": "energy"})
    assert by_feature["chart"]["unit"] == "BPM"
    assert by_feature["chart"]["points"] != base["chart"]["points"]


@pytest.mark.parametrize(
    "params",
    [
        {"x_feature": "energy", "y_feature": "energy"},
        {"cluster_count": 1},
        {"cluster_count": 9},
        {"cluster_count": 2.5},
        {"cluster_count": "four"},
        {"genre": "not-a-genre"},
        {"x_feature": "popularity"},
        {"y_feature": "unknown"},
    ],
)
def test_invalid_params_raise(params):
    with pytest.raises(ValueError):
        engine.analyze(params)


def test_missing_params_use_defaults():
    assert engine.analyze(None) == engine.analyze({})
    assert engine.analyze({"genre": "jazz"})["extra"]["genre_filter"] == "jazz"
