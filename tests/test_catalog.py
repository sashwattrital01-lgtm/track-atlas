import engine


def test_catalog_schema():
    cat = engine.catalog()
    assert set(cat) == {
        "title",
        "description",
        "source",
        "source_url",
        "snapshot",
        "methods",
        "controls",
    }
    for key in ("title", "description", "source", "source_url", "snapshot"):
        assert isinstance(cat[key], str) and cat[key].strip()
    assert cat["source_url"].startswith("https://www.kaggle.com/datasets/maharshipandya/")
    assert isinstance(cat["methods"], list) and len(cat["methods"]) >= 3
    assert all(isinstance(m, str) and m for m in cat["methods"])
    assert "2022" in cat["snapshot"]


def test_catalog_controls():
    controls = engine.catalog()["controls"]
    assert 3 <= len(controls) <= 6
    keys = [c["key"] for c in controls]
    assert keys == ["genre", "cluster_count", "x_feature", "y_feature"]
    for control in controls:
        assert set(control) >= {"key", "label", "type", "default"}
        if control["type"] == "select":
            options = control["options"]
            assert options
            assert all(isinstance(o["value"], str) and isinstance(o["label"], str) for o in options)
            assert control["default"] in {o["value"] for o in options}
        elif control["type"] == "range":
            assert control["min"] < control["max"]
            assert control["min"] <= control["default"] <= control["max"]
        else:  # pragma: no cover - no other control types are used
            raise AssertionError(control["type"])
    genre_options = controls[0]["options"]
    assert genre_options[0]["value"] == "all"
    assert len(genre_options) > 50  # real genre list from the data, not a stub
