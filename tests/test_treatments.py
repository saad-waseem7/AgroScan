from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.inference import CLASS_NAMES
from core.treatments import TREATMENTS_PATH, load_treatments


def test_shipped_file_covers_exactly_the_model_classes() -> None:
    assert set(json.loads(TREATMENTS_PATH.read_text("utf-8"))) == set(CLASS_NAMES)
    assert set(load_treatments(CLASS_NAMES)) == set(CLASS_NAMES)


def test_no_antibiotic_advice() -> None:
    text = TREATMENTS_PATH.read_text("utf-8").lower()
    assert "tetracycline" not in text
    assert "streptomycin" not in text


@pytest.mark.parametrize("content", [None, "{broken", "[]", "\udcff"])
def test_unreadable_file_gives_no_entries(tmp_path: Path, content: str | None) -> None:
    path = tmp_path / "t.json"
    if content is not None:
        path.write_bytes(content.encode("utf-8", "surrogateescape"))
    assert load_treatments(["a"], path) == {}


@pytest.mark.parametrize("bad", [None, {}, [], "text"])
def test_bad_entry_is_skipped_not_fatal(tmp_path: Path, bad: object) -> None:
    good = {"biological": ["x"], "organic": ["y"], "cultural": ["z"]}
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"good": good, "bad": bad}))
    assert list(load_treatments(["good", "bad"], path)) == ["good"]


@pytest.mark.parametrize("value", [[], [""], [1], "x"])
def test_field_validation(tmp_path: Path, value: object) -> None:
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"a": {"biological": value, "organic": ["y"], "cultural": ["z"]}}))
    assert load_treatments(["a"], path) == {}
