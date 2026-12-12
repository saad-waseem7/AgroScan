"""Loading and validation of the treatment recommendations."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

TREATMENTS_PATH = Path(__file__).resolve().parent.parent / "data" / "treatments.json"


@dataclass(frozen=True, slots=True)
class Treatment:
    biological: tuple[str, ...]
    organic: tuple[str, ...]
    cultural: tuple[str, ...]


def _items(entry: object, key: str) -> tuple[str, ...]:
    values = entry.get(key) if isinstance(entry, dict) else None
    if (
        not isinstance(values, list)
        or not values
        or not all(isinstance(value, str) and value.strip() for value in values)
    ):
        raise ValueError(f"'{key}' must be a non-empty list of strings")
    return tuple(values)


def load_treatments(
    class_names: Sequence[str], path: Path = TREATMENTS_PATH
) -> dict[str, Treatment]:
    """Return one validated entry per class.

    A missing or invalid entry is left out and logged, so one bad record does not
    disable diagnosis. The test suite requires the shipped file to be complete.
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        logger.exception("Could not read treatments from %s", path)
        return {}
    if not isinstance(raw, dict):
        logger.error("Treatments file must contain a JSON object")
        return {}

    result: dict[str, Treatment] = {}
    for name in class_names:
        try:
            entry = raw.get(name)
            result[name] = Treatment(
                biological=_items(entry, "biological"),
                organic=_items(entry, "organic"),
                cultural=_items(entry, "cultural"),
            )
        except ValueError as exc:
            logger.error("Invalid treatment entry for %s: %s", name, exc)
    return result
