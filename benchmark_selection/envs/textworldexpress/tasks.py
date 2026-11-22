"""Task metadata for TextWorldExpress benchmarks."""
from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any


SUPPORTED_GAMES = [
    "coin",
    "cookingworld",
    "twc",
    "mapreader",
    "arithmetic",
    "sorting",
    "simonsays",
    "peckingorder",
]


DEFAULT_GAME_PARAMS = {
    "coin": "numLocations=5,numDistractorItems=1,includeDoors=1,limitInventorySize=1",
    "cookingworld": "",
    "twc": "",
    "mapreader": "",
    "arithmetic": "",
    "sorting": "",
    "simonsays": "",
    "peckingorder": "",
}


def normalize_game_names(game_names: str | Iterable[str] | None, fallback: str = "coin") -> list[str]:
    """Return normalized TextWorldExpress game names from config/CLI values."""

    raw: list[str]
    if game_names is None:
        raw = [fallback]
    elif isinstance(game_names, str):
        text = game_names.strip()
        if not text:
            raw = [fallback]
        elif text.startswith("["):
            parsed = json.loads(text)
            raw = [str(item).strip() for item in parsed]
        else:
            raw = [part.strip() for part in text.split(",")]
    else:
        raw = [str(item).strip() for item in game_names]
    names = [name for name in raw if name]
    return names or [fallback]


def parse_game_params_by_name(value: Any) -> dict[str, str]:
    """Parse optional per-game params from a dict or JSON string."""

    if not value:
        return {}
    if isinstance(value, dict):
        return {str(key): str(val) for key, val in value.items()}
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return {}
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("game_params_by_name must be a JSON object")
        return {str(key): str(val) for key, val in parsed.items()}
    raise TypeError(f"Unsupported game_params_by_name type: {type(value).__name__}")


def default_game_params(game_name: str, fallback: str = "") -> str:
    return DEFAULT_GAME_PARAMS.get(str(game_name), fallback)


def task_description_fallback(game_name: str) -> str:
    return f"Complete the TextWorldExpress '{game_name}' task as efficiently as possible."
