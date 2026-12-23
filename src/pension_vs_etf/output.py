"""Files written to output/: numbers in plain decimal notation.

Every CSV of this repository writes its numbers the same way: the shortest digits that read back
to the same value, without an exponent (0.00001, not 1e-05; 30000, not 30000.0). Missing values
stay empty.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def format_number(value: float) -> str:
    """A number in plain decimal notation, with the shortest digits that read back exactly."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return np.format_float_positional(value, unique=True, trim="-")


def percent(value: float) -> str:
    """A fraction as a percentage in plain decimal notation, without the sign: 0.0015 is 0.15."""
    return format_number(round(100 * value, 6))


def json_text(value, level: int = 0, flat_lists: bool = False) -> str:
    """JSON indented by two spaces, as `json.dumps(value, indent=2)`, with every float in plain
    decimal notation; with `flat_lists`, a list of numbers takes one line. Refuses NaN and
    infinity, which JSON cannot hold."""
    inner, outer = "  " * (level + 1), "  " * level
    if isinstance(value, dict) and value:
        items = [f"{inner}{json.dumps(str(key))}: {json_text(item, level + 1, flat_lists)}"
                 for key, item in value.items()]
        return "{\n" + ",\n".join(items) + f"\n{outer}}}"
    if isinstance(value, (list, tuple)) and value:
        if flat_lists and all(isinstance(item, (int, float)) for item in value):
            return "[" + ", ".join(json_text(item) for item in value) + "]"
        items = [f"{inner}{json_text(item, level + 1, flat_lists)}" for item in value]
        return "[\n" + ",\n".join(items) + f"\n{outer}]"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"JSON cannot hold {value}")
        return format_number(value)
    return json.dumps(value, allow_nan=False)


def write_json(value, path: Path, flat_lists: bool = False) -> Path:
    """Write JSON with every float in plain decimal notation (see `json_text`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json_text(value, flat_lists=flat_lists) + "\n")
    return path


def write_csv(frame: pd.DataFrame | pd.Series, path: Path, **kwargs) -> Path:
    """Write a table as CSV with every float in plain decimal notation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, float_format=format_number, **kwargs)
    return path
