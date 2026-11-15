"""JSON serialization for public reports."""
from dataclasses import asdict, is_dataclass
from pathlib import Path
import json

import numpy as np


def plain(value):
    """Convert supported numeric and configuration objects to JSON values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return asdict(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write_json(path, record):
    """Write UTF-8 report text without embedding Python-specific objects."""
    Path(path).write_text(
        json.dumps(record, indent=2, ensure_ascii=False, default=plain) + "\n",
        encoding="utf-8",
    )
