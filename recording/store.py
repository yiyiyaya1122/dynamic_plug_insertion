"""JSON and NPZ run directories."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def write_json(path: Path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_streams(path: Path, rows: list[dict]):
    columns = {key: [row[key] for row in rows] for key in rows[0]}
    arrays = {}
    for key, values in columns.items():
        if isinstance(values[0], str):
            arrays[key] = np.asarray(values)
            continue
        arrays[key] = np.asarray(values, dtype=float)
    np.savez_compressed(path, **arrays)
    return arrays
