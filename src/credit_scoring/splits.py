"""Chronological train/validation/test splits by issue month."""

from __future__ import annotations

import pandas as pd

from .validation import assert_temporal_integrity, validate_modelling_frame


def chronological_split(
    frame: pd.DataFrame,
    *,
    train_start: str,
    train_end: str,
    validation_end: str,
    test_end: str,
) -> dict[str, pd.DataFrame]:
    """Split on whole months without shuffling."""
    start, a, b, c = map(pd.Timestamp, (train_start, train_end, validation_end, test_end))
    issued = frame["issue_d"]
    parts = {
        "train": frame.loc[(issued >= start) & (issued <= a)],
        "validation": frame.loc[(issued > a) & (issued <= b)],
        "test": frame.loc[(issued > b) & (issued <= c)],
    }
    for name, part in parts.items():
        validate_modelling_frame(part, name)
    assert_temporal_integrity(**parts)
    return {name: part.reset_index(drop=True) for name, part in parts.items()}


def split_manifest(parts: dict[str, pd.DataFrame]) -> dict[str, dict[str, object]]:
    return {
        name: {
            "start": part["issue_d"].min().strftime("%Y-%m-%d"),
            "end": part["issue_d"].max().strftime("%Y-%m-%d"),
            "loans": len(part),
            "bad": int(part["target"].sum()),
            "default_rate": round(float(part["target"].mean()), 5),
        }
        for name, part in parts.items()
    }
