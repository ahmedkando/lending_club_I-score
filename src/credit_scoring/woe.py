"""Weight of Evidence binning. WOE = ln(good distribution / bad distribution).

Fit on training data only. Missing values get their own bin. IV is left to Person 2
and can be computed from the good_dist, bad_dist and woe columns.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .validation import DataValidationError, assert_no_leakage

MISSING = "Missing"
OTHER = "Other"


def _fine_edges(values: pd.Series, min_count: float) -> list[float]:
    """Right-inclusive cut points such that each bin holds at least min_count rows."""
    counts = values.value_counts().sort_index()
    edges, running, remaining = [], 0, int(counts.sum())
    for value, count in counts.items():
        running += count
        remaining -= count
        if running >= min_count and remaining >= min_count:
            edges.append(float(value))
            running = 0
    return edges


def _make_monotonic(values: pd.Series, target: pd.Series, edges: list[float]) -> list[float]:
    """Merge neighbouring bins until the bad rate moves in one direction."""
    direction = 1 if values.rank().corr(target) >= 0 else -1
    while edges:
        codes = np.searchsorted(edges, values.to_numpy(), side="left")
        rates = target.groupby(codes).mean().to_numpy()
        violations = np.where(np.diff(rates) * direction < 0)[0]
        if not len(violations):
            break
        edges.pop(int(violations[0]))
    return edges


class WOEBinner:
    def __init__(self, *, max_bins: int = 10, min_bin_fraction: float = 0.05,
                 smoothing: float = 0.5, monotonic: bool = True) -> None:
        if smoothing <= 0:
            raise DataValidationError("smoothing must be positive")
        self.max_bins = max_bins
        self.min_bin_fraction = min_bin_fraction
        self.smoothing = smoothing
        self.monotonic = monotonic
        self.rules: dict[str, dict] = {}

    def fit(self, train: pd.DataFrame, target: pd.Series,
            features: list[str], categorical: list[str] = ()) -> "WOEBinner":
        assert_no_leakage(features)
        if not set(target.unique()) == {0, 1}:
            raise DataValidationError("Training target needs both 0 and 1")
        self.rules = {}
        for name in features:
            values = train[name]
            if name in categorical:
                share = values.value_counts(normalize=True)
                rule = {"kind": "categorical",
                        "categories": sorted(share[share >= self.min_bin_fraction].index)}
            else:
                present = values.notna()
                size = max(self.min_bin_fraction, 1 / self.max_bins) * present.sum()
                edges = _fine_edges(values[present], size)
                if self.monotonic and edges:
                    edges = _make_monotonic(values[present], target[present], edges)
                rule = {"kind": "numeric", "edges": edges}
            rule["table"] = self._table(self._assign(values, rule), target, rule)
            self.rules[name] = rule
        return self

    @staticmethod
    def _labels(rule: dict) -> list[str]:
        if rule["kind"] == "categorical":
            return rule["categories"] + [OTHER, MISSING]
        cuts = ["-inf"] + [f"{e:g}" for e in rule["edges"]] + ["inf"]
        labels = [f"({lo}, {hi}]" for lo, hi in zip(cuts[:-1], cuts[1:])]
        return labels + [MISSING]

    def _assign(self, values: pd.Series, rule: dict) -> pd.Series:
        labels = self._labels(rule)
        result = pd.Series(MISSING, index=values.index, dtype=object)
        present = values.notna()
        if rule["kind"] == "categorical":
            kept = values[present]
            result[present] = kept.where(kept.isin(rule["categories"]), OTHER)
        else:
            codes = np.searchsorted(rule["edges"], values[present].to_numpy(), side="left")
            result[present] = np.array(labels, dtype=object)[codes]
        return result

    def _table(self, bins: pd.Series, target: pd.Series, rule: dict) -> list[dict]:
        counts = pd.crosstab(bins, target).reindex(columns=[0, 1], fill_value=0)
        counts = counts.reindex([x for x in self._labels(rule) if x in counts.index])
        k, s = len(counts), self.smoothing
        good_dist = (counts[0] + s) / (counts[0].sum() + s * k)
        bad_dist = (counts[1] + s) / (counts[1].sum() + s * k)
        return [
            {"bin": label, "count": int(row[0] + row[1]), "good": int(row[0]),
             "bad": int(row[1]), "bad_rate": float(row[1] / (row[0] + row[1])),
             "good_dist": float(good_dist[label]), "bad_dist": float(bad_dist[label]),
             "woe": float(np.log(good_dist[label] / bad_dist[label]))}
            for label, row in counts.iterrows()
        ]

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Apply training bins. A bin never seen in training gets WOE 0 (neutral)."""
        if not self.rules:
            raise DataValidationError("WOEBinner must be fitted first")
        columns = {}
        for name, rule in self.rules.items():
            lookup = {row["bin"]: row["woe"] for row in rule["table"]}
            columns[f"{name}_woe"] = (
                self._assign(frame[name], rule).map(lookup).fillna(0.0).astype(float)
            )
        return pd.DataFrame(columns, index=frame.index)

    def tables(self) -> pd.DataFrame:
        return pd.DataFrame(
            [{"feature": n, **row} for n, rule in self.rules.items() for row in rule["table"]]
        )

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.rules, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "WOEBinner":
        binner = cls()
        binner.rules = json.loads(Path(path).read_text(encoding="utf-8"))
        return binner
