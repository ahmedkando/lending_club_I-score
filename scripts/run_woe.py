""" fit WOE on training loans, then apply the same bins to every split."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from credit_scoring.features import CATEGORICAL_FEATURES, FEATURES  # noqa: E402
from credit_scoring.woe import WOEBinner  # noqa: E402


def main(root: Path = ROOT) -> None:
    config = yaml.safe_load(
        (root / "configs" / "experiment.yaml").read_text(encoding="utf-8-sig"))
    processed = root / "data" / "processed"
    exports = root / "data" / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    train = pd.read_parquet(processed / "train.parquet")

    binner = WOEBinner(**config["woe"]).fit(
        train, train["target"], list(FEATURES), CATEGORICAL_FEATURES)
    binner.save(root / "artifacts" / "models" / "woe_bins.json")
    (root / "artifacts" / "tables").mkdir(parents=True, exist_ok=True)
    binner.tables().to_csv(root / "artifacts" / "tables" / "woe_tables.csv", index=False)

    for name in ("train", "validation", "test"):
        part = pd.read_parquet(processed / f"{name}.parquet")
        output = pd.concat(
            [part[["row_id", "issue_d", "target"]], binner.transform(part)], axis=1)
        output.to_parquet(processed / f"{name}_woe.parquet", index=False)
        output.to_csv(exports / f"{name}_woe.csv", index=False, date_format="%Y-%m-%d")
        print(f"{name}: {len(output):,} rows, {len(binner.rules)} WOE features")


if __name__ == "__main__":
    main()