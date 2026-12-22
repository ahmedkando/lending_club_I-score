""" reduce the CSV, define the target and freeze chronological splits."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from credit_scoring.data import reduce_csv_to_parquet, sha256_file, write_json 
from credit_scoring.features import FEATURES, add_features, feature_dictionary 
from credit_scoring.splits import chronological_split, split_manifest 
from credit_scoring.targets import build_eligible 
from credit_scoring.transforms import clean_loans 
from credit_scoring.validation import DataValidationError, assert_no_leakage 


def main(root: Path = ROOT) -> None:
    config_path = root / "configs" / "experiment.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    selected = root / "data" / "interim" / "loan_selected.parquet"
    tables = root / "artifacts" / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    source = reduce_csv_to_parquet(
        root / config["raw_csv"], selected, chunk_size=config["chunk_size"]
    )
    source["path"] = config["raw_csv"]
    write_json(root / "data" / "raw" / "manifest.json", source)

    loans = clean_loans(pd.read_parquet(selected))
    loans["loan_status"].fillna("(missing)").value_counts().rename_axis(
        "loan_status").reset_index(name="loans").to_csv(
        tables / "loan_status_counts.csv", index=False)

    latest = source["latest_payment_month"]
    if latest and pd.Timestamp(latest) > pd.Timestamp(config["observation_cutoff"]):
        raise DataValidationError(
            f"Data has payments up to {latest}; update observation_cutoff in the config")

    eligible, flow = build_eligible(
        add_features(loans),
        cutoff=config["observation_cutoff"],
        buffer_months=config["maturity_buffer_months"],
        terms=config["terms"],
        application_types=config["application_types"],
    )
    flow.to_csv(tables / "eligibility_flow.csv", index=False)

    features = list(FEATURES)
    assert_no_leakage(features)
    eligible = eligible[["row_id", "issue_d", "target"] + features]
    eligible.to_parquet(root / "data" / "interim" / "loan_eligible.parquet", index=False)

    parts = chronological_split(eligible, **config["split"])
    processed = root / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    exports = root / "data" / "exports"          # CSV copies for sharing
    exports.mkdir(parents=True, exist_ok=True)
    for name, part in parts.items():
        part.to_parquet(processed / f"{name}.parquet", index=False)
        part.to_csv(exports / f"{name}.csv", index=False, date_format="%Y-%m-%d")

    write_json(root / "artifacts" / "split_manifest.json", {
        "config_sha256": sha256_file(config_path),
        "raw_sha256": source["sha256"],
        "observation_cutoff": config["observation_cutoff"],
        "maturity_buffer_months": config["maturity_buffer_months"],
        "splits": split_manifest(parts),
    })

    quality = pd.DataFrame({"feature": features})
    for name, part in parts.items():
        quality[f"{name}_missing_rate"] = [part[f].isna().mean() for f in features]
    quality.to_csv(tables / "data_quality.csv", index=False)
    feature_dictionary(parts["train"]).to_csv(
        root / "artifacts" / "feature_dictionary.csv", index=False)

    duplicates = int(loans.drop(columns="row_id").duplicated().sum())
    print(f"rows read: {source['rows']:,}; identical selected-column rows: {duplicates:,}")
    print(flow.to_string(index=False))
    print(pd.DataFrame(split_manifest(parts)).T.to_string())
    print(f"CSV copies written to: {exports}")


if __name__ == "__main__":
    main()