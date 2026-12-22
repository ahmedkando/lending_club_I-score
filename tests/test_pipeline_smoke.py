"""End to end on SYNTHETIC loans; it checks the code, not any credit finding."""

import shutil

import numpy as np
import pandas as pd
from conftest import ROOT

import build_dataset
import run_woe
from credit_scoring.data import AUDIT_COLUMN, NUMERIC_COLUMNS


def test_pipeline_runs(tmp_path) -> None:
    rng = np.random.default_rng(0)
    n = 6000
    raw = pd.DataFrame({c: rng.integers(0, 40, n).astype(float) for c in NUMERIC_COLUMNS})
    months = pd.date_range("2012-08-01", "2015-12-01", freq="MS")
    raw["issue_d"] = rng.choice(months.strftime("%b-%Y"), n)
    raw["earliest_cr_line"] = "Apr-2001"
    raw["term"] = " 36 months"
    raw["loan_status"] = rng.choice(["Fully Paid", "Charged Off"], n, p=[0.85, 0.15])
    raw["application_type"] = "Individual"
    raw["emp_length"] = "10+ years"
    raw["home_ownership"] = rng.choice(["RENT", "MORTGAGE"], n)
    raw["verification_status"] = "Not Verified"
    raw[AUDIT_COLUMN] = "Feb-2019"

    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    (tmp_path / "data" / "raw").mkdir(parents=True)
    raw.to_csv(tmp_path / "data" / "raw" / "loan.csv", index=False)

    build_dataset.main(tmp_path)
    run_woe.main(tmp_path)

    result = pd.read_parquet(tmp_path / "data" / "processed" / "test_woe.parquet")
    assert not result.filter(like="_woe").isna().any().any()
