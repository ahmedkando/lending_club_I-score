"""Unit and smoke tests for Person 3 credit scoring EDA, plotting, and cohort deliverables."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from credit_scoring.cohort_analysis import (
    build_cohort_table,
    build_split_summary,
    detect_date_column,
)
from credit_scoring.feature_audit import (
    ISCORE_CATEGORY_WEIGHTS,
    audit_feature_dictionary,
    compute_descriptive_stats,
)
from credit_scoring.plots import (
    compute_binned_default_rates,
    plot_cohort_trends,
    plot_correlation_heatmap,
    plot_default_rate_by_category,
    plot_loan_status_distribution,
    plot_missing_values,
    plot_numeric_distributions,
    plot_split_summary,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = PROJECT_ROOT / "eda_outputs" / "tables"
FIGURES_DIR = PROJECT_ROOT / "eda_outputs" / "figures"
REPORTS_DIR = PROJECT_ROOT / "reports"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"


@pytest.fixture
def synthetic_loans_df() -> pd.DataFrame:
    """Create a deterministic synthetic loan DataFrame for unit/smoke testing."""
    rng = np.random.default_rng(42)
    n = 240
    dates = pd.date_range("2013-01-01", periods=12, freq="MS")
    issue_d = np.repeat(dates, n // len(dates))
    revol_util = rng.uniform(5.0, 98.0, size=n)
    dti = rng.uniform(2.0, 34.0, size=n)
    annual_inc = rng.lognormal(mean=11.0, sigma=0.5, size=n)
    credit_history_months = rng.integers(48, 360, size=n).astype(float)
    inq_last_6mths = rng.integers(0, 5, size=n).astype(float)
    delinq_2yrs = rng.choice([0.0, 1.0, 2.0, 3.0], size=n, p=[0.8, 0.12, 0.05, 0.03])
    bc_util = np.clip(revol_util + rng.normal(0, 8, size=n), 0, 110)
    revol_bal = rng.lognormal(mean=9.2, sigma=0.7, size=n)
    emp_length_years = rng.choice([0.0, 2.0, 5.0, 10.0, np.nan], size=n, p=[0.1, 0.2, 0.25, 0.35, 0.1])
    home_ownership = rng.choice(["MORTGAGE", "RENT", "OWN"], size=n, p=[0.5, 0.4, 0.1])

    # Inject controlled missingness
    revol_util[0:3] = np.nan
    mths_since_last_delinq = np.where(delinq_2yrs > 0, rng.integers(1, 48, size=n), np.nan)

    # Higher risk for higher utilization and DTI
    logits = -3.2 + 0.02 * np.nan_to_num(revol_util, nan=50.0) + 0.04 * dti
    probs = 1.0 / (1.0 + np.exp(-logits))
    target = (rng.uniform(size=n) < probs).astype(int)
    credit_score = np.round(780 - 300 * probs)

    return pd.DataFrame(
        {
            "row_id": np.arange(1, n + 1),
            "issue_d": issue_d,
            "target": target,
            "revol_util": revol_util,
            "dti": dti,
            "annual_inc": annual_inc,
            "revol_bal": revol_bal,
            "bc_util": bc_util,
            "credit_history_months": credit_history_months,
            "inq_last_6mths": inq_last_6mths,
            "delinq_2yrs": delinq_2yrs,
            "mths_since_last_delinq": mths_since_last_delinq,
            "emp_length_years": emp_length_years,
            "home_ownership": home_ownership,
            "loan_status": np.where(target == 1, "Charged Off", "Fully Paid"),
            "pred_pd": probs,
            "credit_score": credit_score,
        }
    )


# ---------------------------------------------------------------------------
# Unit tests: cohort_analysis.py
# ---------------------------------------------------------------------------


def test_detect_date_column(synthetic_loans_df: pd.DataFrame) -> None:
    assert detect_date_column(synthetic_loans_df) == "issue_d"
    renamed = synthetic_loans_df.rename(columns={"issue_d": "origination_date"})
    assert detect_date_column(renamed) == "origination_date"
    with pytest.raises(KeyError):
        detect_date_column(pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}))


def test_build_cohort_table_monthly_and_quarterly(
    synthetic_loans_df: pd.DataFrame, tmp_path: Path
) -> None:
    out_csv = tmp_path / "cohort_m.csv"
    monthly = build_cohort_table(
        synthetic_loans_df,
        date_col="issue_d",
        target_col="target",
        freq="M",
        save_path=out_csv,
    )
    assert len(monthly) == 12
    assert out_csv.exists() and out_csv.stat().st_size > 0
    assert list(monthly.columns[:6]) == [
        "cohort",
        "cohort_start_date",
        "n_loans",
        "n_defaults",
        "default_rate",
        "default_rate_pct",
    ]
    assert int(monthly["n_loans"].sum()) == len(synthetic_loans_df)
    assert int(monthly["n_defaults"].sum()) == int(synthetic_loans_df["target"].sum())
    assert np.allclose(monthly["default_rate_pct"], monthly["default_rate"] * 100.0)

    quarterly = build_cohort_table(
        synthetic_loans_df,
        date_col="issue_d",
        target_col="target",
        freq="Q",
        pred_pd_col="pred_pd",
        score_col="credit_score",
    )
    assert len(quarterly) == 4
    assert "avg_pred_pd" in quarterly.columns
    assert "avg_credit_score" in quarterly.columns
    assert quarterly["avg_pred_pd"].between(0.0, 1.0).all()
    assert quarterly["avg_credit_score"].notna().all()


def test_build_cohort_table_invalid_freq(synthetic_loans_df: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        build_cohort_table(synthetic_loans_df, date_col="issue_d", target_col="target", freq="W")


def test_build_split_summary(synthetic_loans_df: pd.DataFrame, tmp_path: Path) -> None:
    s1 = synthetic_loans_df.iloc[:80]
    s2 = synthetic_loans_df.iloc[80:160]
    s3 = synthetic_loans_df.iloc[160:]
    out = tmp_path / "splits.csv"
    summary = build_split_summary({"Train": s1, "Validation": s2, "Test": s3}, save_path=out)
    assert len(summary) == 3
    assert np.isclose(summary["share_pct"].sum(), 100.0)
    assert out.exists()


# ---------------------------------------------------------------------------
# Unit tests: feature_audit.py
# ---------------------------------------------------------------------------


def test_feature_audit_and_descriptive_stats(
    synthetic_loans_df: pd.DataFrame, tmp_path: Path
) -> None:
    audit_path = tmp_path / "audit.csv"
    audit = audit_feature_dictionary(synthetic_loans_df, save_path=audit_path)
    assert audit_path.exists()
    assert set(["feature", "iscore_category", "iscore_weight", "missing_pct", "n_unique"]).issubset(
        audit.columns
    )
    assert (audit["present_in_train"]).all()
    assert set(ISCORE_CATEGORY_WEIGHTS.keys()) >= {
        "Payment History",
        "Amounts Owed / Utilization",
        "Length of Credit History",
        "New Credit",
        "Credit Mix",
    }

    stats_path = tmp_path / "desc.csv"
    stats = compute_descriptive_stats(synthetic_loans_df, save_path=stats_path)
    assert stats_path.exists()
    for qcol in ("p01", "p05", "p25", "p50", "p75", "p95", "p99"):
        assert qcol in stats.columns


# ---------------------------------------------------------------------------
# Smoke tests: plots.py (all 7 public plotting functions)
# ---------------------------------------------------------------------------


def test_all_plot_functions_render_and_save_pngs(
    synthetic_loans_df: pd.DataFrame, tmp_path: Path
) -> None:
    split_df = build_split_summary(
        {
            "Train": synthetic_loans_df.iloc[:100],
            "Validation": synthetic_loans_df.iloc[100:170],
            "Test": synthetic_loans_df.iloc[170:],
        }
    )
    p1 = tmp_path / "split.png"
    fig = plot_split_summary(split_df, save_path=p1, dpi=100)
    plt.close(fig)
    assert p1.exists() and p1.stat().st_size > 1000

    p2 = tmp_path / "status.png"
    fig = plot_loan_status_distribution(synthetic_loans_df, status_col="loan_status", save_path=p2, dpi=100)
    plt.close(fig)
    assert p2.exists() and p2.stat().st_size > 1000

    # Also test graceful fallback when loan_status column is absent
    p2b = tmp_path / "status_fallback.png"
    fig = plot_loan_status_distribution(
        synthetic_loans_df.drop(columns=["loan_status"]),
        status_col="loan_status",
        save_path=p2b,
        dpi=100,
    )
    plt.close(fig)
    assert p2b.exists() and p2b.stat().st_size > 1000

    p3 = tmp_path / "missing.png"
    fig = plot_missing_values(synthetic_loans_df, save_path=p3, dpi=100)
    plt.close(fig)
    assert p3.exists() and p3.stat().st_size > 1000

    p4 = tmp_path / "dists.png"
    fig = plot_numeric_distributions(
        synthetic_loans_df,
        features=["annual_inc", "dti", "revol_util", "revol_bal"],
        save_path=p4,
        dpi=100,
    )
    plt.close(fig)
    assert p4.exists() and p4.stat().st_size > 1000

    p5 = tmp_path / "corr.png"
    fig = plot_correlation_heatmap(
        synthetic_loans_df,
        features=["annual_inc", "dti", "revol_util", "bc_util", "credit_history_months"],
        save_path=p5,
        dpi=100,
    )
    plt.close(fig)
    assert p5.exists() and p5.stat().st_size > 1000

    p6 = tmp_path / "binned.png"
    fig, tbl = plot_default_rate_by_category(
        synthetic_loans_df,
        feature="revol_util",
        bins=[0, 25, 50, 75, 100],
        labels=["0-25%", "25-50%", "50-75%", "75-100%"],
        include_missing=True,
        save_path=p6,
        dpi=100,
    )
    plt.close(fig)
    assert p6.exists() and p6.stat().st_size > 1000
    assert int(tbl["n_loans"].sum()) == len(synthetic_loans_df)

    # Cohort trends WITH optional avg_pred_pd and avg_credit_score (Person 2 hook)
    cohort_df = build_cohort_table(
        synthetic_loans_df,
        date_col="issue_d",
        target_col="target",
        freq="M",
        pred_pd_col="pred_pd",
        score_col="credit_score",
    )
    p7 = tmp_path / "cohort_scored.png"
    fig = plot_cohort_trends(
        cohort_df,
        freq_label="Monthly",
        split_boundaries=[("2013-07", "Midyear")],
        save_path=p7,
        dpi=100,
    )
    plt.close(fig)
    assert p7.exists() and p7.stat().st_size > 1000


def test_compute_binned_default_rates_categorical(synthetic_loans_df: pd.DataFrame) -> None:
    tbl = compute_binned_default_rates(
        synthetic_loans_df,
        feature="home_ownership",
        labels=["MORTGAGE", "OWN", "RENT"],
    )
    assert list(tbl["bin"]) == ["MORTGAGE", "OWN", "RENT"]
    assert int(tbl["n_loans"].sum()) == len(synthetic_loans_df)


# ---------------------------------------------------------------------------
# End-to-end deliverable verification tests (generated CSVs, PNGs, reports)
# ---------------------------------------------------------------------------


EXPECTED_TABLES = [
    "split_summary.csv",
    "feature_dictionary_audited.csv",
    "data_quality_train.csv",
    "descriptive_stats_train.csv",
    "correlation_matrix_train.csv",
    "high_correlation_pairs_train.csv",
    "default_rate_by_category_train.csv",
    "cohort_monthly.csv",
    "cohort_quarterly.csv",
]

EXPECTED_FIGURES = [
    "01_split_summary.png",
    "02_terminal_outcome_distribution.png",
    "03_missing_values_train.png",
    "04_numeric_distributions_train.png",
    "05_correlation_heatmap_train.png",
    "06_default_rate_revol_util.png",
    "07_default_rate_dti.png",
    "08_default_rate_inq_last_6mths.png",
    "09_default_rate_delinq_2yrs.png",
    "10_default_rate_annual_inc.png",
    "11_default_rate_credit_history_months.png",
    "12_default_rate_emp_length_years.png",
    "13_default_rate_home_ownership.png",
    "14_cohort_monthly_trends.png",
    "15_cohort_quarterly_trends.png",
]


@pytest.mark.parametrize("filename", EXPECTED_TABLES)
def test_generated_tables_exist_and_non_empty(filename: str) -> None:
    path = TABLES_DIR / filename
    assert path.exists(), f"Missing expected table: {path}"
    assert path.stat().st_size > 0, f"Empty table file: {path}"
    df = pd.read_csv(path)
    assert len(df) > 0, f"CSV has zero rows: {path}"


@pytest.mark.parametrize("filename", EXPECTED_FIGURES)
def test_generated_figures_exist_and_non_empty(filename: str) -> None:
    path = FIGURES_DIR / filename
    assert path.exists(), f"Missing expected figure: {path}"
    assert path.stat().st_size > 10_000, f"Figure unexpectedly small: {path}"


def test_generated_reports_and_executed_notebook_exist() -> None:
    nb_path = NOTEBOOKS_DIR / "01_data_audit_and_eda.ipynb"
    html_path = REPORTS_DIR / "01_data_audit_and_eda.html"
    md_path = REPORTS_DIR / "person3_final_report.md"

    assert nb_path.exists() and nb_path.stat().st_size > 100_000
    assert html_path.exists() and html_path.stat().st_size > 100_000
    assert md_path.exists() and md_path.stat().st_size > 5_000

    # Verify audited feature dictionary covers all 5 Egyptian i-Score categories
    audit_df = pd.read_csv(TABLES_DIR / "feature_dictionary_audited.csv")
    present_cats = set(audit_df["iscore_category"].unique())
    for required_cat in (
        "Payment History",
        "Amounts Owed / Utilization",
        "Length of Credit History",
        "New Credit",
        "Credit Mix",
    ):
        assert required_cat in present_cats, f"Missing i-Score category: {required_cat}"

    # Verify split summary totals match expected chronological partitions
    split_df = pd.read_csv(TABLES_DIR / "split_summary.csv")
    assert list(split_df["split"]) == ["Train", "Validation", "Test"]
    assert int(split_df["n_loans"].sum()) == 570_329

    # Verify monthly and quarterly cohort totals match full portfolio
    cohort_m = pd.read_csv(TABLES_DIR / "cohort_monthly.csv")
    cohort_q = pd.read_csv(TABLES_DIR / "cohort_quarterly.csv")
    assert int(cohort_m["n_loans"].sum()) == 570_329
    assert int(cohort_q["n_loans"].sum()) == 570_329
