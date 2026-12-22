"""Validation rules for source and modelling data."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


class DataValidationError(ValueError):
    """Raised when data violates a declared project contract."""


FORBIDDEN_PREFIXES = (
    "total_pymnt", "total_rec", "recoveries", "collection_recovery", "last_pymnt",
    "next_pymnt", "last_credit_pull", "out_prncp", "debt_settlement", "settlement",
    "hardship", "deferral", "payment_plan", "orig_projected", "pymnt_plan",
    "int_rate", "grade", "sub_grade", "installment", "funded_amnt",
)


def require_columns(frame: pd.DataFrame, required: Iterable[str], label: str) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise DataValidationError(f"{label} is missing required columns: {missing}")


def assert_no_leakage(features: Iterable[str]) -> None:
    """Reject target, post-origination and lender-decision columns as predictors."""
    bad = [f for f in features
           if f in {"loan_status", "target"} or f.startswith(FORBIDDEN_PREFIXES)]
    if bad:
        raise DataValidationError(f"Leakage columns used as features: {sorted(bad)}")


def validate_modelling_frame(frame: pd.DataFrame, label: str) -> None:
    require_columns(frame, {"row_id", "issue_d", "target"}, label)
    if frame.empty:
        raise DataValidationError(f"{label} is empty")
    if frame["row_id"].duplicated().any():
        raise DataValidationError(f"{label} contains duplicate row_id values")
    if frame["issue_d"].isna().any():
        raise DataValidationError(f"{label} contains missing issue dates")
    if not frame["target"].isin([0, 1]).all():
        raise DataValidationError(f"{label} target must be 0 or 1")
    if frame["target"].nunique() < 2:
        raise DataValidationError(f"{label} needs both good and bad loans")


def assert_temporal_integrity(
    train: pd.DataFrame, validation: pd.DataFrame, test: pd.DataFrame
) -> None:
    """Prove that the three sets are strictly ordered in time."""
    if train["issue_d"].max() >= validation["issue_d"].min():
        raise DataValidationError("Validation loans must be issued after training loans")
    if validation["issue_d"].max() >= test["issue_d"].min():
        raise DataValidationError("Test loans must be issued after validation loans")
