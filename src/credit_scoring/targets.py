"""Binary target and maturity eligibility."""

from __future__ import annotations

import pandas as pd

from .validation import DataValidationError

GOOD_STATUSES = {"Fully Paid"}
BAD_STATUSES = {"Charged Off", "Default"}


def is_mature(
    issue_d: pd.Series,
    term_months: pd.Series,
    *,
    cutoff: str, 
    buffer_months: int
) -> pd.Series:
    """True when the contractual term plus buffer has passed by the cutoff."""
    end = pd.Timestamp(cutoff)
    age = (end.year - issue_d.dt.year) * 12 + (end.month - issue_d.dt.month)
    return age >= term_months + buffer_months


def build_eligible(
    frame: pd.DataFrame,
    *,
    cutoff: str,
    buffer_months: int,
    terms: list[int],
    application_types: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return eligible loans with a target, plus the row count after each filter.

    Maturity is applied before looking at the outcome: keeping early-resolved loans
    from immature cohorts would distort the default rate.
    """
    steps = [{"step": "all rows", "rows": len(frame)}]

    def keep(data: pd.DataFrame, mask: pd.Series, name: str) -> pd.DataFrame:
        data = data.loc[mask]
        steps.append({"step": name, "rows": len(data)})
        return data

    data = keep(frame, frame["issue_d"].notna() & frame["term_months"].notna(),
                "valid issue date and term")
    data = keep(data, data["term_months"].isin(terms), f"term in {terms}")
    data = keep(data, data["application_type"].isin(application_types),
                f"application type in {application_types}")
    data = keep(data, is_mature(data["issue_d"], data["term_months"],
                                cutoff=cutoff, buffer_months=buffer_months), "mature cohort")
    data = keep(data, data["loan_status"].isin(GOOD_STATUSES | BAD_STATUSES),
                "terminal status")
    if data.empty:
        raise DataValidationError(
            f"No eligible loans. Row counts by step: {steps}. "
            "Run on the full file, not on the first rows (they are recent, unresolved loans)."
        )
    result = data.copy()
    result["target"] = result["loan_status"].isin(BAD_STATUSES).astype("int8")
    return result, pd.DataFrame(steps)
