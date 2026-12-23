"""Row-level cleaning. Nothing here learns from the data, so it cannot leak."""

from __future__ import annotations

import numpy as np
import pandas as pd


def parse_month(series: pd.Series) -> pd.Series:
    """'Dec-2018' -> 2018-12-01; unreadable values become missing."""
    return pd.to_datetime(series.str.strip(), format="%b-%Y", errors="coerce")


def parse_term(series: pd.Series) -> pd.Series:
    """' 36 months' -> 36."""
    return pd.to_numeric(series.str.extract(r"(\d+)")[0], errors="coerce")


def parse_emp_length(series: pd.Series) -> pd.Series:
    """'< 1 year' -> 0, '6 years' -> 6, '10+ years' -> 10, blank stays missing."""
    text = series.str.strip()
    years = pd.to_numeric(text.str.extract(r"(\d+)")[0], errors="coerce")
    return years.mask(text == "< 1 year", 0.0)


def clean_loans(frame: pd.DataFrame) -> pd.DataFrame:
    """Parse text fields and turn impossible values into missing (never into zero)."""
    result = frame.copy()
    result["issue_d"] = parse_month(result["issue_d"])
    result["earliest_cr_line"] = parse_month(result["earliest_cr_line"])
    
    result["term_months"] = parse_term(result["term"])
    
    result["emp_length_years"] = parse_emp_length(result["emp_length"])
    
    for column in (
        "loan_status",
        "application_type",
        "home_ownership",
        "verification_status"):
        result[column] = result[column].str.strip()
    result["home_ownership"] = result["home_ownership"].replace(["ANY", "NONE"], "OTHER")

    for column in (
        "revol_bal", 
        "revol_util",
        "annual_inc",
        "tot_cur_bal",
        "total_bal_ex_mort",
        "bc_util"
        ):
        result[column] = result[column].where(result[column] >= 0)
    # -1 and 999 are placeholders in dti, not real ratios.
    result["dti"] = result["dti"].where((result["dti"] >= 0) & (result["dti"] < 999))
    return result.replace([np.inf, -np.inf], np.nan)
