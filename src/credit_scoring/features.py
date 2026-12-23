"""Derived features and the feature dictionary."""

from __future__ import annotations

import pandas as pd

# feature -> (i-Score category, meaning)

FEATURES: dict[str, tuple[str, str]] = {
    "delinq_2yrs": ("Payment history", "30+ day delinquencies in the past 2 years"),
    "mths_since_last_delinq": ("Payment history", "Months since last delinquency; missing usually means none recorded"),
    "pub_rec": ("Payment history", "Derogatory public records"),
    "pub_rec_bankruptcies": ("Payment history", "Public-record bankruptcies"),
    "num_tl_90g_dpd_24m": ("Payment history", "Accounts 90+ days past due in the past 24 months"),
    
    "revol_bal": ("Amounts owed", "Total revolving balance"),
    "revol_util": ("Amounts owed", "Revolving credit utilization, percent"),
    "dti": ("Amounts owed", "Debt-to-income ratio, percent"),
    "tot_cur_bal": ("Amounts owed", "Total current balance of all accounts"),
    "total_bal_ex_mort": ("Amounts owed", "Total balance excluding mortgage"),
    "bc_util": ("Amounts owed", "Bankcard utilization, percent"),
    
    "credit_history_months": ("Credit history", "Months from earliest credit line to issue date"),
    "mo_sin_old_rev_tl_op": ("Credit history", "Months since oldest revolving account opened"),
    "mo_sin_old_il_acct": ("Credit history", "Months since oldest instalment account opened"),
    
    "inq_last_6mths": ("New credit", "Credit inquiries in the past 6 months"),
    "acc_open_past_24mths": ("New credit", "Accounts opened in the past 24 months"),
    "num_tl_op_past_12m": ("New credit", "Accounts opened in the past 12 months"),
    "mths_since_recent_inq": ("New credit", "Months since most recent inquiry"),
    
    "open_acc": ("Credit mix", "Open credit lines"),
    "total_acc": ("Credit mix", "Total credit lines"),
    "num_il_tl": ("Credit mix", "Instalment accounts"),
    "num_rev_accts": ("Credit mix", "Revolving accounts"),
    "mort_acc": ("Credit mix", "Mortgage accounts"),
    
    "annual_inc": ("Supplementary", "Self-reported annual income"),
    "emp_length_years": ("Supplementary", "Employment length, 0 to 10+ years"),
    "home_ownership": ("Supplementary", "Home ownership status"),
    "verification_status": ("Supplementary", "Income verification status"),
}
CATEGORICAL_FEATURES = ["home_ownership", "verification_status"]


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    issued, first = result["issue_d"], result["earliest_cr_line"]
    months = (issued.dt.year - first.dt.year) * 12 + (issued.dt.month - first.dt.month)
    #Because the original earliest_cr_line is a date, while our model needs a numerical measurement of credit-history length.
    result["credit_history_months"] = months.where(months >= 0)
    return result


def feature_dictionary(train: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"feature": name, "iscore_category": category, "description": text,
             "type": "categorical" if name in CATEGORICAL_FEATURES else "numeric",
             "train_missing_rate": round(float(train[name].isna().mean()), 4)}
            for name, (category, text) in FEATURES.items()
        ]
    )
