import pandas as pd

from credit_scoring.targets import build_eligible


def test_only_mature_terminal_loans_are_eligible() -> None:
    frame = pd.DataFrame({
        "issue_d": pd.to_datetime(["2015-12-01", "2015-12-01", "2015-12-01", "2018-12-01"]),
        "term_months": [36, 36, 36, 36],
        "application_type": ["Individual"] * 4,
        "loan_status": ["Fully Paid", "Charged Off", "Current", "Charged Off"],
    })
    result, _ = build_eligible(frame, cutoff="2019-03-01", buffer_months=3,
                               terms=[36], application_types=["Individual"])
    assert result["target"].tolist() == [0, 1]
