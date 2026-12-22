import pandas as pd

from credit_scoring.splits import chronological_split


def test_splits_are_ordered_in_time() -> None:
    months = pd.date_range("2012-01-01", "2015-12-01", freq="MS").repeat(2)
    frame = pd.DataFrame({"row_id": range(len(months)), "issue_d": months,
                          "target": [0, 1] * (len(months) // 2)})
    parts = chronological_split(frame, train_start="2012-08-01", train_end="2013-12-01",
                                validation_end="2014-12-01", test_end="2015-12-01")
    assert parts["train"]["issue_d"].min() == pd.Timestamp("2012-08-01")
    assert parts["train"]["issue_d"].max() < parts["validation"]["issue_d"].min()
    assert parts["validation"]["issue_d"].max() < parts["test"]["issue_d"].min()
