import numpy as np
import pandas as pd
import pytest

from credit_scoring.validation import DataValidationError
from credit_scoring.woe import WOEBinner


def sample() -> tuple[pd.DataFrame, pd.Series]:
    frame = pd.DataFrame({"dti": [1.0] * 50 + [9.0] * 50 + [np.nan] * 10})
    target = pd.Series([0] * 45 + [1] * 5 + [0] * 30 + [1] * 20 + [0] * 5 + [1] * 5)
    return frame, target


def test_woe_matches_hand_calculation() -> None:
    frame, target = sample()
    table = WOEBinner().fit(frame, target, ["dti"]).tables()
    good, bad = (45 + 0.5) / (80 + 1.5), (5 + 0.5) / (30 + 1.5)
    assert table["woe"].iloc[0] == pytest.approx(np.log(good / bad))
    assert table["bin"].tolist()[-1] == "Missing"


def test_other_data_cannot_change_fitted_bins() -> None:
    frame, target = sample()
    binner = WOEBinner().fit(frame, target, ["dti"])
    before = binner.tables()
    binner.transform(pd.DataFrame({"dti": [-100.0, 1e9, np.nan]}))
    pd.testing.assert_frame_equal(before, binner.tables())


def test_leakage_column_is_rejected() -> None:
    frame, target = sample()
    with pytest.raises(DataValidationError, match="Leakage"):
        WOEBinner().fit(frame.rename(columns={"dti": "total_pymnt"}), target, ["total_pymnt"])
