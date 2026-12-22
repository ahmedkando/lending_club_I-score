import pandas as pd

from credit_scoring.transforms import parse_emp_length, parse_month, parse_term


def test_parsers_match_lending_club_formats() -> None:
    assert parse_month(pd.Series(["Dec-2018"]))[0] == pd.Timestamp("2018-12-01")
    assert parse_term(pd.Series([" 36 months"]))[0] == 36
    years = parse_emp_length(pd.Series(["< 1 year", "6 years", "10+ years", None]))
    assert years.iloc[:3].tolist() == [0, 6, 10]
    assert pd.isna(years.iloc[3])
