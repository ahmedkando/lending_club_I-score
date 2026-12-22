# Lending Club credit scorecard: Person 1 (data and WOE)

An i-Score-inspired research scorecard. It does not reproduce the official Egyptian i-Score.

## Run
1. Put the full CSV at `data/raw/loan.csv` (never edit it).
2. `uv sync`
3. `uv run pytest`
4. `uv run python scripts/build_dataset.py`
5. `uv run python scripts/run_woe.py`

## Target and maturity
- Good (0): `Fully Paid`. Bad (1): `Charged Off`, `Default`.
- Excluded: `Current`, late, grace-period and "Does not meet the credit policy" statuses.
- A loan is eligible only if `issue month + term + buffer <= observation_cutoff`.
- With the default config: 36-month individual loans; train Aug 2012 to Dec 2013,
  validation 2014, test 2015.

## Handoffs
- Person 3: `data/interim/loan_selected.parquet` (status and missingness audit),
  `data/processed/train.parquet` (default-rate EDA), `artifacts/feature_dictionary.csv`.
- Person 2: `data/processed/*_woe.parquet`, `artifacts/tables/woe_tables.csv`.
  WOE = ln(good/bad) and the model predicts P(default), so coefficients should be
  negative. Investigate any positive one.
  IV = sum((good_dist - bad_dist) * woe) per feature.

## Review before final submission
- Check `data_quality.csv` for fields with very different missing rates across splits.
- Check each feature in `woe_tables.csv`; monotonic merging can hide a real U-shape.
- A field that ends with one non-missing bin carries little information.
