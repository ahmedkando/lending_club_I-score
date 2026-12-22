"""CSV ingestion, column reduction, Parquet conversion and provenance."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .validation import require_columns

# Numeric candidate predictors, grouped by the five i-Score categories.
NUMERIC_COLUMNS = [
    "delinq_2yrs", "mths_since_last_delinq", "pub_rec", "pub_rec_bankruptcies",
    "num_tl_90g_dpd_24m",                                          # payment history
    "revol_bal", "revol_util", "dti", "tot_cur_bal", "total_bal_ex_mort", "bc_util",
    "mo_sin_old_rev_tl_op", "mo_sin_old_il_acct",                  # credit history
    "inq_last_6mths", "acc_open_past_24mths", "num_tl_op_past_12m",
    "mths_since_recent_inq",                                       # new credit
    "open_acc", "total_acc", "num_il_tl", "num_rev_accts", "mort_acc",  # mix
    "annual_inc", "loan_amnt",                                     # supplementary
]
TEXT_COLUMNS = [
    "loan_status", "issue_d", "term", "application_type", "earliest_cr_line",
    "emp_length", "home_ownership", "verification_status",
]
# Read only to check the observation cutoff; never stored.
AUDIT_COLUMN = "last_pymnt_d"


def sha256_file(path: str | Path) -> str:
    """SHA-256 of a file without loading it all into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: str | Path, payload: object) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def reduce_csv_to_parquet(
    source: str | Path, destination: str | Path, *, chunk_size: int = 100_000
) -> dict[str, object]:
    """Stream the large CSV, keep the selected columns, and write one Parquet file."""
    header = pd.read_csv(source, nrows=0)
    wanted = NUMERIC_COLUMNS + TEXT_COLUMNS
    require_columns(header, wanted + [AUDIT_COLUMN], "Lending Club CSV")

    schema = pa.schema(
        [("row_id", pa.int64())]
        + [(c, pa.float64()) for c in NUMERIC_COLUMNS]
        + [(c, pa.string()) for c in TEXT_COLUMNS]
    )
    invalid = dict.fromkeys(NUMERIC_COLUMNS, 0)
    rows = 0
    latest_payment = pd.NaT
    Path(destination).parent.mkdir(parents=True, exist_ok=True)

    chunks = pd.read_csv(
        source, usecols=wanted + [AUDIT_COLUMN], dtype=str, chunksize=chunk_size
    )
    with pq.ParquetWriter(destination, schema) as writer:
        for chunk in chunks:
            for column in NUMERIC_COLUMNS:
                text = chunk[column].str.strip().str.rstrip("%")
                values = pd.to_numeric(text, errors="coerce")
                invalid[column] += int((values.isna() & chunk[column].notna()).sum())
                chunk[column] = values.astype("float64")
            paid = pd.to_datetime(chunk[AUDIT_COLUMN], format="%b-%Y", errors="coerce").max()
            if pd.notna(paid) and (pd.isna(latest_payment) or paid > latest_payment):
                latest_payment = paid
            chunk["row_id"] = range(rows, rows + len(chunk))  # id is blank in this file
            rows += len(chunk)
            writer.write_table(
                pa.Table.from_pandas(chunk[schema.names], schema=schema, preserve_index=False)
            )

    return {
        "path": str(source),
        "sha256": sha256_file(source),
        "rows": rows,
        "original_columns": len(header.columns),
        "selected_columns": len(wanted),
        "non_numeric_values_set_to_missing": {k: v for k, v in invalid.items() if v},
        "latest_payment_month": None if pd.isna(latest_payment)
        else latest_payment.strftime("%Y-%m-%d"),
    }
