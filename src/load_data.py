"""
Step 1: Load the Home Credit CSV files into a local SQLite database.
Only the columns this project uses are loaded, to keep it fast.

Usage:
    python src/load_data.py                 # reads data/raw/, writes data/credit.db
    python src/load_data.py --raw tests/sample_data --db data/sample.db
"""
import argparse
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

APP_COLUMNS = [
    "SK_ID_CURR", "TARGET", "NAME_CONTRACT_TYPE", "CODE_GENDER", "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY", "CNT_CHILDREN", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
    "AMT_GOODS_PRICE", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE", "REGION_POPULATION_RELATIVE", "DAYS_BIRTH", "DAYS_EMPLOYED",
    "DAYS_REGISTRATION", "DAYS_ID_PUBLISH", "OWN_CAR_AGE", "OCCUPATION_TYPE",
    "CNT_FAM_MEMBERS", "REGION_RATING_CLIENT_W_CITY", "ORGANIZATION_TYPE",
    "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "DEF_30_CNT_SOCIAL_CIRCLE",
    "DEF_60_CNT_SOCIAL_CIRCLE", "DAYS_LAST_PHONE_CHANGE", "AMT_REQ_CREDIT_BUREAU_YEAR",
]
BUREAU_COLUMNS = [
    "SK_ID_CURR", "SK_ID_BUREAU", "CREDIT_ACTIVE", "DAYS_CREDIT", "CREDIT_DAY_OVERDUE",
    "AMT_CREDIT_MAX_OVERDUE", "CNT_CREDIT_PROLONG", "AMT_CREDIT_SUM",
    "AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM_OVERDUE", "CREDIT_TYPE",
]
FILES = {"application_train.csv": ("applications", APP_COLUMNS),
         "bureau.csv": ("bureau", BUREAU_COLUMNS)}


def load(raw_dir: Path, db_path: Path) -> None:
    missing = [f for f in FILES if not (raw_dir / f).exists()]
    if missing:
        raise SystemExit(
            f"Missing files in {raw_dir}: {', '.join(missing)}\n"
            "Download them from https://www.kaggle.com/competitions/home-credit-default-risk/data "
            "(accept the competition rules first) and put the CSVs directly in data/raw/")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    with sqlite3.connect(db_path) as con:
        for file_name, (table, cols) in FILES.items():
            n = 0
            # read in chunks so large files don't use too much memory
            for chunk in pd.read_csv(raw_dir / file_name, usecols=cols, chunksize=200_000):
                chunk.to_sql(table, con, index=False, if_exists="append")
                n += len(chunk)
            print(f"  {table:<14} {n:>10,} rows")
        con.execute("CREATE INDEX ix_app_id ON applications(SK_ID_CURR)")
        con.execute("CREATE INDEX ix_bureau_id ON bureau(SK_ID_CURR)")
    print(f"Database written to {db_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default=ROOT / "data" / "raw", type=Path)
    p.add_argument("--db", default=ROOT / "data" / "credit.db", type=Path)
    a = p.parse_args()
    load(a.raw, a.db)
