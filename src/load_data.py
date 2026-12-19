"""
Load the raw Ames Housing CSV and store it in a SQLite database.

Run from the project root:
    python src/load_data.py
"""
from pathlib import Path
import sqlite3

import pandas as pd

# ---------- Paths ----------
# Path(__file__) = this file. .parents[1] = go up one folder (to project root).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "AmesHousing.csv"
DB_PATH = PROJECT_ROOT / "data" / "housing.db"
TABLE_NAME = "houses"


def load_csv(path: Path) -> pd.DataFrame:
    """Read the raw CSV file into a DataFrame."""
    df = pd.read_csv(path)
    print(f"Loaded CSV: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """'Gr Liv Area' -> 'gr_liv_area', 'Year Remod/Add' -> 'year_remod_add'."""
    df = df.copy()
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_")
        .str.replace("/", "_")
    )
    return df


def save_to_sqlite(df: pd.DataFrame, db_path: Path, table_name: str) -> None:
    """Write the DataFrame into a SQLite table (replaces it if it exists)."""
    conn = sqlite3.connect(db_path)
    df.to_sql(table_name, conn, if_exists="replace", index=False)
    conn.close()
    print(f"Saved table '{table_name}' to {db_path}")


def check_database(db_path: Path, table_name: str) -> None:
    """Read back from the database to confirm the data is there."""
    conn = sqlite3.connect(db_path)
    count = pd.read_sql_query(f"SELECT COUNT(*) AS n FROM {table_name}", conn)
    conn.close()
    print(f"Rows in database: {count['n'][0]}")


def main() -> None:
    df = load_csv(RAW_CSV)
    df = clean_column_names(df)
    save_to_sqlite(df, DB_PATH, TABLE_NAME)
    check_database(DB_PATH, TABLE_NAME)


if __name__ == "__main__":
    main()