"""
Build the train/test split. Always use this function so every model
is trained and tested on exactly the same houses.
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.features import add_features
from src.preprocessing import TARGET, clean_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "housing.db"

TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_raw() -> pd.DataFrame:
    """Load the raw table from SQLite."""
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM houses", conn)
    conn.close()
    return df


def load_dataset() -> pd.DataFrame:
    """Load, clean, and add engineered features."""
    return add_features(clean_data(load_raw()))


def get_train_test():
    """Return X_train, X_test, y_train, y_test (y is log price)."""
    df = load_dataset()
    X = df.drop(columns=[TARGET])
    y = np.log1p(df[TARGET])

    # Put prices into 10 equal-sized groups and keep each group's share
    # the same in train and test
    price_bins = pd.qcut(y, q=10, labels=False)

    return train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=price_bins,
    )


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_train_test()
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")