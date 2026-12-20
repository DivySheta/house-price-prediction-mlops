"""
Feature engineering for the Ames Housing dataset.
All features are row-wise (use only each house's own values),
so they are safe to create before the train-test split.
"""
import pandas as pd

# Quality / condition columns share the same scale in the data description
QUALITY_MAP = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "None": 0}
QUALITY_COLS = [
    "exter_qual", "exter_cond", "bsmt_qual", "bsmt_cond", "heating_qc",
    "kitchen_qual", "fireplace_qu", "garage_qual", "garage_cond", "pool_qc",
]


def add_size_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["total_sf"] = df["total_bsmt_sf"] + df["1st_flr_sf"] + df["2nd_flr_sf"]
    df["total_porch_sf"] = (
        df["open_porch_sf"] + df["enclosed_porch"] + df["3ssn_porch"]
        + df["screen_porch"] + df["wood_deck_sf"]
    )
    df["total_bathrooms"] = (
        df["full_bath"] + 0.5 * df["half_bath"]
        + df["bsmt_full_bath"] + 0.5 * df["bsmt_half_bath"]
    )
    return df


def add_age_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # clip(lower=0): a few houses were sold before construction/remodel finished
    df["house_age"] = (df["yr_sold"] - df["year_built"]).clip(lower=0)
    df["years_since_remod"] = (df["yr_sold"] - df["year_remod_add"]).clip(lower=0)
    df["is_remodeled"] = (df["year_remod_add"] != df["year_built"]).astype(int)
    return df


def add_flag_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["has_garage"] = (df["garage_area"] > 0).astype(int)
    df["has_pool"] = (df["pool_area"] > 0).astype(int)
    df["has_fireplace"] = (df["fireplaces"] > 0).astype(int)
    df["has_2nd_floor"] = (df["2nd_flr_sf"] > 0).astype(int)
    return df


def encode_quality(df: pd.DataFrame) -> pd.DataFrame:
    """Ordinal encoding: Ex > Gd > TA > Fa > Po > None."""
    df = df.copy()
    for col in QUALITY_COLS:
        if col in df.columns:
            df[col] = df[col].map(QUALITY_MAP)
        else:
            print(f"Warning: column '{col}' not found")
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run all feature engineering steps."""
    df = add_size_features(df)
    df = add_age_features(df)
    df = add_flag_features(df)
    df = encode_quality(df)
    return df