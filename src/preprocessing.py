"""
Data cleaning and preprocessing for the Ames Housing dataset.

- clean_data():         rule-based cleaning (safe on the full dataset)
- build_preprocessor(): scikit-learn pipeline for learned steps
                        (must be fit ONLY on training data)
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "saleprice"
ID_COLS = ["order", "pid"]

# From the data description: NA means "this feature does not exist"
NONE_CAT_COLS = [
    "pool_qc", "misc_feature", "alley", "fence", "fireplace_qu",
    "garage_type", "garage_finish", "garage_qual", "garage_cond",
    "bsmt_qual", "bsmt_cond", "bsmt_exposure", "bsmtfin_type_1", "bsmtfin_type_2",
    "mas_vnr_type",
]

# Numeric columns where NA means "none of it" -> 0
ZERO_NUM_COLS = [
    "garage_cars", "garage_area",
    "total_bsmt_sf", "bsmtfin_sf_1", "bsmtfin_sf_2", "bsmt_unf_sf",
    "bsmt_full_bath", "bsmt_half_bath",
    "mas_vnr_area",
]


def drop_id_columns(df: pd.DataFrame) -> pd.DataFrame:
    """ID columns carry no information about price."""
    return df.drop(columns=[c for c in ID_COLS if c in df.columns])


def remove_outliers(df: pd.DataFrame, max_area: int = 4000) -> pd.DataFrame:
    """De Cock recommends removing houses with more than 4000 sq ft living area."""
    before = len(df)
    df = df[df["gr_liv_area"] <= max_area].copy()
    print(f"Removed {before - len(df)} outliers (gr_liv_area > {max_area})")
    return df


def fill_structural_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill NAs that mean 'feature does not exist'."""
    df = df.copy()
    for col in NONE_CAT_COLS:
        if col in df.columns:
            df[col] = df[col].fillna("None")
        else:
            print(f"Warning: column '{col}' not found")
    for col in ZERO_NUM_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(0)
        else:
            print(f"Warning: column '{col}' not found")
    # No garage -> no garage year. Use the house's build year instead of 0.
    df["garage_yr_blt"] = df["garage_yr_blt"].fillna(df["year_built"])
    return df


def fix_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """ms_subclass looks numeric (20, 60, ...) but is actually a category code."""
    df = df.copy()
    df["ms_subclass"] = df["ms_subclass"].astype(str)
    return df

def fix_typos(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fix impossible values found during EDA.
    One house has garage_yr_blt = 2207 (typo, probably 2007).
    Rule: a garage cannot be built after the house was sold,
    so replace those values with year_built.
    """
    df = df.copy()
    bad = df["garage_yr_blt"] > df["yr_sold"]
    print(f"Fixed {bad.sum()} impossible garage_yr_blt value(s)")
    df.loc[bad, "garage_yr_blt"] = df.loc[bad, "year_built"]
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Run all rule-based cleaning steps in order."""
    df = drop_id_columns(df)
    df = remove_outliers(df)
    df = fill_structural_missing(df)
    df = fix_typos(df)
    df = fix_dtypes(df)
    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """
    Learned preprocessing steps. Returns an UNFITTED transformer.
    Fit it on training data only (Step 6).
    """
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(include="object").columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer([
        ("num", numeric_pipeline, num_cols),
        ("cat", categorical_pipeline, cat_cols),
    ])