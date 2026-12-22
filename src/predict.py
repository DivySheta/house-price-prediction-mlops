"""Turn API input into the exact DataFrame the trained pipeline expects."""
import pandas as pd

from src.features import add_features
from src.preprocessing import fill_structural_missing, fix_dtypes

# Python names can't start with a digit, so the API uses friendlier names
API_TO_DATA = {"first_flr_sf": "1st_flr_sf", "second_flr_sf": "2nd_flr_sf"}


def prepare_input(house: dict, defaults: dict, columns) -> pd.DataFrame:
    # Rename API fields, ignore fields the user left empty
    house = {API_TO_DATA.get(k, k): v for k, v in house.items() if v is not None}

    # Start from a typical house, overwrite with what the user sent
    row = {**defaults, **house}

    # Keep related columns consistent with the user's input
    row["gr_liv_area"] = row["1st_flr_sf"] + row["2nd_flr_sf"] + row.get("low_qual_fin_sf", 0)
    row["garage_yr_blt"] = row["year_built"]
    if "year_remod_add" not in house:
        row["year_remod_add"] = row["year_built"]

    df = pd.DataFrame([row])
    df = fill_structural_missing(df)
    df = fix_dtypes(df)
    df = add_features(df)
    return df[list(columns)]   # same columns, same order as in training