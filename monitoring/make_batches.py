"""Create data batches for drift monitoring.
Run (main venv):  python -m monitoring.make_batches
"""
from pathlib import Path

import joblib
import numpy as np

from src.features import add_features
from src.preprocessing import TARGET, clean_data
from src.split import get_train_test, load_raw

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "monitoring" / "data"
COLUMNS = [
    "overall_qual", "gr_liv_area", "total_sf", "total_bsmt_sf", "lot_area",
    "house_age", "garage_area", "total_bathrooms", "kitchen_qual", "neighborhood",
]


def save_batch(X, pipeline, name):
    batch = X[COLUMNS].copy()
    batch["predicted_price"] = np.expm1(pipeline.predict(X))
    batch.to_csv(OUT_DIR / f"{name}.csv", index=False)
    print(f"{name}: {len(batch)} rows, average prediction ${batch['predicted_price'].mean():,.0f}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pipeline = joblib.load(ROOT / "models" / "model.pkl")
    X_train, X_test, _, _ = get_train_test()

    save_batch(X_train, pipeline, "reference")
    save_batch(X_test, pipeline, "normal")

    # SIMULATED drift: bigger, higher-quality houses
    houses = clean_data(load_raw()).loc[X_test.index].drop(columns=[TARGET])
    for col in ["gr_liv_area", "1st_flr_sf", "2nd_flr_sf", "total_bsmt_sf"]:
        houses[col] = houses[col] * 1.3
    houses["overall_qual"] = (houses["overall_qual"] + 2).clip(upper=10)
    save_batch(add_features(houses), pipeline, "drifted")


if __name__ == "__main__":
    main()