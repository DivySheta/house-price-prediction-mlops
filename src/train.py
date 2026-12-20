"""
Train the chosen model on the full training set and save it.
Run from project root:  python -m src.train
"""
from pathlib import Path

import joblib

from src.models import get_models, make_pipeline
from src.split import get_train_test

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"
MODEL_NAME = "xgboost"   # <- change to your best model from the notebook


def main() -> None:
    X_train, X_test, y_train, y_test = get_train_test()

    model = get_models()[MODEL_NAME]
    pipeline = make_pipeline(model, X_train)
    pipeline.fit(X_train, y_train)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Trained '{MODEL_NAME}' on {len(X_train)} houses")
    print(f"Saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()