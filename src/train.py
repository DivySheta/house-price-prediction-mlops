"""
Train the FINAL model with the best hyperparameters, evaluate it
on the test set, log everything to MLflow, and save it.
Run from project root:  python -m src.train
"""
import json
from pathlib import Path

import joblib
import mlflow
import pandas as pd

from src.evaluate import evaluate
from src.models import make_pipeline
from src.preprocessing import TARGET, clean_data
from src.split import get_train_test, load_raw
from src.tune import MLFLOW_URI, PARAMS_PATH, build_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"
METRICS_PATH = PROJECT_ROOT / "reports" / "final_metrics.json"
DEFAULTS_PATH = PROJECT_ROOT / "models" / "feature_defaults.json"
MODEL_NAME = "lasso"


def save_feature_defaults(train_index) -> None:
    """Save 'typical house' values from the TRAINING data for the API."""
    clean = clean_data(load_raw()).loc[train_index].drop(columns=[TARGET])
    defaults = {}
    for col in clean.columns:
        if pd.api.types.is_numeric_dtype(clean[col]):
            defaults[col] = float(clean[col].median())   # number: middle value
        else:
            defaults[col] = str(clean[col].mode()[0])    # text: most common value
    DEFAULTS_PATH.write_text(json.dumps(defaults, indent=2))
    print(f"Saved feature defaults to {DEFAULTS_PATH}")


def main() -> None:
    best = json.loads(PARAMS_PATH.read_text())
    params = best[MODEL_NAME]["params"]

    X_train, X_test, y_train, y_test = get_train_test()

    pipeline = make_pipeline(build_model(MODEL_NAME, params), X_train)
    pipeline.fit(X_train, y_train)
    save_feature_defaults(X_train.index)

    test_scores = evaluate(y_test, pipeline.predict(X_test))

    joblib.dump(pipeline, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps({
        "model": MODEL_NAME,
        "params": params,
        "cv_rmse": round(best[MODEL_NAME]["cv_rmse"], 4),
        "test": test_scores,
    }, indent=2))

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("house-price-final")
    with mlflow.start_run(run_name=f"final_{MODEL_NAME}"):
        mlflow.log_param("model", MODEL_NAME)
        mlflow.log_params(params)
        mlflow.log_metric("cv_rmse", best[MODEL_NAME]["cv_rmse"])
        mlflow.log_metrics({f"test_{k}": v for k, v in test_scores.items()})
        mlflow.log_artifact(str(MODEL_PATH))

    print(f"Final model: {MODEL_NAME}")
    print(f"CV RMSE (train): {best[MODEL_NAME]['cv_rmse']:.4f}")
    print(f"Test scores:     {test_scores}")


if __name__ == "__main__":
    main()