"""
Train the FINAL model with the best hyperparameters, evaluate it
ONCE on the test set, log everything to MLflow, and save it.
Run from project root:  python -m src.train
"""
import json
from pathlib import Path

import joblib
import mlflow

from src.evaluate import evaluate
from src.models import make_pipeline
from src.split import get_train_test
from src.tune import MLFLOW_URI, PARAMS_PATH, build_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"
METRICS_PATH = PROJECT_ROOT / "reports" / "final_metrics.json"
MODEL_NAME = "lasso"   # <- your choice from Part 2


def main() -> None:
    best = json.loads(PARAMS_PATH.read_text())
    params = best[MODEL_NAME]["params"]

    X_train, X_test, y_train, y_test = get_train_test()

    pipeline = make_pipeline(build_model(MODEL_NAME, params), X_train)
    pipeline.fit(X_train, y_train)

    # ===== The ONE AND ONLY time we use the test set =====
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