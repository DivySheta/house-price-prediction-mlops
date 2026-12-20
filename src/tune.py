"""
Hyperparameter tuning with Optuna. Every trial is logged to MLflow.
Run from project root:  python -m src.tune
"""
import json
from pathlib import Path

import mlflow
import optuna
from sklearn.linear_model import Lasso
from sklearn.model_selection import KFold, cross_val_score
from xgboost import XGBRegressor

from src.models import RANDOM_STATE, make_pipeline
from src.split import get_train_test

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PARAMS_PATH = PROJECT_ROOT / "models" / "best_params.json"
MLFLOW_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"

N_TRIALS = {"lasso": 40, "xgboost": 50}
CV = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def suggest_params(trial: optuna.Trial, model_name: str) -> dict:
    """The search space: which values Optuna is allowed to try."""
    if model_name == "lasso":
        return {"alpha": trial.suggest_float("alpha", 1e-5, 1e-1, log=True)}
    return {
        "n_estimators": trial.suggest_int("n_estimators", 300, 2000),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 1.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
    }


def build_model(model_name: str, params: dict):
    """Create a model with the given hyperparameters."""
    if model_name == "lasso":
        return Lasso(max_iter=20000, **params)
    # n_jobs=1 here because cross_val_score already runs folds in parallel
    return XGBRegressor(random_state=RANDOM_STATE, n_jobs=1, **params)


def cv_rmse(model, X, y) -> float:
    pipe = make_pipeline(model, X)
    scores = -cross_val_score(
        pipe, X, y, cv=CV, scoring="neg_root_mean_squared_error", n_jobs=-1
    )
    return scores.mean()


def tune(model_name: str, X, y) -> dict:
    def objective(trial):
        params = suggest_params(trial, model_name)
        # Each trial = one small "child" run inside the parent run
        with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
            score = cv_rmse(build_model(model_name, params), X, y)
            mlflow.log_params(params)
            mlflow.log_metric("cv_rmse", score)
        return score

    with mlflow.start_run(run_name=f"{model_name}_tuning"):
        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        )
        study.optimize(objective, n_trials=N_TRIALS[model_name])
        mlflow.log_params(study.best_params)
        mlflow.log_metric("best_cv_rmse", study.best_value)

    print(f"\n{model_name}: best CV RMSE = {study.best_value:.4f}")
    print(f"best params = {study.best_params}\n")
    return {"params": study.best_params, "cv_rmse": study.best_value}


def main() -> None:
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("house-price-tuning")

    X_train, _, y_train, _ = get_train_test()   # test set NOT used
    results = {name: tune(name, X_train, y_train) for name in N_TRIALS}

    PARAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    PARAMS_PATH.write_text(json.dumps(results, indent=2))
    print(f"Saved best params to {PARAMS_PATH}")


if __name__ == "__main__":
    main()