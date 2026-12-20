"""Candidate models and the full preprocessing + model pipeline."""
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.preprocessing import build_preprocessor

RANDOM_STATE = 42


def get_models() -> dict:
    """Models to compare. Settings are sensible defaults; we tune in Step 10."""
    return {
        "linear_regression": LinearRegression(),
        "ridge": Ridge(alpha=10.0),
        "lasso": Lasso(alpha=0.0005, max_iter=10000),
        "random_forest": RandomForestRegressor(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "xgboost": XGBRegressor(
            n_estimators=600, learning_rate=0.05, max_depth=4,
            subsample=0.8, colsample_bytree=0.8,
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }


def make_pipeline(model, X) -> Pipeline:
    """Preprocessing + model in one object, so it can be cross-validated and saved."""
    return Pipeline([
        ("preprocessor", build_preprocessor(X)),
        ("model", model),
    ])