"""Evaluation metrics, used for every model so results are comparable."""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate(y_true_log, y_pred_log) -> dict:
    """
    Inputs are on the LOG scale (what the model predicts).
    Returns:
      rmse_log    - main metric (RMSE on log price)
      mae_dollars - average error in real dollars (easy to explain)
      r2          - share of variance explained (on log scale)
    """
    rmse_log = np.sqrt(mean_squared_error(y_true_log, y_pred_log))
    r2 = r2_score(y_true_log, y_pred_log)

    # expm1 is the inverse of log1p: converts back to dollars
    mae_dollars = mean_absolute_error(np.expm1(y_true_log), np.expm1(y_pred_log))

    return {
    "rmse_log": round(float(rmse_log), 4),
    "mae_dollars": round(float(mae_dollars), 0),
    "r2": round(float(r2), 4),
}