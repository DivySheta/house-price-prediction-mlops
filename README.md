# House Price Prediction: End-to-End ML Project

Predicts house sale prices in Ames, Iowa, covering the full workflow from
raw data to a containerized API with drift monitoring.

**Test results:** R² = 0.907 (log scale) | MAE = $12,413 | **77% lower error than the baseline**

![API](reports/figures/api_docs.png)

## Results

| Model | CV RMSE (log price) |
|---|---|
| Baseline (always predict the median)* | 0.4045 |
| Random Forest | 0.1295 |
| Linear Regression | 0.1204 |
| Ridge | 0.1122 |
| XGBoost (tuned) | 0.1097 |
| **Lasso (tuned, selected)** | **0.1114** |

*Baseline measured on the test set.

**Why Lasso?** Tuned XGBoost scored 0.0017 better, far less than the variation
between CV folds (about 0.012). I chose the simpler, more explainable model.
Its final test RMSE was 0.1228.

![Model comparison](reports/figures/10_model_comparison.png)

## Key findings

- Prices are right-skewed, so the model predicts log(price).
- Many missing values mean "feature does not exist" (e.g. no pool), so they
  were filled with "None" or 0 instead of being dropped.
- One garage was recorded as built in 2207. A general rule now fixes such values.
- 9 of the 10 worst predictions were non-normal sales (e.g. foreclosures, family sales).

![Predicted vs actual](reports/figures/11_pred_vs_actual.png)

## Tech stack

Python, pandas, SQLite, scikit-learn, XGBoost, Optuna, MLflow, FastAPI,
pytest, Docker, Evidently

## Project structure

```
api/          FastAPI application
docs/         Problem statement
monitoring/   Data drift detection
notebooks/    EDA, modeling and error analysis
reports/      Figures and final metrics
src/          Cleaning, features, tuning, training, prediction
tests/        API tests
```

## How to run

Developed on Windows with Python 3.14.

1. Clone the repo, create a virtual environment and install the packages:
   `pip install -r requirements.txt`
2. Download `AmesHousing.csv` (Ames Housing dataset, Kaggle) into `data/raw/`
3. Build the database and train the model:
   ```
   python src/load_data.py
   python -m src.train
   ```
4. Start the API and open http://127.0.0.1:8000/docs
   ```
   uvicorn api.main:app
   ```
5. Run the tests: `python -m pytest -v`

**With Docker** (after step 3):
```
docker build -t house-price-api .
docker run --rm -p 8000:8000 house-price-api
```

## Experiment tracking

Every Optuna trial is logged to MLflow.

![MLflow](reports/figures/mlflow_dashboard.png)

## Monitoring

Evidently compares new data with the training data. With **simulated** drift
(larger, higher-quality houses), 45% of columns drifted and triggered an alert.
An unchanged batch showed 0%.

![Drift report](reports/figures/14_drift_report.png)

## Limitations

- One US city, 2006-2010 sales: not suitable for pricing houses today.
- Houses above 4,000 sq ft were excluded.
- Less accurate in percentage terms for the cheapest houses (12.1% average error).

## Data source

De Cock, D. (2011). *Ames, Iowa: Alternative to the Boston Housing Data.*