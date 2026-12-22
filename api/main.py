"""
House Price Prediction API.
Run locally:  uvicorn api.main:app --reload
Docs:         http://127.0.0.1:8000/docs
"""
import json
from pathlib import Path
from typing import Literal, Optional

import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.predict import prepare_input

ROOT = Path(__file__).resolve().parents[1]
pipeline = joblib.load(ROOT / "models" / "model.pkl")
defaults = json.loads((ROOT / "models" / "feature_defaults.json").read_text())
metrics = json.loads((ROOT / "reports" / "final_metrics.json").read_text())

Quality = Literal["Ex", "Gd", "TA", "Fa", "Po"]


class House(BaseModel):
    """Input: the most important features of a house."""
    overall_qual: int = Field(..., ge=1, le=10, description="Overall material & finish quality (1-10)")
    first_flr_sf: float = Field(..., gt=0, description="First floor area (sq ft)")
    second_flr_sf: float = Field(0, ge=0, description="Second floor area (sq ft), 0 if none")
    total_bsmt_sf: float = Field(0, ge=0, description="Basement area (sq ft)")
    year_built: int = Field(..., ge=1870, le=2010)
    year_remod_add: Optional[int] = Field(None, ge=1870, le=2010, description="Remodel year (defaults to year_built)")
    yr_sold: int = Field(2010, ge=2006, le=2010, description="Model trained on 2006-2010 sales")
    garage_cars: int = Field(0, ge=0, le=5)
    garage_area: float = Field(0, ge=0)
    full_bath: int = Field(1, ge=0, le=5)
    half_bath: int = Field(0, ge=0, le=5)
    fireplaces: int = Field(0, ge=0, le=5)
    lot_area: float = Field(..., gt=0, description="Lot size (sq ft)")
    neighborhood: str = Field(..., description="Ames neighborhood code, e.g. CollgCr, NAmes, NridgHt")
    kitchen_qual: Quality = "TA"
    exter_qual: Quality = "TA"

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "overall_qual": 7, "first_flr_sf": 1100, "second_flr_sf": 800,
                "total_bsmt_sf": 1000, "year_built": 2003, "yr_sold": 2010,
                "garage_cars": 2, "garage_area": 550, "full_bath": 2, "half_bath": 1,
                "fireplaces": 1, "lot_area": 9000, "neighborhood": "CollgCr",
                "kitchen_qual": "Gd", "exter_qual": "Gd",
            }]
        }
    }


class Prediction(BaseModel):
    predicted_price: float
    algorithm: str


app = FastAPI(
    title="House Price Prediction API",
    description="Predicts house sale prices (Ames, Iowa) with a tuned Lasso pipeline.",
    version="1.0.0",
)


@app.get("/")
def health():
    """Health check: is the service up?"""
    return {"status": "ok"}


@app.get("/model-info")
def model_info():
    """Which model is deployed and how well it performed on the test set."""
    return metrics


@app.post("/predict", response_model=Prediction)
def predict(house: House):
    X = prepare_input(house.model_dump(), defaults, pipeline.feature_names_in_)
    log_price = pipeline.predict(X)[0]
    price = float(np.expm1(log_price))   # model predicts log price -> convert back
    return Prediction(predicted_price=round(price, -2), algorithm=metrics["model"])