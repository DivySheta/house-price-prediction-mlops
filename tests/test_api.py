"""API tests. Run from project root:  python -m pytest -v"""
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)

EXAMPLE = {
    "overall_qual": 7, "first_flr_sf": 1100, "second_flr_sf": 800,
    "total_bsmt_sf": 1000, "year_built": 2003, "yr_sold": 2010,
    "garage_cars": 2, "garage_area": 550, "full_bath": 2, "half_bath": 1,
    "fireplaces": 1, "lot_area": 9000, "neighborhood": "CollgCr",
    "kitchen_qual": "Gd", "exter_qual": "Gd",
}


def test_health():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_returns_reasonable_price():
    response = client.post("/predict", json=EXAMPLE)
    assert response.status_code == 200
    price = response.json()["predicted_price"]
    assert 50_000 < price < 600_000


def test_invalid_quality_is_rejected():
    bad = {**EXAMPLE, "overall_qual": 11}
    assert client.post("/predict", json=bad).status_code == 422


def test_missing_required_field_is_rejected():
    bad = {k: v for k, v in EXAMPLE.items() if k != "lot_area"}
    assert client.post("/predict", json=bad).status_code == 422


def test_higher_quality_costs_more():
    low = client.post("/predict", json={**EXAMPLE, "overall_qual": 5}).json()
    high = client.post("/predict", json={**EXAMPLE, "overall_qual": 9}).json()
    assert high["predicted_price"] > low["predicted_price"]