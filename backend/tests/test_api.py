from io import StringIO

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.config import DATASET_PATH
from backend.app.main import app, predictor, risk_band


def customer_payload():
    row = pd.read_csv(DATASET_PATH).iloc[0].drop(labels=["Churn"]).to_dict()
    row["TotalCharges"] = float(str(row["TotalCharges"]).strip())
    row["SeniorCitizen"] = int(row["SeniorCitizen"])
    row["tenure"] = int(row["tenure"])
    row["MonthlyCharges"] = float(row["MonthlyCharges"])
    return row


def test_health_and_model_loading():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_ready": True}
    assert predictor.pipeline is not None


def test_individual_prediction_uses_saved_pipeline():
    with TestClient(app) as client:
        response = client.post("/predict", json=customer_payload())
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in {"Yes", "No"}
    assert 0 <= body["churn_probability"] <= 1
    assert body["risk_level"] == risk_band(body["churn_probability"])
    assert body["retention_suggestions"]
    explanation = body["explanation"]
    assert explanation["method"] == "Approximate Shapley attribution"
    assert explanation["contributions"]
    assert explanation["reference_count"] > 0
    contribution_sum = sum(item["contribution"] for item in explanation["contributions"])
    assert contribution_sum == pytest.approx(explanation["explained_delta"], abs=1e-8)
    assert "not a cause" in body["explanation_note"]


def test_individual_prediction_validates_missing_and_unexpected_features():
    payload = customer_payload()
    payload.pop("tenure")
    with TestClient(app) as client:
        missing = client.post("/predict", json=payload)
        extra = client.post("/predict", json={**customer_payload(), "unmodeled": "value"})
    assert missing.status_code == 422
    assert extra.status_code == 422


def test_individual_prediction_validates_feature_values():
    payload = customer_payload()
    payload["SeniorCitizen"] = 2
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_bulk_csv_prediction_without_target_and_with_customer_id():
    frame = pd.read_csv(DATASET_PATH).head(2).drop(columns=["Churn"])
    csv = StringIO()
    frame.to_csv(csv, index=False)
    with TestClient(app) as client:
        response = client.post(
            "/predict/bulk",
            files={"file": ("customers.csv", csv.getvalue(), "text/csv")},
        )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["count"] == 2
    assert result["results"][0]["customerID"] == frame.iloc[0]["customerID"]
    assert all(0 <= row["churn_probability"] <= 1 for row in result["results"])


def test_bulk_rejects_non_csv_upload():
    with TestClient(app) as client:
        response = client.post(
            "/predict/bulk", files={"file": ("customers.txt", "a,b\n1,2", "text/plain")}
        )
    assert response.status_code == 400


def test_bulk_accepts_rows_without_customer_id():
    frame = pd.read_csv(DATASET_PATH).head(2).drop(columns=["Churn", "customerID"])
    csv = StringIO()
    frame.to_csv(csv, index=False)
    with TestClient(app) as client:
        response = client.post("/predict/bulk", files={"file": ("customers.csv", csv.getvalue(), "text/csv")})
    assert response.status_code == 200, response.text
    assert all(row["customerID"] is None for row in response.json()["results"])


def test_bulk_ignores_optional_churn_target():
    frame = pd.read_csv(DATASET_PATH).head(2)
    csv = StringIO()
    frame.to_csv(csv, index=False)
    with TestClient(app) as client:
        response = client.post("/predict/bulk", files={"file": ("customers.csv", csv.getvalue(), "text/csv")})
    assert response.status_code == 200, response.text
    assert response.json()["count"] == 2


@pytest.mark.parametrize("mutate", ["missing", "unexpected", "bad_total", "empty", "duplicate_header", "malformed"])
def test_bulk_rejects_invalid_csv_cases(mutate):
    frame = pd.read_csv(DATASET_PATH).head(1).drop(columns=["Churn"])
    if mutate == "missing":
        frame = frame.drop(columns=["TotalCharges"])
        csv = StringIO(); frame.to_csv(csv, index=False); body = csv.getvalue()
    elif mutate == "unexpected":
        frame["UnexpectedFeature"] = "value"
        csv = StringIO(); frame.to_csv(csv, index=False); body = csv.getvalue()
    elif mutate == "bad_total":
        frame.loc[0, "TotalCharges"] = "not-a-number"
        csv = StringIO(); frame.to_csv(csv, index=False); body = csv.getvalue()
    elif mutate == "empty":
        body = ",".join(frame.columns) + "\n"
    elif mutate == "duplicate_header":
        columns = list(frame.columns)
        columns[-1] = columns[0]
        csv = StringIO(); frame.to_csv(csv, index=False, header=columns); body = csv.getvalue()
    else:
        body = '"unfinished,quote\n'
    with TestClient(app) as client:
        response = client.post("/predict/bulk", files={"file": ("invalid.csv", body, "text/csv")})
    assert response.status_code == 422


def test_bulk_rejects_oversize_csv(monkeypatch):
    import backend.app.main as main
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 10)
    with TestClient(app) as client:
        response = client.post("/predict/bulk", files={"file": ("large.csv", "a,b\n1234567890,1234567890", "text/csv")})
    assert response.status_code == 413


def test_bulk_requires_multipart_csv_upload():
    with TestClient(app) as client:
        response = client.post("/predict/bulk", json={"rows": []})
    assert response.status_code == 400


@pytest.mark.parametrize("customer_id,expected", [("5575-GNVDE", "Low"), ("7590-VHVEG", "Medium"), ("9237-HQITU", "High")])
def test_individual_prediction_covers_each_risk_band(customer_id, expected):
    row = pd.read_csv(DATASET_PATH).set_index("customerID").loc[customer_id].drop(labels=["Churn"]).to_dict()
    row["TotalCharges"] = float(str(row["TotalCharges"]).strip())
    row["SeniorCitizen"] = int(row["SeniorCitizen"])
    row["tenure"] = int(row["tenure"])
    row["MonthlyCharges"] = float(row["MonthlyCharges"])
    with TestClient(app) as client:
        response = client.post("/predict", json=row)
    assert response.status_code == 200, response.text
    assert response.json()["risk_level"] == expected


def test_historical_analytics_uses_dataset_and_model():
    with TestClient(app) as client:
        response = client.get("/analytics")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["customers"] == 7043
    assert {item["label"] for item in body["risk_scores"]} == {"High", "Medium", "Low"}
    assert body["feature_importance"]


def test_risk_threshold_assignment():
    assert risk_band(0.3999) == "Low"
    assert risk_band(0.4) == "Medium"
    assert risk_band(0.7) == "High"
