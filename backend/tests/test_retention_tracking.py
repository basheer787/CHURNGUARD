from fastapi.testclient import TestClient

from backend.app import tracking
from backend.app.main import app


def test_retention_records_store_real_followups_and_summarize_observations(monkeypatch, tmp_path):
    monkeypatch.setattr(tracking, "TRACKING_DB", tmp_path / "retention.sqlite3")
    with TestClient(app) as client:
        initial = client.get("/retention/records").json()
        assert initial["summary"]["total_records"] == 0

        offer = client.post("/retention/records", json={
            "customer_id": "DEMO-1", "campaign": "Test pilot",
            "assignment_group": "Offer", "action": "Discount discussed",
        })
        comparison = client.post("/retention/records", json={
            "customer_id": "DEMO-2", "campaign": "Test pilot",
            "assignment_group": "Comparison", "action": "No offer (comparison group)",
        })
        assert offer.status_code == 201
        assert comparison.status_code == 201
        assert offer.json()["outcome"] == "Pending"

        followed_up = client.patch(f"/retention/records/{offer.json()['id']}", json={"outcome": "Retained"})
        churned = client.patch(f"/retention/records/{comparison.json()['id']}", json={"outcome": "Churned"})
        assert followed_up.status_code == 200
        assert followed_up.json()["followed_up_at"]
        assert churned.status_code == 200

        summary = client.get("/retention/records").json()["summary"]
        assert summary["total_records"] == 2
        assert summary["pending_followups"] == 0
        assert summary["groups"][0]["observed_churn_rate"] == 0
        assert summary["groups"][1]["observed_churn_rate"] == 1


def test_retention_outcome_requires_known_record_and_valid_value(monkeypatch, tmp_path):
    monkeypatch.setattr(tracking, "TRACKING_DB", tmp_path / "retention.sqlite3")
    with TestClient(app) as client:
        missing = client.patch("/retention/records/900", json={"outcome": "Retained"})
        invalid = client.patch("/retention/records/900", json={"outcome": "Won"})
    assert missing.status_code == 404
    assert invalid.status_code == 422
