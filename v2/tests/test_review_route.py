"""The review route: off by default, local-only, never touches the score."""
import pytest
from fastapi.testclient import TestClient

from rba.ats import review
from rba_api.app import create_app

DOC = {"sections": [{"title": "Resume", "entries": [{"title": "e", "bullets": [
    {"text": "Built Python REST services on AWS with PostgreSQL"}]}]}]}
BODY = {"document": DOC, "target": {"jd_text": "Python engineer with AWS and PostgreSQL experience",
                                     "required_skills": [], "preferred_skills": []}}


@pytest.fixture
def client():
    with TestClient(create_app(testing=True)) as c:
        yield c


def test_review_is_off_by_default(client, monkeypatch):
    monkeypatch.delenv("RBA_REVIEW", raising=False)
    assert client.get("/api/review/status").json()["enabled"] is False
    assert client.post("/api/review", json=BODY).status_code == 404


def test_review_returns_verified_claims_and_stays_local(client, monkeypatch, tmp_path):
    monkeypatch.setenv("RBA_REVIEW", "on")
    monkeypatch.delenv("RBA_REVIEW_ALLOW_HOSTED", raising=False)
    monkeypatch.setattr(review, "CACHE_PATH", tmp_path / "reviews.json")
    seen = []

    def fake(messages, model):
        seen.append(model)
        return review.ReviewOut(requirements=[
            review.Requirement(requirement="Python", support="strong",
                               quote="Built Python REST services on AWS", reason="direct"),
            review.Requirement(requirement="Kafka", support="strong",
                               quote="Ran Kafka clusters", reason="invented")])

    monkeypatch.setattr(review, "_ollama_call", fake)
    monkeypatch.setattr(review, "review_resume",
                        lambda t, j, **kw: _orig(t, j, call=fake, **kw))
    r = client.post("/api/review", json=BODY)
    assert r.status_code == 200
    out = r.json()
    assert out["dropped_unverified"] == ["Kafka"]           # invented quote is downgraded
    assert out["missing"] == ["Kafka"]
    assert all(not m.endswith(":cloud") for m in seen)      # resume never goes to a hosted model


_orig = review.review_resume
