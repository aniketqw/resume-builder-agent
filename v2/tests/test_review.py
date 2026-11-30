"""Tests for the LLM review layer. No network: the model call is injected."""
import pytest

from rba.ats import review
from rba.ats.review import Requirement, ReviewOut

RESUME = ("Built Python data pipelines on AWS for the finance team.\n"
          "Maintained MySQL databases and wrote reporting queries.")
JD = "We need a Python engineer with PostgreSQL and Kubernetes experience."


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(review, "CACHE_PATH", tmp_path / "reviews.json")
    monkeypatch.setattr(review, "_cloud_failures", 0)
    monkeypatch.setattr(review, "_cloud_down_until", 0.0)
    monkeypatch.setattr(review, "_MEM", None)
    monkeypatch.delenv("RBA_REVIEW_ALLOW_HOSTED", raising=False)


def _out():
    return ReviewOut(requirements=[
        Requirement(requirement="Python", support="strong",
                    quote="Built Python data pipelines on AWS", reason="Clear."),
        Requirement(requirement="PostgreSQL", support="weak",
                    quote="Maintained MySQL databases", reason="Related database."),
        Requirement(requirement="Kubernetes", support="strong",
                    quote="Ran Kubernetes clusters in production", reason="Invented."),
    ])


def test_unquoted_claim_is_downgraded_and_listed():
    reqs, dropped = review.verify(_out(), RESUME)
    assert [r.support for r in reqs] == ["strong", "weak", "none"]
    assert dropped == ["Kubernetes"]
    assert reqs[2].quote == ""


def test_score_and_missing():
    res = review.ReviewResult(*review.verify(_out(), RESUME))
    assert res.score == pytest.approx((1 + 0.5 + 0) / 3)
    assert res.missing == ["Kubernetes"]
    assert review.ReviewResult([]).score is None


def test_local_only_unless_public_or_opted_in(monkeypatch):
    assert all(not m.endswith(":cloud") for m in review.allowed_models(False))
    assert any(m.endswith(":cloud") for m in review.allowed_models(True))
    monkeypatch.setenv("RBA_REVIEW_ALLOW_HOSTED", "1")
    assert any(m.endswith(":cloud") for m in review.allowed_models(False))


def test_private_resume_never_reaches_a_cloud_model():
    seen = []
    def call(messages, model):
        seen.append(model)
        return _out()
    review.review_resume(RESUME, JD, public_data=False, call=call)
    assert seen and not any(m.endswith(":cloud") for m in seen)


def test_cached_per_resume_and_jd_and_model():
    calls = []
    def call(messages, model):
        calls.append(model)
        return _out()
    first = review.review_resume(RESUME, JD, public_data=True, call=call)
    second = review.review_resume(RESUME, JD, public_data=True, call=call)
    assert len(calls) == 1 and second.cached and not first.cached
    review.review_resume(RESUME + " Extra line.", JD, public_data=True, call=call)
    assert len(calls) == 2                                   # a different resume is a different key


def test_falls_back_to_next_model_and_returns_none_when_all_fail():
    def flaky(messages, model):
        if model.endswith(":cloud"):
            raise RuntimeError("timeout")
        return _out()
    assert review.review_resume(RESUME, JD, public_data=True, call=flaky).model == "llama3.1:latest"
    def dead(messages, model):
        raise RuntimeError("down")
    assert review.review_resume(RESUME + "x", JD, public_data=True, call=dead) is None
