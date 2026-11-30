"""Offline smoke test of the improved scorer's headline behaviours.

Not a benchmark (that needs datasets and the embedding model; see benchmarks/).
This only guards the directions the benchmark established, on tiny hand-written
texts with no network and no model: if a refactor flips one of these, CI fails
before anyone has to re-run the benchmark.
"""
import pytest

from rba.ats.batch import Candidate, score_many
from rba.resume.chunking import document_chunks
from rba.resume.document import Bullet, Entry, ResumeDoc, Section

JD = ("We are hiring a backend engineer. You will build Python services on AWS, "
      "design PostgreSQL schemas, run Docker containers in production and write "
      "automated tests. Experience with Kafka and REST APIs is a plus.")
RELEVANT = ("Built Python REST services on AWS backed by PostgreSQL and shipped "
            "them in Docker containers with automated tests")
IRRELEVANT = ("Managed a retail floor team of twelve, handled customer complaints "
              "and scheduled seasonal staff across three store regions")
STUFFED = "python aws postgresql docker kafka rest api tests backend services engineer"


def _doc(*texts):
    return ResumeDoc(sections=[Section("Resume", entries=[
        Entry(title="e", bullets=[Bullet(t) for t in texts])])])


def _score(doc):
    cand = Candidate(id="x", text=doc.as_text(), skills=doc.skills(),
                     chunks=tuple(document_chunks(doc)))
    return score_many([cand], JD, required_skills=[], preferred_skills=[],
                      use_dense=False)[0].raw * 100


@pytest.fixture(autouse=True)
def improved(monkeypatch):
    monkeypatch.setenv("RBA_SCORER", "improved")
    monkeypatch.setenv("RBA_SKILLS_MODE", "cache")      # never calls a model


BASE = ("Wrote internal tooling in Go for the finance team and documented the "
        "reconciliation process for new joiners")


def test_matching_resume_outscores_unrelated_one():
    assert _score(_doc(RELEVANT)) > _score(_doc(IRRELEVANT))


def test_relevant_bullet_adds_more_than_irrelevant_bullet():
    base = _score(_doc(BASE))
    rel = _score(_doc(BASE, RELEVANT)) - base
    irr = _score(_doc(BASE, IRRELEVANT)) - base
    assert rel > 0 and rel > 2 * irr


def test_keyword_stuffed_bullet_adds_almost_nothing():
    from rba.ats.improved import prepare_doc
    base = _score(prepare_doc(_doc(BASE), JD))
    stuffed = _score(prepare_doc(_doc(BASE, STUFFED), JD)) - base
    assert abs(stuffed) < 1.0


def test_garbage_input_scores_zero():
    assert _score(_doc("asdf qwer")) == 0.0
