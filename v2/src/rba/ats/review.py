"""An LLM review of a resume against a job description, beside the score.

The deterministic score (`ats/score.py`, `ats/improved.py`) stays the headline
number and is never replaced by this. This module answers a different question
that similarity cannot: for each requirement in the posting, *which resume line
supports it and how strongly*, in words a person can read and argue with.

Rules that keep it honest:

* **Every claim quotes the resume.** A "strong" or "weak" support whose quote is
  not in the resume text is downgraded to "none" and listed in `dropped`, the
  same idea as `ats/extract.source_verify`: the model proposes, this module
  disposes. A reviewer that can invent evidence is worse than no reviewer.
* **Deterministic as far as a model can be:** temperature 0 (project config),
  schema-validated output, and results cached on disk per (model, resume, JD).
* **Privacy:** resumes go to local models only. Cloud models (names ending
  ":cloud") are used only when the caller declares the data public (the
  benchmark datasets) or RBA_REVIEW_ALLOW_HOSTED=1 is set.
* Reuses the project's `OllamaClient`; no new HTTP code.

Opt-in: nothing imports this module.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

log = logging.getLogger(__name__)

SUPPORT_VALUE = {"strong": 1.0, "weak": 0.5, "none": 0.0}
MAX_REQUIREMENTS = 8
MODELS_PUBLIC = tuple(os.environ.get("RBA_REVIEW_MODELS",
                                     "glm-5.3:cloud,llama3.1:latest").split(","))
MODELS_LOCAL = tuple(m for m in MODELS_PUBLIC if not m.endswith(":cloud")) or ("llama3.1:latest",)
CACHE_PATH = Path(os.environ.get("RBA_REVIEW_CACHE",
                                 Path.home() / ".cache" / "rba" / "reviews.json"))

_PROMPT = """You are reviewing a resume against a job description.

1. List up to %d of the job description's most important requirements (skills, tools, experience, qualifications).
2. For each, find the resume line that best supports it and rate the support:
   - "strong": the resume line clearly shows the requirement.
   - "weak": partial or related evidence. If the resume shows a closely related tool or skill rather than the exact one (for example MySQL for PostgreSQL), rate "weak" and say so in the reason.
   - "none": no supporting line. Leave quote empty.
3. The quote MUST be copied exactly, word for word, from the resume. Do not paraphrase.
4. Keep each reason to one short sentence.
5. Reply with ONLY a JSON object, no markdown and no other text, in exactly this shape:
{"requirements": [{"requirement": "...", "support": "strong", "quote": "...", "reason": "..."}]}

JOB DESCRIPTION:
%s

RESUME:
%s
"""


class Requirement(BaseModel):
    requirement: str = Field(description="A requirement taken from the job description")
    support: Literal["strong", "weak", "none"]
    quote: str = Field(description="Exact resume line supporting it, or empty")
    reason: str = Field(description="One short sentence")


class ReviewOut(BaseModel):
    requirements: list[Requirement] = Field(min_length=1)


@dataclass
class ReviewResult:
    requirements: list[Requirement]
    dropped: list[str] = field(default_factory=list)   # claims whose quote was not in the resume
    model: str = ""
    cached: bool = False

    @property
    def score(self) -> float | None:
        """Mean support over the requirements, 0-1; None if there were none."""
        if not self.requirements:
            return None
        return sum(SUPPORT_VALUE[r.support] for r in self.requirements) / len(self.requirements)

    @property
    def missing(self) -> list[str]:
        return [r.requirement for r in self.requirements if r.support == "none"]

    def to_dict(self) -> dict:
        return {"score": self.score, "model": self.model, "cached": self.cached,
                "requirements": [r.model_dump() for r in self.requirements],
                "missing": self.missing, "dropped_unverified": self.dropped}


# --------------------------------------------------------------------------
# verification
# --------------------------------------------------------------------------

def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s+#./-]", " ", (text or "").lower()).split())


def verify(out: ReviewOut, resume_text: str) -> tuple[list[Requirement], list[str]]:
    """Downgrade any claim whose quote is not in the resume; return what was dropped."""
    haystack = _norm(resume_text)
    kept: list[Requirement] = []
    dropped: list[str] = []
    for req in out.requirements[:MAX_REQUIREMENTS]:
        quote = _norm(req.quote.rstrip(". …"))
        if req.support == "none":
            kept.append(req.model_copy(update={"quote": ""}))
        elif quote and quote in haystack:
            kept.append(req)
        else:
            dropped.append(req.requirement)
            kept.append(Requirement(requirement=req.requirement, support="none", quote="",
                                    reason="No supporting line found in the resume."))
    return kept, dropped


# --------------------------------------------------------------------------
# model call (project's OllamaClient) + cache
# --------------------------------------------------------------------------

_cache_lock = threading.Lock()
_cloud_failures = 0
_cloud_down_until = 0.0
CLOUD_COOLDOWN_S = 90.0


def _key(model: str, resume: str, jd: str) -> str:
    blob = "\x1f".join([model, " ".join(resume.split()), " ".join(jd.split())])
    return hashlib.sha256(blob.encode()).hexdigest()[:24]


def _load_cache() -> dict:
    try:
        return json.loads(CACHE_PATH.read_text())
    except Exception:
        return {}


def _run_sync(coro):
    import asyncio
    import concurrent.futures
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(1) as ex:
        return ex.submit(asyncio.run, coro).result()


def _ollama_call(messages: list[dict], model: str) -> ReviewOut:
    from ..config import Config
    from ..ollama_client import OllamaClient

    async def go() -> ReviewOut:
        async with OllamaClient(Config.load()) as client:
            out, _ = await client.structured(messages, ReviewOut, model=model, node="review")
        return out

    return _run_sync(go())


def allowed_models(public_data: bool) -> tuple[str, ...]:
    hosted_ok = public_data or os.environ.get("RBA_REVIEW_ALLOW_HOSTED") == "1"
    return MODELS_PUBLIC if hosted_ok else MODELS_LOCAL


def review_resume(resume_text: str, jd_text: str, *, public_data: bool = False,
                  call=_ollama_call) -> ReviewResult | None:
    """The review for one (resume, JD), or None if every allowed model failed.

    `public_data=True` is the caller's statement that the texts are public
    (dataset resumes/JDs), which allows cloud models. Anything else stays local.
    """
    global _cloud_failures, _cloud_down_until
    for model in allowed_models(public_data):
        # After 3 straight failures the cloud model is skipped for a cool-down,
        # not for the rest of the process: one timeout burst must not demote a
        # long batch to the slow local model for good.
        if model.endswith(":cloud") and time.time() < _cloud_down_until:
            continue
        key = _key(model, resume_text, jd_text)
        with _cache_lock:
            hit = _load_cache().get(key)
        if hit is not None:
            reqs = [Requirement(**r) for r in hit["requirements"]]
            return ReviewResult(reqs, hit.get("dropped", []), model, cached=True)
        messages = [{"role": "user",
                     "content": _PROMPT % (MAX_REQUIREMENTS, jd_text[:3500], resume_text[:6000])}]
        try:
            out = call(messages, model)
        except Exception as exc:
            log.warning("review via %s failed: %s", model, exc)
            if model.endswith(":cloud"):
                _cloud_failures += 1
                if _cloud_failures >= 3:
                    _cloud_down_until = time.time() + CLOUD_COOLDOWN_S
                    _cloud_failures = 0
            continue
        if model.endswith(":cloud"):
            _cloud_failures = 0
        reqs, dropped = verify(out, resume_text)
        with _cache_lock:
            cache = _load_cache()
            cache[key] = {"requirements": [r.model_dump() for r in reqs], "dropped": dropped}
            CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            CACHE_PATH.write_text(json.dumps(cache))
        return ReviewResult(reqs, dropped, model)
    return None


_MEM: dict | None = None


def cached_review(resume_text: str, jd_text: str, *, public_data: bool = False) -> ReviewResult | None:
    """Cache lookup only: never calls a model (for scoring many pairs after a run)."""
    global _MEM
    if _MEM is None:
        _MEM = _load_cache()
    for model in allowed_models(public_data):
        hit = _MEM.get(_key(model, resume_text, jd_text))
        if hit is not None:
            return ReviewResult([Requirement(**r) for r in hit["requirements"]],
                                hit.get("dropped", []), model, cached=True)
    return None
