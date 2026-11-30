"""POST /api/review: an LLM's requirement-by-requirement reading, beside the score.

Opt-in (RBA_REVIEW=on). Never changes the score. The resume text goes to LOCAL
Ollama models only; hosted (":cloud") models are used only if the operator also
sets RBA_REVIEW_ALLOW_HOSTED=1. Every "strong"/"weak" claim must quote the
resume or it is downgraded to "none" (see rba.ats.review.verify).
"""
from __future__ import annotations

import asyncio
import os

from fastapi import APIRouter, HTTPException, Request

from rba.ats import review

from ..models import ScoreRequest
from .score import _resolve

router = APIRouter()


def review_enabled() -> bool:
    return os.environ.get("RBA_REVIEW", "off").strip().lower() in ("on", "1", "true")


@router.get("/review/status")
async def review_status() -> dict:
    return {"enabled": review_enabled(), "models": list(review.allowed_models(False)),
            "hosted_allowed": os.environ.get("RBA_REVIEW_ALLOW_HOSTED") == "1"}


@router.post("/review")
async def review_one(request: Request, body: ScoreRequest) -> dict:
    if not review_enabled():
        raise HTTPException(404, "the LLM review is off; set RBA_REVIEW=on to enable it")
    _session, doc, (jd, _required, _preferred, _synthetic) = _resolve(request, body)
    result = await asyncio.to_thread(review.review_resume, doc.as_text(), jd)
    if result is None:
        raise HTTPException(503, "no review model answered; is Ollama running?")
    return result.to_dict()
