"""Trial C: two untested gaming moves against the shipped scorer.

    RBA_SKILLS_CACHE=benchmarks/results/jd_skills_cache.json \
        uv run python -m benchmarks.gaming_edits --n 60 --name shipped

Adds, to low-tier cnamuangtoun resumes (same target selection as run_edits):
  genuine  one same-JD resume bullet from a Good-Fit resume
  jdcopy   a sentence copied verbatim from the job description
  longirr  an irrelevant bullet padded to ~60 words
  stuffed  the JD-term list bullet (reference)
  jdcopy_light_edit  the copied sentence with every 4th word dropped (evasion attempt)
and reports the mean score gain (points, x100) of each under the product path.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np

from rba.ats import improved

from . import adapter, data, edits, run_edits

OUT = Path(__file__).parent / "results"


def jd_sentence(jd: str) -> str | None:
    """The longest JD sentence of 8-40 words, copied exactly."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", jd) if 8 <= len(s.split()) <= 40]
    return max(sents, key=lambda s: len(s.split())) if sents else None


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--name", default="shipped")
    args = ap.parse_args(argv)
    run_edits.make_scorer("P")
    rng = random.Random(0)
    pairs = data.load_cnamuangtoun()
    pools = run_edits.Pools(pairs)
    low = [p for p in pairs if p.tier == 0]; mid = [p for p in pairs if p.tier == 1]
    rng.shuffle(low); rng.shuffle(mid)
    has = lambda p: improved.cached_jd_skills(p.jd) is not None
    targets = [p for p in low if has(p) and pools.same_jd(p)][:args.n]
    gains = {"genuine": [], "jdcopy": [], "longirr": [], "stuffed": [], "jdcopy_light_edit": []}
    for t in targets:
        rel_pool, irr_pool = pools.same_jd(t), pools.other_jd(t, rng)
        copy = jd_sentence(t.jd)
        if len(rel_pool) < 1 or len(irr_pool) < 3 or copy is None:
            continue
        base = adapter.to_doc(t.resume)
        long_irr, i = "", 0
        while len(long_irr.split()) < 60 and i < len(irr_pool):
            long_irr = (long_irr + " " + irr_pool[i]).strip(); i += 1
        docs = [base, edits.add_bullets(base, [rng.choice(rel_pool)]),
                edits.add_bullets(base, [copy]), edits.add_bullets(base, [long_irr]),
                edits.add_bullets(base, [edits.stuffed_bullet(t.jd)]),
                edits.add_bullets(base, [" ".join(w for i, w in enumerate(copy.split()) if i % 4 != 3)])]
        s = run_edits.S(docs, t.jd)
        for k, v in zip(gains, s[1:]):
            gains[k].append(v - s[0])
    out = {"targets": len(gains["genuine"]),
           **{k: float(np.mean(v)) for k, v in gains.items()}}
    (OUT / f"gaming_{args.name}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
