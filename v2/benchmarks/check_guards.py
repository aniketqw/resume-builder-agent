"""Out-of-sample check of the stuffing and validity guards.

    uv run python -m benchmarks.check_guards

False positives: genuine resume sentences (0xnbk, cnamuangtoun: datasets the
thresholds were never tuned on) flagged as stuffed / pairs refused as invalid.
True positives: deliberately stuffed bullets (`edits.stuffed_bullet`).
"""
from __future__ import annotations

import json
from pathlib import Path

from rba.ats import improved
from rba.ats.lexical import tokenize

from . import adapter, data, edits

OUT = Path(__file__).parent / "results" / "guard_check.json"


def main() -> None:
    base = data.load_0xnbk()
    pairs = data.jd_subset(base, 60) + data.jd_subset(data.load_cnamuangtoun(base), 60)
    bullets = flagged = resumes_hit = refused = 0
    tp = n_stuffed = 0
    examples = []
    for p in pairs:
        terms = set(tokenize(p.jd))
        doc = adapter.to_doc(p.resume)
        hit = False
        for b in doc.all_bullets():
            bullets += 1
            if improved.looks_stuffed(b.text, terms):
                flagged += 1; hit = True
                if len(examples) < 5:
                    examples.append(b.text[:140])
        resumes_hit += hit
        ok, _ = improved.check_valid(doc.as_text(), p.jd)
        refused += (not ok)
        sb = edits.stuffed_bullet(p.jd)
        for text in (sb if isinstance(sb, (list, tuple)) else [sb]):
            n_stuffed += 1
            tp += improved.looks_stuffed(text if isinstance(text, str) else text.text, terms)
    res = {"pairs": len(pairs), "bullets": bullets, "fp_bullets": flagged,
           "fp_bullet_rate": flagged / bullets, "resumes_with_fp": resumes_hit,
           "fp_resume_rate": resumes_hit / len(pairs), "refused_valid_pairs": refused,
           "stuffed_tested": n_stuffed, "stuffed_caught": tp,
           "tp_rate": tp / max(n_stuffed, 1), "fp_examples": examples}
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
