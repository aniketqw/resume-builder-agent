"""Step 9 criterion (e): bullet-gain guard with the review layer fused in.

    RBA_REVIEW_CACHE=benchmarks/results/review_cache.json \
        uv run python -m benchmarks.review_edits --n 20

Same experiment as run_edits E1 on cnamuangtoun (public data): add 5 relevant vs
5 length-matched irrelevant bullets, and one stuffed vs one genuine bullet, to
low-tier resumes; report the score gain under the shipped scorer, the review
alone, and the fused score (0.7 x shipped + 0.3 x review).
"""
from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from rba.ats import improved, review

from . import adapter, data, edits, run_edits

OUT = Path(__file__).parent / "results" / "review_edits.json"
W = 0.3


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args(argv)
    run_edits.make_scorer("P")                        # shipped scorer (env + product path)
    rng = random.Random(0)
    pairs = data.load_cnamuangtoun()
    pools = run_edits.Pools(pairs)
    low = [p for p in pairs if p.tier == 0]
    mid = [p for p in pairs if p.tier == 1]
    rng.shuffle(low); rng.shuffle(mid)
    has = lambda p: improved.cached_jd_skills(p.jd) is not None
    targets = [p for p in low if has(p) and pools.same_jd(p)][:args.n]
    plans = []                                        # (target, docs by kind)
    for t in targets:
        rel_pool, irr_pool = pools.same_jd(t), pools.other_jd(t, rng)
        if len(rel_pool) < 5 or len(irr_pool) < 5:
            continue
        base = adapter.to_doc(t.resume)
        rel = rng.sample(rel_pool, 5)
        irr = [edits.nearest_length(irr_pool, len(r.split()), rng) for r in rel]
        plans.append((t, {"base": base, "rel5": edits.add_bullets(base, rel),
                          "irr5": edits.add_bullets(base, irr),
                          "genuine1": edits.add_bullets(base, rel[:1]),
                          "stuffed1": edits.add_bullets(base, [edits.stuffed_bullet(t.jd)])}))
    print(f"{len(plans)} targets", flush=True)
    jobs = [(t, k, d) for t, docs in plans for k, d in docs.items()]

    def rev(job):
        t, _, d = job
        r = review.review_resume(d.as_text(), t.jd, public_data=True)
        return None if r is None else r.score

    with ThreadPoolExecutor(args.workers) as ex:
        rev_scores = list(ex.map(rev, jobs))
    by: dict = {}
    for (t, k, d), rs in zip(jobs, rev_scores):
        by.setdefault(t.id, {"t": t})[k] = {"doc": d, "rev": rs}
    gains = {k: {"cur": [], "rev": [], "fused": []} for k in ("rel5", "irr5", "genuine1", "stuffed1")}
    for rec in by.values():
        t = rec["t"]
        kinds = ["base", "rel5", "irr5", "genuine1", "stuffed1"]
        if any(rec[k]["rev"] is None for k in kinds):
            continue
        cur = run_edits.S([rec[k]["doc"] for k in kinds], t.jd)        # points (x100)
        fused = [(1 - W) * c / 100 + W * rec[k]["rev"] for c, k in zip(cur, kinds)]
        for i, k in enumerate(kinds[1:], start=1):
            gains[k]["cur"].append(cur[i] - cur[0])
            gains[k]["rev"].append((rec[k]["rev"] - rec["base"]["rev"]) * 100)
            gains[k]["fused"].append((fused[i] - fused[0]) * 100)
    out = {"targets_used": len(gains["rel5"]["cur"])}
    for name in ("cur", "rev", "fused"):
        m = {k: float(np.mean(v[name])) for k, v in gains.items()}
        m["ratio_rel5_over_irr5"] = m["rel5"] / m["irr5"] if m["irr5"] > 0 else None
        out[name] = m
    out["criterion_e"] = {
        "fused_ratio_at_least_5.7": (out["fused"]["ratio_rel5_over_irr5"] or 0) >= 5.7,
        "stuffed_not_above_genuine": out["fused"]["stuffed1"] <= out["fused"]["genuine1"]}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
