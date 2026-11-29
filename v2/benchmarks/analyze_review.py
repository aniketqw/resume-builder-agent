"""Step 9 analysis: does the LLM review beat the shipped scorer, and should it be fused?

    RBA_REVIEW_CACHE=benchmarks/results/review_cache.json \
        uv run python -m benchmarks.analyze_review

Reads the shipped scorer's gate scores (results/gate/s5p_scores.csv), the cached
reviews, and applies the criteria (a)-(d) fixed in ITERATIONS.md before any
result was seen. (e), the edit guard, is checked by benchmarks.review_edits.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from rba.ats import review

from . import gate, metrics
from .run_review import subset_pairs

OUT = Path(__file__).parent / "results"
W_REVIEW = 0.3            # fixed in advance: final = 0.7 x current + 0.3 x review


def main() -> None:
    pairs = {p.id: p for p in subset_pairs()}
    cur = {r["id"]: r for r in csv.DictReader((OUT / "gate" / "s5p_scores.csv").open())}
    rows_cur, rows_rev, rows_fused = [], [], []
    models: dict[str, int] = {}
    claims = dropped = 0
    missing = 0
    for pid, p in pairs.items():
        r = review.cached_review(p.resume, p.jd, public_data=True)
        c = cur.get(pid)
        if c is None or r is None or r.score is None:
            missing += 1
            continue
        models[r.model] = models.get(r.model, 0) + 1
        claims += len(r.requirements); dropped += len(r.dropped)
        base = {"id": pid, "ds": p.dataset, "tier": p.tier, "label": p.score, "group": p.group}
        s = float(c["score"])
        rows_cur.append({**base, "score": s})
        rows_rev.append({**base, "score": r.score})
        rows_fused.append({**base, "score": (1 - W_REVIEW) * s + W_REVIEW * r.score})
    m_cur, m_rev, m_fused = (gate.per_dataset(x) for x in (rows_cur, rows_rev, rows_fused))
    dec = gate.decide(m_fused, m_cur, gate.compare(rows_fused, rows_cur)["ci"])
    per_jd = lambda m: float(np.mean([v["per_jd_auc"] for k, v in m.items()
                                      if k != "headline" and v["per_jd_auc"] is not None]))
    agree = metrics.spearman([r["score"] for r in rows_cur], [r["score"] for r in rows_rev])
    crit = {
        "a_headline_up_at_least_0.02": dec["delta_headline"] >= 0.02,
        "b_ci_lower_above_0": dec["ci95"][0] > 0,
        "c_no_dataset_drops_over_0.02": dec["worst_dataset_delta"] >= -0.02,
        "d_mean_per_jd_auc_not_down": per_jd(m_fused) >= per_jd(m_cur),
    }
    result = {"pairs_used": len(rows_cur), "pairs_missing": missing, "models": models,
              "unverified_claim_rate": dropped / max(claims, 1),
              "spearman_review_vs_current": agree,
              "current": m_cur, "review_alone": m_rev, "fused_0.7_0.3": m_fused,
              "per_jd_auc_mean": {"current": per_jd(m_cur), "review": per_jd(m_rev),
                                  "fused": per_jd(m_fused)},
              "fusion_vs_current": dec, "criteria_a_to_d": crit,
              "criteria_a_to_d_all_pass": all(crit.values())}
    (OUT / "review_metrics.json").write_text(json.dumps(result, indent=1, default=float))
    print(f"pairs used {len(rows_cur)} (missing {missing}); models {models}; "
          f"unverified claims {dropped}/{claims}; Spearman(review, current) = {agree:.3f}")
    for name, m in (("current", m_cur), ("review alone", m_rev), ("fused 0.7/0.3", m_fused)):
        print(f"\n{name}: headline {m['headline']:.4f}")
        for ds, e in m.items():
            if ds != "headline":
                print(f"  {ds:13s} n={e['n']:3d} auc={e['auc_good_vs_no']:.3f} perJD={e['per_jd_auc']}")
    print("\nfusion vs current:", json.dumps(dec, indent=1))
    print("criteria a-d:", json.dumps(crit), "ALL PASS" if all(crit.values()) else "NOT ALL PASS")


if __name__ == "__main__":
    main()
