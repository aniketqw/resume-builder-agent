"""Trial F: fit channel weights on the tuning panel, check on the eval panel.

    RBA_SKILLS_CACHE=benchmarks/results/jd_skills_cache.json \
        uv run python -m benchmarks.fit_weights

Channels are computed once per (resume, JD) and per (resume, distractor JD) via
the product path with specificity off; fusion + specificity are then redone in
numpy for every weight point, exactly as `improved.fuse` / `apply_specificity`.
"""
from __future__ import annotations

import itertools
import json
import os
import pickle
from pathlib import Path

import numpy as np

from . import adapter, gate

CH = ("dense", "lexical", "skills")
OUT = Path(__file__).parent / "results" / "gate"
DUMP = Path(__file__).parent / ".cache" / "channels_{}.pkl"


def dump(panel: str) -> list[dict]:
    path = Path(str(DUMP).format(panel))
    if path.exists():
        return pickle.loads(path.read_bytes())
    os.environ.update({"RBA_SCORER": "improved", "RBA_SKILLS_MODE": "cache",
                       "RBA_SPECIFICITY": "off"})
    from rba.ats import improved
    gate._load_cache()
    pairs = gate.load_panel(list(gate.PANEL), panel)
    by: dict[str, list] = {}
    for p in pairs:
        by.setdefault(p.group, []).append(p)
    rows = []
    for i, ps in enumerate(by.values()):
        jd = ps[0].jd
        docs = [improved.prepare_doc(adapter.to_doc(p.resume), jd) for p in ps]
        own = adapter.score_docs(docs, jd, shortcut_skills=False)
        dis = [adapter.score_docs(docs, d, shortcut_skills=False)
               for d in improved.distractor_jds(jd)]
        for j, p in enumerate(ps):
            rows.append({"id": p.id, "ds": p.dataset, "tier": p.tier, "label": p.score,
                         "group": p.group, "own": dict(own[j].channels or {}),
                         "dis": [dict(d[j].channels or {}) for d in dis]})
        if i % 20 == 0:
            print(f"  {panel}: {i}/{len(by)} JDs", flush=True)
    gate._save_cache()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(rows))
    return rows


def _fuse(ch: dict, w: dict) -> float:
    used = {k: v for k, v in ch.items() if v is not None and w.get(k, 0) > 0}
    tot = sum(w[k] for k in used)
    return sum(w[k] * used[k] for k in used) / tot if tot > 0 else 0.0


def scores(rows: list[dict], w: dict, lam: float = 0.5) -> list[dict]:
    out = []
    for r in rows:
        if not r["own"]:            # validity guard: raw 0, specificity leaves it
            s = 0.0
        else:
            s = _fuse(r["own"], w)
            if r["dis"]:
                s -= lam * float(np.mean([_fuse(d, w) if d else 0.0 for d in r["dis"]]))
            s = max(0.0, min(1.0, s))
        out.append({**{k: r[k] for k in ("id", "ds", "tier", "label", "group")}, "score": s})
    return out


def mean_pj(m: dict) -> float:
    return float(np.mean([v["per_jd_auc"] for k, v in m.items() if k != "headline"]))


def main() -> None:
    shipped = {"dense": 0.5, "lexical": 0.2, "skills": 0.3}
    ev = dump("eval")
    ref_m = gate.per_dataset(scores(ev, shipped))
    s5p = json.loads((OUT / "s5p_metrics.json").read_text())["metrics"]
    print(f"sanity: dumped-shipped headline {ref_m['headline']:.4f} vs s5p {s5p['headline']:.4f}")
    tu = dump("tune")
    grid = []
    for a, b in itertools.product(range(21), range(21)):
        if a + b > 20:
            continue
        w = {"dense": a / 20, "lexical": b / 20, "skills": (20 - a - b) / 20}
        m = gate.per_dataset(scores(tu, w))
        grid.append((mean_pj(m), m["headline"], w))
    grid.sort(key=lambda g: -g[0])
    tune_ship = gate.per_dataset(scores(tu, shipped))
    print(f"tune shipped: perJD {mean_pj(tune_ship):.4f} headline {tune_ship['headline']:.4f}")
    for g in grid[:5]:
        print(f"tune top: perJD {g[0]:.4f} headline {g[1]:.4f} {g[2]}")
    best = grid[0][2]
    new_m = gate.per_dataset(scores(ev, best))
    res = {"weights": best, "tune_top5": [(g[0], g[1], g[2]) for g in grid[:5]],
           "tune_shipped": {"perjd": mean_pj(tune_ship), "headline": tune_ship["headline"]},
           "eval_new": new_m, "eval_ref": ref_m, "rule_v2": gate.decide_v2(new_m, ref_m)}
    print(json.dumps({"weights": best, "rule_v2": res["rule_v2"],
                      "eval_new_perds": {k: v.get("per_jd_auc") for k, v in new_m.items() if k != "headline"},
                      "eval_ref_perds": {k: v.get("per_jd_auc") for k, v in ref_m.items() if k != "headline"}},
                     indent=1, default=float))
    (OUT / "f_weights.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
