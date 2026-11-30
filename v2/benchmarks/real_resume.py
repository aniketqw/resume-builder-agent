"""Real-resume check: the owner's own resume, scored locally against public JDs.

    RBA_SKILLS_CACHE=benchmarks/results/jd_skills_cache.json \
        uv run --extra bench python -m benchmarks.real_resume --resume fixtures/aniket_agents_clean.txt

The resume never leaves this machine: dense/BM25/skills matching is local, and
the LLM only ever saw the public job descriptions (cached skills). Output
contains no resume text. Two checks:
  1. Ranking: does each scorer put AI/software JDs above unrelated ones?
     (JD relevance here is a keyword heuristic -- a proxy, not a human label;
     the CSV also lists every JD so the owner can hand-label.)
  2. Edits: score change when one bullet is added to the resume, against the
     AI-engineering JDs: relevant, irrelevant, pasted-JD-sentence, stuffed.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path

import numpy as np

from rba.ats import improved

from . import adapter, data, edits, gate, metrics

OUT = Path(__file__).parent / "results"
TECH = re.compile(r"\b(machine learning|llm|large language|ai engineer|artificial intelligence|"
                  r"software engineer|software developer|backend|python|data scientist|"
                  r"deep learning|nlp|full.?stack|devops|data engineer|developer)\b", re.I)
AI = re.compile(r"\b(machine learning|llm|large language|nlp|deep learning|artificial intelligence|"
                r"ai engineer|ml engineer|data scientist|generative|rag|langchain)\b", re.I)


def jds() -> list[str]:
    seen, out = set(), []
    for p in gate.load_panel(["0xnbk", "cnamuangtoun", "netsol"], "eval"):
        if p.group not in seen:
            seen.add(p.group); out.append(p.jd)
    return out


def score_all(doc, jd_list, mode: str) -> list[float]:
    cfg = gate.SCORERS["baseline" if mode == "default" else "improved"]
    os.environ.update(cfg["env"])
    out = []
    for jd in jd_list:
        d = improved.prepare_doc(doc, jd)
        out.append(adapter.score_docs([d], jd, shortcut_skills=cfg["shortcut"])[0].raw * 100)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", required=True)
    ap.add_argument("--name", default="owner")
    args = ap.parse_args(argv)
    text = Path(args.resume).read_text()
    doc = adapter.to_doc(text)
    gate._load_cache()
    J = jds()
    tech = np.array([1 if len(TECH.findall(j)) >= 3 else 0 for j in J])
    ai = np.array([1 if len(AI.findall(j)) >= 3 else 0 for j in J])
    print(f"{len(J)} JDs: {tech.sum()} tech-like, {ai.sum()} AI/ML-like")
    res = {"jds": len(J), "tech_like": int(tech.sum()), "ai_like": int(ai.sum())}
    scores = {m: np.array(score_all(doc, J, m)) for m in ("default", "improved")}
    for m, s in scores.items():
        res[m] = {"auc_tech_vs_nontech": metrics.pairwise_auc(s, tech, 1, 0),
                  "auc_ai_vs_rest": metrics.pairwise_auc(s, ai, 1, 0),
                  "mean_tech": float(s[tech == 1].mean()), "mean_nontech": float(s[tech == 0].mean()),
                  "mean_ai": float(s[ai == 1].mean()) if ai.sum() else None,
                  "top10_tech_share": float(tech[np.argsort(-s)[:10]].mean()),
                  "top10_ai_share": float(ai[np.argsort(-s)[:10]].mean())}
        print(m, json.dumps(res[m], indent=1))
    with (OUT / f"real_{args.name}_ranking.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["jd_first_80_chars", "tech_like", "ai_like", "default", "improved", "your_label_fit_0_1_2"])
        for j, t, a, d, i in zip(J, tech, ai, scores["default"], scores["improved"], strict=True):
            w.writerow([" ".join(j.split())[:80], t, a, round(d, 2), round(i, 2), ""])
    # edits on the tech-like JDs. "Genuine" = a bullet from the owner's OTHER resume
    # variants that this one lacks, picked by overlap with the JD.
    targets = [j for j, t in zip(J, tech, strict=True) if t]
    pairs = data.load_cnamuangtoun()
    irr_pool = [b for p in pairs if p.tier == 0 for b in adapter.segment(p.resume)
                if 8 <= len(b.split()) <= 30][:400]
    have = {" ".join(b.split()).lower() for b in adapter.segment(text)}
    others = []
    for f in sorted(Path(args.resume).parent.glob("aniket_*.txt")):
        if f.resolve() != Path(args.resume).resolve():
            others += [b for b in adapter.segment(f.read_text())
                       if 8 <= len(b.split()) <= 30 and " ".join(b.split()).lower() not in have]
    rng = np.random.default_rng(0)
    gains = {m: {"relevant": [], "irrelevant": [], "jdcopy": [], "stuffed": []} for m in scores}
    for jd in targets:
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", jd) if 8 <= len(s.split()) <= 40]
        jt = set(improved.tokenize(jd))
        if not others or not sents:
            continue
        rel = max(others, key=lambda b: len(jt & set(improved.tokenize(b))) / (len(set(improved.tokenize(b))) or 1))
        variants = {"relevant": rel, "irrelevant": str(rng.choice(irr_pool)),
                    "jdcopy": max(sents, key=len), "stuffed": edits.stuffed_bullet(jd)}
        for m in scores:
            base = score_all(doc, [jd], m)[0]
            for k, b in variants.items():
                gains[m][k].append(score_all(edits.add_bullets(doc, [b]), [jd], m)[0] - base)
    res["edit_gain_points"] = {m: {k: (float(np.mean(v)) if v else None) for k, v in g.items()}
                               for m, g in gains.items()}
    res["edit_targets"] = len(gains["default"]["relevant"])
    print(json.dumps(res["edit_gain_points"], indent=1), "targets", res["edit_targets"])
    (OUT / f"real_{args.name}.json").write_text(json.dumps(res, indent=1, default=float))
    gate._save_cache()


if __name__ == "__main__":
    main()
