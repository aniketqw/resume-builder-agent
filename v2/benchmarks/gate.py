"""Iteration gate: measure a scorer on a fixed panel and decide accept/reject.

    uv run python -m benchmarks.gate --name base --scorer baseline
    uv run python -m benchmarks.gate --name s1 --scorer improved --ref base

The scorer runs through the product path (`score_many`, `RBA_SCORER` switch), on
the same panel of pairs every time, so any change in the numbers comes from the
change under test. Chunk embeddings are cached on disk
(benchmarks/.cache/), so after the first run a gate takes seconds, not minutes.

Accept rule, fixed BEFORE looking at any result (so it cannot be bent to fit):
    headline  = mean over datasets of AUC(Good vs No Fit)
    ACCEPT if   (a) headline improves over --ref,
            and (b) no dataset's AUC drops by more than 0.02,
            and (c) the lower end of the 95% JD-cluster bootstrap interval of
                    the headline difference is above -0.01.
Steps that target a specific behaviour add their own guard metric (edit
experiments); those are reported separately in benchmarks/ITERATIONS.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np

from . import adapter, data, metrics

ROOT = Path(__file__).parent
OUT = ROOT / "results" / "gate"
CACHE_FILE = Path(os.environ.get("GATE_CACHE", ROOT / ".cache" / "dense_chunks.pkl"))
# JDs per dataset. Prefixes of the deterministic ordering used for the LLM-skills
# cache, so every JD here already has extracted skills.
PANEL = {"0xnbk": 30, "cnamuangtoun": 30, "netsol": 30, "screening": 100}
SCORERS = {
    # product default, as benchmarked so far (shortcut skills)
    "baseline": {"env": {"RBA_SCORER": "default"}, "shortcut": True},
    # RBA_SCORER=improved: validity guard, capped BM25, LLM JD skills (alias-table
    # fallback when none), stuffing guard
    "improved": {"env": {"RBA_SCORER": "improved", "RBA_SKILLS_MODE": "cache"}, "shortcut": False},
    # step 5 experiment: score minus 0.5 x mean score against 3 unrelated JDs
    "specificity": {"env": {"RBA_SCORER": "improved", "RBA_SKILLS_MODE": "cache"},
                    "shortcut": False, "specificity": (3, 0.5)},
}


# Tuning panel: JDs ranked after the evaluation panel's, so tuned settings are
# confirmed on JDs they were never fitted to.
TUNE = {"0xnbk": (60, 30), "cnamuangtoun": (60, 30), "netsol": (60, 30), "screening": (200, 100)}


def load_panel(names, panel: str = "eval") -> list[data.Pair]:
    pairs: list[data.Pair] = []
    base = data.load_0xnbk()
    for ds in names:
        if panel == "tune":
            allp = {"0xnbk": base, "cnamuangtoun": None, "netsol": None, "screening": None}[ds]
            if ds == "cnamuangtoun":
                allp = data.load_cnamuangtoun(base)
            elif ds == "netsol":
                allp = data.load_netsol()
            elif ds == "screening":
                allp = data.load_screening()
            big, small = TUNE[ds]
            skip = {p.group for p in data.jd_subset(allp, small)}
            pairs += [p for p in data.jd_subset(allp, big) if p.group not in skip]
            continue
        if ds == "0xnbk":
            allp = base
        elif ds == "cnamuangtoun":
            allp = data.load_cnamuangtoun(base)
        elif ds == "netsol":
            allp = data.load_netsol()
        else:
            allp = data.load_screening()
        pairs += data.jd_subset(allp, PANEL[ds])
    return pairs


def _load_cache() -> None:
    if CACHE_FILE.exists():
        adapter.CACHE._chunks.update(pickle.loads(CACHE_FILE.read_bytes()))


def _save_cache() -> None:
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    CACHE_FILE.write_bytes(pickle.dumps(dict(adapter.CACHE._chunks)))


def run(scorer: str, pairs: list[data.Pair]) -> list[dict]:
    from rba.ats import improved
    cfg = SCORERS[scorer]
    os.environ.update(cfg["env"])
    _load_cache()
    by_jd: dict[str, list[data.Pair]] = {}
    for p in pairs:
        by_jd.setdefault(p.group, []).append(p)
    rows, t0, done = [], time.time(), 0
    spec = cfg.get("specificity")
    keys = sorted(by_jd)
    for jd_pairs in by_jd.values():
        jd = jd_pairs[0].jd
        docs = [improved.prepare_doc(adapter.to_doc(p.resume), jd) for p in jd_pairs]
        scored = adapter.score_docs(docs, jd, shortcut_skills=cfg["shortcut"])
        generic = [0.0] * len(jd_pairs)
        if spec:
            k, lam = spec
            own = keys.index(jd_pairs[0].group)
            others = [by_jd[keys[(own + 1 + 7 * j) % len(keys)]][0].jd for j in range(k)]
            for other in others:
                for i, s in enumerate(adapter.score_docs(docs, other, shortcut_skills=cfg["shortcut"])):
                    generic[i] += lam * s.raw / k
        for p, s, g in zip(jd_pairs, scored, generic, strict=True):
            rows.append({"id": p.id, "ds": p.dataset, "tier": p.tier, "label": p.score,
                         "group": p.group, "score": s.raw - g})
        done += len(jd_pairs)
        if done % 200 < len(jd_pairs):
            print(f"  {done}/{len(pairs)}  {done / (time.time() - t0):.1f} pairs/s", flush=True)
    _save_cache()
    return rows


def _auc_gn(rows):
    t = np.array([r["tier"] for r in rows]); s = np.array([r["score"] for r in rows])
    return metrics.pairwise_auc(s, t, 2, 0)


def per_dataset(rows: list[dict]) -> dict:
    out = {}
    for ds in dict.fromkeys(r["ds"] for r in rows):
        sub = [r for r in rows if r["ds"] == ds]
        s = np.array([r["score"] for r in sub]); t = np.array([r["tier"] for r in sub])
        e = {"n": len(sub), "auc_good_vs_no": _auc_gn(sub)}
        lab = np.array([np.nan if r["label"] is None else r["label"] for r in sub])
        if np.isfinite(lab).sum() > 30:
            m = np.isfinite(lab); e["spearman"] = metrics.spearman(s[m], lab[m])
        by: dict = {}
        for r in sub:
            by.setdefault(r["group"], []).append(r)
        vals = [_auc_gn(g) for g in by.values()
                if any(x["tier"] == 2 for x in g) and any(x["tier"] == 0 for x in g)]
        e["per_jd_auc"] = float(np.mean(vals)) if vals else None
        out[ds] = e
    out["headline"] = float(np.mean([v["auc_good_vs_no"] for v in out.values()]))
    return out


def compare(new: list[dict], ref: list[dict], n_boot: int = 300, seed: int = 0) -> dict:
    """Paired JD-cluster bootstrap of the headline difference (new - ref)."""
    ref_by = {r["id"]: r for r in ref}
    rng = np.random.default_rng(seed)
    groups = {}
    for r in new:
        if r["id"] in ref_by:
            groups.setdefault(r["ds"], {}).setdefault(r["group"], []).append(r)
    diffs = []
    for _ in range(n_boot):
        per_ds = []
        for ds, g in groups.items():
            keys = list(g)
            pick = rng.integers(0, len(keys), len(keys))
            a = [r for k in pick for r in g[keys[k]]]
            b = [ref_by[r["id"]] for r in a]
            try:
                per_ds.append(_auc_gn(a) - _auc_gn(b))
            except ValueError:
                continue
        if per_ds:
            diffs.append(float(np.mean(per_ds)))
    return {"ci": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}


def decide(new_m: dict, ref_m: dict, ci: list[float]) -> dict:
    d_head = new_m["headline"] - ref_m["headline"]
    worst = min(new_m[d]["auc_good_vs_no"] - ref_m[d]["auc_good_vs_no"]
                for d in new_m if d != "headline" and d in ref_m)
    ok = d_head > 0 and worst >= -0.02 and ci[0] > -0.01
    return {"delta_headline": d_head, "worst_dataset_delta": worst, "ci95": ci,
            "decision": "ACCEPT" if ok else "REJECT"}


def decide_v2(new_m: dict, ref_m: dict) -> dict:
    """Accept rule v2 (ITERATIONS.md trials 10-12): ranking within a job first."""
    ds = [d for d in new_m if d != "headline" and d in ref_m]
    pj = lambda m, d: m[d]["per_jd_auc"] if m[d]["per_jd_auc"] is not None else 0.0
    d_pj = float(np.mean([pj(new_m, d) - pj(ref_m, d) for d in ds]))
    worst_pj = min(pj(new_m, d) - pj(ref_m, d) for d in ds)
    d_head = new_m["headline"] - ref_m["headline"]
    ok = d_pj >= 0.005 and d_head >= -0.01 and worst_pj >= -0.02
    return {"delta_mean_per_jd_auc": d_pj, "delta_headline": d_head,
            "worst_dataset_per_jd_delta": worst_pj,
            "rule_v2_a_to_c": "PASS" if ok else "FAIL"}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--scorer", required=True, choices=list(SCORERS))
    ap.add_argument("--ref", default=None, help="name of an earlier gate run to compare to")
    ap.add_argument("--datasets", default=",".join(PANEL))
    ap.add_argument("--panel", default="eval", choices=["eval", "tune"])
    ap.add_argument("--env", action="append", default=[], help="KEY=VAL set before scoring")
    args = ap.parse_args(argv)
    for kv in args.env:
        k, v = kv.split("=", 1); SCORERS[args.scorer]["env"][k] = v
    names = [d for d in args.datasets.split(",") if d]
    pairs = load_panel(names, args.panel)
    print(f"panel: {len(pairs)} pairs over {len(names)} datasets", flush=True)
    rows = run(args.scorer, pairs)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{args.name}_scores.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    m = per_dataset(rows)
    result = {"name": args.name, "scorer": args.scorer, "metrics": m}
    print(f"\n{args.name}  headline AUC(Good vs No) = {m['headline']:.4f}")
    for ds, e in m.items():
        if ds != "headline":
            sp = f" spearman={e['spearman']:.3f}" if "spearman" in e else ""
            print(f"  {ds:13s} n={e['n']:4d} auc={e['auc_good_vs_no']:.3f} perJD={e['per_jd_auc']}{sp}")
    if args.ref:
        ref = list(csv.DictReader((OUT / f"{args.ref}_scores.csv").open()))
        ref = [{**r, "tier": int(r["tier"]), "score": float(r["score"]),
                "label": None if r["label"] in ("", "None") else float(r["label"])} for r in ref]
        ref_m = per_dataset(ref)
        result["vs"] = {"ref": args.ref, **decide(m, ref_m, compare(rows, ref)["ci"])}
        result["vs_v2"] = decide_v2(m, ref_m)
        print(f"\nvs {args.ref}: {json.dumps(result['vs'], indent=1)}")
        print(f"rule v2: {json.dumps(result['vs_v2'], indent=1)}")
    (OUT / f"{args.name}_metrics.json").write_text(json.dumps(result, indent=1, default=float))


if __name__ == "__main__":
    main()
