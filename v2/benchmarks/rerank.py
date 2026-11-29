"""Trial G: a local cross-encoder (bge-reranker-base, int8 ONNX) as an extra signal.

    RBA_SKILLS_CACHE=benchmarks/results/jd_skills_cache.json \
        uv run --extra bench python -m benchmarks.rerank

Benchmark-only: nothing in src/ imports this. Reranker signals are cached in
benchmarks/.cache/rerank.pkl. The shipped scores come from the gate's CSVs
(s5p = eval panel; tune_ref = tuning panel).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np

from . import gate

REPO, FILE = "Xenova/bge-reranker-base", "onnx/model_int8.onnx"
CACHE = Path(__file__).parent / ".cache" / "rerank.pkl"
OUT = Path(__file__).parent / "results" / "gate"
W_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)


class Reranker:
    def __init__(self):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        d = Path.home() / ".cache" / "rba-models"
        self.tok = Tokenizer.from_file(hf_hub_download(REPO, "tokenizer.json", cache_dir=str(d)))
        self.qtok = Tokenizer.from_file(hf_hub_download(REPO, "tokenizer.json", cache_dir=str(d)))
        self.qtok.enable_truncation(max_length=256)
        self.tok.enable_truncation(max_length=512)
        opt = ort.SessionOptions(); opt.intra_op_num_threads = int(os.environ.get("RBA_ONNX_THREADS", "4"))
        self.sess = ort.InferenceSession(hf_hub_download(REPO, FILE, cache_dir=str(d)), opt,
                                         providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def signal(self, jd: str, resume: str) -> float:
        q = self.tok.decode(self.qtok.encode(jd).ids, skip_special_tokens=True)
        words = resume.split()
        wins = [" ".join(words[i:i + 200]) for i in range(0, max(len(words), 1), 200)] or [""]
        logits = []
        for k in range(0, len(wins), 4):
            encs = [self.tok.encode(q, w) for w in wins[k:k + 4]]
            n = max(len(e.ids) for e in encs)
            ids = np.array([e.ids + [1] * (n - len(e.ids)) for e in encs], dtype=np.int64)
            mask = np.array([[1] * len(e.ids) + [0] * (n - len(e.ids)) for e in encs], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            feed = {k2: v for k2, v in feed.items() if k2 in self.inputs}
            logits += list(self.sess.run(None, feed)[0].reshape(-1))
        top = sorted((1 / (1 + np.exp(-x)) for x in logits), reverse=True)[:2]
        return float(np.mean(top))


def _key(jd: str, resume: str) -> str:
    return hashlib.sha256((jd + "\x1f" + resume).encode()).hexdigest()[:24]


def signals(pairs, rr: Reranker, cache: dict) -> tuple[dict, float]:
    t0, n = time.time(), 0
    for i, p in enumerate(pairs):
        k = _key(p.jd, p.resume)
        if k not in cache:
            cache[k] = rr.signal(p.jd, p.resume); n += 1
        if i % 100 == 0:
            print(f"  {i}/{len(pairs)}", flush=True)
            CACHE.write_bytes(pickle.dumps(cache))
    CACHE.write_bytes(pickle.dumps(cache))
    return {p.id: cache[_key(p.jd, p.resume)] for p in pairs}, (time.time() - t0) / max(n, 1)


def _read(name: str) -> list[dict]:
    rows = list(csv.DictReader((OUT / f"{name}_scores.csv").open()))
    return [{**r, "tier": int(r["tier"]), "score": float(r["score"]),
             "label": None if r["label"] in ("", "None") else float(r["label"])} for r in rows]


def combine(rows, sig, w):
    return [{**r, "score": (1 - w) * r["score"] + w * sig[r["id"]]} for r in rows]


def mean_pj(m):
    return float(np.mean([v["per_jd_auc"] for k, v in m.items() if k != "headline"]))


def main() -> None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    cache = pickle.loads(CACHE.read_bytes()) if CACHE.exists() else {}
    rr = Reranker()
    tune_rows, ev_rows = _read("tune_ref"), _read("s5p")
    tune_pairs = gate.load_panel(list(gate.PANEL), "tune")
    ev_pairs = gate.load_panel(list(gate.PANEL), "eval")
    tsig, _ = signals(tune_pairs, rr, cache)
    esig, sec = signals(ev_pairs, rr, cache)
    grid = []
    for w in W_GRID:
        m = gate.per_dataset(combine(tune_rows, tsig, w))
        grid.append((mean_pj(m), m["headline"], w))
        print(f"tune w={w}: perJD {grid[-1][0]:.4f} headline {grid[-1][1]:.4f}")
    best = max(grid)[2]
    ref_m = gate.per_dataset(ev_rows)
    new_m = gate.per_dataset(combine(ev_rows, esig, best))
    alone = gate.per_dataset(combine(ev_rows, esig, 1.0))
    res = {"w": best, "tune_grid": grid, "sec_per_pair": sec, "eval_new": new_m,
           "eval_ref": ref_m, "eval_reranker_alone": alone, "rule_v2": gate.decide_v2(new_m, ref_m)}
    (OUT / "g_rerank.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"w": best, "sec_per_pair": sec, "rule_v2": res["rule_v2"],
                      "new": {k: v.get("per_jd_auc") for k, v in new_m.items() if k != "headline"},
                      "ref": {k: v.get("per_jd_auc") for k, v in ref_m.items() if k != "headline"},
                      "alone_headline": alone["headline"], "alone_perjd": mean_pj(alone)},
                     indent=1, default=float))


if __name__ == "__main__":
    main()
