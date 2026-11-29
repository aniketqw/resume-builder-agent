"""Trial A: is JD-skill extraction reproducible with temperature 0 and a fixed seed?

    uv run python -m benchmarks.check_determinism --n 30

Extracts the skills of `n` panel JDs twice into two separate caches (same model
chain, public data) and reports how many give identical lists.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rba.ats import improved

from . import data


def run(jds, path: Path) -> list:
    improved.CACHE_PATH = path
    improved._cloud_failures = 0
    with ThreadPoolExecutor(2) as ex:
        return list(ex.map(improved.llm_jd_skills, jds))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=30)
    args = ap.parse_args(argv)
    base = data.load_0xnbk()
    pairs = data.jd_subset(base, 30) + data.jd_subset(data.load_cnamuangtoun(base), 30)
    jds = list({p.group: p.jd for p in pairs}.values())[:args.n]
    tmp = Path(tempfile.mkdtemp())
    a, b = run(jds, tmp / "a.json"), run(jds, tmp / "b.json")
    key = lambda r: None if r is None else (sorted(r["required"]), sorted(r["preferred"]))
    same = sum(key(x) == key(y) for x, y in zip(a, b))
    both = sum(x is not None and y is not None for x, y in zip(a, b))
    models = sorted({(x or {}).get("model") for x in a} | {(y or {}).get("model") for y in b} - {None})
    print(json.dumps({"jds": len(jds), "answered_both_runs": both, "identical": same,
                      "identical_rate": same / len(jds), "models": [m for m in models if m]}))


if __name__ == "__main__":
    main()
