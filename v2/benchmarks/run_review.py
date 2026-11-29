"""Run the LLM review on the pre-registered benchmark subset (public data only).

    RBA_REVIEW_CACHE=benchmarks/results/review_cache.json \
        uv run python -m benchmarks.run_review [--workers 3]

Subset (fixed in ITERATIONS.md step 9): the first 10 JDs of 0xnbk, cnamuangtoun
and netsol and the first 20 of screening. These are public datasets, so cloud
models are allowed (public_data=True). Results land in the review cache; the
analysis reads them back with `review.cached_review`.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

from rba.ats import review

from . import data

SUBSET = {"0xnbk": 10, "cnamuangtoun": 10, "netsol": 10, "screening": 20}


def subset_pairs() -> list[data.Pair]:
    base = data.load_0xnbk()
    pools = {"0xnbk": base, "cnamuangtoun": data.load_cnamuangtoun(base),
             "netsol": data.load_netsol(), "screening": data.load_screening()}
    out: list[data.Pair] = []
    for ds, n in SUBSET.items():
        out += data.jd_subset(pools[ds], n)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args(argv)
    pairs = subset_pairs()
    print(f"{len(pairs)} pairs to review; cache {review.CACHE_PATH}", flush=True)
    t0, done, failed, hosted = time.time(), 0, 0, 0

    def work(p):
        return review.review_resume(p.resume, p.jd, public_data=True)

    with ThreadPoolExecutor(args.workers) as ex:
        for res in ex.map(work, pairs):
            done += 1
            failed += res is None
            hosted += bool(res and res.model.endswith(":cloud"))
            if done % 20 == 0:
                print(f"  {done}/{len(pairs)} failed={failed} cloud={hosted} "
                      f"{time.time() - t0:.0f}s", flush=True)
    print(f"done: {done} reviews, {failed} failed, {hosted} by cloud model, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
