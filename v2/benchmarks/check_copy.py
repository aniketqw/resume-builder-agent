"""Trial D: flag rate of the containment copy detector per dataset."""
from __future__ import annotations
import re
from rba.ats.improved import _FUNCTION
from rba.ats.lexical import tokenize
from . import adapter, data

def sentences(jd: str) -> list[set[str]]:
    out = []
    for s in re.split(r"(?<=[.!?])\s+|\n+", jd):
        t = {w for w in tokenize(s) if w not in _FUNCTION}
        if t:
            out.append(t)
    return out

def containment(text: str, jd_sents: list[set[str]]) -> float:
    toks = [w for w in tokenize(text) if w not in _FUNCTION]
    if not toks or not jd_sents:
        return 0.0
    return max(sum(1 for w in toks if w in s) / len(toks) for s in jd_sents)

def copied(text: str, jd_sents, t: float) -> bool:
    return len(text.split()) >= 8 and containment(text, jd_sents) >= t

if __name__ == "__main__":
    base = data.load_0xnbk()
    sets = {"0xnbk": base, "cnamuangtoun": data.load_cnamuangtoun(base), "netsol": data.load_netsol()}
    for ds, pairs in sets.items():
        pairs = data.jd_subset(pairs, 30)
        tot = {0.8: 0, 0.7: 0}; n = 0; res = set()
        for p in pairs:
            js = sentences(p.jd)
            for b in adapter.segment(p.resume):
                if len(b.split()) < 8: continue
                n += 1
                for t in tot:
                    if copied(b, js, t): tot[t] += 1
        print(ds, n, {t: f"{v/n:.3%}" for t, v in tot.items()})
