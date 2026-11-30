# Iteration log: change -> benchmark -> keep or revert

Each step is measured with `python -m benchmarks.gate` on a fixed panel
(1,557 pairs: 30 JDs each from 0xnbk, cnamuangtoun, netsol; 100 JDs from the
screening dataset) through the product scoring path. Rule fixed in advance:
ACCEPT only if the headline (mean Good-vs-No-Fit AUC over the four datasets)
improves, no dataset drops by more than 0.02, and the lower end of the 95%
JD-cluster bootstrap interval of the difference is above -0.01.
Rejected steps are reverted and still recorded here.

| Step | Change | Headline AUC | Delta (95% CI) | Decision |
|---|---|---|---|---|
| 0 | Reference: product default scorer | 0.5136 | n/a | n/a |
| 1 | `RBA_SCORER=improved` routes the live path through the fixes | 0.7106 | +0.197 (+0.056, +0.287) | ACCEPT |
| 2a | Skill extraction via project LLM clients, local llama3.1 only | 0.6657 | -0.045 (-0.093, +0.008) | REJECT (confounded: model changed) |
| 2a' | Same, original glm-first model chain (vs 2b) | 0.7144 | -0.008 (-0.050, +0.020) | REJECT (cnamuangtoun -0.058); reverted |
| 2b | Alias-table fallback when a JD has no LLM skills | 0.7221 | +0.012 (-0.005, +0.033) | ACCEPT |
| 3 | Alias-aware matching of LLM skills in the resume | 0.7108 | -0.011 (-0.019, -0.003) | REJECT; reverted |
| 4 | Dense-heavier weights 0.7/0.2/0.1 (was 0.5/0.2/0.3) | 0.7057 | -0.016 (-0.045, +0.014) | REJECT; reverted |
| 5 | Specificity: score minus 0.5 x mean score vs 3 unrelated JDs | 0.7231 | +0.001 (-0.014, +0.017) | REJECT by rule (fails lower bound); strong on edit guard, see below; kept as experiment only |
| 5p | Step 5 shipped in the product path (unrelated JDs = built-in role profiles) | 0.7379 | +0.016 (-0.015, +0.048) | SHIPPED by user decision (misses the rule's lower bound only) |
| 9 | LLM review layer fused 0.7 x shipped + 0.3 x review (461 pairs) | 0.6255 -> 0.5678 | -0.058 (-0.115, +0.035) | REJECT fusion (all of a-d fail); review kept as a separate non-scoring output |
| 10 | Deterministic skill extraction (temperature 0, seed 0) | cloud 3% identical; local 95% identical but headline 0.686 vs 0.738 | n/a | NOT VIABLE; reverted |
| 11 | Specificity weight 0.35 / 0.25 instead of 0.5 | per-JD AUC +0.009 / +0.006, headline -0.002 / -0.005 | edit ratio 2.8x / 2.2x (needs 5.7x) | NOT VIABLE (fails the padding guard); weight stays 0.5 |
| 12 | Copy-guard: ignore bullets that largely copy a JD sentence | headline 0.595 vs 0.738 | rule v2 FAIL | NOT VIABLE; reverted. Gaming hole found and recorded |
| 6 | Dense = mean of 3 best chunk cosines (RBA_DENSE_POOL=topk) | 0.7183 | -0.004 (-0.010, +0.001) | REJECT; reverted |
| 7 | Out-of-sample check of the stuffing and validity guards | n/a | n/a | PASS (no change needed) |
| 8 | Calibration as a band (10th-90th percentile of residuals) | n/a | n/a | REJECT; reverted |

## Step 1: wire the fixes into the product scorer
`RBA_SCORER=improved` (default off) makes `_score_from_parts` use the
validity guard, capped BM25 and LLM-extracted JD skills, and applies the
stuffing guard in `rescore`, `attribute` and the API `_resolve`.
Per dataset (AUC Good vs No Fit, base -> step 1): 0xnbk 0.697 -> 0.816,
cnamuangtoun 0.713 -> 0.744, netsol 0.231 -> 0.856, screening 0.413 -> 0.427.
Reading: most of the headline gain is netsol, where the validity guard was
tuned (not independent evidence). Excluding netsol the gains are +0.119,
+0.031, +0.014. Screening stays at chance, as expected for noise labels.
Existing default behaviour is unchanged (a test covers the switch both ways).

## Step 2: reuse the project's LLM clients; fall back to alias-table skills
2a. `llm_jd_skills` now calls `OllamaClient` / `GroqClient` (same
`LLM_PROVIDER` switch, config and schema validation as the app) instead of
raw HTTP. Re-extracting 40 JDs: 40/40 succeeded; skill lists overlap only
0.28 (Jaccard) with the cached ones. Full gate with every panel JD
re-extracted by local llama3.1 alone: headline 0.7106 -> 0.6657, REJECT by
the rule (cnamuangtoun 0.744 -> 0.649). Confound: the committed cache came
mostly from glm-5.3:cloud (381 of 466 entries; llama3.1 85), and llama3.1
lists more skills per JD (8.0 required vs 6.3). Finding that stands either
way: the headline is sensitive to WHICH model extracts the skills.
2b. When a JD has no LLM skills (29% of cnamuangtoun pairs) and no caller
skills, the JD's alias-table skills are used. Per dataset AUC: cnamuangtoun
0.744 -> 0.791; others unchanged (they already have ~100% coverage).
Now the default (RBA_SKILLS_FALLBACK=off disables).
2a'. Re-run with the original model chain (glm-5.3:cloud first, 180/180 JDs
answered by glm) through the project clients, compared with 2b: headline
-0.008 (CI includes 0) but cnamuangtoun 0.791 -> 0.732, a drop over the
0.02 per-dataset limit, so REJECT and the client refactor was reverted
(direct HTTP call kept). The refactor was meant to be behaviour-neutral;
what the data shows is that regenerating skill lists with the same model
already moves a dataset's AUC by ~0.06, i.e. extraction randomness is a
larger effect than the client change. Action item (not done): make
extraction deterministic (temperature 0) before judging further
extraction changes.

## Step 3: alias-aware matching of LLM skills against the resume
A JD skill counted as present if its canonical alias-table name was found in
the resume ("JS" for JavaScript, "Postgres" for PostgreSQL), in addition to
the literal phrase match. Panel result vs step 2b: headline 0.7221 ->
0.7108, 0xnbk 0.816 -> 0.792, cnamuangtoun 0.791 -> 0.769; the whole 95%
interval is below zero. Reverted. Reading: the extra matches lift skills
scores on resumes that do not fit as well as on ones that do, so recall went
up and separation went down. A literal match is the stricter evidence.

## Step 4: rebalance channel weights
Candidate fixed in advance: dense 0.7, keyword 0.2, skills 0.1, motivated by
the earlier finding that dense alone nearly matches the full score. Panel
vs step 2b: headline 0.7221 -> 0.7057; 0xnbk 0.816 -> 0.800 (Spearman 0.392 ->
0.371, the dataset the weights were fitted on), cnamuangtoun 0.791 -> 0.755,
netsol 0.856 -> 0.868, screening 0.427 -> 0.400. REJECT, default weights
kept. Reading: skills still adds separation once it is LLM-sourced with the
alias fallback; the earlier "skills adds little" came from the shortcut skills.

## Step 5: specificity (generic-text baseline subtraction)
Hypothesis: irrelevant bullets raise the score against every JD, so subtract
how much the resume scores against unrelated JDs. K=3 unrelated JDs, weight
0.5, fixed before running.
Gate vs step 2b: headline 0.7221 -> 0.7231 (+0.001, CI -0.014..+0.017).
Per dataset AUC: 0xnbk 0.816 -> 0.802, cnamuangtoun 0.791 -> 0.799, netsol
0.856 -> 0.861, screening 0.427 -> 0.431. Fails the fixed rule on criterion
(c) (lower bound -0.014 < -0.01), so REJECT as the rule is written.
But the rule scores the global ranking, not what this step targets:
 - Ranking within a JD (mean per-JD AUC) improved on all four datasets:
   0xnbk 0.846 -> 0.863, cnamuangtoun 0.942 -> 0.951, netsol 0.991 -> 1.000,
   screening 0.546 -> 0.583.
 - Edit test E1 (cnamuangtoun, 81 pairs, +5 bullets): relevant +2.08 -> +1.47,
   irrelevant +1.28 -> +0.58; relevant/irrelevant ratio 1.63x -> 2.56x.
   Stuffed fake bullet stays suppressed (+0.04 -> +0.03).
Not shipped: the rule stands, and changing it after seeing this result would
be bending it. It is the most promising lead so far; the open decision is
whether the accept rule should also include per-JD AUC and the edit ratio
(the two things a resume-editing product actually relies on).
Code kept for reproducibility: gate scorer `specificity`, run_edits `P`/`PS`.

## Step 6: top-k dense pooling as an option
Hook added to the shared dense path (score_many and rescore) so they could
not disagree. Panel vs step 2b: headline 0.7221 -> 0.7183; per-JD AUC fell on
0xnbk (0.846 -> 0.841), cnamuangtoun (0.942 -> 0.919) and screening
(0.546 -> 0.495). Reverted, including the edits to batch.py/attribution.py.
The earlier hint that it helped "gap closing" (28% vs 6%) did not carry over
to any label-agreement metric, so it is not worth a change to the hot path.

## Step 7: re-check the guards on data they were not tuned on
Thresholds were set while looking at netsol / the screening data. Check on
0xnbk + cnamuangtoun (2,687 pairs, 50,305 bullets; never used to set them),
rule fixed in advance: wrongly flagged < 1% of bullets, >= 90% of
deliberately stuffed bullets caught.
 - Genuine bullets flagged as stuffed: 7 / 50,305 (0.014%), in 6 resumes
   (0.22%). Examples are keyword dumps ("Skills accounting, accountant,
   accounts payable, ..."), which arguably should not count as evidence.
 - Valid pairs refused by the validity guard: 0 / 2,687.
 - Deliberately stuffed bullets caught: 2,514 / 2,687 (93.6%).
PASS on both criteria, so thresholds stay. Script: benchmarks/check_guards.py,
output results/guard_check.json. Caveat: no labelled "stuffed" data exists;
the positives are synthetic.

## Step 8: calibration as a band instead of a single number
Isotonic map raw score -> label score fitted on half of the 0xnbk JDs, plus
the 10th-90th percentile of the residuals as a band, tested on the other
half. Criterion fixed in advance: coverage of the nominal 80% band within
+-7 points. Result: coverage 66%, mean band width 54.5 label points (the
labels span ~70). Too wide to inform and still over-confident, so not
shipped. The point calibration (error 20.2 vs 22.3 for the mean) remains the
only usable result; it is weak.

## Step 5, shipped version (user decision: keep step 5)
The rule rejected step 5 (lower bound -0.014 vs the -0.01 limit); the project
owner decided to keep it because it fixes the problem it targets. The version
measured above used other datasets' JDs as the "unrelated" ones, which the
product does not have, so it was re-implemented in the product path
(`improved.apply_specificity`, hooked into `score_many` and `rescore`, active
only under RBA_SCORER=improved, RBA_SPECIFICITY=off disables) with the 22
built-in role profiles as the pool (3 chosen deterministically per JD,
skipping ones that resemble the JD), and re-measured.
Gate vs step 2b: headline 0.7221 -> 0.7379 (+0.016, CI -0.015..+0.048).
AUC per dataset: 0xnbk 0.816 -> 0.842 (Spearman 0.392 -> 0.427),
cnamuangtoun 0.791 -> 0.811, netsol 0.856 -> 0.854, screening 0.427 -> 0.444.
Edit test E1 (cnamuangtoun, 81 pairs), gain in score points:
                       baseline   step 2b   shipped step 5
  +5 relevant bullets     +4.26    +2.08      +1.22
  +5 irrelevant bullets   +3.54    +1.28      +0.19
  relevant / irrelevant    1.2x     1.6x       6.3x
  stuffed fake bullet     +0.73    +0.04      +0.03
Reading: irrelevant bullets now add almost nothing, while relevant ones
still add a clear gain (59% of the step-2b gain is kept). Caveat: the role
profiles are keyword-list texts, not real postings; the result held, but
the pool was not tuned.

## Step 9 (pre-registered before any result): LLM review layer
Idea: a semantic layer beyond similarity. For each requirement in the JD, an
LLM finds the resume line that supports it, rates the support strong / weak /
none (related-tool experience may count as weak, with a reason), and lists
what is missing. The deterministic score stays the headline number; the
review is a separate output, and is fused into the score only if it clearly
beats the current numbers.

Design (fixed now):
 - Module `src/rba/ats/review.py`; reuses the project's `OllamaClient`;
   temperature 0 (config `ollama.defaults`); cached on disk per
   (resume, JD, model); schema-validated output.
 - Every claim must quote a resume line. A "strong"/"weak" claim whose quote
   is not in the resume text (whitespace/case-normalised) is downgraded to
   "none" and listed as dropped (same idea as `ats/extract.source_verify`).
 - Privacy: resumes go only to local models by default. Cloud models (names
   ending ":cloud") are used only when the caller says the data is public
   (the benchmark) or RBA_REVIEW_ALLOW_HOSTED=1 is set.
 - Review score = mean over the verified requirements of strong 1, weak 0.5,
   none 0.
Benchmark (same gate machinery, same pairs as the gate panel but a subset
because each pair needs an LLM call): the first 10 JDs of each of 0xnbk,
cnamuangtoun, netsol and the first 20 of screening, with the models chain
glm-5.3:cloud then llama3.1:latest (the model used per pair is recorded).
Compared against the SHIPPED scorer (step 5) on the same pairs.
Fusion candidate, fixed now: final = 0.7 x current + 0.3 x review.
FUSE only if ALL hold ("clearly beats"):
 (a) headline AUC (mean Good-vs-No over datasets) up by >= +0.02;
 (b) lower end of the 95% JD-cluster bootstrap interval of that change > 0;
 (c) no dataset's AUC drops by more than 0.02;
 (d) mean per-JD AUC does not drop;
 (e) edit guard (cnamuangtoun, 20 targets, +5 bullets): relevant / irrelevant
     gain ratio stays >= 5.7 (shipped step 5: 6.3) and a stuffed fake bullet
     gains no more than a genuine one.
Otherwise the review stays a separate, non-scoring output. The review alone
(AUC, per-JD AUC) is reported either way.
Warning to carry into the results: the public labels were themselves written
by LLMs, so agreement of an LLM reviewer with them may be inflated
(self-preference / shared habits); the screening labels are noise-like, so
they can only show that the layer does not invent signal.

### Step 9 results (review layer; benchmark subset of 463 pairs, 461 usable)
Reviews: 456 by glm-5.3:cloud, 5 by llama3.1 (fallback), 2 failed; 29 of 3,500
claims (0.8%) had a quote not in the resume and were downgraded by the
verifier. Compared with the SHIPPED scorer on the same pairs (AUC Good vs No):
                      headline  0xnbk  cnamuangtoun  netsol  screening
  shipped scorer       0.626    0.664     0.696      0.851     0.291
  review alone         0.538    0.594     0.504      0.522     0.533
  fused 0.7 / 0.3      0.568    0.641     0.574      0.748     0.309
Per-JD AUC (mean over datasets): shipped 0.871, review 0.759, fused 0.842.
Spearman(review, shipped) = 0.62. Criteria: (a) headline +0.02: no (-0.058);
(b) CI lower bound > 0: no (-0.115); (c) no dataset down > 0.02: no (netsol
-0.103, cnamuangtoun -0.122); (d) per-JD AUC not down: no. => do not fuse.
Mean review score by tier: 0xnbk No 0.352 / Potential 0.393 / Good 0.406;
cnamuangtoun 0.436 / 0.570 / 0.410; screening ~0.86 for both select and reject
(the reviewer is lenient on resumes written for the role).
Edit guard (e), cnamuangtoun, 20 targets, +5 bullets (score points):
                        shipped   review alone   fused
  relevant bullets        +1.90      +8.1         +3.77
  irrelevant bullets      -0.14      +5.6         +1.59
  relevant/irrelevant      n/a        1.44x        2.37x   (needs >= 5.7: fails)
  one genuine / stuffed   +0.61/+0.07  +2.19/+1.56  +1.08/+0.52
The review layer is itself padding-prone: irrelevant bullets earn about 70% of
the relevant gain, because off-topic text still gets "weak" support from
related-looking lines. So fusing it would undo what step 5 fixed.
Reading and caveats: the review's reasons are readable and mostly sensible
(e.g. "shows RESTful API development but in Java, no Python"), and it lists
missing requirements, which similarity cannot. It is not a good ranker on
these labels. The labels are themselves LLM-written, so agreement with them
could have been inflated, and the review still agreed little; the screening
labels are noise-like. Subset only (463 pairs, 10-20 JDs per dataset): wide
intervals. The cloud model is non-deterministic across runs; results are
cached per (model, resume, JD) so this analysis is reproducible from
results/review_cache.json.
Code: src/rba/ats/review.py (opt-in, nothing imports it), tests/test_review.py,
benchmarks/run_review.py, analyze_review.py, review_edits.py.

## Trials 10-12 (pre-registered before any result): the remaining improvement list
Everything proposed after step 9 is tried and measured; only what is viable
is added. Items that cannot be benchmarked here are not tried: the hand-labelled
real-resume check needs real resumes from the project owner, and the API route,
CI smoke test and README are product work, not measurable improvements.

Accept rule v2 (replaces the global-AUC-only rule for these trials, as
proposed in the improvement list; steps 1-9 keep the rule they were run under).
A change is VIABLE only if ALL hold, on the evaluation panel (the 1,557-pair
gate panel):
 (a) mean per-JD AUC over the four datasets (ranking within a job, which is
     what an ATS does) improves by >= +0.005;
 (b) the global headline AUC does not drop by more than 0.01;
 (c) no dataset's per-JD AUC drops by more than 0.02;
 (d) where the change touches bullet behaviour, the cnamuangtoun edit test
     keeps the relevant/irrelevant gain ratio >= 5.7 and the relevant gain
     >= 50% of the current +1.22 points.
Trials that change a threshold or weight are tuned ONLY on a separate tuning
panel (different JDs: ranks 31-60 of the deterministic JD ordering of each
dataset, ranks 101-200 for screening) and confirmed once on the evaluation
panel, so the confirmation is not tuned-on data.

Trial A, deterministic skill extraction. Re-extraction noise (same model, new
run) moved one dataset's AUC by ~0.06 in step 2a, larger than most changes
tested. Send temperature 0 and a fixed seed, extract every panel JD twice,
compare. VIABLE if (i) >= 95% of JDs give identical lists across the two runs
and (ii) the re-extracted panel's headline is not worse than the shipped
number by more than 0.01 (the lists change, so this is a new reference, not a
claimed gain; the gain is reproducibility).
Trial B, tune specificity. Grid on the tuning panel: weight {0.25, 0.5, 0.75,
1.0} x unrelated postings K {3, 5}; pick the best by (a)-(d)'s primary metric,
confirm on the evaluation panel under rule v2.
Trial C, padding and JD-copy defences. Two untested gaming moves: a 60-word
irrelevant bullet, and a bullet that is a sentence copied verbatim from the JD.
If either gains more than a genuine relevant bullet under the shipped scorer,
a guard is tried (ignore bullets that largely copy a JD sentence); VIABLE if it
brings the copy bullet's gain to <= the genuine bullet's gain and passes (a)-(d).

## Results of trials 10-12 (rules were pre-registered above; none is viable)

### Trial A: deterministic skill extraction -- NOT VIABLE
Temperature 0 and a fixed seed, every JD extracted twice.
 - glm-5.3:cloud: 1 of 30 JDs gave identical lists (3%); the cloud model does
   not honour the seed. Needed >= 95%.
 - llama3.1 (local): 19 of 20 identical (95%), which meets the reproducibility bar.
 - But re-extracting the whole evaluation panel with the local model gives
   headline 0.6855 vs the shipped 0.7379 (-0.052; limit -0.010) and mean per-JD
   AUC 0.8208 vs 0.8357. Reproducible lists exist, at a cost in accuracy.
Decision: do not change the extraction model. Reproducibility in practice comes
from the frozen, committed cache (results/jd_skills_cache.json): one list per
JD, reused. The request-option change was reverted.

### Trial B: tune the specificity weight and posting count -- NOT VIABLE
Grid on the separate tuning panel (2,585 pairs, JDs never used for evaluation),
reference = shipped (weight 0.5, K=3 postings). Headline AUC / mean per-JD AUC:
  off      0.6665 / 0.7119      weight 0.25, K=3  0.6573 / 0.7131
  0.10     0.6638 / 0.7086      weight 0.35, K=3  0.6515 / 0.7046
  0.50 (ref) 0.6407 / 0.6953    weight 0.75, K=3  0.6236 / 0.6806
  1.00, K=3: 0.6021 / 0.6514    K=5: 0.6575/0.7078 (0.25), 0.6424/0.6830 (0.5),
                                0.6238/0.6547 (0.75), 0.6009/0.6269 (1.0)
Confirmed on the evaluation panel against the shipped scorer (headline 0.7379,
mean per-JD AUC 0.8357): weight 0.35 -> 0.7364 / 0.8450 (rule v2 a-c PASS);
weight 0.25 -> 0.7328 / 0.8419 (PASS). But the padding guard (d) fails:
  cnamuangtoun, +5 bullets      relevant  irrelevant  ratio   stuffed
  weight 0.5 (shipped)            +1.22     +0.19      6.3x    +0.03
  weight 0.35                     +1.48     +0.52      2.8x    +0.03
  weight 0.25                     +1.65     +0.74      2.2x    +0.04
  specificity off                 +2.08     +1.28      1.6x    +0.04
Reading: a lower weight ranks slightly better within a job (+0.006 to +0.009)
but gives up most of the padding protection, which is what specificity is for.
Decision: weight 0.5 stays. Two further observations: (1) on the tuning panel,
specificity OFF scored higher than the shipped 0.5 (headline 0.6665 vs 0.6407),
while on the evaluation panel specificity helped (+0.016 vs step 2b), so its
effect on ranking is not consistent across panels; its justification is the
padding behaviour, not ranking. (2) K=5 postings never beat K=3.
`RBA_SPEC_WEIGHT` / `RBA_SPEC_K` env knobs were kept so the grid can be reproduced;
defaults unchanged.

### Trial C: padding and JD-copy gaming -- hole found, fix NOT VIABLE
Gain in score points when one bullet is added to a low-tier resume (cnamuangtoun,
60 targets, shipped scorer):
  genuine same-job bullet        +0.50
  sentence copied from the JD    +2.88   <- 5.8x a genuine bullet: a real hole
  60-word irrelevant bullet      +0.47   (about equal to a genuine bullet)
  keyword-stuffed bullet         +0.08
Trigger met (copy > genuine), so a guard was tried: ignore bullets whose
word-trigrams are >= 60% contained in the JD (>= 8 words).
 - Copy gain 2.88 -> 0.00; genuine gain unchanged (+0.50); edit guard unchanged
   (relevant +1.22, ratio 6.3x).
 - False positives: 0 of 50,305 genuine bullets on 0xnbk + cnamuangtoun. On
   netsol, 712 of 9,143 long bullets (7.8%, 37 resumes) are flagged, because
   its "match" resumes were generated from the JD text.
 - Gate on the evaluation panel: headline 0.7379 -> 0.5950, rule v2 FAIL (netsol
   within-job AUC collapses). A first false-positive check had covered only
   0xnbk and cnamuangtoun and missed this.
 - Evasion: dropping every 4th word of the copied sentence still gains +2.39.
Decision: reverted. The hole is real and unfixed: verbatim copies are easy to
catch, light edits are not, and word-overlap detectors are penalised by data
where honest-looking resumes echo the JD. A semantic test is needed (e.g. does
the bullet say anything the JD does not), which is not built.
Code kept: benchmarks/gaming_edits.py, check_determinism.py, gate --panel tune
and rule v2 (decide_v2).

### Trial D (pre-registered): semantic JD-copy detector
Target: the Trial C hole (a JD sentence pasted into a resume gains +2.88, a
lightly edited copy +2.39). Trial C's trigram test failed on netsol, whose
"match" resumes echo the JD, and on word-dropping edits.
Detector (order-agnostic): a bullet of >= 8 words is "copied" when at least T
of its content tokens (function words removed) occur in ONE JD sentence.
Variants fixed now: T in {0.8, 0.7}; action in {drop all copied bullets,
keep at most 2 copied bullets per resume (cap)}. No other tuning.
Accept ONLY if all hold (any T/action pair):
  (a) copy gain <= +1.0 and light-edit gain <= +1.0 points (gaming_edits, 60 targets);
  (b) genuine gain >= +0.40 and edit guard intact (relevant >= +0.61, ratio >= 5.7x);
  (c) rule v2 a-c on the evaluation panel, and no dataset (netsol included)
      loses > 0.02 within-job AUC;
  (d) flags < 1% of bullets on 0xnbk + cnamuangtoun.
If none passes: reverted, logged, hole stays documented.

Trial D results (containment detector, T=0.8; T=0.7 flags the same bullets):
  flag rate on bullets >= 8 words: 0xnbk 0.00%, cnamuangtoun 0.01%, netsol 7.77%
  cap (keep 2 per resume): copy gain +2.88, light edit +2.39  -> fails (a) by construction
  drop: copy +0.00, light edit +0.00, genuine +0.50, long irrelevant +0.47 -> (a), (b) pass
        gate: headline 0.7379 -> 0.5942; netsol AUC 0.854 -> 0.279 (inverted);
        rule v2 FAIL (worst dataset within-job drop -0.71), -> (c) fails
Decision: REJECTED, code reverted. Reason: it is not a detector problem. netsol's
"Good" resumes are built from sentences of the JD itself, so any rule that treats
JD-copied text as worthless ranks them lowest. The detector works (kills both the
exact and the lightly edited copy), but the data cannot tell a pasted sentence from
a genuine match; separating them needs resume history (what the candidate added
since the last version) or real-resume labels, not a better text test.
Kept: benchmarks/check_copy.py (flag-rate measurement). Hole remains documented.

## Trials E-G (pre-registered 2026-11-30, before any result)
Common rule: rule v2 (decide_v2) vs the shipped scorer (gate run s5p), plus the
edit guard (relevant >= +0.61, ratio >= 5.7x) and the gaming test must not get
worse than shipped (copy +2.88, light edit +2.39, genuine +0.50).

### Trial F (pre-registered): learned channel weights
Channel weights (dense, lexical, skills), non-negative, summing to 1, on a 0.05
grid. Fitted ONLY on the tuning panel (gate --panel tune): pick the grid point
with the highest mean within-job AUC over the four datasets. Specificity stays
on at weight 0.5 (distractor scores re-fused with the same weights). The single
chosen point is then checked once on the evaluation panel with the common rule.
A sanity check must first reproduce s5p's eval metrics with the shipped weights
(0.5/0.2/0.3) from the dumped channels, to within 0.002 headline.

### Trial E (pre-registered stop check): corroboration-gated copy guard -- STOPPED
Stop condition fixed in the plan: if netsol Good-vs-No AUC scored WITHOUT copied
bullets falls below 0.75, gating on the "without" score cannot rescue it. That
score already exists: Trial D's gate run (d_copydrop) is exactly the shipped
scorer with copied bullets removed: netsol AUC 0.279. Condition met; not built.
Reading: netsol's Good resumes carry their match in the copied lines themselves,
so "the rest of the resume must back it up" removes their evidence too.

### Trial G (pre-registered): local cross-encoder as an extra signal
Model: Xenova/bge-reranker-base, int8 ONNX (279 MB), CPU, local only.
Input: query = JD truncated to 256 tokens; passages = the resume split into
200-word windows; reranker signal = mean sigmoid of the top-2 window logits.
Combined score = (1 - w) * shipped score + w * reranker signal, with w in
{0, 0.1, 0.2, 0.3, 0.4, 0.5} chosen ONLY on the tuning panel (highest mean
within-job AUC), then checked once on the evaluation panel with the common rule.
Extra: reject if scoring time per resume exceeds 5x the shipped scorer's.

Trial F results (benchmarks/fit_weights.py; sanity: shipped weights reproduce s5p
headline 0.7379 exactly from dumped channels).
  tuning panel, 0.05 simplex grid, mean within-job AUC:
    shipped 0.5/0.2/0.3          0.6953 (headline 0.6407)
    best    0.3/0.4/0.3 (dense/lexical/skills)  0.7044 (headline 0.6475)
    next four best: very different mixes (0.05/0.75/0.2, 0.75/0.15/0.1, ...) within 0.001
  evaluation panel, best weights vs shipped: within-job AUC -0.0145, headline -0.0241,
    worst dataset -0.0214 -> rule v2 FAIL.
Decision: REJECTED; weights stay 0.5/0.2/0.3. The landscape is flat (+0.009 on the
tuning panel from the best of 231 points, which does not transfer), so the
channel mix is not where the remaining headroom is.

Trial G results (benchmarks/rerank.py; bge-reranker-base int8, ~0.76 s per pair on CPU):
  reranker signal alone, eval panel: headline AUC 0.512 (chance), within-job 0.407
  tuning panel blend weight: 0.0 -> 0.6953, 0.1 -> 0.7059, 0.2 -> 0.6731, 0.3 -> 0.6155,
    0.4 -> 0.5838, 0.5 -> 0.5600 (within-job AUC); chosen w = 0.1
  evaluation panel, w = 0.1 vs shipped: within-job -0.0224, headline -0.0498,
    worst dataset -0.0322 -> rule v2 FAIL
Decision: REJECTED. A generic web-passage reranker carries no usable signal on
resume-vs-JD text (alone it is at chance), and the +0.011 it gave on the tuning
panel at w=0.1 did not transfer. Nothing added to src/.

### Summary of trials D-G
None viable: D (copy detector) inverts netsol, E stopped at its pre-registered
check, F (learned weights) and G (cross-encoder) fail rule v2 on the evaluation
panel. The shipped scorer is unchanged.

## Real-resume check (owner's resume, scored locally; benchmarks/real_resume.py)
Resume: fixtures/aniket_agents_clean.txt, scored on this machine only (the LLM
only ever saw the public job descriptions, via the cached skills). 80 public JDs
from the evaluation panel; only 10 are tech-like (keyword proxy, not a human
label) and 1 AI/ML-like, so this is a thin check. Per-JD scores are in
results/real_owner_ranking.csv with an empty column for hand labels.
Ranking, tech-like vs other JDs:        default      improved
  AUC                                    0.766        0.930
  tech-like JDs in the top 10            2 of 10      5 of 10
  mean score tech / non-tech            51.6 / 46.7  19.1 / 7.4
Edits (add one bullet, 10 tech-like JDs; genuine = a bullet from the owner's
other resume variants, chosen by overlap with the JD):
                         default   improved
  genuine bullet          +0.13     +0.12
  irrelevant bullet       +0.25     +0.19
  pasted JD sentence      +2.47     +2.07
  keyword-stuffed         +2.00     +0.17
Reading:
 + Ranking improves on a real resume, and the stuffing hole is closed (2.00 -> 0.17).
 - The "relevant bullet adds 6x more than an irrelevant one" result from the
   datasets does NOT reproduce here: both scorers give the irrelevant bullet at
   least as much as the genuine one. Likely causes: this resume already covers the
   posting's vocabulary (little room left for a near-duplicate bullet) and the
   "genuine" bullets are close variants of ones already present; not shown to be
   the cause. It means the dataset edit result should not be quoted as proven for
   real resumes.
 - The JD-copy hole is confirmed on a real resume (+2.07).
Decision: RBA_SCORER stays default-off. One resume and 10 tech JDs cannot justify
switching the default.

## Product items (done 2026-11-30)
 - tests/test_scorer_smoke.py: offline (no network, no model) CI guard for the
   headline directions: relevant resume beats unrelated, relevant bullet adds more than an
   irrelevant one, stuffed adds ~0, garbage scores 0.
 - POST /api/review + GET /api/review/status (rba_api/routes/review.py): opt-in
   (RBA_REVIEW=on), local models only unless RBA_REVIEW_ALLOW_HOSTED=1, claims
   verified against the resume; tests/test_review_route.py.
 - Workbench panel (web/js/components/review.js): shown only when the server
   enables it; button runs the review, shows requirement / quote / reason, lists
   downgraded claims. Syntax-checked only, not yet exercised in a browser.
 - Lint: fixed 17 ruff errors left by earlier benchmark work so `ruff check src tests` (CI) passes.
