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
