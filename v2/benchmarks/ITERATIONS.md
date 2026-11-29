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
