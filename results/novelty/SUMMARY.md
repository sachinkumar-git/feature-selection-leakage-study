# When does feature-selection leakage matter? Novelty sweep summary

**Setup.** Three public microarray datasets: Golub leukemia (72 × 7128),
Alon colon (62 × 2000) and Singh prostate (102 × 12600). Two classifiers:
ID3 (depth 5, 3 quantile bins) and k-NN (k = 3, training-only
standardization). Feature selection is an ANOVA F-test, top k = 50 unless
stated otherwise. Each of the 20 reps is a full 3-fold × 5-repeat stratified
CV with CV seed 42 + rep. Rep 0 with real labels, full n and k = 50 is the
published protocol and reproduces Table I fold for fold (`tests/test_novelty.py`).

In every fold, the safe and leaky selectors use identical train/test indices
and identical training-fold preprocessing. The safe selector is fitted on
the training rows. The leaky selector is fitted on all rows of the (sub)sample,
held-out labels included. **Inflation** = macro-F1(leaky) − macro-F1(safe) on
the same fold. It is averaged over the 15 folds of a rep and then summarized
across 20 reps: mean and 95% percentile-bootstrap CI (10,000 resamples).
Repeated-CV folds are dependent, so the intervals are **descriptive**, not
formal tests.

- Signal sweep: labels are corrupted once on the whole dataset before CV.
  Both conditions are trained and scored on the same corrupted labels.
- Sample-size sweep: stratified subsamples, with both conditions using only
  the subsample.
- Feature-count sweep: real labels and full n.

Config: `configs/novelty_experiment_config.json`. Raw outputs:
`novelty_fold_results.csv` (per fold), `novelty_rep_results.csv` (per rep),
`novelty_summary.csv`. Every cell is listed in
[`novelty_summary_tables.md`](novelty_summary_tables.md). Figures are in
`figures/` (A: signal, B: n, C: k).

**Sanity checks passed.** With shuffled labels, safe macro-F1 is at chance in
every cell: 0.474–0.499 (band 0.40–0.60). Every cell has all 15 folds.
**No cell's 95% CI for mean inflation contains 0**, so no cell is marked.

## Inflation (leaky − safe), mean [95% CI], 20 reps

| Experiment | Level | Golub ID3 | Golub k-NN | Colon ID3 | Colon k-NN | Prostate ID3 | Prostate k-NN |
|---|---|---|---|---|---|---|---|
| signal | real | +0.013 [+0.009, +0.017] | +0.012 [+0.009, +0.015] | +0.042 [+0.029, +0.056] | +0.019 [+0.015, +0.024] | +0.013 [+0.007, +0.019] | +0.014 [+0.010, +0.018] |
| signal | 10% flip | +0.036 [+0.027, +0.045] | +0.037 [+0.030, +0.044] | +0.054 [+0.039, +0.068] | +0.056 [+0.046, +0.066] | +0.030 [+0.022, +0.039] | +0.033 [+0.026, +0.041] |
| signal | 30% flip | +0.094 [+0.077, +0.109] | +0.192 [+0.166, +0.217] | +0.057 [+0.044, +0.069] | +0.133 [+0.119, +0.149] | +0.067 [+0.054, +0.080] | +0.118 [+0.093, +0.144] |
| signal | shuffled | +0.089 [+0.076, +0.102] | +0.327 [+0.302, +0.352] | +0.064 [+0.043, +0.086] | +0.123 [+0.109, +0.139] | +0.083 [+0.072, +0.094] | +0.181 [+0.156, +0.206] |
| n | 20 | +0.152 [+0.124, +0.180] | +0.066 [+0.050, +0.083] | +0.089 [+0.066, +0.112] | +0.194 [+0.147, +0.248] | +0.169 [+0.142, +0.194] | +0.181 [+0.152, +0.210] |
| n | 30 | +0.063 [+0.043, +0.085] | +0.041 [+0.029, +0.052] | +0.072 [+0.055, +0.088] | +0.098 [+0.077, +0.123] | +0.113 [+0.101, +0.125] | +0.112 [+0.096, +0.127] |
| n | 40 | +0.034 [+0.025, +0.043] | +0.036 [+0.027, +0.045] | +0.048 [+0.032, +0.062] | +0.061 [+0.047, +0.078] | +0.067 [+0.055, +0.079] | +0.071 [+0.054, +0.088] |
| n | 50 | +0.014 [+0.004, +0.025] | +0.026 [+0.019, +0.034] | +0.047 [+0.035, +0.059] | +0.048 [+0.040, +0.057] | +0.032 [+0.020, +0.043] | +0.054 [+0.043, +0.066] |
| n | full (72/62/102) | +0.013 [+0.009, +0.017] | +0.012 [+0.009, +0.015] | +0.042 [+0.029, +0.056] | +0.019 [+0.015, +0.024] | +0.013 [+0.007, +0.019] | +0.014 [+0.010, +0.018] |
| k | 10 | +0.022 [+0.018, +0.027] | +0.017 [+0.013, +0.021] | +0.066 [+0.054, +0.077] | +0.048 [+0.042, +0.055] | +0.009 [+0.002, +0.016] | +0.015 [+0.010, +0.019] |
| k | 25 | +0.014 [+0.009, +0.019] | +0.011 [+0.008, +0.014] | +0.040 [+0.031, +0.049] | +0.048 [+0.042, +0.054] | +0.014 [+0.011, +0.018] | +0.018 [+0.014, +0.022] |
| k | 50 | +0.013 [+0.009, +0.017] | +0.012 [+0.009, +0.015] | +0.042 [+0.029, +0.056] | +0.019 [+0.015, +0.024] | +0.013 [+0.007, +0.019] | +0.014 [+0.010, +0.018] |
| k | 100 | +0.014 [+0.010, +0.018] | +0.015 [+0.012, +0.018] | +0.034 [+0.023, +0.044] | +0.012 [+0.005, +0.020] | +0.022 [+0.016, +0.028] | +0.008 [+0.004, +0.012] |

Real labels/full n/k = 50 is the same computation in all three sweeps, so
those three rows are identical by construction.

Safe/leaky macro-F1 for every cell are in `novelty_summary_tables.md`. With
shuffled labels, safe vs leaky is: Golub ID3 0.499 vs 0.588, Golub k-NN
0.474 vs 0.802, colon ID3 0.492 vs 0.556, colon k-NN 0.488 vs 0.611,
prostate ID3 0.495 vs 0.578, prostate k-NN 0.480 vs 0.660.

### Larger-rep checks (100 reps)

| Cell | 20 reps | 100 reps |
|---|---|---|
| Golub k-NN, shuffled labels | +0.327 [+0.302, +0.352] | +0.327 [+0.314, +0.339] (safe 0.479, leaky 0.805) |
| Golub ID3, n = 50 | +0.014 [+0.004, +0.025] | +0.017 [+0.013, +0.020] (safe 0.841, leaky 0.858) |

## Findings

1. **At full n with real labels, inflation is small but consistently
   positive.** It is +0.012 to +0.019 in five of the six dataset × classifier
   cells. Colon ID3 is the exception at +0.042. On the original Golub setup,
   leakage changes macro-F1 by about one percentage point.

2. **Inflation grows as the label signal weakens, most strongly for k-NN.**
   From real labels to shuffled labels, k-NN inflation rises from +0.012 to
   +0.327 (Golub), +0.019 to +0.123 (colon) and +0.014 to +0.181 (prostate).
   With shuffled labels the safe pipeline is at chance (0.474–0.499), while
   leaky k-NN reports 0.611–0.802. Without true signal, a leaky pipeline can
   therefore produce apparently useful accuracy.

3. **The signal pattern is not strictly monotone, and it is weak for colon
   ID3.** Colon ID3 rises only from +0.042 to +0.064 across the four signal
   levels, and the CIs of adjacent levels overlap. Golub ID3 at 30% flips
   (+0.094) and shuffled (+0.089) are indistinguishable. For colon k-NN,
   30% flips (+0.133) is slightly above shuffled (+0.123) with overlapping
   CIs. For ID3, the main increase in inflation happens before labels are
   fully random.

4. **Inflation grows as n shrinks, in all six cells.** At n = 20, inflation is
   +0.066 to +0.194 against +0.012 to +0.042 at full n. The largest values are
   colon k-NN (+0.194) and prostate k-NN/ID3 (+0.181/+0.169). The decrease
   with n is monotone in every cell except colon ID3 between n = 40 (+0.048)
   and n = 50 (+0.047), where it is flat.

5. **k-NN is usually more sensitive than ID3, but not always.** With noisy or
   shuffled labels, k-NN inflation exceeds ID3 inflation on every dataset
   (for example, shuffled +0.327 vs +0.089 on Golub). The reverse holds for
   Golub at n = 20 (ID3 +0.152 vs k-NN +0.066) and for colon at full n with
   real labels (ID3 +0.042 vs k-NN +0.019). Neither classifier is uniformly
   "safer".

6. **The number of selected features k has no consistent effect (a null result).**
   On Golub and prostate, inflation stays between +0.008 and +0.022 for all
   k in {10, 25, 50, 100}, with no monotone trend. Only colon shows a
   decrease with k: ID3 goes from +0.066 to +0.034 and k-NN from +0.048 to
   +0.012. The data do not support a general claim that a smaller k makes
   leakage worse.

7. **The "harder" dataset is not simply more inflated.** With real labels,
   colon (safe macro-F1 0.72 ID3 / 0.82 k-NN) shows the largest inflation
   (+0.042 / +0.019). Prostate (0.86 / 0.91) is as low as Golub (0.87 / 0.96).
   Under shuffled labels, however, Golub k-NN inflates most (+0.327),
   ahead of prostate (+0.181) and colon (+0.123). A higher feature count
   alone does not explain this, since prostate has the most features.
   Dataset-specific structure matters, and three datasets are too few to
   isolate the cause.

8. **The earlier quick-run oddities resolved with more reps.** Golub ID3 at
   n = 50 gave −0.005 in the 3-rep run. It is +0.014 at 20 reps and
   +0.017 [+0.013, +0.020] at 100 reps, so the null was noise. The large
   Golub k-NN shuffled-label inflation holds at 100 reps: +0.327
   [+0.314, +0.339].

**Caveats.** CIs are descriptive (dependent folds; reps share the same
underlying samples). Signal-sweep scores are measured against the corrupted
labels that both pipelines see. Only ANOVA selection was run; MI was skipped
for runtime. Prostate uses raw published intensities without a transform,
and the ANOVA ranking may depend on that choice.
