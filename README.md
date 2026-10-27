# Leakage-Safe Feature Selection for ID3 and k-NN

[![Tests](https://github.com/sommayadeep/feature-selection-leakage-study/actions/workflows/tests.yml/badge.svg)](https://github.com/sommayadeep/feature-selection-leakage-study/actions/workflows/tests.yml)

How much do cross-validation scores inflate when feature selection is allowed
to see the held-out labels? This project measures that on a
high-dimensional leukemia gene-expression matrix (72 samples, 7,128 features).
It uses a custom ID3-style decision tree and k-NN, two filter selectors (ANOVA
and mutual information), and 15 identical outer folds for every condition.

It contains two complementary research modules that share the data, the
folds and the classifier settings:

1. **Core leakage study.** Leakage-safe vs. deliberately leaky selection,
   plus a no-selection baseline and feature-stability analysis.
2. **Consensus experiment.** A pre-specified secondary analysis of whether
   keeping features that recur across inner-training resamples improves
   stability or reduces feature count without hurting held-out performance.

One command runs both and builds a combined summary from their saved outputs.
The implementation is the `leakage_study` package in `src/`; the scripts next
to it are the command-line entry points.

## Contents

- [Key results](#key-results)
- [Quick start](#quick-start)
- [Workflow](#workflow)
- [Methodology](#methodology)
- [Outputs](#outputs)
- [Manuscript](#manuscript)
- [Repository layout](#repository-layout)
- [Tests and CI](#tests-and-ci)
- [Limitations](#limitations)
- [Data and citation](#data-and-citation)

## Key results

**Core leakage study.** Mean over the 15 shared outer folds; standard
deviations are in `results/core/core_performance_summary.csv`.

| Classifier | Feature selection | Macro-F1 safe | Macro-F1 leaky | Bal. acc. safe | Bal. acc. leaky |
|---|---|---:|---:|---:|---:|
| ID3 | none (all 7,128) | 0.816 | — | 0.834 | — |
| ID3 | ANOVA, k=50 | 0.871 | 0.880 | 0.890 | 0.898 |
| ID3 | MI, k=50 | 0.863 | 0.891 | 0.880 | 0.907 |
| k-NN | none (all 7,128) | 0.942 | — | 0.942 | — |
| k-NN | ANOVA, k=50 | 0.954 | 0.960 | 0.956 | 0.960 |
| k-NN | MI, k=50 | 0.960 | 0.982 | 0.961 | 0.982 |

- **Leakage inflates scores, modestly.** All eight leaky − safe mean
  differences are positive (+0.004 to +0.029). Mutual information inflates
  more than ANOVA for both classifiers.
- **The inflation is not statistically significant.** Many folds are tied,
  and k-NN + ANOVA has 3 folds where leakage lowered the score. With the
  Nadeau–Bengio corrected resampled t-test and Holm adjustment, every
  adjusted p = 1.0.
- **The leaky selector is not fold-specific.** It sees the same 72 samples in
  every fold, so it returns one identical feature set across all 15 folds.
- **Leakage-safe selection is unstable.** Across the 15 training sets (k=50),
  mean Jaccard is 0.473 (ANOVA) / 0.375 (MI) and the Kuncheva index is
  0.637 / 0.540. Only 16 (ANOVA) and 13 (MI) features are selected in every
  fold.

**Consensus experiment.** This shows the primary configuration (k=50, τ=0.6)
against leakage-safe top-50 on the same folds.

| Classifier | Selector | Features (mean) | Macro-F1 | Bal. acc. | Nogueira stability (top-50 → consensus) |
|---|---|---:|---:|---:|---|
| ID3 | ANOVA | 40.5 | 0.871 | 0.890 | 0.637 → 0.632 |
| ID3 | MI | 35.4 | 0.869 | 0.889 | 0.540 → 0.579 |
| k-NN | ANOVA | 40.5 | 0.966 | 0.964 | 0.637 → 0.632 |
| k-NN | MI | 35.4 | 0.963 | 0.964 | 0.540 → 0.579 |

- **Fewer features, no detected change.** Mean score differences
  vs. leakage-safe top-50 range from 0.000 to +0.012, and all Holm-adjusted
  p = 1.0. ID3 + ANOVA made identical predictions in every fold.
- **A loss is not ruled out.** The Bonferroni-adjusted intervals reach
  −0.096, so a loss larger than 0.05 cannot be excluded.
- **Mixed stability.** Stability rose for MI but not for ANOVA. Plain top-25
  selection was more stable than either (0.661 / 0.599). Consensus is not
  shown to be better in general.

These are descriptive results for one dataset and fixed settings. They are
not population estimates, and they do not show that one classifier or
selector is better in general.

## Quick start

Requires Python 3.12 (also tested on 3.14).

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Windows
# .venv/bin/python -m pip install -r requirements.txt     # macOS/Linux
```

Run both research modules and the combined summary:

```bash
export PYTHONPATH=src            # PowerShell: $env:PYTHONPATH="src"
python src/run_all_experiments.py --download
```

`--download` fetches the dataset only if it is absent and rejects any file
whose SHA-256 differs from the recorded value (see
[Data and citation](#data-and-citation)). With the committed results present,
the command verifies them and rebuilds the combined summary; it does not
rerun anything. A complete fresh run (see [Workflow](#workflow)) takes about
15 minutes for the core study on a laptop, mostly mutual-information
estimation, and about 4 minutes for the consensus experiment on 16 cores.

## Workflow

```text
data/raw (hash-checked) -> data/processed/leukemia.csv
        |                  shared: configs/shared_experiment_config.json
        |                          configs/outer_fold_manifest.csv (15 folds)
        +--> core leakage study   ------> results/core/
        |    (safe / leaky / no selection / stability)
        +--> consensus experiment ------> results/consensus/
             (inner-fold consensus; baseline = the core run's safe top-50)
                       |
                       +--> combined summary --> results/combined/
```

`src/run_all_experiments.py` runs three steps in order:

1. **core**: `run_core_experiments.py`.
2. **consensus**: `run_consensus_experiment.py`.
3. **summary**: `summarize_all_experiments.py`.

Safeguards:

- **Completed runs are kept.** A module whose output directory already has a
  `run_manifest.json` is not rerun. Its outputs are checked against the hashes
  recorded at run time, and the runner stops if any file changed. Recorded
  files that are not distributed (per-patient predictions) are listed as
  missing.
- **Interrupted runs are never overwritten.** A directory with outputs but no
  manifest stops the runner without writing.
- **The combined summary is never silently replaced.** It is rebuilt each
  time. Files with unchanged content are left alone; text is compared with
  line endings normalized. If content would change, the runner stops unless
  `--overwrite-summary` is given.
- **Cross-experiment checks.** Before summarizing, the runner checks that both
  experiments used the same processed dataset, outer folds and shared
  configuration, and that consensus reproduced the core leakage-safe
  baseline fold by fold.
- **Fresh reruns go to a new root.** For example:

  ```bash
  python src/run_all_experiments.py --output-root results/reruns/<name>
  ```

  This writes `core/`, `consensus/` and `combined/` under that root.
  `results/reruns/` is git-ignored, and the root must be inside the
  repository. Consensus uses the core run of the same root as its baseline.
  The summary also reports whether the fresh core results are identical to
  the registered `results/core/`, which is never modified.
- **Single modules.** Use `--only core`, `--only consensus` or
  `--only summary` (repeatable).

Running `src/run_core_experiments.py` directly reruns only stale steps,
always regenerates the analysis tables in `results/core/`, and writes the
three core figures to `figures/`. That output is deterministic and identical
when nothing upstream changed. A step's fingerprint includes the hashes of
the package modules that implement it, so changing those modules reruns the
step.

Individual steps (all with `PYTHONPATH=src`, from the repository root):

| Command | What it does |
|---|---|
| `python src/run_core_experiments.py [--force] [--output-dir DIR]` | Core study only (resumable) |
| `python src/run_consensus_experiment.py [--output-dir DIR] [--core-dir DIR]` | Consensus experiment only |
| `python src/analyze_core_results.py [--output-dir DIR] [--figure-dir DIR]` | Rebuild the core tables and figures from saved runs |
| `python src/analyze_consensus_results.py [--output-dir DIR]` | Rebuild the consensus tables and figures from saved runs |
| `python src/summarize_all_experiments.py [--overwrite-summary]` | Rebuild the combined summary |
| `python src/analyze_phase7_results.py` / `plot_research_results.py` | Earlier descriptive phase-7 analysis and figures |

Every script accepts `--help`.

## Methodology

**Dataset.** 72 samples (47 ALL, 25 AML) × 7,128 numeric features, with no
missing values, duplicates or constant features. Features are named
`gene_0001` … `gene_7128` by position; they are not verified gene
identifiers. Details are in [Data and citation](#data-and-citation).

**Shared protocol.** Stratified 3-fold × 5 repeats = 15 outer folds
(48 train / 24 test, seed 42), fixed in
[`configs/outer_fold_manifest.csv`](configs/outer_fold_manifest.csv) and
used by every condition, so all comparisons are paired by fold. Each sample
is tested 5 times. All hyper-parameters are fixed in advance in
[`configs/shared_experiment_config.json`](configs/shared_experiment_config.json)
and never tuned on held-out data.

**Classifiers.**

- ID3-style tree, implemented in this repository: information gain on
  3 training-fold quantile bins, maximum depth 5, minimum split size 4.
- k-NN: `KNeighborsClassifier(n_neighbors=3)` on features standardized with
  training-fold statistics.

**Feature selection.** scikit-learn `SelectKBest` with `f_classif` (ANOVA
F-test) or `mutual_info_classif(random_state=42)`.

**Core leakage study.**

- **Safe condition.** In every outer fold, imputation, scaling, feature
  selection, ID3 discretization and the classifier are fitted on the training
  rows only (k=50).
- **Leaky condition (diagnostic control).** Identical, except the selector is
  fitted on all 72 rows and labels, including the held-out fold. This isolates
  selection leakage; it is not a valid way to evaluate a model.
- **Baseline.** All 7,128 features, with the same training-only
  preprocessing.
- **Stability.** Pairwise Jaccard and Kuncheva indices over the 15
  training-fold feature sets (k=50), plus 20 stratified 75% subsamples
  (k=100).

**Consensus experiment.** This is an empirical application of consensus
nested cross-validation (Parvandeh et al., 2020), not a new algorithm. Its
configuration was fixed before the first run in
[`configs/consensus_experiment_config.json`](configs/consensus_experiment_config.json).

- **Inner resampling.** Each outer training partition is split into 5
  stratified inner folds (`random_state = 42 + global_fold`). Preprocessing
  and the selector are fitted on each inner-training subset (about 38
  samples). The inner validation samples are not used, and nothing is tuned.
- **Consensus subset.** Features in at least ⌈5τ⌉ of the 5 inner top-k sets.
  Subset sizes vary, and can exceed k when τ = 0.4.
- **Configurations.** The primary configuration is k=50, τ=0.6. The grid
  k ∈ {10, 25, 50, 100}, τ ∈ {0.4, 0.6, 0.8, 1.0} is a sensitivity analysis
  and is not used to pick a winner.
- **Empty-set fallback.** Fixed in advance: keep the features with the
  largest inner count, truncated to k by mean inner rank. It was never
  triggered (0 of 960 consensus sets).
- **Final model.** Preprocessing and the classifier are refitted on the full
  outer training partition and evaluated once on the untouched outer test
  fold. Classifier settings are unchanged.

**Statistics.** Macro-F1 and balanced accuracy. Paired fold differences are
tested with the Nadeau–Bengio corrected resampled t-test (variance inflated
by 1/J + n_test/n_train, J=15). The correction only approximates the
dependence between overlapping folds, so p-values are approximate and power
is low. Holm adjustment is applied within each family:

- core leakage, 8 tests;
- core selection vs. baseline, 8 tests;
- consensus primary, 8 tests;
- consensus sensitivity, 128 tests.

Families are never pooled across experiments. Consensus stability uses
Nogueira's estimator, which handles variable subset sizes. Its intervals
assume independent resamples and are nominal here. The 0.05
material-degradation margin is an analyst choice, used descriptively.

## Outputs

| Path | Contents |
|---|---|
| `results/core/core_performance_summary.csv` | Mean, SD and pooled out-of-fold score per classifier, selector and condition |
| `results/core/core_paired_contrasts.csv` | Leaky − safe and safe − baseline differences, corrected t, Holm-adjusted p |
| `results/core/core_stability_summary.csv` | Jaccard and Kuncheva statistics |
| `results/core/core_*_results.csv`, `*_selected_features.csv` | Per-fold metrics and selected features |
| `results/core/run_manifest.json`, `steps.json` | Provenance: config, dataset hashes, packages, output hashes, Git commit |
| `results/consensus/consensus_performance_summary.csv` | Consensus and standard top-k performance, feature counts, stability |
| `results/consensus/consensus_paired_differences.csv` | Differences vs. leakage-safe top-50, by family, with intervals |
| `results/consensus/consensus_stability_outer.csv`, `_inner.csv` | Stability of final and inner feature sets |
| `results/consensus/consensus_selected_sets.csv`, `consensus_inner_*` | Feature sets and inner split indices (no labels) |
| `results/consensus/figures/` | Performance and stability vs. feature count; primary paired differences |
| `results/consensus/run_manifest.json` | Consensus provenance, including per-file source hashes |
| `results/combined/` | Side-by-side summary report, CSVs and figure of both experiments |
| `results/tables/` | Canonical `shared_3x5_*` tables and phase-7 analysis tables (see below) |
| `figures/` | The three core figures used by the manuscript |

Per-sample prediction files (`*predictions.csv`) repeat each sample's class
label, so they are regenerated locally and not distributed.

The committed `results/core/` and `results/consensus/` runs were produced on
2026-10-25 from an earlier revision of this code. A complete fresh run from a
clean commit reproduced every committed table, figure and selected feature
set. The only differences were the per-fold runtime column
(`fit_predict_seconds`) and provenance or path labels.

`results/tables/` holds the canonical `shared_3x5_*` tables, which the core
runner compares new runs against. It also holds the outputs of an earlier
descriptive analysis of the same folds: `analyze_phase7_results.py`
(bootstrap intervals) and `plot_research_results.py`. Those two modules are
kept because the test suite verifies them against these tables.

## Manuscript

The conference manuscript, `conference_paper.tex`, is a private local file
and is git-ignored, so it is not part of the public repository. Its number
macros and results tables were generated from the saved results by
`analyze_core_results.write_latex` and `analyze_consensus_results.latex_fragments`.
When the file is present, `tests/test_conference_paper.py` regenerates them
and fails if the paper and `results/` disagree. It also checks that the
figures in `figures/` are the ones recorded for the core run, and that every
reference, citation and macro resolves. Without the file those tests are
skipped.

## Repository layout

```text
configs/                Shared and consensus configurations, 15-fold outer manifest
data/                   Local dataset files only (git-ignored, never published)
figures/                The three core figures (also used by the manuscript)
results/
  core/                 Core leakage study outputs
  consensus/            Consensus experiment outputs
  combined/             Combined summary of both (derived from saved outputs)
  tables/               Canonical shared_3x5 tables and phase-7 analysis tables
src/
  leakage_study/        The implementation (importable package)
    paths.py            Repository locations
    config.py           Shared experiment settings (seed, folds, k, tree, k-NN)
    folds.py            Outer-fold creation, validation and manifest
    provenance.py       File hashes, Git revision, package versions
    statistics.py       Corrected resampled t, Holm, corrected intervals
    data/               download.py, prepare.py, loading.py
    models/             id3.py (ID3-style tree), knn.py (k-NN pipeline)
    selection/          univariate.py (ANOVA, MI), consensus.py (inner-fold consensus)
    stability/          pairwise.py (Jaccard, Kuncheva), nogueira.py
    experiments/        records.py, id3_leakage.py, id3_report.py, id3_run.py,
                        knn_leakage.py, baseline.py, stability.py, core_steps.py,
                        core_canonical.py, consensus_folds.py, consensus_baseline.py,
                        consensus_manifest.py, consensus_run.py
    analysis/           core_*.py, consensus_*.py, combined_*.py, phase7_*.py
  *.py                  Command-line entry points (see below)
tests/                  Unit tests, data-gated integration tests, helpers.py
```

The package holds all logic. Each analysis is split into inputs and
validation, tables, figures, LaTeX or report, and a pipeline module that
writes the outputs. Dependencies point inward: entry points import the
package, and the package never imports an entry point (checked by
`tests/test_compatibility.py`).

The scripts in `src/` are thin entry points. They keep their historical
module names, constants and functions, so existing commands and imports keep
working:

| Script in `src/` | Purpose | Implementation |
|---|---|---|
| `run_all_experiments.py` | Unified entry point: core, consensus, combined summary | (orchestration) |
| `run_core_experiments.py` | Core study (resumable steps, run manifest) | `experiments/core_steps.py`, `core_canonical.py` |
| `run_id3_experiment.py` | ID3 safe/leaky experiment | `models/id3.py`, `experiments/id3_*.py` |
| `compare_leakage.py` | k-NN safe/leaky experiment | `models/knn.py`, `experiments/knn_leakage.py` |
| `run_baseline_experiment.py` | No-selection baseline | `experiments/baseline.py` |
| `run_stability_experiment.py` | Jaccard and Kuncheva stability | `experiments/stability.py` |
| `analyze_core_results.py` | Core tables, statistics, figures | `analysis/core_*.py` |
| `run_consensus_experiment.py` | Consensus experiment | `experiments/consensus_*.py` |
| `analyze_consensus_results.py` | Consensus tables, statistics, stability, figures | `analysis/consensus_*.py` |
| `summarize_all_experiments.py` | Integrity checks and combined summary | `analysis/combined_*.py` |
| `download_leukemia.py`, `prepare_leukemia.py` | Dataset download (hash-checked) and preparation | `data/download.py`, `data/prepare.py` |
| `analyze_phase7_results.py`, `plot_research_results.py` | Earlier descriptive analysis of the canonical tables | `analysis/phase7_*.py` |
| `experiment_config.py`, `leukemia_data.py`, `consensus_selection.py`, `nogueira_stability.py`, `stability_metrics.py` | Import-compatible names for library code | `config.py`, `folds.py`, `data/loading.py`, `selection/`, `stability/` |

## Tests and CI

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_*.py'
```

95 tests run. All pass with the local dataset and the private manuscript
present. On a clean clone (as in CI), 85 pass and 10 are skipped: 5 need the
dataset and 5 need the manuscript. A single module can also be run with
`python -m unittest tests.test_consensus`.

| Test module | Covers |
|---|---|
| `test_id3_and_configuration.py` | ID3 entropy, information gain, tree growth; import safety |
| `test_outer_folds.py` | Shared outer-fold manifest: determinism, completeness, reuse |
| `test_leakage_boundaries.py`, `test_knn_pipeline.py` | Selection and preprocessing never fit on test rows; safe vs. leaky k-NN |
| `test_dataset_and_stability.py` | Dataset validation; Jaccard and Kuncheva |
| `test_core_pipeline.py`, `test_core_real_data.py` | Metrics, baseline, corrected t and Holm; real-data reproduction |
| `test_consensus.py`, `test_consensus_isolation.py` | Consensus construction, fallback, determinism, outer-test isolation |
| `test_nogueira_stability.py` | Nogueira estimator and variance |
| `test_run_all_experiments.py`, `test_summary_publishing.py`, `test_combined_summary.py` | Unified runner no-overwrite rules, integrity checks, combined summary |
| `test_phase9b_analysis.py`, `test_plot_research_results.py` | Phase-7 analysis and figures |
| `test_conference_paper.py` | Agreement between the manuscript and the saved results |
| `test_compatibility.py` | Entry-point names, `--help` of every script, dependency direction |

Shared setup and synthetic fixtures live in `tests/helpers.py`.

GitHub Actions runs the suite on every push and pull request to `main`
([workflow](.github/workflows/tests.yml)). CI never downloads the dataset.

## Limitations

- One small, easily separable dataset; no external validation cohort.
- Repeated-CV folds share samples, so they are dependent; p-values and
  intervals are approximate and power is low.
- Feature names are positional, so no biological interpretation is
  possible. No ground-truth relevant genes exist, so no false-positive gene
  rates are reported.
- No sample, batch or patient metadata are available.
- The leaky pipeline is a diagnostic control only.
- Consensus selection detected no performance difference, but cannot rule
  out a loss of more than 0.05. Its Nogueira intervals are nominal, ID3 and
  k-NN received identical consensus subsets, and the 15 non-primary
  configurations are exploratory.
- Random Forest importance, sequential forward selection, extra datasets and
  nested hyper-parameter tuning were out of scope.

## Data and citation

The dataset is **not included** in this repository and must never be
committed or redistributed. The experiments use the Stanford CASI mirror
`leukemia_big.csv`; its source page states no license, so its
redistribution terms are unresolved.

| Item | Value |
|---|---|
| Source page | <https://hastie.su.domains/CASI_files/DATA/leukemia.html> |
| Direct file | <https://hastie.su.domains/CASI_files/DATA/leukemia_big.csv> |
| Raw SHA-256 | `35e84928da625da0787efb31a451dedbdf390e821a94ef74b7b7ab6cab9466d4` (6,364,027 bytes) |
| Raw format | 7,129 rows × 72 columns, no header; row 1 = class labels (ALL/AML) |
| Processed SHA-256 (LF line endings) | `21ea525a9a66b19945d2f7d2788c9d83373eaafd4ffdafe00a3f959a6b677fce` |
| Processed format | 72 rows × 7,129 columns: `gene_0001` … `gene_7128` (positional) + `target` |

```bash
python src/download_leukemia.py      # downloads to data/raw/ and verifies SHA-256
python src/prepare_leukemia.py       # writes data/processed/leukemia.csv
```

To use a copy obtained another way, place it at `data/raw/leukemia_big.csv`
and run `python src/download_leukemia.py --verify-only`.

The source states that the matrix was transformed upstream and that the
exact transformation is lost. Every sample has a mean of about 0 and an SD of
about 1 across genes. This per-sample normalization uses no other sample, so
it cannot leak information across folds.

There is no published paper for this repository yet; cite the repository
itself. The underlying study and the consensus method are:

> Golub, T. R. et al. (1999). Molecular classification of cancer: class
> discovery and class prediction by gene expression monitoring. *Science*,
> 286(5439), 531–537. <https://doi.org/10.1126/science.286.5439.531>
>
> Parvandeh, S., Yeh, H.-W., Paulus, M. P., & McKinney, B. A. (2020).
> Consensus features nested cross-validation. *Bioinformatics*, 36(10),
> 3093–3098. <https://doi.org/10.1093/bioinformatics/btaa046>
