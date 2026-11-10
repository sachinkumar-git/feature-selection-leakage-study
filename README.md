<h1 align="center">Leakage-Safe Feature Selection for High-Dimensional Data</h1>

<p align="center">
  <b>How much does feature-selection leakage inflate model scores when there are 100× more features than samples?</b><br>
  A reproducible ML study using a from-scratch ID3 decision tree, k-NN, leakage-safe evaluation, corrected statistical tests, and automated testing.
</p>

<p align="center">
  <a href="https://github.com/sachinkumar-git/feature-selection-leakage-study/actions/workflows/tests.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/sachinkumar-git/feature-selection-leakage-study/tests.yml?branch=main&label=tests" alt="Tests">
  </a>
  <img src="https://img.shields.io/badge/Python-3.12%20%7C%203.14-blue" alt="Python versions">
  <img src="https://img.shields.io/badge/scikit--learn-ML-orange" alt="scikit-learn">
  <img src="https://img.shields.io/badge/focus-reproducible%20ML-6f42c1" alt="Reproducible ML">
</p>

<p align="center">
  <a href="#-overview">Overview</a> •
  <a href="#-key-results">Results</a> •
  <a href="#-what-this-project-demonstrates">Skills</a> •
  <a href="#-methodology">Methodology</a> •
  <a href="#-quick-start">Quick start</a> •
  <a href="#-limitations">Limitations</a>
</p>

---

## 🎯 Overview

In high-dimensional data such as gene expression (here, **72 samples × 7,128 features**), selecting features before cross-validation lets the selector see the test labels. This is an easy-to-miss mistake, and it can make a model look better than it really is. This project measures how large that effect is.

I built an end-to-end experimental pipeline that compares **leakage-safe** and **leaky** feature selection (ANOVA F-test and mutual information) for a **custom ID3 decision tree** and **k-NN**, on 15 shared, paired cross-validation folds. It is extended with **consensus feature selection** based on nested inner folds.

**Key findings**

- Leaky selection scored higher in **all 8** comparisons (+0.004 to +0.029). After the **Nadeau–Bengio correction** and **Holm adjustment**, none of the differences were statistically significant.
- Consensus selection used **19–29% fewer features** with no statistically detectable performance difference. Its confidence intervals do not rule out a meaningful loss.
- The main contribution is the evaluation method: paired folds, overlap-aware tests, multiple-comparison control, and reporting results that were not significant.

> **Note:** The "leaky" condition is a **deliberate diagnostic control** to measure inflation. It is not a valid way to evaluate a model.

---

## What this project demonstrates

<table>
<tr>
<td width="50%" valign="top">

**Machine learning**

- Implemented an **ID3 decision tree from scratch** (information gain, quantile discretisation learned on training folds only)
- k-NN with train-only standardisation
- Filter-based feature selection (ANOVA F-test, mutual information)
- Consensus / nested-CV feature selection (Parvandeh et al., 2020)
- Feature-stability metrics: **Jaccard, Kuncheva, Nogueira**

</td>
<td width="50%" valign="top">

**Statistics & experimental design**

- Repeated stratified CV with a **shared fold manifest** for paired comparisons
- **Nadeau–Bengio corrected resampled t-test** for overlapping CV folds
- **Holm** / **Bonferroni** multiple-comparison control
- Pre-registered hyperparameters and primary configuration (no tuning on test data)
- Honest reporting of non-significant findings and limitations

</td>
</tr>
<tr>
<td valign="top">

**Software engineering**

- Modular Python package (`src/leakage_study/`) with clear sub-packages
- CLI entry points with `--help`, resumable runs, and isolated re-run directories
- **95 unit, integration, and compatibility tests**
- **GitHub Actions CI** (dependency checks, compile, test)

</td>
<td valign="top">

**Reproducibility & data governance**

- SHA-256 verification of raw and processed data
- Run manifests with config, input, and output hashes
- Automatic cross-checks that both experiments used the same data, config, and folds
- Dataset and per-sample predictions kept out of version control (licence and privacy)

</td>
</tr>
</table>

---

## 📊 Key results

### 1. Core leakage study: safe vs leaky feature selection

Mean scores over 15 shared outer folds (top-50 features).

| Classifier | Selection        | Macro-F1 safe | Macro-F1 leaky | Bal. acc. safe | Bal. acc. leaky |
| ---------- | ---------------- | ------------: | -------------: | -------------: | --------------: |
| ID3        | None (all 7,128) |         0.816 |              — |          0.834 |               — |
| ID3        | ANOVA            |         0.871 |          0.880 |          0.890 |           0.898 |
| ID3        | MI               |         0.863 |      **0.891** |          0.880 |       **0.907** |
| k-NN       | None (all 7,128) |         0.942 |              — |          0.942 |               — |
| k-NN       | ANOVA            |         0.954 |          0.960 |          0.956 |           0.960 |
| k-NN       | MI               |         0.960 |      **0.982** |          0.961 |       **0.982** |

<p align="center">
  <img src="figures/core_leakage_differences.png" alt="Leaky minus safe score differences across folds" width="85%">
  <br><em>Leaky-minus-safe score differences per fold. Every mean difference is positive, but the fold-to-fold spread is wide.</em>
</p>

**Findings**

- **Leakage always looked better.** All 8 mean leaky-minus-safe differences were positive (**+0.004 to +0.029**). MI was hit hardest.
- **But the effect was not statistically significant.** Every Holm-adjusted p-value was **1.0** once fold overlap was accounted for.
- **Feature selection helps ID3 a lot** (macro-F1 0.816 → 0.871). k-NN is strong even without it (0.942).
- **Leaky selection is falsely stable.** It sees all 72 labelled samples, so it picks the same features in every fold. Safe top-50 stability was much lower: Jaccard **0.473** (ANOVA) / **0.375** (MI), Kuncheva **0.637** / **0.540**.

<details>
<summary><b>More figures: performance and stability</b></summary>
<br>
<p align="center">
  <img src="figures/core_performance.png" alt="Core study performance comparison" width="85%">
  <br><em>Performance across feature-selection conditions.</em>
</p>
<p align="center">
  <img src="figures/core_stability.png" alt="Core study feature-selection stability" width="85%">
  <br><em>Feature-selection stability across training folds.</em>
</p>
</details>

### 2. Consensus feature selection

Primary configuration fixed in advance: **k = 50, τ = 0.6**, compared with leakage-safe top-50 on the same folds.

| Classifier | Selector | Mean features | Macro-F1 | Bal. acc. | Stability\* (top-50 → consensus) |
| ---------- | -------- | ------------: | -------: | --------: | -------------------------------: |
| ID3        | ANOVA    |          40.5 |    0.871 |     0.890 |                    0.637 → 0.632 |
| ID3        | MI       |          35.4 |    0.869 |     0.889 |                    0.540 → 0.579 |
| k-NN       | ANOVA    |          40.5 |    0.966 |     0.964 |                    0.637 → 0.632 |
| k-NN       | MI       |          35.4 |    0.963 |     0.964 |                    0.540 → 0.579 |

<sub>\*Nogueira stability. For fixed-size top-k sets it equals the Kuncheva index, which is why the top-50 values match the core study.</sub>

**Findings**

- Consensus used **19–29% fewer features** with differences vs top-50 between **0.000 and +0.012** (all Holm-adjusted p = 1.0).
- Stability **improved for MI** but **dipped slightly for ANOVA**. Plain top-25 was more stable than either.
- Bonferroni-adjusted intervals reached **−0.096**, so a loss larger than 0.05 **cannot be ruled out**. The data does not support "consensus is better".

<details>
<summary><b>Consensus figures</b></summary>
<br>
<p align="center">
  <img src="results/consensus/figures/consensus_macro_f1_vs_features.png" alt="Consensus macro-F1 versus number of selected features" width="80%">
</p>
<p align="center">
  <img src="results/consensus/figures/consensus_stability_vs_features.png" alt="Consensus stability versus feature count" width="80%">
</p>
</details>

---

## 🔬 Methodology

```mermaid
flowchart LR
    A[Hash-verified dataset<br/>72 × 7,128] --> B[Shared 15-fold manifest<br/>3-fold × 5 repeats, seed 42]
    B --> C[Core leakage study<br/>safe vs leaky vs none]
    B --> D[Consensus experiment<br/>5 inner folds, τ threshold]
    C --> E[Integrity checks<br/>same data, config and folds]
    D --> E
    E --> F[Corrected paired tests<br/>tables, figures, manifests]
```

| Component        | Setup                                                                                        |
| ---------------- | -------------------------------------------------------------------------------------------- |
| **Data**         | Golub leukemia gene expression: 72 samples (47 ALL / 25 AML), 7,128 numeric features         |
| **Evaluation**   | Stratified 3-fold × 5-repeat CV, 15 outer folds shared by every condition (paired design)    |
| **ID3 (custom)** | Information gain on 3 training-fold quantile bins, max depth 5, min split size 4             |
| **k-NN**         | k = 3, standardisation fit on the training partition only                                    |
| **Selectors**    | `SelectKBest` with `f_classif` (ANOVA) and `mutual_info_classif(random_state=42)` (MI)       |
| **Metrics**      | Macro-F1 and balanced accuracy (the classes are imbalanced)                                  |
| **Statistics**   | Nadeau–Bengio corrected resampled t-test, Holm adjustment within pre-specified test families |

<details>
<summary><b>Leakage conditions</b></summary>

- **Safe:** imputation, scaling, feature selection, ID3 discretisation and model fitting are all learned from the outer training partition only.
- **Leaky (diagnostic):** the selector is fit on all samples and labels, including the held-out fold. Everything else is unchanged so the comparison isolates selection leakage.
- **No selection:** all 7,128 features with training-only preprocessing.
- **Stability:** Jaccard and Kuncheva over outer-fold selections, plus a separate 20-subsample experiment.

</details>

<details>
<summary><b>Consensus procedure</b></summary>

Inside each outer training partition, 5 stratified inner folds each produce a top-k feature set. A feature is kept if it appears in at least `ceil(5τ)` of them. Preprocessing and the classifier are then refit on the full outer training partition and scored once on the untouched outer test fold. `k=50, τ=0.6` is the primary setting. The wider (k, τ) grid is a sensitivity analysis, not a search for the best result.

</details>

---

## Quick start

**Requirements:** Python 3.12 (used in CI). Also tested locally with Python 3.14.

<details open>
<summary><b>macOS / Linux</b></summary>

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=src
python src/run_all_experiments.py --download
```

</details>

<details>
<summary><b>Windows PowerShell</b></summary>

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
python src/run_all_experiments.py --download
```

</details>

- `--download` fetches the dataset only if it is missing and verifies its SHA-256.
- If registered results already exist, the runner **verifies** them and rebuilds the combined summary instead of re-running.
- Fresh run time: about **15 min** for the core study (laptop) and **4 min** for the consensus study (16-core machine).

To reproduce everything into a separate folder without touching the saved results:

```bash
python src/run_all_experiments.py --output-root results/reruns/my-verification-run --download
```

**"When does leakage matter?" sweeps (3 datasets, signal / n / k).** One command
downloads and verifies the colon and prostate datasets (Golub must already be
present, see above), then runs every sweep, figure and table into
`results/novelty/` (about 13 min on 16 cores):

```bash
python data/download_datasets.py && python src/run_novelty_experiments.py
```

Findings: [`results/novelty/SUMMARY.md`](results/novelty/SUMMARY.md). Datasets:
[`data/DATASETS.md`](data/DATASETS.md). Settings:
`configs/novelty_experiment_config.json`. The runner refuses to write into a
non-empty directory, so use `--output-dir results/reruns/novelty` to rerun it
alongside the saved results.

<details>
<summary><b>Run individual steps</b></summary>

From the repository root with `PYTHONPATH=src` (every script supports `--help`):

| Command                                                                      | Purpose                                   |
| ---------------------------------------------------------------------------- | ----------------------------------------- |
| `python src/run_core_experiments.py [--force] [--output-dir DIR]`            | Run or resume the core study              |
| `python src/run_consensus_experiment.py [--output-dir DIR] [--core-dir DIR]` | Run the consensus experiment              |
| `python src/analyze_core_results.py [--output-dir DIR] [--figure-dir DIR]`   | Rebuild core tables and figures           |
| `python src/analyze_consensus_results.py [--output-dir DIR]`                 | Rebuild consensus tables and figures      |
| `python src/summarize_all_experiments.py [--overwrite-summary]`              | Validate and rebuild the combined summary |

</details>

---

## Testing and CI

```bash
PYTHONPATH=src python -m unittest discover -s tests -p "test_*.py"
```

- **95 tests** covering selectors, stability metrics, the ID3 implementation, experiment integrity, and backward-compatible CLIs.
- On a clean clone (no local dataset), expect **85 passed, 10 skipped**. The skipped tests need the local dataset or a private manuscript file.
- [GitHub Actions](.github/workflows/tests.yml) runs on every push and pull request to `main`: install, dependency check, compile, test (Ubuntu, Python 3.12).

---

## Project structure

```text
.
├── configs/                  # Pre-specified hyperparameters and the shared fold manifest
├── src/leakage_study/
│   ├── data/                 # Download, hash-verify, prepare and load the dataset
│   ├── models/               # From-scratch ID3 and the k-NN wrapper
│   ├── selection/            # ANOVA, MI and consensus selection
│   ├── stability/            # Jaccard, Kuncheva and Nogueira metrics
│   ├── experiments/          # Experiment runners and run manifests
│   └── analysis/             # Statistical tests, tables, figures and reports
├── src/*.py                  # CLI entry points
├── results/                  # core/, consensus/, combined/ outputs and manifests
├── figures/                  # Core study figures
├── tests/                    # Unit, integration and compatibility tests
└── .github/workflows/        # CI
```

<details>
<summary><b>Output files</b></summary>

| Path                                                  | Contents                                                     |
| ----------------------------------------------------- | ------------------------------------------------------------ |
| `results/core/core_performance_summary.csv`           | Core performance means and standard deviations               |
| `results/core/core_paired_contrasts.csv`              | Safe vs leaky vs baseline contrasts with adjusted tests      |
| `results/core/core_stability_summary.csv`             | Jaccard and Kuncheva stability                               |
| `results/consensus/consensus_performance_summary.csv` | Consensus vs top-k performance, feature counts and stability |
| `results/consensus/consensus_paired_differences.csv`  | Paired differences and intervals                             |
| `results/consensus/consensus_stability_outer.csv`     | Outer-fold consensus stability                               |
| `results/combined/`                                   | Combined summary tables, report and figures                  |

Per-sample prediction files are not committed because they repeat sample labels. They can be regenerated locally.

</details>

---

## Limitations

- **One small dataset** (n = 72) with no external validation cohort.
- Repeated-CV folds share samples, so p-values and intervals are **approximate** and statistical power is limited.
- Feature names (`gene_0001`, …) are positional labels, **not verified gene identifiers**, so no biological claims are made.
- Random-forest importance, wrapper methods (e.g. sequential forward selection), more datasets and nested hyperparameter tuning were out of scope.

## Future work

- Repeat the study on several public high-dimensional datasets to see whether the leakage effect becomes detectable with more power.
- Add embedded and wrapper selectors (L1 / random-forest importance, sequential forward selection).
- Add nested hyperparameter tuning to measure tuning leakage alongside selection leakage.

## What I learned

- A positive score difference is not the same as a real effect. Accounting for fold overlap changed the conclusion completely.
- In p ≫ n settings, **every** fitted step (imputation, scaling, discretisation, selection) has to live inside the CV loop.
- Reproducibility is engineering work: fixed fold manifests, hashes and integrity checks caught mismatches that would otherwise have gone unnoticed.
- Reporting a null result clearly is more useful, and more honest, than tuning until something looks significant.

---

If you found this useful, a ⭐ on the repository is appreciated.
