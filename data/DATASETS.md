# Datasets

All three datasets are public two-class microarray benchmarks. Data files sit in
the git-ignored `data/raw/` and `data/processed/` folders and are never
committed. Hashes of every raw file and generated CSV are in
[`dataset_hashes.json`](dataset_hashes.json).

Reproduce the new CSVs with:

```
python data/download_datasets.py
```

| Dataset | CSV | Samples x features | Classes (label 0 / label 1) |
|---|---|---|---|
| Golub leukemia | `data/processed/leukemia.csv` (column `target`) | 72 x 7128 | ALL 47 / AML 25 |
| Alon colon | `data/processed/colon.csv` (column `label`) | 62 x 2000 | tumor 40 / normal 22 |
| Singh prostate | `data/processed/prostate.csv` (column `label`) | 102 x 12600 | tumor 52 / normal 50 |

In each new CSV, the majority class is coded 0. Golub keeps its existing
format (see `README.md`, Data). Its `LabelEncoder` coding puts ALL (the
majority) at 0, which matches.

## Golub leukemia

- Citation: Golub, T. R. et al. (1999). Molecular classification of cancer:
  class discovery and class prediction by gene expression monitoring.
  *Science* 286(5439), 531–537.
- Source and hash: see `README.md` and `src/leakage_study/data/download.py`.

## Alon colon cancer

- Citation: Alon, U., Barkai, N., Notterman, D. A., Gish, K., Ybarra, S., Mack, D.,
  & Levine, A. J. (1999). Broad patterns of gene expression revealed by
  clustering analysis of tumor and normal colon tissues probed by
  oligonucleotide arrays. *PNAS* 96(12), 6745–6750.
- Version used: the Dettling preprocessed version (Dettling, M. (2004).
  BagBoosting for tumor classification with gene expression data.
  *Bioinformatics* 20(18), 3583–3593). It has the same 62 x 2000 size as the original.
- Source URL: https://stat.cmu.edu/~jiashun/Research/software/GenomicsData/Colon/
  (files `colon.x.txt`, a 2000 x 62 genes-by-samples matrix, and `colon.y.txt`).
- Conversion: transposed to samples x genes. `colon.y.txt` codes the 22 normal
  samples as 0 and the 40 tumor samples as 1. The file does not name the codes,
  so the classes are identified from the published counts (40 tumor, 22 normal).
  The labels are recoded so that tumor (majority) = 0 and normal = 1. No other
  transformation is applied.

## Singh prostate cancer

- Citation: Singh, D., Febbo, P. G., Ross, K., Jackson, D. G., Manola, J.,
  Ladd, C., Tamayo, P., Renshaw, A. A., D'Amico, A. V., Richie, J. P.,
  Lander, E. S., Loda, M., Kantoff, P. W., Golub, T. R., & Sellers, W. R. (2002).
  Gene expression correlates of clinical prostate cancer behavior.
  *Cancer Cell* 1(2), 203–209.
- Version used: the original 12,600-probe Affymetrix HG-U95Av2 training set
  (102 samples) in the Broad/Whitehead `.res` format, file
  `Prostate_TN_final0701_allmeanScale_res.txt`. The Dettling 6,033-gene
  version (`prostate.x.txt`), which was already filtered and log-transformed,
  was deliberately **not** used, so the dataset matches the expected
  102 x 12600 size.
- Source URL: https://stat.cmu.edu/~jiashun/Research/software/GenomicsData/Prostate/
  (a mirror of the file originally distributed at
  http://www.broad.mit.edu/cgi-bin/cancer/dataset.cgi).
- Conversion: the numeric value column of each sample is kept and the
  P/A/M detection-call columns are dropped. Classes come from the sample
  names (`...__normal` / `...__tumor`). The values are checked to be identical
  to `Prostate_normal_matrix.txt` (50 samples) and `Prostate_tumor_matrix.txt`
  (52 samples) from the same source. Labels: tumor (majority) = 0, normal = 1.
  **Raw published intensities, no transformation**: the values are the
  published MAS average-difference intensities, negative values included,
  with no log transform, flooring or filtering.
  Training-fold standardization (k-NN) and training-fold quantile binning
  (ID3) happen inside the experiment pipeline.
  Probe IDs are in `data/processed/prostate_features.csv`.
- The independent Welsh et al. test set in the same folder is not used.
