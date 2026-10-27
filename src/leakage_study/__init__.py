"""Feature-selection leakage, consensus selection and stability on gene-expression data.

Subpackages:

* ``data``: download, preparation and validated loading of the leukemia matrix;
* ``models``: the ID3-style tree and the k-NN pipeline;
* ``selection``: univariate (ANOVA, MI) and inner-fold consensus selection;
* ``stability``: pairwise (Jaccard, Kuncheva) and Nogueira stability;
* ``experiments``: the core leakage, baseline, stability and consensus runs;
* ``analysis``: tables, statistics, figures and reports built from saved outputs.

The scripts in ``src/`` are the command-line entry points and keep the
historical import names (for example ``run_id3_experiment``).
"""
