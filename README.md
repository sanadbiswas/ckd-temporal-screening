# CKD Temporal Screening — MLWA Revisions 1 and 2

Reproducibility repository for:

**Temporal Validation of a Non-Laboratory Machine Learning Framework for Chronic Kidney Disease Screening in U.S. Adults**

Manuscript: **MLWA-D-26-01812**, *Machine Learning with Applications*.

## Current code (Revisions 1 and 2)

The reviewer-revision pipeline is distributed as:

- **`ckd-project.zip`** — the complete modular project used for Revisions 1 and 2.
- **`ckd-runner-colab.ipynb`** — Google Colab runner that pins the manuscript environment, executes the complete pipeline, and stops if the published values are not reproduced.
- **`mlwa_results_revision1.zip`** — the result files and figures from the run reported in the manuscript.
- **`mlwa_results_revision2.zip`** — the result files of the second-revision analyses (module 42).
- **`modules/`, `pipeline_runner.py`, `make_figures.py`, `requirements.txt`** — the same code as in the archive, unpacked for browsing.
- **`nhanes_ckd_risk_clean.csv`** — the corrected development dataset.

The archive contains **43 ordered modules (00–42)**, `pipeline_runner.py`, the corrected development dataset (`nhanes_ckd_risk_clean.csv`), requirements, changelogs, and figure-generation code.

Modules 00–25 reproduce the primary analysis. Modules 26–39 implement reviewer-requested analyses. Modules 40–41 export the figure data and generate the manuscript figures. Module 42 holds the second-revision analyses; it re-uses the frozen temporal predictions and refits nothing.

The older pre-revision code remains available in Git history; the files on `main` are the current reproducibility release.

## Reproduce in Google Colab

1. Download `ckd-project.zip` and `ckd-runner-colab.ipynb`.
2. Put `ckd-project.zip` in:
   `My Drive/CKD-Paper-Final/`
3. Open `ckd-runner-colab.ipynb` in Google Colab.
4. Choose **Runtime → Run all**.
5. If the first environment cell changes an already-loaded package, restart the runtime and **Run all** once more.

The runner checks that all 43 modules are present, executes them in order, and prints reproduction checks against the manuscript's anchor results.

## Reproduction environment

The manuscript results were reproduced on Linux (Google Colab, on both 2-core and 8-core machines) using:

```text
Python              3.13.18
numpy               2.4.6
pandas              2.2.3
scipy               1.16.3
scikit-learn        1.6.1
xgboost             3.4.1
lightgbm            4.7.0
imbalanced-learn    0.14.2
statsmodels         0.15.0
joblib              1.6.0
threadpoolctl       3.7.0
```

The runner pins the Python packages above. The manuscript documents a platform-specific XGBoost near-tie observed on Windows; the published values were reproduced with the Linux environment above.

## Corrected cohorts

The outcome-lab correction excludes participants with missing serum creatinine or urinary ACR **before** constructing the single-visit CKD-compatible phenotype.

- Development (NHANES 2017–2018): **5,063 adults; 939 phenotype-positive**
- Temporal validation (NHANES 2021–2023): **5,552 adults; 949 phenotype-positive**

The obsolete pre-fix 5,533-row development dataset is not used.

## Anchor results

- Internal calibrated ROC-AUC: **0.7864**
- Temporal ROC-AUC: **0.7949**
- Frozen primary threshold: **0.1239**
- Temporal sensitivity / specificity: **0.8251 / 0.6037**
- Survey-weighted temporal sensitivity at primary threshold: **0.7671**
- Survey-weighted development threshold: **0.0948**
- Survey-weighted temporal sensitivity at the survey-weighted threshold: **0.8012** (design-based 95% CI 0.7630–0.8419)

## Revision 1 analyses

The revision code adds, among other analyses:

- calibrated comparison of all model families and a nested re-evaluation of tuning, calibration, and threshold selection;
- calibrated logistic-regression and reduced-predictor benchmarks;
- risk-factor screening rules compared at development-matched thresholds;
- survey-weighted threshold selection;
- Rao–Wu design-based uncertainty using NHANES strata and PSUs;
- calibration confidence intervals and threshold-local calibration;
- subgroup confidence intervals and screening-policy comparisons;
- age-only, age-removed, and outcome-component analyses;
- alcohol-missingness sensitivity analyses;
- screening scenarios and decision-curve interpretation;
- grouped permutation importance for correlated predictors;
- blood-pressure protocol sensitivity analysis.

## Revision 2 analyses (module 42)

- model versus risk-factor rules at equal temporal testing capacity, unweighted and survey-weighted;
- the same comparison among adults without diagnosed diabetes;
- evaluation after removing adults with self-reported kidney disease (NHANES item KIQ022);
- point estimate, replicate distribution, and interval for survey-weighted sensitivity at both frozen thresholds;
- survey-weighted decision curves and net benefit.

## Data

NHANES source data are publicly available from the U.S. CDC/NCHS. The project archive includes the corrected cleaned development dataset and can rebuild it from the public raw NHANES files.

## Archive integrity

SHA-256 checksums (also in `SHA256SUMS.txt`):

- `ckd-project.zip`: `67e793f4e439ca8a185ca8f1bb84c214c412e78afcd56e945df53a2440b01f7c`
- `mlwa_results_revision1.zip`: `0c820b7e425800859dd7c48a593281547d81e836cb078726299d01976bf3ab50`
- `mlwa_results_revision2.zip`: `27427f6eda2312191c8709897962be0f491859aa82db0d043195e4ca0d97b1a6`

## License

MIT License.
