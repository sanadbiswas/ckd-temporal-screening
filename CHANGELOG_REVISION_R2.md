# Changelog — Revision 2 (MLWA-D-26-01812R1, Major Revision)

## Unchanged

Modules 00–41 are identical to the Revision 1 version. The frozen model,
both frozen thresholds and every number reported in Revision 1 are
reproduced exactly.

## Added

- `modules/42_revision_round2.py`
  - Model versus the two risk-factor rules, evaluated (a) at the frozen
    development-matched threshold, where testing burden in 2021–2023 can
    differ from the rule, and (b) at equal temporal testing capacity, where
    the model tests exactly as many adults as the rule, highest predicted
    risk first. Both are reported unweighted (participant-level bootstrap)
    and survey-weighted (Rao–Wu design bootstrap).
  - The same comparison among adults without diagnosed diabetes.
  - Evaluation after removing adults who reported having been told they had
    weak or failing kidneys (KIQ022).
  - Point estimate, replicate distribution and interval for weighted
    sensitivity at both frozen thresholds.
  - Survey-weighted decision curves for the model, logistic regression and
    the rules.
  - Two reproduction checks against modules 29 and 30.
- `pipeline_runner.py`: `run_revision_round2()`.
- `ckd-runner-colab.ipynb`: section 8 (two cells); expected module count 43.

## Outputs

`mlwa_results/revision_round2/` (CSV files and `R2_KEY_NUMBERS.json`).
