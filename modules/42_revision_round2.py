# Modular pipeline stage — REVISION ROUND 2 (MLWA-D-26-01812R1).
#
# Nothing here refits or changes the frozen model, its calibration map, or
# either frozen threshold. Every analysis below re-uses the temporal
# predictions (p_ext) produced by the primary pipeline.
#
# Addresses:
#   Reviewer 1 — comparison with the risk-factor rule "at the same testing
#       capacity"; interpretation of the 80.1% weighted sensitivity and its
#       confidence interval.
#   Reviewer 4, comment 1 — incremental case finding and testing burden
#       among adults without diagnosed diabetes; mismatch between the
#       intended screening population and the cohort eligibility criteria.
#   Reviewer 4, comment 2 — development-matched versus temporal testing
#       burden; unweighted versus survey-weighted gains in case finding.
#   Reviewer 4, comment 3 — whether the 80% target is established with
#       statistical confidence.
#   Reviewer 4, minor — survey-weighted versus unweighted net benefit.

REVISION2_DIR = RESULTS_DIR / "revision_round2"
REVISION2_DIR.mkdir(parents=True, exist_ok=True)
print("Revision round 2 outputs directory:", REVISION2_DIR)

R2_SEED_IID = RANDOM_STATE + 4200       # participant-level bootstrap
R2_SEED_DESIGN = RANDOM_STATE + 3000    # same Rao-Wu replicates as modules 30-31

p_ext_r2 = np.asarray(p_ext, dtype=float)
n_ext_r2 = len(y_ext_arr)
ones_ext = np.ones(n_ext_r2, dtype=float)

RULE_A = "Rule: diabetes or hypertension"
RULE_B = "Rule: diabetes, hypertension, or age >=60"
RULE_SHORT = {RULE_A: "Rule A", RULE_B: "Rule B"}


# =========================================================
# 1. Helpers
# =========================================================
def binary_summary(y, pred, w):
    """Per-1,000 testing burden and operating characteristics of a binary
    strategy. `w` may be unit weights, survey weights, bootstrap counts, or
    Rao-Wu replicate weights; rows with zero weight do not contribute."""
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    w = np.asarray(w, dtype=float)
    tot = w.sum()
    pos = (w * y).sum()
    neg = tot - pos
    tp = (w * y * pred).sum()
    fp = (w * (1 - y) * pred).sum()
    return {
        "tests_per_1000": 1000 * (tp + fp) / tot,
        "cases_found_per_1000": 1000 * tp / tot,
        "cases_missed_per_1000": 1000 * (pos - tp) / tot,
        "sensitivity": tp / pos if pos > 0 else np.nan,
        "specificity": (neg - fp) / neg if neg > 0 else np.nan,
        "ppv": tp / (tp + fp) if (tp + fp) > 0 else np.nan,
        "tests_per_case_found": (tp + fp) / tp if tp > 0 else np.nan,
    }


class CapacityRanker:
    """Model-guided testing at a fixed testing capacity.

    A programme able to test a fraction c of adults would test those with
    the highest predicted risk. That ranking uses predicted risk only (no
    outcome information). When several adults share the predicted risk at
    the capacity boundary, the tied group is included fractionally, which
    is the expected result of breaking ties at random.
    """

    def __init__(self, y, p):
        y = np.asarray(y, dtype=float)
        p = np.asarray(p, dtype=float)
        self.order = np.argsort(-p, kind="mergesort")
        self.p_sorted = p[self.order]
        self.y_sorted = y[self.order]
        new_block = np.r_[True, np.diff(self.p_sorted) != 0]
        self.block_id = np.cumsum(new_block) - 1
        self.n_blocks = int(self.block_id[-1]) + 1
        self.block_p = self.p_sorted[new_block]

    def at_capacity(self, w, capacity):
        """Summary of testing the top `capacity` fraction (by weight)."""
        w_s = np.asarray(w, dtype=float)[self.order]
        tot = w_s.sum()
        pos = (w_s * self.y_sorted).sum()
        neg = tot - pos
        bw = np.bincount(self.block_id, weights=w_s, minlength=self.n_blocks)
        bwy = np.bincount(self.block_id, weights=w_s * self.y_sorted,
                          minlength=self.n_blocks)
        cw = np.cumsum(bw)
        cwy = np.cumsum(bwy)
        target = float(np.clip(capacity, 0.0, 1.0)) * tot
        j = int(np.searchsorted(cw, target, side="left"))
        j = min(j, self.n_blocks - 1)
        w_before = cw[j - 1] if j > 0 else 0.0
        wy_before = cwy[j - 1] if j > 0 else 0.0
        frac = (target - w_before) / bw[j] if bw[j] > 0 else 0.0
        frac = float(np.clip(frac, 0.0, 1.0))
        tested = w_before + frac * bw[j]
        tp = wy_before + frac * bwy[j]
        fp = tested - tp
        return {
            "tests_per_1000": 1000 * tested / tot,
            "cases_found_per_1000": 1000 * tp / tot,
            "cases_missed_per_1000": 1000 * (pos - tp) / tot,
            "sensitivity": tp / pos if pos > 0 else np.nan,
            "specificity": (neg - fp) / neg if neg > 0 else np.nan,
            "ppv": tp / tested if tested > 0 else np.nan,
            "tests_per_case_found": tested / tp if tp > 0 else np.nan,
            "implied_threshold": float(self.block_p[j]),
        }


def iid_count_weights(n, n_boot, seed):
    """Participant-level bootstrap expressed as resampling counts."""
    for idx in iid_bootstrap_indices(n, n_boot, seed):
        yield np.bincount(idx, minlength=n).astype(float)


def replicate_weights(scale, mask):
    """Replicate weights for one scale, restricted to a subgroup mask.

    Unweighted: participant-level bootstrap counts (whole cohort resampled,
    then restricted, so the subgroup size varies as it should).
    Survey-weighted: Rao-Wu replicate weights (domain estimation)."""
    m = np.asarray(mask, dtype=float)
    if scale == "unweighted":
        for c in iid_count_weights(n_ext_r2, N_BOOT, R2_SEED_IID):
            yield c * m
    else:
        for rw in design_bootstrap_weights(w_ext_arr, ext_strata, ext_psu,
                                           N_BOOT_DESIGN, R2_SEED_DESIGN):
            yield rw * m


SCALES = {
    "unweighted": ("NHANES sample (unweighted)", ones_ext,
                   "participant-level bootstrap"),
    "weighted": ("U.S. adults (survey-weighted, WTPH2YR)", w_ext_arr,
                 "Rao-Wu design bootstrap"),
}
DIFF_KEYS = ["tests_per_1000", "cases_found_per_1000", "sensitivity",
             "specificity", "ppv"]


def compare_model_with_rules(mask, rule_flags, population_label):
    """Strategy table and paired differences (model minus rule) within the
    adults selected by `mask`, on both scales.

    For each rule the model is evaluated three ways:
      (i)  development-matched threshold: the frozen threshold that flagged
           the same share of the DEVELOPMENT cohort as the rule (module 29);
           testing burden in 2021-2023 is then free to differ from the rule;
      (ii) equal temporal capacity: the model tests exactly as many adults
           as the rule does in 2021-2023 (highest predicted risk first);
      (iii) the two frozen screening thresholds, for reference.
    """
    mask = np.asarray(mask, dtype=bool)
    ranker = CapacityRanker(y_ext_arr[mask], p_ext_r2[mask])
    y_m = y_ext_arr[mask]
    p_m = p_ext_r2[mask]

    strategy_rows, diff_rows = [], []
    for scale, (scale_label, base_w, boot_label) in SCALES.items():
        w_m = base_w[mask]
        tot_w = base_w[mask].sum()

        fixed = {
            f"Model, original threshold ({SCREENING_THRESHOLD:.4f})":
                (p_m >= SCREENING_THRESHOLD).astype(float),
            f"Model, survey-weighted threshold ({WEIGHTED_SCREENING_THRESHOLD:.4f})":
                (p_m >= WEIGHTED_SCREENING_THRESHOLD).astype(float),
            "Test all": np.ones(mask.sum()),
        }
        for name, flags in rule_flags.items():
            fixed[name] = np.asarray(flags, dtype=float)[mask]
            if name in burden_matched:
                fixed[f"Model, development-matched to {RULE_SHORT.get(name, name)}"] = (
                    p_m >= burden_matched[name]
                ).astype(float)

        point = {k: binary_summary(y_m, v, w_m) for k, v in fixed.items()}
        for name in rule_flags:
            cap = (w_m * fixed[name]).sum() / tot_w
            point[f"Model, equal temporal capacity to {RULE_SHORT.get(name, name)}"] = (
                ranker.at_capacity(w_m, cap)
            )

        for strat, vals in point.items():
            strategy_rows.append({
                "population": population_label, "scale": scale_label,
                "strategy": strat, **vals,
            })

        # ---- paired differences, model minus rule ----
        contrasts = []
        for name in rule_flags:
            short = RULE_SHORT.get(name, name)
            if name in burden_matched:
                contrasts.append((f"Model, development-matched to {short}", name,
                                  "development-matched threshold"))
            contrasts.append((f"Model, equal temporal capacity to {short}", name,
                              "equal temporal capacity"))
            contrasts.append((f"Model, original threshold ({SCREENING_THRESHOLD:.4f})",
                              name, "original frozen threshold"))

        boot = defaultdict(list)
        full_mask_float = mask.astype(float)
        for rep_full in replicate_weights(scale, full_mask_float):
            rw = rep_full[mask]
            if rw.sum() <= 0 or (rw * y_m).sum() <= 0:
                continue
            rep_tot = rw.sum()
            rep_fixed = {k: binary_summary(y_m, v, rw) for k, v in fixed.items()}
            for name in rule_flags:
                cap = (rw * fixed[name]).sum() / rep_tot
                rep_fixed[
                    f"Model, equal temporal capacity to {RULE_SHORT.get(name, name)}"
                ] = ranker.at_capacity(rw, cap)
            for model_strat, rule_name, kind in contrasts:
                for k in DIFF_KEYS:
                    boot[(model_strat, rule_name, k)].append(
                        rep_fixed[model_strat][k] - rep_fixed[rule_name][k]
                    )

        for model_strat, rule_name, kind in contrasts:
            row = {
                "population": population_label, "scale": scale_label,
                "comparison": kind, "model_strategy": model_strat,
                "rule": rule_name, "ci_method": boot_label,
                "model_tests_per_1000": point[model_strat]["tests_per_1000"],
                "rule_tests_per_1000": point[rule_name]["tests_per_1000"],
                "model_sensitivity": point[model_strat]["sensitivity"],
                "rule_sensitivity": point[rule_name]["sensitivity"],
                "model_cases_found_per_1000": point[model_strat]["cases_found_per_1000"],
                "rule_cases_found_per_1000": point[rule_name]["cases_found_per_1000"],
            }
            for k in DIFF_KEYS:
                d = point[model_strat][k] - point[rule_name][k]
                lo, hi = percentile_ci(boot[(model_strat, rule_name, k)])
                row[f"diff_{k}"] = d
                row[f"diff_{k}_ci_low"] = lo
                row[f"diff_{k}_ci_high"] = hi
            diff_rows.append(row)

    return pd.DataFrame(strategy_rows), pd.DataFrame(diff_rows)


# =========================================================
# 2. Whole temporal cohort: development-matched vs equal-capacity comparison
#    (Reviewer 1; Reviewer 4, comment 2)
# =========================================================
whole_mask = np.ones(n_ext_r2, dtype=bool)
whole_rules = {RULE_A: rule_flags_ext[RULE_A], RULE_B: rule_flags_ext[RULE_B]}

r2_whole_strategies, r2_whole_diffs = compare_model_with_rules(
    whole_mask, whole_rules, "All adults (temporal cohort)"
)
display(r2_whole_strategies.round(4))
display(r2_whole_diffs.round(4))
r2_whole_strategies.to_csv(
    REVISION2_DIR / "R2_capacity_strategies_all_adults.csv", index=False)
r2_whole_diffs.to_csv(
    REVISION2_DIR / "R2_capacity_differences_all_adults.csv", index=False)

# Reproduction check against module 29 (frozen, development-matched, unweighted).
_chk = r2_whole_strategies[
    (r2_whole_strategies["scale"] == SCALES["unweighted"][0])
    & (r2_whole_strategies["strategy"] == "Model, development-matched to Rule A")
].iloc[0]
_ref = testing_burden[
    (testing_burden["weighting"] == "unweighted")
    & (testing_burden["strategy"]
       == f"Primary model, burden-matched to '{RULE_A}'")
].iloc[0]
R2_CHECK_BURDEN = bool(
    abs(_chk["tests_per_1000"] - _ref["tests_per_1000"]) < 1e-9
    and abs(_chk["sensitivity"] - _ref["sensitivity"]) < 1e-12
)
print("Check vs module 29 (development-matched model, Rule A):",
      "PASSED" if R2_CHECK_BURDEN else "FAILED")


# =========================================================
# 3. Adults without diagnosed diabetes (Reviewer 4, comment 1)
# =========================================================
# Adults with diagnosed diabetes are tested regardless of model output
# (Section 4.9), so the model's triage role is among the remaining adults.
# Within this group Rule A reduces to "diagnosed hypertension" and Rule B
# to "diagnosed hypertension or age >= 60". Participants with missing
# diabetes status are not included (reported separately in Table 9).
dm_status = ext["has_diabetes_dx"].to_numpy()
nodm_mask = dm_status == "no"

nodm_rules = {RULE_A: rule_flags_ext[RULE_A], RULE_B: rule_flags_ext[RULE_B]}
r2_nodm_strategies, r2_nodm_diffs = compare_model_with_rules(
    nodm_mask, nodm_rules, "Adults without diagnosed diabetes"
)
display(r2_nodm_strategies.round(4))
display(r2_nodm_diffs.round(4))
r2_nodm_strategies.to_csv(
    REVISION2_DIR / "R2_capacity_strategies_no_diabetes.csv", index=False)
r2_nodm_diffs.to_csv(
    REVISION2_DIR / "R2_capacity_differences_no_diabetes.csv", index=False)


def subgroup_description(mask, label):
    mask = np.asarray(mask, dtype=bool)
    y_m, p_m, w_m = y_ext_arr[mask], p_ext_r2[mask], w_ext_arr[mask]
    return {
        "population": label,
        "n": int(mask.sum()),
        "cases": int(y_m.sum()),
        "prevalence_unweighted": float(y_m.mean()),
        "prevalence_weighted": float(np.average(y_m, weights=w_m)),
        "share_of_cohort_unweighted": float(mask.mean()),
        "share_of_population_weighted": float(w_m.sum() / w_ext_arr.sum()),
        "roc_auc_unweighted": float(roc_auc_score(y_m, p_m)),
        "roc_auc_weighted": float(roc_auc_score(y_m, p_m, sample_weight=w_m)),
    }


# Net benefit within the subgroup at the frozen threshold probability.
def subgroup_net_benefit(mask, rule_flags, label):
    mask = np.asarray(mask, dtype=bool)
    y_m, p_m = y_ext_arr[mask], p_ext_r2[mask]
    rows = []
    for scale, (scale_label, base_w, boot_label) in SCALES.items():
        w_m = base_w[mask]
        strategies = {
            "Model, original threshold": (p_m >= SCREENING_THRESHOLD).astype(int),
            "Test all": np.ones(mask.sum(), dtype=int),
        }
        for name, flags in rule_flags.items():
            strategies[name] = np.asarray(flags, dtype=int)[mask]
        nb = {k: net_benefit_binary(y_m, v, SCREENING_THRESHOLD, w_m)
              for k, v in strategies.items()}
        boot = defaultdict(list)
        for rep_full in replicate_weights(scale, mask.astype(float)):
            rw = rep_full[mask]
            if rw.sum() <= 0:
                continue
            rep = {k: net_benefit_binary(y_m, v, SCREENING_THRESHOLD, rw)
                   for k, v in strategies.items()}
            for k in strategies:
                if k != "Model, original threshold":
                    boot[k].append(rep["Model, original threshold"] - rep[k])
        for k, v in nb.items():
            row = {"population": label, "scale": scale_label, "strategy": k,
                   "threshold_probability": SCREENING_THRESHOLD,
                   "net_benefit": v, "ci_method": boot_label}
            if k != "Model, original threshold":
                lo, hi = percentile_ci(boot[k])
                row["model_minus_strategy"] = nb["Model, original threshold"] - v
                row["model_minus_strategy_ci_low"] = lo
                row["model_minus_strategy_ci_high"] = hi
            rows.append(row)
    return pd.DataFrame(rows)


r2_net_benefit = pd.concat([
    subgroup_net_benefit(whole_mask, whole_rules, "All adults (temporal cohort)"),
    subgroup_net_benefit(nodm_mask, nodm_rules, "Adults without diagnosed diabetes"),
], ignore_index=True)
display(r2_net_benefit.round(4))
r2_net_benefit.to_csv(
    REVISION2_DIR / "R2_net_benefit_weighted_and_unweighted.csv", index=False)


# =========================================================
# 4. Intended screening population vs cohort eligibility
#    (Reviewer 4, comment 1)
# =========================================================
# The intended population is adults without known CKD. The cohort was not
# restricted in that way. NHANES asks adults aged 20 years or older
# "Have you ever been told by a doctor or other health professional that
# you had weak or failing kidneys?" (KIQ022). The frozen model is evaluated
# again after removing participants who answered yes. Recent kidney testing
# is not recorded in NHANES and cannot be used as a restriction.
population_rows = [
    subgroup_description(whole_mask, "All adults (temporal cohort)"),
    subgroup_description(nodm_mask, "Adults without diagnosed diabetes"),
]
r2_known_ckd = None
R2_KIQ_AVAILABLE = False
try:
    kiq_l = read_xpt_url(f"{BASE_L}/KIQ_U_L.XPT")
    if "KIQ022" not in kiq_l.columns:
        raise KeyError("KIQ022 not found in KIQ_U_L.XPT")
    kiq_l = kiq_l[["SEQN", "KIQ022"]].copy()
    _merged = ext[["SEQN"]].merge(kiq_l, on="SEQN", how="left",
                                  validate="one_to_one")
    kiq022 = _merged["KIQ022"].to_numpy(dtype=float)
    told_kidney = kiq022 == 1
    not_asked = ~np.isfinite(kiq022) | np.isin(kiq022, [7, 9])
    R2_KIQ_AVAILABLE = True

    no_known_mask = ~told_kidney
    no_known_nodm_mask = no_known_mask & nodm_mask

    population_rows.append(subgroup_description(
        no_known_mask, "Adults without self-reported kidney disease"))
    population_rows.append(subgroup_description(
        no_known_nodm_mask,
        "Adults without self-reported kidney disease or diagnosed diabetes"))

    known_rows = [{
        "n_temporal_cohort": int(n_ext_r2),
        "n_told_weak_or_failing_kidneys": int(told_kidney.sum()),
        "n_not_asked_or_no_answer": int(not_asked.sum()),
        "n_retained": int(no_known_mask.sum()),
        "cases_among_told": int(y_ext_arr[told_kidney].sum()),
        "share_told_unweighted": float(told_kidney.mean()),
        "share_told_weighted": float(
            w_ext_arr[told_kidney].sum() / w_ext_arr.sum()),
    }]
    r2_known_ckd = pd.DataFrame(known_rows)
    display(r2_known_ckd)
    r2_known_ckd.to_csv(
        REVISION2_DIR / "R2_self_reported_kidney_disease_counts.csv", index=False)

    # Frozen-threshold operating characteristics in the restricted cohorts.
    restricted_rows = []
    for label, mask in [
        ("All adults (temporal cohort)", whole_mask),
        ("Adults without self-reported kidney disease", no_known_mask),
        ("Adults without self-reported kidney disease or diagnosed diabetes",
         no_known_nodm_mask),
    ]:
        y_m, p_m = y_ext_arr[mask], p_ext_r2[mask]
        for thr_name, thr in [("original", SCREENING_THRESHOLD),
                              ("survey-weighted", WEIGHTED_SCREENING_THRESHOLD)]:
            pred = (p_m >= thr).astype(float)
            uw = binary_summary(y_m, pred, np.ones(mask.sum()))
            wt = binary_summary(y_m, pred, w_ext_arr[mask])
            boot = defaultdict(list)
            for rw_full in design_bootstrap_weights(
                    w_ext_arr, ext_strata, ext_psu, N_BOOT_DESIGN, R2_SEED_DESIGN):
                rep = binary_summary(y_m, pred, rw_full[mask])
                boot["sens"].append(rep["sensitivity"])
                boot["spec"].append(rep["specificity"])
            s_lo, s_hi = percentile_ci(boot["sens"])
            c_lo, c_hi = percentile_ci(boot["spec"])
            restricted_rows.append({
                "population": label, "threshold_rule": thr_name, "threshold": thr,
                "n": int(mask.sum()), "cases": int(y_m.sum()),
                "roc_auc_unweighted": float(roc_auc_score(y_m, p_m)),
                "roc_auc_weighted": float(
                    roc_auc_score(y_m, p_m, sample_weight=w_ext_arr[mask])),
                "sensitivity_unweighted": uw["sensitivity"],
                "specificity_unweighted": uw["specificity"],
                "sensitivity_weighted": wt["sensitivity"],
                "sensitivity_weighted_ci_low": s_lo,
                "sensitivity_weighted_ci_high": s_hi,
                "specificity_weighted": wt["specificity"],
                "specificity_weighted_ci_low": c_lo,
                "specificity_weighted_ci_high": c_hi,
                "tests_per_1000_weighted": wt["tests_per_1000"],
                "cases_found_per_1000_weighted": wt["cases_found_per_1000"],
            })
    r2_restricted = pd.DataFrame(restricted_rows)
    display(r2_restricted.round(4))
    r2_restricted.to_csv(
        REVISION2_DIR / "R2_performance_excluding_self_reported_kidney_disease.csv",
        index=False)

    r2_noknown_nodm_strategies, r2_noknown_nodm_diffs = compare_model_with_rules(
        no_known_nodm_mask, nodm_rules,
        "Adults without self-reported kidney disease or diagnosed diabetes"
    )
    display(r2_noknown_nodm_diffs.round(4))
    r2_noknown_nodm_strategies.to_csv(
        REVISION2_DIR / "R2_capacity_strategies_no_known_kidney_no_diabetes.csv",
        index=False)
    r2_noknown_nodm_diffs.to_csv(
        REVISION2_DIR / "R2_capacity_differences_no_known_kidney_no_diabetes.csv",
        index=False)
except Exception as exc:   # the rest of the module does not depend on this file
    print("NOTE: self-reported kidney disease analysis was skipped:", repr(exc))

r2_populations = pd.DataFrame(population_rows)
display(r2_populations.round(4))
r2_populations.to_csv(REVISION2_DIR / "R2_population_descriptions.csv", index=False)


# =========================================================
# 5. Weighted sensitivity at the two frozen thresholds: point estimate,
#    replicate distribution and interval (Reviewer 1; Reviewer 4, comment 3)
# =========================================================
sens_rows = []
_rep_store = {"original": [], "survey-weighted": []}
_thr_map = {"original": SCREENING_THRESHOLD,
            "survey-weighted": WEIGHTED_SCREENING_THRESHOLD}
for rw in design_bootstrap_weights(w_ext_arr, ext_strata, ext_psu,
                                   N_BOOT_DESIGN, R2_SEED_DESIGN):
    for name, thr in _thr_map.items():
        _rep_store[name].append(
            operating_point_row(y_ext_arr, (p_ext_r2 >= thr).astype(int),
                                sample_weight=rw)["sensitivity"]
        )
for name, thr in _thr_map.items():
    reps = np.asarray(_rep_store[name], dtype=float)
    point = operating_point_row(
        y_ext_arr, (p_ext_r2 >= thr).astype(int), sample_weight=w_ext_arr
    )["sensitivity"]
    lo, hi = percentile_ci(reps)
    se = float(np.std(reps, ddof=1))
    sens_rows.append({
        "threshold_rule": name, "threshold": thr,
        "weighted_sensitivity_point_estimate": point,
        "percentile_ci_low": lo, "percentile_ci_high": hi,
        "ci_midpoint": (lo + hi) / 2,
        "point_minus_ci_midpoint": point - (lo + hi) / 2,
        "distance_point_to_lower": point - lo,
        "distance_upper_to_point": hi - point,
        "replicate_mean": float(reps.mean()),
        "replicate_median": float(np.median(reps)),
        "replicate_se": se,
        "normal_ci_low": point - 1.959964 * se,
        "normal_ci_high": point + 1.959964 * se,
        "share_of_replicates_at_or_above_0.80": float((reps >= 0.80).mean()),
        "n_replicates": int(len(reps)),
    })
r2_weighted_sens = pd.DataFrame(sens_rows)
display(r2_weighted_sens.round(4))
r2_weighted_sens.to_csv(
    REVISION2_DIR / "R2_weighted_sensitivity_interval_details.csv", index=False)

# Reproduction check: same seed and replicates as module 30.
_prev = weighted_threshold_comparison[
    (weighted_threshold_comparison["cohort"] == "2021-2023 temporal")
    & (weighted_threshold_comparison["threshold_rule"]
       == "Revised (survey-weighted 80% target)")
].iloc[0]
_now = r2_weighted_sens[r2_weighted_sens["threshold_rule"] == "survey-weighted"].iloc[0]
R2_CHECK_INTERVAL = bool(
    abs(_prev["weighted_sensitivity_design_ci_low"] - _now["percentile_ci_low"]) < 1e-12
    and abs(_prev["weighted_sensitivity_design_ci_high"] - _now["percentile_ci_high"]) < 1e-12
)
print("Check vs module 30 (weighted sensitivity interval):",
      "PASSED" if R2_CHECK_INTERVAL else "FAILED")


# =========================================================
# 6. Survey-weighted decision curves (Reviewer 4, minor)
# =========================================================
# Figure 4 and the net-benefit values in Sections 3.8 and 3.11 are
# unweighted. The same curves are recomputed here with WTPH2YR.
def weighted_model_curve(y, p, w, thresholds):
    return np.array([
        net_benefit_binary(y, (p >= pt).astype(int), pt, w) for pt in thresholds
    ])

primary_label_r2 = f"{SELECTED_MODEL_NAME} (primary, 12 predictors)"
dca_w = {"threshold": DCA_THRESHOLDS}
for name in [primary_label_r2,
             "Calibrated logistic regression (12 predictors)",
             "Calibrated logistic regression (age, diabetes, hypertension)"]:
    dca_w[name] = weighted_model_curve(
        y_ext_arr, np.asarray(comparator_results[name]["p_ext"], dtype=float),
        w_ext_arr, DCA_THRESHOLDS)
for name in [RULE_A, RULE_B, "Test all"]:
    dca_w[name] = policy_decision_curve(
        y_ext_arr, rule_flags_ext[name], sample_weight=w_ext_arr
    )["net_benefit"].to_numpy()
dca_w["Test none"] = np.zeros(len(DCA_THRESHOLDS))
r2_dca_weighted = pd.DataFrame(dca_w)
r2_dca_weighted.to_csv(
    REVISION2_DIR / "R2_dca_models_vs_rules_temporal_weighted.csv", index=False)

_model_w = r2_dca_weighted[primary_label_r2].to_numpy()
r2_dca_summary = pd.DataFrame([{
    "comparator": name,
    "share_of_thresholds_model_at_or_above_weighted": float(
        (_model_w >= r2_dca_weighted[name].to_numpy() - 1e-12).mean()),
    "min_difference_weighted": float(
        (_model_w - r2_dca_weighted[name].to_numpy()).min()),
    "threshold_range": f"{DCA_THRESHOLDS.min():.2f}-{DCA_THRESHOLDS.max():.2f}",
} for name in ["Calibrated logistic regression (12 predictors)",
               RULE_A, RULE_B, "Test all", "Test none"]])
display(r2_dca_summary.round(4))
r2_dca_summary.to_csv(
    REVISION2_DIR / "R2_dca_weighted_summary.csv", index=False)


# =========================================================
# 7. Key numbers for the manuscript
# =========================================================
def _pick(frame, **conds):
    sel = frame
    for k, v in conds.items():
        sel = sel[sel[k] == v]
    return sel.iloc[0].to_dict() if len(sel) else None

R2_KEY = {
    "screening_threshold": float(SCREENING_THRESHOLD),
    "weighted_screening_threshold": float(WEIGHTED_SCREENING_THRESHOLD),
    "development_matched_thresholds": {k: float(v) for k, v in burden_matched.items()},
    "checks": {"burden_vs_module29": R2_CHECK_BURDEN,
               "interval_vs_module30": R2_CHECK_INTERVAL},
    "kiq_available": R2_KIQ_AVAILABLE,
    "n_without_diagnosed_diabetes": int(nodm_mask.sum()),
    "cases_without_diagnosed_diabetes": int(y_ext_arr[nodm_mask].sum()),
}
with open(REVISION2_DIR / "R2_KEY_NUMBERS.json", "w") as fh:
    json.dump(R2_KEY, fh, indent=2)

print("\n" + "=" * 78)
print("REVISION ROUND 2 — summary")
print("=" * 78)
for pop, diffs in [("All adults", r2_whole_diffs),
                   ("Adults without diagnosed diabetes", r2_nodm_diffs)]:
    print(f"\n{pop}")
    for _, r in diffs[diffs["comparison"] != "original frozen threshold"].iterrows():
        print(
            f"  [{r['scale'][:12]:<12}] {r['comparison']:<30} vs "
            f"{RULE_SHORT.get(r['rule'], r['rule'])}: "
            f"tests {r['model_tests_per_1000']:.0f} vs {r['rule_tests_per_1000']:.0f}; "
            f"sens {r['model_sensitivity']:.4f} vs {r['rule_sensitivity']:.4f}; "
            f"diff {r['diff_sensitivity']:+.4f} "
            f"({r['diff_sensitivity_ci_low']:+.4f} to {r['diff_sensitivity_ci_high']:+.4f}); "
            f"cases/1000 {r['diff_cases_found_per_1000']:+.1f} "
            f"({r['diff_cases_found_per_1000_ci_low']:+.1f} to "
            f"{r['diff_cases_found_per_1000_ci_high']:+.1f})"
        )
print("\nWeighted sensitivity interval details:")
print(r2_weighted_sens[[
    "threshold_rule", "weighted_sensitivity_point_estimate", "percentile_ci_low",
    "percentile_ci_high", "ci_midpoint", "replicate_mean",
    "share_of_replicates_at_or_above_0.80"]].round(4).to_string(index=False))
print("\nChecks:", "burden", "PASSED" if R2_CHECK_BURDEN else "FAILED",
      "| interval", "PASSED" if R2_CHECK_INTERVAL else "FAILED")
print("Self-reported kidney disease analysis:",
      "completed" if R2_KIQ_AVAILABLE else "skipped")
