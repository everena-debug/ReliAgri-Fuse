"""
reliagri_benchmark.py
=====================
Paired-scenario evaluation of decision fusion and the Crop Health Index.

Runs entirely from the exported branch-output pools (CSV), so every fusion /
CHI table and figure in the paper can be regenerated without a GPU:

    python reliagri_benchmark.py --pools reliagri_outputs/pools --out fusion_rerun

Pool files: pool_{image,soil,climate}_{val,test}.csv and optional corrupted
pools  pool_{modality}_{val,test}__{corruption}.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, cohen_kappa_score, roc_auc_score

import reliagri_core as rc

DEFAULTS = dict(n_scenarios=20000, prevalence={"image": 0.5, "soil": 0.5, "climate": None},
                seed=42, n_boot=1000, proposed="rd_nor_platt",
                alpha_grid=(0.005, 0.01, 0.02, 0.05, 0.10, 0.20), cost_fn=5.0, cost_fp=1.0)


def recommendation_flags(row: pd.Series, category: str, alpha: float) -> str:
    """Decision-support flags (not prescriptions). Each flag names the branch
    that raised it so an agronomist can verify it (Reviewer 2, comment 6)."""
    flags = []
    if row["image_p"] >= 0.5:
        flags.append(f"leaf symptoms consistent with '{row.get('image_pred_class', 'disease')}' "
                     f"(P={row['image_p']:.2f}) - confirm by field scouting before treatment")
    if row["soil_p"] >= 0.5:
        flags.append(f"soil/agro-climatic profile not matched to cotton (P={row['soil_p']:.2f}) - "
                     "verify with a soil test")
    if row["climate_p"] >= 0.5:
        flags.append(f"agro-climatic stress expected in the next days (P={row['climate_p']:.2f}) - "
                     "monitor weather advisories")
    low = [m for m in rc.MODALITIES if row[f"{m}_pval"] < alpha]   # same level as the reliability gate
    if low:
        flags.append("low-typicality input from " + ", ".join(low) + " - re-acquire before acting")
    if not flags:
        flags.append("no adverse indicator - routine monitoring")
    return f"[{category}] " + "; ".join(flags)


def _table(df, cfg, st, pl, methods, n_boot, seed, cost_fn, cost_fp):
    rows = []
    y = df["Y_any"].to_numpy()
    for m in methods:
        p = rc.fusion_scores(df, m, cfg, st, pl)
        rep = rc.binary_report(y, p, cost_fn=cost_fn, cost_fp=cost_fp)
        if n_boot:
            _, rep["auroc_lo"], rep["auroc_hi"] = rc.bootstrap_ci(
                roc_auc_score, y, p, n_boot=n_boot, seed=seed)
        rep["spearman_chi_vs_count"] = float(
            pd.Series(rc.chi_from_p(p)).corr(-df["Y_count"], method="spearman"))
        _, _, rep["aurc"] = rc.risk_coverage(y, p, np.abs(2 * p - 1))
        rep["method"] = m
        rep["label"] = rc.FUSION_METHODS[m]
        rows.append(rep)
    return pd.DataFrame(rows).set_index("method")


def run_benchmark(pools_val: Dict[str, pd.DataFrame], pools_test: Dict[str, pd.DataFrame],
                  corrupt_val: Dict[str, Tuple[str, pd.DataFrame]],
                  corrupt_test: Dict[str, Tuple[str, pd.DataFrame]],
                  out: str, settings: dict = None, make_figures: bool = True) -> dict:
    S = {**DEFAULTS, **(settings or {})}
    os.makedirs(out, exist_ok=True)
    methods = list(rc.FUSION_METHODS)
    R = {"settings": {k: (list(v) if isinstance(v, tuple) else v) for k, v in S.items()}}

    # ---------------- 1. scenarios ----------------
    iv = rc.sample_scenarios(pools_val, S["n_scenarios"], S["prevalence"], seed=S["seed"])
    it = rc.sample_scenarios(pools_test, S["n_scenarios"], S["prevalence"], seed=S["seed"] + 1)
    dv = rc.scenario_table(pools_val, iv)
    dt = rc.scenario_table(pools_test, it)
    pd.DataFrame({f"{m}_idx": iv[m] for m in rc.MODALITIES}).to_csv(f"{out}/scenario_indices_val.csv", index_label="scenario")
    pd.DataFrame({f"{m}_idx": it[m] for m in rc.MODALITIES}).to_csv(f"{out}/scenario_indices_test.csv", index_label="scenario")
    R["scenario_counts"] = {"val": int(len(dv)), "test": int(len(dt)),
                            "test_prevalence_any": float(dt["Y_any"].mean()),
                            "test_count_distribution": dt["Y_count"].value_counts().sort_index().to_dict()}

    # ---------------- 2. priors, alpha, learners (validation only) ----------------
    priors = {m: float(dv[f"{m}_p"].mean()) for m in rc.MODALITIES}
    cfg0 = rc.FusionConfig(alpha=0.05, priors=priors)
    val_frames = [dv] + [rc.with_pool_swap(dv, m, pool) for _, (m, pool) in corrupt_val.items()]
    alpha, alpha_tab = rc.select_alpha(val_frames, cfg0, S["alpha_grid"])
    alpha_tab.to_csv(f"{out}/alpha_selection_val.csv", index=False)
    cfg = rc.FusionConfig(alpha=alpha, priors=priors)
    fit_frame = pd.concat(val_frames, ignore_index=True)
    st, pl = rc.fit_fusion_learners(fit_frame, cfg, seed=S["seed"])
    # primary operator chosen on VALIDATION scenarios (lowest Brier), not on test
    val_brier = {m: float(np.mean((rc.fusion_scores(fit_frame, m, cfg, st, pl) - fit_frame["Y_any"].to_numpy()) ** 2))
                 for m in ("rd_nor", "rd_nor_platt")}
    S["proposed"] = min(val_brier, key=val_brier.get)
    R["proposed_selected_on_val"] = {"choice": S["proposed"], "val_brier": val_brier}
    R["fusion_config"] = {"alpha": alpha, "priors": priors,
                          "stacker_coef": st.coef_.tolist(), "stacker_intercept": st.intercept_.tolist(),
                          "platt_coef": pl.coef_.tolist(), "platt_intercept": pl.intercept_.tolist()}

    # ---------------- 3. clean test comparison ----------------
    kw = dict(n_boot=S["n_boot"], seed=S["seed"], cost_fn=S["cost_fn"], cost_fp=S["cost_fp"])
    main = _table(dt, cfg, st, pl, methods, **kw)
    main.to_csv(f"{out}/fusion_main_test.csv")
    R["main"] = main.drop(columns=["label"]).to_dict(orient="index")

    y = dt["Y_any"].to_numpy()
    prop = rc.fusion_scores(dt, S["proposed"], cfg, st, pl)
    deltas = {}
    for b in ["equal", "conf_cal", "legacy", "noisy_or", "stack", "rule_any"]:
        pb = rc.fusion_scores(dt, b, cfg, st, pl)
        deltas[b] = {
            "delta_auroc": rc.paired_bootstrap_delta(y, prop, pb, roc_auc_score, n_boot=S["n_boot"], seed=S["seed"]),
            "delta_brier": rc.paired_bootstrap_delta(y, prop, pb, brier_score_loss, n_boot=S["n_boot"], seed=S["seed"])}
    R["paired_deltas_vs_proposed"] = deltas

    # ---------------- 4. stress tests ----------------
    conds = {"clean": dt}
    for m in rc.MODALITIES:
        conds[f"missing_{m}"] = rc.with_missing(dt, m)
    for name, (m, pool) in corrupt_test.items():
        conds[f"corrupt_{name}"] = rc.with_pool_swap(dt, m, pool)
    co_mask = (dt["image_y"] == 0) & (dt["soil_y"] == 0) & (dt["climate_y"] == 1)
    conds["climate_only_adverse"] = dt[co_mask].reset_index(drop=True)
    stress_rows = []
    for cname, d in conds.items():
        t = _table(d, cfg, st, pl, methods, n_boot=0, seed=S["seed"],
                   cost_fn=S["cost_fn"], cost_fp=S["cost_fp"])
        t["condition"] = cname
        stress_rows.append(t.reset_index())
    stress = pd.concat(stress_rows, ignore_index=True)
    stress.to_csv(f"{out}/fusion_stress_tests.csv", index=False)
    R["stress"] = {c: g.set_index("method")[["auroc", "brier", "accuracy", "sensitivity",
                                              "expected_cost", "missed_adverse_rate"]].to_dict(orient="index")
                   for c, g in stress.groupby("condition")}

    # ---------------- 4b. selective decisions: abstain ("re-acquire") on low-typicality inputs ----------------
    sel_rows = []
    for cname, d in conds.items():
        if cname == "climate_only_adverse":
            continue
        pv_ = np.stack([np.where(d[f"{m}_present"], d[f"{m}_pval"], 1.0) for m in rc.MODALITIES], 1)
        keep = (pv_ >= alpha).all(1)
        yk = d["Y_any"].to_numpy()[keep]
        for m in ["equal", "legacy", "noisy_or", S["proposed"]]:
            p = rc.fusion_scores(d, m, cfg, st, pl)[keep]
            rep = rc.binary_report(yk, p, cost_fn=S["cost_fn"], cost_fp=S["cost_fp"]) if keep.sum() > 10 else {}
            sel_rows.append({"condition": cname, "method": m, "coverage": float(keep.mean()),
                             "abstained_reacquire": float(1 - keep.mean()),
                             **{k: rep.get(k, np.nan) for k in ["accuracy", "auroc", "brier", "expected_cost", "missed_adverse_rate"]}})
    sel = pd.DataFrame(sel_rows)
    sel.to_csv(f"{out}/fusion_selective_reacquire.csv", index=False)
    R["selective"] = sel.to_dict(orient="records")

    # ---------------- 5. CHI ----------------
    chi_v = rc.chi_expected(dv, cfg)
    chi_t = rc.chi_expected(dt, cfg)
    chi_any_v = rc.chi_from_p(rc.fusion_scores(dv, S["proposed"], cfg, st, pl))
    chi_any_t = rc.chi_from_p(prop)
    t_hi, t_lo, k_val = rc.fit_chi_thresholds(chi_v, dv["Y_count"])
    cat_t = rc.chi_category(chi_t, t_hi, t_lo)
    tgt = np.minimum(dt["Y_count"].to_numpy(), 2)
    pd.DataFrame({"chi": chi_t, "category": cat_t, "Y_count": dt["Y_count"], "Y_any": dt["Y_any"],
                  "p_any": prop}).to_csv(f"{out}/chi_test_scenarios.csv", index_label="scenario")
    leg_v = 100 * rc.legacy_components(dv, cfg) @ np.array([0.35, 0.25, 0.20, 0.20])
    leg_t = 100 * rc.legacy_components(dt, cfg) @ np.array([0.35, 0.25, 0.20, 0.20])
    lt_hi, lt_lo, lk_val = rc.fit_chi_thresholds(leg_v, dv["Y_count"])
    leg_cat = rc.chi_category(leg_t, lt_hi, lt_lo)
    a_hi, a_lo, a_kv = rc.fit_chi_thresholds(chi_any_v, dv["Y_count"])
    R["chi"] = {
        "chi_from_p_any_ablation": {
            "thresholds": [a_hi, a_lo], "val_qwk": a_kv,
            "test_qwk": float(cohen_kappa_score(tgt, rc.chi_category(chi_any_t, a_hi, a_lo), weights="quadratic")),
            "test_spearman_vs_count": float(pd.Series(chi_any_t).corr(-dt["Y_count"], method="spearman"))},
        "proposed": {"thresholds": [t_hi, t_lo], "val_qwk": k_val,
                     "test_qwk": float(cohen_kappa_score(tgt, cat_t, weights="quadratic")),
                     "test_spearman_vs_count": float(pd.Series(chi_t).corr(-dt["Y_count"], method="spearman")),
                     "category_confusion": pd.crosstab(tgt, cat_t).to_dict()},
        "legacy": {"thresholds_refit_on_val": [lt_hi, lt_lo], "val_qwk": lk_val,
                   "test_qwk": float(cohen_kappa_score(tgt, leg_cat, weights="quadratic")),
                   "test_spearman_vs_count": float(pd.Series(leg_t).corr(-dt["Y_count"], method="spearman")),
                   "paper_thresholds_category_distribution":
                       pd.Series(np.digitize(leg_t, [60, 70, 80, 90])).value_counts().sort_index().to_dict()},
    }
    R["sensitivity"] = {
        "alpha": rc.sensitivity_alpha(dv, dt, cfg).to_dict(orient="records"),
        "priors": rc.sensitivity_priors(dt, cfg).to_dict(orient="records"),
        "legacy_weights_dirichlet": rc.legacy_weight_sensitivity(dt, cfg, seed=S["seed"]),
        "confidence_inflation_k3": rc.confidence_inflation_test(dv, dt, cfg, k=3.0),
        "chi_threshold_shift_pm5": {
            str(s): float(np.mean(rc.chi_category(chi_t, t_hi + s, t_lo + s) != cat_t)) for s in (-5, 5)},
    }

    # ---------------- 6. modality attribution ----------------
    sub = dt.iloc[:min(5000, len(dt))].reset_index(drop=True)
    sh = rc.modality_shapley(sub, cfg, "rd_nor")
    sh.to_csv(f"{out}/modality_shapley_test_subset.csv", index=False)
    single = sub["Y_count"] == 1
    adverse_mod = np.select([sub["image_y"] == 1, sub["soil_y"] == 1, sub["climate_y"] == 1],
                            [0, 1, 2], default=-1)
    top = sh[[f"phi_{m}" for m in rc.MODALITIES]].to_numpy().argmax(1)
    R["attribution"] = {
        "mean_abs_phi": {m: float(sh[f"phi_{m}"].abs().mean()) for m in rc.MODALITIES},
        "single_adverse_n": int(single.sum()),
        "top_attribution_hits_adverse_modality": float((top[single] == adverse_mod[single]).mean()),
        "additivity_max_error": float(np.abs(sh[[f"phi_{m}" for m in rc.MODALITIES]].sum(axis=1)
                                             - (sh["fused_logit"] - sh["base_logit"])).max())}

    # ---------------- 7. representative cases ----------------
    types = {"no_adverse": dt["Y_count"] == 0,
             "disease_only": (dt["image_y"] == 1) & (dt["Y_count"] == 1),
             "soil_only": (dt["soil_y"] == 1) & (dt["Y_count"] == 1),
             "climate_only": co_mask,
             "multiple_adverse": dt["Y_count"] >= 2}
    cases = []
    for name, mask in types.items():
        if not mask.any():
            continue
        i = int(np.where(mask)[0][0])                  # first in seeded order: no cherry-picking
        row = dt.iloc[i]
        one = dt.iloc[[i]].reset_index(drop=True)
        phi = rc.modality_shapley(one, cfg, "rd_nor").iloc[0].to_dict()
        cat = rc.CHI_CATEGORIES[int(rc.chi_category(chi_t[i], t_hi, t_lo))]
        cases.append({"case": name, "scenario_index": i,
                      **{c: (row[c].item() if hasattr(row[c], "item") else row[c]) for c in dt.columns},
                      "fused_p_adverse": float(prop[i]), "CHI": float(chi_t[i]), "category": cat,
                      **{k: float(v) for k, v in phi.items()},
                      "decision_support": recommendation_flags(row, cat, alpha)})
    pd.DataFrame(cases).to_csv(f"{out}/representative_cases.csv", index=False)
    R["cases"] = cases

    if make_figures:
        _figures(dt, cfg, st, pl, stress, chi_t, tgt, out, S)
    rc.save_json(R, f"{out}/fusion_results.json")
    return R


def _figures(dt, cfg, st, pl, stress, chi_t, tgt, out, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 12})
    y = dt["Y_any"].to_numpy()
    show = ["equal", "legacy", "conf_cal", "noisy_or", "stack", S["proposed"]]

    fig, ax = plt.subplots(figsize=(7, 5))
    for m in show:
        p = rc.fusion_scores(dt, m, cfg, st, pl)
        cov, risk, aurc = rc.risk_coverage(y, p, np.abs(2 * p - 1))
        ax.plot(cov, risk, label=f"{rc.FUSION_METHODS[m]} (AURC={aurc:.3f})")
    ax.set_xlabel("Coverage (fraction of scenarios decided)")
    ax.set_ylabel("Error rate on decided scenarios")
    ax.legend(fontsize=9)
    ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{out}/fig_risk_coverage.png", dpi=300); plt.close(fig)

    piv = stress.pivot(index="condition", columns="method", values="auroc")[show]
    fig, ax = plt.subplots(figsize=(11, 5))
    piv.plot.bar(ax=ax)
    ax.set_ylabel("AUROC for 'any adverse condition'")
    ax.set_ylim(0.4, 1.0); ax.grid(axis="y", alpha=.3)
    ax.legend([rc.FUSION_METHODS[m] for m in show], fontsize=8, ncol=2)
    plt.xticks(rotation=25, ha="right")
    fig.tight_layout(); fig.savefig(f"{out}/fig_stress_tests_auroc.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    data = [chi_t[tgt == k] for k in range(3)]
    ax.boxplot(data)
    ax.set_xticks([1, 2, 3], ["0 adverse", "1 adverse", ">=2 adverse"])
    ax.set_ylabel("Crop Health Index (proposed)")
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(f"{out}/fig_chi_by_adverse_count.png", dpi=300); plt.close(fig)


def load_pools(folder: str):
    pv = {m: pd.read_csv(f"{folder}/pool_{m}_val.csv") for m in rc.MODALITIES}
    pt = {m: pd.read_csv(f"{folder}/pool_{m}_test.csv") for m in rc.MODALITIES}
    cv, ct = {}, {}
    for f in sorted(glob.glob(f"{folder}/pool_*__*.csv")):
        base = os.path.basename(f)[5:-4]
        mod_split, name = base.split("__")
        m, split = mod_split.rsplit("_", 1)
        (cv if split == "val" else ct)[name] = (m, pd.read_csv(f))
    return pv, pt, cv, ct


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--settings", default=None, help="JSON file with benchmark settings")
    a = ap.parse_args()
    settings = json.load(open(a.settings)) if a.settings else None
    pv, pt, cv, ct = load_pools(a.pools)
    res = run_benchmark(pv, pt, cv, ct, a.out, settings)
    print(json.dumps({k: res[k] for k in ("fusion_config", "chi", "attribution")}, indent=2, default=str))
