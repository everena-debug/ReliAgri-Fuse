"""
revision2_tables.py - regenerates every fusion / CHI result of the second-round revision
(Tables 16-24 and the new robustness tables) from the exported branch-output pools, on a CPU.

    python scripts/revision2_tables.py --pools outputs/pools --splits outputs/splits \
        --kaggle outputs/revision2_kaggle --out outputs/revision2

Inputs
  pools/   pool_{image,soil,climate}_{val,test}[__corruption].csv : unrounded calibrated branch outputs
  splits/  image_primary_split.csv (duplicate group of every image)
  kaggle/  outputs of notebooks/ReliAgri_revision2_experiments.ipynb (weather types, shifts, R2-4)
Every number quoted in the revised manuscript for Sections 4.7-4.10 is written by this script.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import reliagri_core as rc            # noqa: E402
import reliagri_benchmark as rb       # noqa: E402

MODS = rc.MODALITIES
GRID = np.linspace(0.01, 0.99, 99)


def at(y, p, t, c_fn=5.0):
    """Confusion counts and decision cost (per scenario) at threshold t."""
    y = np.asarray(y).astype(int)
    a = (np.asarray(p) >= t).astype(int)
    tp, fp = int(((a == 1) & (y == 1)).sum()), int(((a == 1) & (y == 0)).sum())
    fn, tn = int(((a == 0) & (y == 1)).sum()), int(((a == 0) & (y == 0)).sum())
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, sensitivity=tp / max(tp + fn, 1),
                specificity=tn / (tn + fp) if tn + fp else np.nan,
                false_alert_rate=fp / (fp + tn) if fp + tn else np.nan,
                alert_rate=float(a.mean()), cost=(c_fn * fn + fp) / len(y))


def main(a):
    os.makedirs(a.out, exist_ok=True)
    pv, pt, cv, ct = rb.load_pools(a.pools)
    S = dict(rb.DEFAULTS)
    iv = rc.sample_scenarios(pv, S["n_scenarios"], S["prevalence"], seed=S["seed"])
    it = rc.sample_scenarios(pt, S["n_scenarios"], S["prevalence"], seed=S["seed"] + 1)
    dv, dt = rc.scenario_table(pv, iv), rc.scenario_table(pt, it)
    priors = {m: float(dv[f"{m}_p"].mean()) for m in MODS}
    val_frames = [dv] + [rc.with_pool_swap(dv, m, pool) for _, (m, pool) in cv.items()]
    alpha, _ = rc.select_alpha(val_frames, rc.FusionConfig(alpha=0.05, priors=priors), S["alpha_grid"])
    cfg = rc.FusionConfig(alpha=alpha, priors=priors)
    st, pl = rc.fit_fusion_learners(pd.concat(val_frames, ignore_index=True), cfg, seed=S["seed"])
    PRI = np.array([priors[m] for m in MODS])
    y = dt["Y_any"].to_numpy()
    R = {"alpha": alpha, "priors": priors,
         "test_count_distribution": dt["Y_count"].value_counts().sort_index().to_dict()}
    METHODS = ["equal", "conf_cal", "legacy", "rule_any", "noisy_or", "stack", "rd_nor"]

    # ---------------- R1-1 / R1-2: thresholds made explicit ----------------
    conds = {"clean": dt, **{f"missing_{m}": rc.with_missing(dt, m) for m in MODS}}
    rows = []
    for c, d in conds.items():
        yy = d["Y_any"].to_numpy()
        for m in METHODS:
            p = rc.fusion_scores(d, m, cfg, st, pl)
            for t, tn in [(0.5, "0.5"), (1 / 6, "1/6")]:
                rows.append(dict(condition=c, method=m, threshold=tn, **at(yy, p, t),
                                 auroc=roc_auc_score(yy, p), brier=float(np.mean((p - yy) ** 2))))
    pd.DataFrame(rows).to_csv(f"{a.out}/r1_1_missing_thresholds.csv", index=False)
    co = dt[(dt.image_y == 0) & (dt.soil_y == 0) & (dt.climate_y == 1)].reset_index(drop=True)
    neg = dt[dt.Y_count == 0].reset_index(drop=True)
    both = pd.concat([co, neg], ignore_index=True)
    rows = []
    for m in METHODS:
        p = rc.fusion_scores(co, m, cfg, st, pl)
        pb = rc.fusion_scores(both, m, cfg, st, pl)
        for t, tn in [(0.5, "0.5"), (1 / 6, "1/6")]:
            r = at(co["Y_any"], p, t)
            rows.append(dict(method=m, threshold=tn, n=len(co), TP=r["TP"], FN=r["FN"], sensitivity=r["sensitivity"],
                             cost_per_case=r["cost"], auroc_vs_no_adverse=roc_auc_score(both["Y_any"], pb)))
    pd.DataFrame(rows).to_csv(f"{a.out}/r1_2_climate_only.csv", index=False)

    # ---------------- R1-3: representative case and attribution over all scenarios ----------------
    sh = rc.modality_shapley(dt, cfg, "rd_nor")
    single = (dt["Y_count"] == 1).to_numpy()
    adv = np.select([dt.image_y == 1, dt.soil_y == 1, dt.climate_y == 1], [0, 1, 2], -1)
    top = sh[[f"phi_{m}" for m in MODS]].to_numpy().argmax(1)
    R["attribution_all_test"] = {"single_adverse": int(single.sum()), "hits": int((top[single] == adv[single]).sum())}
    R["image_validation_calibration_n"] = int(len(pv["image"]))

    # ---------------- R1-4: risk at fixed coverage ----------------
    rows = []
    for m in METHODS:
        p = rc.fusion_scores(dt, m, cfg, st, pl)
        cov, risk, aurc = rc.risk_coverage(y, p, np.abs(2 * p - 1))
        rows.append({"method": m, "AURC": aurc,
                     **{f"risk@{int(c * 100)}%": risk[int(np.ceil(c * len(y))) - 1] for c in (0.1, 0.25, 0.5, 0.75, 0.9, 1.0)}})
    pd.DataFrame(rows).to_csv(f"{a.out}/r1_4_risk_coverage_levels.csv", index=False)

    # ---------------- R1-5: max pooling vs truly binary any-branch rule ----------------
    pmax = rc.fusion_scores(dt, "rule_any", cfg, st, pl)
    pbin = (pmax >= 0.5).astype(float)
    R["r1_5"] = {"binary_rule": {**at(y, pbin, 0.5), "auroc": roc_auc_score(y, pbin), "brier": float(np.mean((pbin - y) ** 2)),
                                 "ece": rc.ece_binary(pbin, y)},
                 "max_pooling_at_1/6": at(y, pmax, 1 / 6)}

    # ---------------- R2-2: fair baselines ----------------
    def arrs(d):
        p = np.stack([d[f"{m}_p"].to_numpy(float) for m in MODS], 1)
        pv_ = np.stack([d[f"{m}_pval"].to_numpy(float) for m in MODS], 1)
        pres = np.stack([d[f"{m}_present"].to_numpy(bool) for m in MODS], 1)
        return p, pv_, pres

    def filled(d, gate):
        p, pv_, pres = arrs(d)
        r = np.where(pres, np.clip(pv_ / alpha, 0, 1) if gate else 1.0, 0.0)
        return r * np.where(pres, p, 0) + (1 - r) * PRI, r, pres

    def lgt(x):
        x = np.clip(x, 1e-6, 1 - 1e-6)
        return np.log(x / (1 - x))

    def feats(d, gate):
        q, r, pres = filled(d, gate)
        return np.concatenate([lgt(q), pres.astype(float)] + ([r] if gate else []), 1)

    VF = pd.concat(val_frames + [rc.with_missing(dv, m) for m in MODS], ignore_index=True)
    STK = {"mask": LogisticRegression(max_iter=3000).fit(feats(VF, False), VF["Y_any"]),
           "mask_gate": LogisticRegression(max_iter=3000).fit(feats(VF, True), VF["Y_any"])}

    def score(d, m):
        if m == "prior_only": return np.full(len(d), 1 - np.prod(1 - PRI))
        if m == "equal_prior": return filled(d, False)[0].mean(1)
        if m == "max_prior": return filled(d, False)[0].max(1)
        if m == "noisy_or_prior": return 1 - np.prod(1 - filled(d, False)[0], 1)
        if m == "rd_nor": return 1 - np.prod(1 - filled(d, True)[0], 1)
        if m == "max_gate": return filled(d, True)[0].max(1)
        if m == "stack_mask": return STK["mask"].predict_proba(feats(d, False))[:, 1]
        if m == "stack_mask_gate": return STK["mask_gate"].predict_proba(feats(d, True))[:, 1]
        raise ValueError(m)

    M2 = ["prior_only", "equal_prior", "max_prior", "noisy_or_prior", "rd_nor", "max_gate", "stack_mask", "stack_mask_gate"]
    yv = VF["Y_any"].to_numpy()
    THR = {m: 0.5 if m == "prior_only" else float(GRID[int(np.argmin(
        [(5 * ((score(VF, m) < t) & (yv == 1)).sum() + ((score(VF, m) >= t) & (yv == 0)).sum()) / len(yv) for t in GRID]))])
        for m in M2}
    R["r2_2_validation_thresholds"] = THR
    tconds = {"clean": dt, **{f"missing_{m}": rc.with_missing(dt, m) for m in MODS},
              **{f"corrupt_{n}": rc.with_pool_swap(dt, m, pool) for n, (m, pool) in ct.items()}}
    rows = []
    for c, d in tconds.items():
        yy = d["Y_any"].to_numpy()
        _, pv_, pres = arrs(d)
        keep = np.where(pres, pv_ >= alpha, True).all(1)
        for m in M2:
            s = score(d, m)
            r = at(yy, s, THR[m])
            dec = 5 * ((s < THR[m]) & (yy == 1)) + ((s >= THR[m]) & (yy == 0))
            rows.append(dict(condition=c, method=m, threshold=THR[m], brier=float(np.mean((s - yy) ** 2)),
                             auroc=roc_auc_score(yy, s) if s.std() > 0 else 0.5, false_alarm_rate=r["false_alert_rate"],
                             missed_rate=r["FN"] / max(r["TP"] + r["FN"], 1), FP=r["FP"], FN=r["FN"], cost=r["cost"],
                             gate_coverage=float(keep.mean()), cost_on_accepted=float(dec[keep].mean()) if keep.any() else np.nan))
    pd.DataFrame(rows).to_csv(f"{a.out}/r2_2_fair_baselines.csv", index=False)

    # ---------------- R2-3: hierarchical source bootstrap ----------------
    spl = pd.read_csv(f"{a.splits}/image_primary_split.csv")
    te = spl[spl.split == "test"].sort_values("index")
    G = {"image": te["group"].to_numpy(), "soil": pt["soil"]["id"].to_numpy(),
         "climate": pt["climate"]["id"].str.split(" @ ").str[0].to_numpy()}
    month = pd.to_datetime(pt["climate"]["id"].str.split(" @ ").str[1]).dt.to_period("M").astype(str).to_numpy()
    CMP, NEW = ["equal", "legacy", "noisy_or", "rd_nor", "stack"], ["noisy_or_prior", "max_prior", "stack_mask"]

    def evals(d):
        yy = d["Y_any"].to_numpy()
        sc = {m: rc.fusion_scores(d, m, cfg, st, pl) for m in CMP}
        sc.update({m: score(d, m) for m in NEW})
        out = {}
        for m, s in sc.items():
            out[(m, "brier")] = float(np.mean((s - yy) ** 2))
            for r_ in (2, 5, 10):
                t = 1 / (1 + r_)
                out[(m, f"cost_{r_}:1")] = float((r_ * ((s < t) & (yy == 1)) + ((s >= t) & (yy == 0))).sum() / len(yy))
        return out

    def resample(pool, units, rng):
        u = pd.unique(units)
        pick = rng.choice(u, len(u), replace=True)
        return pool.iloc[np.concatenate([np.where(units == x)[0] for x in pick])].reset_index(drop=True)

    base = pd.Series(evals(dt))
    for label, cl_units, seed in [("location", G["climate"], 7), ("location_month", np.char.add(G["climate"].astype(str), month), 11)]:
        rng = np.random.default_rng(seed)
        res = []
        for _ in range(a.n_boot):
            P = {"image": resample(pt["image"], G["image"], rng), "soil": resample(pt["soil"], G["soil"], rng),
                 "climate": resample(pt["climate"], cl_units, rng)}
            res.append(evals(rc.scenario_table(P, rc.sample_scenarios(P, 20000, S["prevalence"], seed=int(rng.integers(1e9))))))
        BL = pd.DataFrame(res)
        rows = []
        for m in [x for x in CMP + NEW if x != "rd_nor"]:
            for k in ["brier", "cost_2:1", "cost_5:1", "cost_10:1"]:
                dlt = BL[("rd_nor", k)] - BL[(m, k)]
                rows.append(dict(comparison=f"rd_nor - {m}", metric=k, estimate=base[("rd_nor", k)] - base[(m, k)],
                                 lo=dlt.quantile(.025), hi=dlt.quantile(.975), share_proposed_better=float((dlt < 0).mean())))
        pd.DataFrame(rows).to_csv(f"{a.out}/r2_3_hboot_{label}_deltas.csv", index=False)

    # ---------------- R2-1: dependence and prevalence shift ----------------
    def sample_corr(pools, n, prev, rho, seed):
        rng = np.random.default_rng(seed)
        Sg = np.full((3, 3), rho); np.fill_diagonal(Sg, 1)
        z = rng.multivariate_normal(np.zeros(3), Sg, n)
        idx = {}
        for k, m in enumerate(MODS):
            yy = pools[m]["y"].to_numpy()
            pos, ng = np.where(yy == 1)[0], np.where(yy == 0)[0]
            pi = prev[m] if prev[m] is not None else yy.mean()
            isp = z[:, k] < norm.ppf(pi)
            o = np.empty(n, int); o[isp] = rng.choice(pos, isp.sum()); o[~isp] = rng.choice(ng, (~isp).sum())
            idx[m] = o
        return idx

    rows = []
    for pimg, psoil, pclim in [(0.5, 0.5, None), (0.2, 0.2, None), (0.05, 0.1, None), (0.05, 0.1, 0.05), (0.5, 0.5, 0.6)]:
        prev = {"image": pimg, "soil": psoil, "climate": pclim}
        for rho in (0.0, 0.3, 0.6):
            dvs = rc.scenario_table(pv, sample_corr(pv, 20000, prev, rho, 1202))
            dts = rc.scenario_table(pt, sample_corr(pt, 20000, prev, rho, 202))
            yv_, yy = dvs["Y_any"].to_numpy(), dts["Y_any"].to_numpy()
            for m in ["equal", "legacy", "noisy_or", "rd_nor", "stack", "max_prior"]:
                sv = score(dvs, m) if m == "max_prior" else rc.fusion_scores(dvs, m, cfg, st, pl)
                s = score(dts, m) if m == "max_prior" else rc.fusion_scores(dts, m, cfg, st, pl)
                t_val = GRID[int(np.argmin([(5 * ((sv < t) & (yv_ == 1)).sum() + ((sv >= t) & (yv_ == 0)).sum()) / len(yv_) for t in GRID]))]
                rows.append(dict(p_image=pimg, p_soil=psoil, p_climate=pclim if pclim is not None else "natural", rho=rho,
                                 method=m, prevalence_any=float(yy.mean()), brier=float(np.mean((s - yy) ** 2)),
                                 cost_bayes_1_6=at(yy, s, 1 / 6)["cost"], val_threshold=float(t_val),
                                 cost_val_threshold=at(yy, s, t_val)["cost"]))
    pd.DataFrame(rows).to_csv(f"{a.out}/r2_1_dependence_prevalence.csv", index=False)

    # ---------------- R2-5: joint cost of action and deferral (image / soil / climate corruptions) ----------------
    rows = []
    for c, d in {"clean": dt, **{f"corrupt_{n}": rc.with_pool_swap(dt, m, pool) for n, (m, pool) in ct.items()}}.items():
        yy = d["Y_any"].to_numpy()
        s = rc.fusion_scores(d, "rd_nor", cfg, st, pl)
        _, pv_, pres = arrs(d)
        keep = np.where(pres, pv_ >= alpha, True).all(1)
        dec = 5 * ((s < 1 / 6) & (yy == 1)) + ((s >= 1 / 6) & (yy == 0))
        order = np.argsort(-np.abs(2 * s - 1), kind="stable")
        kc = np.zeros(len(yy), bool); kc[order[:int(keep.sum())]] = True
        for dc in (0.25, 0.5, 1.0):
            rows.append(dict(condition=c, defer_cost=dc, coverage=float(keep.mean()), cost_no_deferral=float(dec.mean()),
                             cost_gate=float((dec * keep).sum() / len(yy) + dc * (~keep).mean()),
                             cost_confidence_same_coverage=float((dec * kc).sum() / len(yy) + dc * (~kc).mean())))
    pd.DataFrame(rows).to_csv(f"{a.out}/r2_5_joint_cost_fusion.csv", index=False)
    if a.kaggle and os.path.exists(f"{a.kaggle}/climate_shift_conditions.csv.gz"):
        sh_ = pd.read_csv(f"{a.kaggle}/climate_shift_conditions.csv.gz")
        rows = []
        for c, g in sh_.groupby("condition", sort=False):
            yy, p, keep = g.y_any.to_numpy(), g.p.to_numpy(), g.pval.to_numpy() >= alpha
            dec = 5 * ((p < 1 / 6) & (yy == 1)) + ((p >= 1 / 6) & (yy == 0))
            ex = g.genuine_extreme.to_numpy() == 1
            rows.append(dict(condition=c, auroc=roc_auc_score(yy, p), deferred=float((~keep).mean()),
                             alert_rate=float((p >= 1 / 6).mean()), cost_no_deferral=float(dec.mean()),
                             cost_gate_defer0_5=float((dec * keep).sum() / len(yy) + 0.5 * (~keep).mean()),
                             extreme_windows=int(ex.sum()), extreme_deferred=float((~keep)[ex].mean())))
        pd.DataFrame(rows).to_csv(f"{a.out}/r2_5_climate_shift_joint_cost.csv", index=False)

    # ---------------- R2-6: CHI ----------------
    sum_p = lambda d: 100 * (1 - filled(d, False)[0].sum(1) / 3)
    chi_v, chi_t, sum_t = rc.chi_expected(dv, cfg), rc.chi_expected(dt, cfg), sum_p(dt)
    tgt = np.minimum(dt["Y_count"].to_numpy(), 2)
    th = rc.fit_chi_thresholds(chi_v, dv["Y_count"])[:2]
    qwk = lambda x: float(cohen_kappa_score(tgt, rc.chi_category(x, *th), weights="quadratic"))
    r26 = {"cutoffs": th, "qwk_chi": qwk(chi_t), "qwk_ungated_sum_same_cutoffs": qwk(sum_t)}
    for n, (m, pool) in ct.items():
        d = rc.with_pool_swap(dt, m, pool)
        r26[f"qwk_chi_{n}"], r26[f"qwk_sum_{n}"] = qwk(rc.chi_expected(d, cfg)), qwk(sum_p(d))
    for pimg, psoil in [(0.5, 0.5), (0.2, 0.2), (0.05, 0.1)]:
        d = rc.scenario_table(pt, sample_corr(pt, 20000, {"image": pimg, "soil": psoil, "climate": None}, 0.0, 303))
        r26[f"expected_vs_observed_count_{pimg}_{psoil}"] = (float(rc.discounted_probs(d, cfg).sum(1).mean()),
                                                              float(d["Y_count"].mean()))
    d = dt.copy()
    for m in MODS:
        d[f"{m}_p"] = rc.sigmoid(3.0 * rc.logit(d[f"{m}_p"]))
    ci = rc.chi_expected(d, cfg)
    r26["inflation_k3_calibration_fixed"] = {"mean_shift": float((ci - chi_t).mean()), "max_abs_shift": float(np.abs(ci - chi_t).max()),
                                             "share_category_changed": float(np.mean(rc.chi_category(ci, *th) != rc.chi_category(chi_t, *th)))}
    R["r2_6"] = r26
    rc.save_json(R, f"{a.out}/revision2_summary.json")
    print(json.dumps(R, indent=1, default=str)[:4000])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--kaggle", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=300)
    main(ap.parse_args())
