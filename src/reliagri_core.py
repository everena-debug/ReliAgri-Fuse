"""
reliagri_core.py
================
Framework-independent core of ReliAgri-Fuse (revised).

Everything in this module is plain NumPy / pandas / scikit-learn so that the
fusion, Crop Health Index (CHI), calibration, splitting, duplicate auditing and
climate windowing logic can be re-executed and audited without a GPU or the
trained networks (Reviewer 1, comment 7).  The notebook imports this file and
also ships it inside the reproducibility archive.

Sections
--------
1. Numerics, calibration and metrics
2. Decision indicators and conformal typicality (reliability)
3. Image duplicate / near-duplicate audit
4. Leakage-free splitting (group-aware stratified, blocked climate splits)
5. Climate daily series, consecutive-day windows, stress labels, scaling
6. Paired-scenario benchmark, fusion operators, CHI and sensitivity analysis
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

EPS = 1e-12
MODALITIES = ("image", "soil", "climate")


# =============================================================================
# 1. Numerics, calibration and metrics
# =============================================================================
def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-z))


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p) - np.log1p(-p)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature scaling (Guo et al., 2017) fitted by NLL on a calibration set.

    Works for multiclass logits (N, K) and binary logits (N,).
    The temperature is the only fitted parameter, so the argmax is unchanged.
    """
    logits = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y).astype(int)

    if logits.ndim == 1:
        def nll(log_t):
            p = sigmoid(logits / np.exp(log_t))
            p = np.clip(p, EPS, 1 - EPS)
            return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    else:
        def nll(log_t):
            p = softmax(logits / np.exp(log_t), axis=1)
            return -np.mean(np.log(np.clip(p[np.arange(len(y)), y], EPS, 1)))

    # bounded to [0.25, 10]: a perfectly separable calibration set would otherwise drive T -> 0
    # and produce degenerate 0/1 probabilities (observed in run 1 for the image branch)
    res = minimize_scalar(nll, bounds=(np.log(0.25), np.log(10.0)), method="bounded")
    return float(np.exp(res.x))


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim == 1:
        return sigmoid(logits / temperature)
    return softmax(logits / temperature, axis=1)


def ece_multiclass(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Top-label expected calibration error with equal-width bins."""
    probs = np.asarray(probs)
    y = np.asarray(y).astype(int)
    conf = probs.max(1)
    correct = (probs.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def ece_binary(p: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Calibration error of the positive-class probability."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (p >= lo) & (p <= hi) if i == 0 else (p > lo) & (p <= hi)
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def brier_multiclass(probs, y):
    probs = np.asarray(probs, dtype=float)
    onehot = np.eye(probs.shape[1])[np.asarray(y).astype(int)]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def nll_multiclass(probs, y):
    probs = np.asarray(probs, dtype=float)
    y = np.asarray(y).astype(int)
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], EPS, 1))))


def wilson_ci(k: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def bootstrap_ci(fn: Callable, *arrays, n_boot: int = 1000, seed: int = 0,
                 alpha: float = 0.05, stratify: Optional[np.ndarray] = None):
    """Percentile bootstrap CI of fn(*arrays). Returns (point, lo, hi)."""
    arrays = [np.asarray(a) for a in arrays]
    n = len(arrays[0])
    rng = np.random.default_rng(seed)
    point = fn(*arrays)
    stats = []
    for _ in range(n_boot):
        if stratify is None:
            idx = rng.integers(0, n, n)
        else:
            idx = np.concatenate([
                rng.choice(np.where(stratify == c)[0], (stratify == c).sum(), replace=True)
                for c in np.unique(stratify)])
        try:
            stats.append(fn(*[a[idx] for a in arrays]))
        except ValueError:      # e.g. a resample with a single class for AUC
            continue
    stats = np.asarray(stats, dtype=float)
    lo, hi = np.nanpercentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi)


def multiclass_report(y, probs, class_names: Sequence[str]) -> dict:
    y = np.asarray(y).astype(int)
    probs = np.asarray(probs, dtype=float)
    pred = probs.argmax(1)
    labels = list(range(len(class_names)))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    out = {
        "n": int(len(y)),
        "n_correct": int((pred == y).sum()),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_precision": float(np.mean(p)), "macro_recall": float(np.mean(r)),
        "macro_f1": float(np.mean(f)),
        "weighted_precision": float(np.average(p, weights=s)) if s.sum() else float("nan"),
        "weighted_recall": float(np.average(r, weights=s)) if s.sum() else float("nan"),
        "weighted_f1": float(np.average(f, weights=s)) if s.sum() else float("nan"),
        "ece": ece_multiclass(probs, y), "brier": brier_multiclass(probs, y),
        "nll": nll_multiclass(probs, y),
    }
    lo, hi = wilson_ci(out["n_correct"], out["n"])
    out["accuracy_wilson_lo"], out["accuracy_wilson_hi"] = lo, hi
    try:
        present = np.unique(y)
        if len(present) == probs.shape[1]:
            out["macro_auc_ovr"] = roc_auc_score(y, probs, multi_class="ovr", average="macro")
        else:  # some classes absent (e.g. external dataset)
            out["macro_auc_ovr"] = float(np.mean([
                roc_auc_score((y == c).astype(int), probs[:, c]) for c in present]))
    except ValueError:
        out["macro_auc_ovr"] = float("nan")
    out["per_class"] = {
        class_names[i]: {"precision": float(p[i]), "recall": float(r[i]),
                         "f1": float(f[i]), "support": int(s[i]),
                         "recall_wilson": wilson_ci(int(round(r[i] * s[i])), int(s[i]))}
        for i in labels}
    out["confusion_matrix"] = confusion_matrix(y, pred, labels=labels).tolist()
    return out


def binary_report(y, p, threshold: float = 0.5, cost_fn: float = 5.0,
                  cost_fp: float = 1.0) -> dict:
    """Discrimination, calibration and decision-consequence metrics.

    `expected_cost` uses the Bayes threshold cost_fp/(cost_fp+cost_fn), which is
    the optimal rule only for calibrated probabilities; uncalibrated scores are
    penalised accordingly (Reviewer 2, comment 2: consequences of decisions).
    """
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, dtype=float), 0, 1)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    bayes_t = cost_fp / (cost_fp + cost_fn)
    pb = (p >= bayes_t).astype(int)
    tn_b, fp_b, fn_b, tp_b = confusion_matrix(y, pb, labels=[0, 1]).ravel()
    out = {
        "n": int(len(y)), "prevalence": float(y.mean()),
        "accuracy": float((tp + tn) / len(y)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "brier": float(np.mean((p - y) ** 2)),
        "ece": ece_binary(p, y),
        "expected_cost": float((cost_fn * fn_b + cost_fp * fp_b) / len(y)),
        "missed_adverse_rate": float(fn_b / max(tp_b + fn_b, 1)),
    }
    try:
        out["auroc"] = float(roc_auc_score(y, p))
        out["auprc"] = float(average_precision_score(y, p))
    except ValueError:
        out["auroc"] = out["auprc"] = float("nan")
    return out


def risk_coverage(y, p, selection_score) -> Tuple[np.ndarray, np.ndarray, float]:
    """Selective-prediction curve: error rate when only the most-certain
    fraction (coverage) of cases is decided. Returns coverage, risk, AURC."""
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= 0.5).astype(int)
    err = (pred != y).astype(float)
    order = np.argsort(-np.asarray(selection_score), kind="stable")
    cum = np.cumsum(err[order])
    n = np.arange(1, len(y) + 1)
    risk = cum / n
    coverage = n / len(y)
    return coverage, risk, float(np.mean(risk))


# =============================================================================
# 2. Decision indicators and conformal typicality (reliability)
# =============================================================================
def prob_indicators(probs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Confidence = top probability; certainty = 1 - normalised entropy.
    Accepts (N, K) multiclass or (N,) binary positive-class probabilities."""
    probs = np.asarray(probs, dtype=float)
    if probs.ndim == 1:
        probs = np.stack([1 - probs, probs], axis=1)
    k = probs.shape[1]
    conf = probs.max(1)
    ent = -np.sum(probs * np.log(np.clip(probs, EPS, 1)), axis=1)
    cert = 1.0 - ent / np.log(k)
    return conf, np.clip(cert, 0, 1)


class MahalanobisScorer:
    """Nonconformity score = minimum class-conditional squared Mahalanobis
    distance with a shared Ledoit-Wolf covariance (optionally after PCA).

    The score is invariant to invertible linear re-parameterisations of the
    feature space, so it does not depend on arbitrary coordinate choices
    (Reviewer 1, comment 1)."""

    def __init__(self, n_components: Optional[int] = 128, seed: int = 0):
        self.n_components = n_components
        self.seed = seed

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        X = np.asarray(X, dtype=np.float64)
        self.pca_ = None
        if self.n_components is not None and X.shape[1] > self.n_components:
            k = min(self.n_components, X.shape[0] - 1)
            self.pca_ = PCA(n_components=k, random_state=self.seed).fit(X)
            X = self.pca_.transform(X)
        y = np.zeros(len(X), int) if y is None else np.asarray(y).astype(int)
        self.classes_ = np.unique(y)
        self.means_ = np.stack([X[y == c].mean(0) for c in self.classes_])
        centred = X - self.means_[np.searchsorted(self.classes_, y)]
        self.precision_ = LedoitWolf().fit(centred).precision_
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if self.pca_ is not None:
            X = self.pca_.transform(X)
        d = []
        for mu in self.means_:
            diff = X - mu
            d.append(np.einsum("ij,jk,ik->i", diff, self.precision_, diff))
        return np.min(np.stack(d, 1), axis=1)


class ConformalTypicality:
    """Split-conformal p-value of a nonconformity score.

    p(x) = (1 + #{calibration scores >= s(x)}) / (n_cal + 1).
    Under exchangeability p is (super-)uniform, so P(p <= alpha) <= alpha for
    in-distribution inputs.  Reliability is the soft gate r = min(1, p/alpha):
    typical inputs keep r = 1, atypical / corrupted inputs are discounted.
    """

    def fit(self, cal_scores: np.ndarray):
        self.cal_ = np.sort(np.asarray(cal_scores, dtype=float))
        return self

    def pvalue(self, scores: np.ndarray) -> np.ndarray:
        scores = np.asarray(scores, dtype=float)
        n = len(self.cal_)
        n_ge = n - np.searchsorted(self.cal_, scores, side="left")
        return (1.0 + n_ge) / (n + 1.0)


def reliability_gate(pvalues: np.ndarray, alpha: float = 0.10) -> np.ndarray:
    return np.clip(np.asarray(pvalues, dtype=float) / alpha, 0.0, 1.0)


# =============================================================================
# 3. Image duplicate / near-duplicate audit
# =============================================================================
def md5_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash(path: str, hash_size: int = 8) -> int:
    """Difference hash (64-bit for hash_size=8) - robust to resizing and
    re-encoding, used to find near-duplicate leaves across partitions."""
    from PIL import Image
    with Image.open(path) as im:
        g = im.convert("L").resize((hash_size + 1, hash_size), Image.BILINEAR)
        a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0]) if hash_size == 8 else \
        int("".join("1" if b else "0" for b in bits), 2)


def _popcount64(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.uint64)
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x).astype(np.int64)
    b = x.view(np.uint8).reshape(*x.shape, 8)
    table = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)
    return table[b].sum(-1)


def hamming_pairs(hashes: np.ndarray, max_dist: int, chunk: int = 2048):
    """All pairs (i<j) whose Hamming distance is <= max_dist."""
    h = np.asarray(hashes, dtype=np.uint64)
    out_i, out_j, out_d = [], [], []
    for s in range(0, len(h), chunk):
        block = h[s:s + chunk]
        d = _popcount64(block[:, None] ^ h[None, :])
        ii, jj = np.where(d <= max_dist)
        gi = ii + s
        keep = jj > gi
        out_i.append(gi[keep]); out_j.append(jj[keep]); out_d.append(d[ii[keep], jj[keep]])
    if not out_i:
        return np.array([], int), np.array([], int), np.array([], int)
    return np.concatenate(out_i), np.concatenate(out_j), np.concatenate(out_d)


def union_find_groups(n: int, pairs_i, pairs_j) -> np.ndarray:
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in zip(pairs_i, pairs_j):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([find(i) for i in range(n)])
    _, groups = np.unique(roots, return_inverse=True)
    return groups


def duplicate_audit(paths: Sequence[str], labels: Sequence[int],
                    max_hamming: int = 6) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Exact (MD5) and near (dHash) duplicates -> connected groups.

    Returns (per-image table, duplicate-pair table, group id per image)."""
    md5s = [md5_file(p) for p in paths]
    hashes = np.array([dhash(p) for p in paths], dtype=np.uint64)
    i, j, d = hamming_pairs(hashes, max_hamming)
    exact = {}
    ei, ej = [], []
    for k, m in enumerate(md5s):
        if m in exact:
            ei.append(exact[m]); ej.append(k)
        else:
            exact[m] = k
    pi = np.concatenate([i, np.array(ei, int)])
    pj = np.concatenate([j, np.array(ej, int)])
    groups = union_find_groups(len(paths), pi, pj)
    labels = np.asarray(labels)
    table = pd.DataFrame({"path": list(paths), "label": labels, "md5": md5s,
                          "dhash": [f"{int(x):016x}" for x in hashes], "group": groups})
    pairs = pd.DataFrame({"i": i, "j": j, "hamming": d,
                          "path_i": [paths[k] for k in i], "path_j": [paths[k] for k in j],
                          "label_i": labels[i] if len(i) else [],
                          "label_j": labels[j] if len(j) else []})
    pairs["cross_label"] = pairs["label_i"] != pairs["label_j"]
    return table, pairs, groups


def cross_set_duplicates(ref_hashes: np.ndarray, query_hashes: np.ndarray,
                         max_hamming: int = 6, chunk: int = 2048) -> np.ndarray:
    """Boolean mask over query images that nearly duplicate any reference image
    (used to purge external test images that also occur in training data)."""
    ref = np.asarray(ref_hashes, dtype=np.uint64)
    q = np.asarray(query_hashes, dtype=np.uint64)
    mask = np.zeros(len(q), bool)
    for s in range(0, len(q), chunk):
        d = _popcount64(q[s:s + chunk, None] ^ ref[None, :])
        mask[s:s + chunk] = (d <= max_hamming).any(1)
    return mask


# =============================================================================
# 4. Leakage-free splitting
# =============================================================================
def group_stratified_split(y, groups, test_frac=0.15, val_frac=0.15, seed=0) -> dict:
    """~70/15/15 split in which no duplicate group crosses partitions."""
    y = np.asarray(y)
    groups = np.asarray(groups)
    idx = np.arange(len(y))
    k_test = max(2, int(round(1 / test_frac)))
    sgkf = StratifiedGroupKFold(n_splits=k_test, shuffle=True, random_state=seed)
    rest, test = next(sgkf.split(idx, y, groups))
    k_val = max(2, int(round((1 - test_frac) / val_frac)))
    sgkf2 = StratifiedGroupKFold(n_splits=k_val, shuffle=True, random_state=seed + 1)
    tr_rel, va_rel = next(sgkf2.split(rest, y[rest], groups[rest]))
    split = {"train": np.sort(rest[tr_rel]), "val": np.sort(rest[va_rel]), "test": np.sort(test)}
    assert_disjoint_groups(split, groups)
    return split


def stratified_split(y, test_frac=0.15, val_frac=0.15, seed=0) -> dict:
    y = np.asarray(y)
    idx = np.arange(len(y))
    s1 = StratifiedShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    rest, test = next(s1.split(idx, y))
    s2 = StratifiedShuffleSplit(n_splits=1, test_size=val_frac / (1 - test_frac),
                                random_state=seed + 1)
    tr, va = next(s2.split(rest, y[rest]))
    split = {"train": np.sort(rest[tr]), "val": np.sort(rest[va]), "test": np.sort(test)}
    assert_disjoint(split)
    return split


def assert_disjoint(split: dict):
    names = list(split)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            inter = np.intersect1d(split[names[a]], split[names[b]])
            assert len(inter) == 0, f"{names[a]} and {names[b]} overlap ({len(inter)})"


def assert_disjoint_groups(split: dict, groups: np.ndarray):
    assert_disjoint(split)
    gs = {k: set(np.asarray(groups)[v]) for k, v in split.items()}
    names = list(gs)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            inter = gs[names[a]] & gs[names[b]]
            assert not inter, f"duplicate groups shared by {names[a]}/{names[b]}: {len(inter)}"


def split_to_frame(split: dict, ids: Optional[Sequence] = None) -> pd.DataFrame:
    rows = []
    for k, v in split.items():
        for i in v:
            rows.append({"index": int(i), "split": k,
                         "id": ids[i] if ids is not None else int(i)})
    return pd.DataFrame(rows).sort_values("index").reset_index(drop=True)


# =============================================================================
# 5. Climate: daily series, consecutive-day windows, stress labels, scaling
# =============================================================================
@dataclass
class StressThresholds:
    """Literature-informed cotton agro-climatic stress proxies (configurable).

    heat: daily mean air temperature >= 35 C (high-temperature boll shedding);
    cold: daily mean <= 12 C (chilling / below cotton base temperature);
    wet : daily maximum reported precipitation >= 10 mm (heavy-rain proxy).
    These are *proxy outcomes defined on future days*, not inputs."""
    heat_c: float = 35.0
    cold_c: float = 12.0
    heavy_precip_mm: float = 10.0

    def to_dict(self):
        return {"heat_c": self.heat_c, "cold_c": self.cold_c,
                "heavy_precip_mm": self.heavy_precip_mm}


def build_daily(df: pd.DataFrame, feature_cols: Sequence[str],
                time_col: str = "last_updated",
                loc_cols: Sequence[str] = ("country", "location_name"),
                max_cols: Sequence[str] = ("precip_mm",)) -> pd.DataFrame:
    """One record per location-day (local calendar date of `last_updated`).

    Several observations on one day are averaged (precipitation: maximum).
    Rows with missing features after aggregation are dropped; no imputation is
    performed across gaps, so windows never bridge missing days."""
    d = df[list(loc_cols) + [time_col] + list(feature_cols)].copy()
    d[time_col] = pd.to_datetime(d[time_col], errors="coerce")
    d = d.dropna(subset=[time_col] + list(loc_cols))
    d["loc_id"] = d[list(loc_cols)].astype(str).agg(" | ".join, axis=1)
    d["date"] = d[time_col].dt.normalize()
    agg = {c: ("max" if c in max_cols else "mean") for c in feature_cols}
    daily = d.groupby(["loc_id", "date"], sort=True).agg(agg)
    daily["n_obs"] = d.groupby(["loc_id", "date"], sort=True).size()
    daily = daily.reset_index().dropna(subset=list(feature_cols))
    return daily.sort_values(["loc_id", "date"]).reset_index(drop=True)


def daily_stress_flags(daily: pd.DataFrame, thr: StressThresholds,
                       temp_col="temperature_celsius", precip_col="precip_mm") -> pd.DataFrame:
    f = pd.DataFrame(index=daily.index)
    f["heat"] = daily[temp_col] >= thr.heat_c
    f["cold"] = daily[temp_col] <= thr.cold_c
    f["wet"] = daily[precip_col] >= thr.heavy_precip_mm
    f["any"] = f[["heat", "cold", "wet"]].any(axis=1)
    return f


def make_windows(daily: pd.DataFrame, feature_cols: Sequence[str],
                 stress_any: np.ndarray, L: int = 7, H: int = 3):
    """Windows of L input days followed by H label days, all consecutive.

    Returns X_raw (N, L, F) in physical units, y (N,) = stress on any of the H
    future days, persist (N,) = stress on the last input day (persistence
    baseline), and meta (loc_id, start, end_input, end_label, row indices)."""
    from numpy.lib.stride_tricks import sliding_window_view
    F = len(feature_cols)
    Xs, ys, ps, metas = [], [], [], []
    stress_any = np.asarray(stress_any, dtype=bool)
    for loc, g in daily.groupby("loc_id", sort=True):
        if len(g) < L + H:
            continue
        rows = g.index.to_numpy()
        days = (g["date"].values.astype("datetime64[D]").astype(np.int64))
        vals = g[list(feature_cols)].to_numpy(np.float32)
        st = stress_any[rows]
        W = L + H
        dwin = sliding_window_view(days, W)
        ok = (dwin[:, -1] - dwin[:, 0]) == (W - 1)       # strictly consecutive days
        if not ok.any():
            continue
        starts = np.where(ok)[0]
        vwin = sliding_window_view(vals, (W, F))[:, 0]   # (n, W, F)
        swin = sliding_window_view(st, W)
        Xs.append(vwin[starts, :L, :])
        ys.append(swin[starts, L:].any(1))
        ps.append(swin[starts, L - 1])
        metas.append(pd.DataFrame({
            "loc_id": loc,
            "start": pd.to_datetime(days[starts], unit="D"),
            "end_input": pd.to_datetime(days[starts + L - 1], unit="D"),
            "end_label": pd.to_datetime(days[starts + W - 1], unit="D"),
            "row_start": rows[starts]}))
    X = np.concatenate(Xs).astype(np.float32)
    y = np.concatenate(ys).astype(int)
    persist = np.concatenate(ps).astype(int)
    meta = pd.concat(metas, ignore_index=True)
    return X, y, persist, meta


def blocked_climate_split(meta: pd.DataFrame, mode: str = "location_time",
                          fracs=(0.70, 0.15, 0.15), gap_days: int = 7,
                          seed: int = 0) -> Tuple[dict, dict]:
    """Leakage-free partitions of overlapping windows.

    mode = 'location_time': unseen locations AND later period (strictest);
           'time'         : all locations, later period;
           'location'     : unseen locations, any period;
           'random'       : legacy random split of overlapping windows (for
                            contrast only - optimistic).
    Time blocks: train windows end (incl. label days) before t1; validation
    windows start >= t1 + gap and end before t2; test windows start >= t2 + gap.
    """
    rng = np.random.default_rng(seed)
    n = len(meta)
    names = ("train", "val", "test")
    if mode == "random":
        perm = rng.permutation(n)
        a, b = int(fracs[0] * n), int((fracs[0] + fracs[1]) * n)
        split = {"train": np.sort(perm[:a]), "val": np.sort(perm[a:b]), "test": np.sort(perm[b:])}
        return split, {"mode": mode}

    locs = np.array(sorted(meta["loc_id"].unique()))
    perm = rng.permutation(len(locs))
    a = int(round(fracs[0] * len(locs)))
    b = int(round((fracs[0] + fracs[1]) * len(locs)))
    loc_split = {**{l: "train" for l in locs[perm[:a]]},
                 **{l: "val" for l in locs[perm[a:b]]},
                 **{l: "test" for l in locs[perm[b:]]}}
    loc_of = meta["loc_id"].map(loc_split).to_numpy()

    start = meta["start"].values.astype("datetime64[D]")
    end = meta["end_label"].values.astype("datetime64[D]")
    t1 = np.quantile(start.astype(np.int64), fracs[0]).astype("int64").astype("datetime64[D]")
    t2 = np.quantile(start.astype(np.int64), fracs[0] + fracs[1]).astype("int64").astype("datetime64[D]")
    gap = np.timedelta64(gap_days, "D")
    time_of = np.full(n, None, dtype=object)
    time_of[end < t1] = "train"
    time_of[(start >= t1 + gap) & (end < t2)] = "val"
    time_of[start >= t2 + gap] = "test"

    split = {}
    for s in names:
        if mode == "location_time":
            m = (loc_of == s) & (time_of == s)
        elif mode == "time":
            m = time_of == s
        elif mode == "location":
            m = loc_of == s
        else:
            raise ValueError(mode)
        split[s] = np.where(m)[0]
    info = {"mode": mode, "t1": str(t1), "t2": str(t2), "gap_days": gap_days,
            "n_locations": {s: int(sum(v == s for v in loc_split.values())) for s in names},
            "n_windows": {s: int(len(v)) for s, v in split.items()},
            "n_discarded_in_gaps_or_cross_blocks": int(n - sum(len(v) for v in split.values()))}
    assert_disjoint(split)
    return split, info


def window_overlap_fraction(meta: pd.DataFrame, split: dict, a="train", b="test") -> float:
    """Fraction of `b` windows sharing at least one calendar day at the same
    location with some `a` window (quantifies leakage of random splits)."""
    A = meta.iloc[split[a]]
    B = meta.iloc[split[b]]
    hit = 0
    a_groups = {k: (g["start"].values, g["end_label"].values) for k, g in A.groupby("loc_id")}
    for loc, g in B.groupby("loc_id"):
        if loc not in a_groups:
            continue
        s_a, e_a = a_groups[loc]
        s_a = np.sort(s_a)
        for s, e in zip(g["start"].values, g["end_label"].values):
            # any train window with start <= e and end >= s ; windows have equal length
            k = np.searchsorted(s_a, e, side="right")
            if k > 0 and (s_a[:k] + (e - s) >= s).any():
                hit += 1
    return hit / max(len(B), 1)


@dataclass
class WindowScaler:
    """Standardisation fitted on training daily records only, after log1p of
    heavy-tailed variables. Parameters are exported for audit."""
    feature_cols: List[str]
    log1p_cols: List[str] = field(default_factory=list)
    mean_: Optional[np.ndarray] = None
    std_: Optional[np.ndarray] = None

    def _tx(self, X):
        X = np.array(X, dtype=np.float64, copy=True)
        for c in self.log1p_cols:
            k = self.feature_cols.index(c)
            X[..., k] = np.log1p(np.clip(X[..., k], 0, None))
        return X

    def fit(self, daily_train: pd.DataFrame):
        X = self._tx(daily_train[self.feature_cols].to_numpy())
        self.mean_ = X.mean(0)
        self.std_ = X.std(0) + 1e-8
        return self

    def transform(self, X):
        return ((self._tx(X) - self.mean_) / self.std_).astype(np.float32)

    def to_dict(self):
        return {"feature_cols": self.feature_cols, "log1p_cols": self.log1p_cols,
                "mean": self.mean_.tolist(), "std": self.std_.tolist()}


# =============================================================================
# 6. Paired-scenario benchmark, fusion, CHI and sensitivity
# =============================================================================
"""
A *branch pool* is a DataFrame of held-out branch outputs, one row per record:
    p      calibrated probability that the branch's condition is ADVERSE
           (image: 1 - P(healthy); soil: 1 - P(cotton profile); climate: P(stress))
    p_raw  the same probability before calibration
    conf, cert          calibrated confidence / certainty
    conf_raw, cert_raw  uncalibrated (legacy) confidence / certainty
    pval                conformal typicality p-value (reliability source)
    y                   ground-truth adverse indicator of that record
    id                  record identifier (file name / row / window)
A *scenario* pairs one record from every pool. Its reference outcome is
Y_any = 1 if any of the three ground-truth conditions is adverse, and
Y_count = number of adverse conditions (0-3). Records come from independent
datasets, so the scenario target is a controlled, semi-synthetic benchmark
with a known shared outcome - not a field observation.
"""


def sample_scenarios(pools: Dict[str, pd.DataFrame], n: int,
                     prevalence: Dict[str, Optional[float]], seed: int = 0) -> Dict[str, np.ndarray]:
    """Draw n scenarios; each modality is adverse with probability prevalence[m]
    (None = natural prevalence of the pool). Sampling is with replacement."""
    rng = np.random.default_rng(seed)
    idx = {}
    for m, pool in pools.items():
        y = pool["y"].to_numpy().astype(int)
        pi = prevalence.get(m)
        if pi is None:
            idx[m] = rng.integers(0, len(pool), n)
            continue
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        is_pos = rng.random(n) < pi
        out = np.empty(n, dtype=int)
        out[is_pos] = rng.choice(pos, is_pos.sum(), replace=True)
        out[~is_pos] = rng.choice(neg, (~is_pos).sum(), replace=True)
        idx[m] = out
    return idx


def scenario_table(pools: Dict[str, pd.DataFrame], idx: Dict[str, np.ndarray]) -> pd.DataFrame:
    cols = ["p", "p_raw", "conf", "cert", "conf_raw", "cert_raw", "pval", "y", "id", "pred_class",
            "true_class", "true_crop", "pred_crop", "p_cotton", "window_index"]
    parts = []
    for m in MODALITIES:
        sub = pools[m].iloc[idx[m]][[c for c in cols if c in pools[m].columns]].reset_index(drop=True)
        sub.columns = [f"{m}_{c}" for c in sub.columns]
        sub[f"{m}_idx"] = idx[m]
        sub[f"{m}_present"] = True
        parts.append(sub)
    df = pd.concat(parts, axis=1)
    df["Y_count"] = sum(df[f"{m}_y"].astype(int) for m in MODALITIES)
    df["Y_any"] = (df["Y_count"] > 0).astype(int)
    return df


def _stack(df, key, fill=np.nan):
    out = np.stack([df[f"{m}_{key}"].to_numpy(float) for m in MODALITIES], 1)
    pres = np.stack([df[f"{m}_present"].to_numpy(bool) for m in MODALITIES], 1)
    return np.where(pres, out, fill), pres


@dataclass
class FusionConfig:
    alpha: float = 0.10                       # conformal gate level
    priors: Dict[str, float] = field(default_factory=dict)   # adverse prior per modality
    legacy_weights: Tuple[float, float, float] = (0.40, 0.30, 0.30)


def fusion_scores(df: pd.DataFrame, method: str, cfg: FusionConfig,
                  stacker=None, platt=None) -> np.ndarray:
    """Fused probability that the scenario is adverse (Y_any = 1)."""
    pri = np.array([cfg.priors[m] for m in MODALITIES])[None, :]
    p, pres = _stack(df, "p")
    if method == "equal":
        return np.nanmean(np.where(pres, p, np.nan), 1)
    if method == "conf_raw":
        pr, _ = _stack(df, "p_raw")
        w, _ = _stack(df, "conf_raw", 0.0)
        return np.nansum(w * np.nan_to_num(pr), 1) / np.clip(w.sum(1), EPS, None)
    if method == "conf_cal":
        w, _ = _stack(df, "conf", 0.0)
        return np.nansum(w * np.nan_to_num(p), 1) / np.clip(w.sum(1), EPS, None)
    if method == "legacy":
        # original ReliAgri-Fuse weighting (0.4C + 0.3S + 0.3R with R = confidence)
        pr, _ = _stack(df, "p_raw")
        c, _ = _stack(df, "conf_raw", 0.0)
        s, _ = _stack(df, "cert_raw", 0.0)
        a, b, g = cfg.legacy_weights
        q = a * c + b * s + g * c
        return np.nansum(q * np.nan_to_num(pr), 1) / np.clip(q.sum(1), EPS, None)
    if method == "rule_any":
        return np.nanmax(np.where(pres, p, -np.inf), 1)
    if method == "noisy_or":
        return 1 - np.prod(np.where(pres, 1 - p, 1.0), 1)
    if method in ("rd_nor", "rd_nor_platt"):
        pt = discounted_probs(df, cfg)
        fused = 1 - np.prod(1 - pt, 1)
        if method == "rd_nor_platt":
            fused = platt.predict_proba(logit(fused)[:, None])[:, 1]
        return fused
    if method == "stack":
        return stacker.predict_proba(stack_features(df, cfg))[:, 1]
    raise ValueError(method)


def discounted_probs(df: pd.DataFrame, cfg: FusionConfig) -> np.ndarray:
    """Reliability-discounted branch probabilities
        p~_m = r_m * p_m + (1 - r_m) * pi_m,   r_m = min(1, pval_m / alpha),
    with r_m = 0 for a missing modality (falls back to its prior pi_m)."""
    pri = np.array([cfg.priors[m] for m in MODALITIES])[None, :]
    p, pres = _stack(df, "p")
    pv, _ = _stack(df, "pval", 0.0)
    r = np.where(pres, reliability_gate(pv, cfg.alpha), 0.0)
    return r * np.nan_to_num(p) + (1 - r) * pri


def chi_expected(df: pd.DataFrame, cfg: FusionConfig) -> np.ndarray:
    """Graded Crop Health Index = 100 x (1 - E[number of adverse conditions]/3)
    with the expectation taken over reliability-discounted calibrated branch
    probabilities.  Equal weights follow from the definition (each condition
    counts once); nothing is hand-tuned and reliability is not double counted."""
    return 100.0 * (1.0 - discounted_probs(df, cfg).sum(1) / len(MODALITIES))


def stack_features(df: pd.DataFrame, cfg: FusionConfig) -> np.ndarray:
    pri = np.array([cfg.priors[m] for m in MODALITIES])[None, :]
    p, pres = _stack(df, "p")
    pv, _ = _stack(df, "pval", 0.0)
    r = np.where(pres, reliability_gate(pv, cfg.alpha), 0.0)
    lp = np.where(pres, logit(np.nan_to_num(p, nan=0.5)), logit(pri))
    return np.concatenate([lp, r, lp * r, pres.astype(float)], 1)


FUSION_METHODS = {
    "equal": "Equal-weight average",
    "conf_raw": "Confidence-weighted (uncalibrated)",
    "conf_cal": "Confidence-weighted (calibrated)",
    "legacy": "Legacy ReliAgri-Fuse weighting",
    "rule_any": "Agronomic rule (any branch adverse)",
    "noisy_or": "Noisy-OR (no reliability)",
    "stack": "Learned stacking (logistic)",
    "rd_nor": "Proposed: reliability-discounted noisy-OR",
    "rd_nor_platt": "Proposed + Platt calibration",
}


def fit_fusion_learners(df_val: pd.DataFrame, cfg: FusionConfig, seed: int = 0):
    """Learned components are fitted on VALIDATION scenarios only."""
    stacker = LogisticRegression(max_iter=2000, C=1.0, random_state=seed).fit(
        stack_features(df_val, cfg), df_val["Y_any"])
    raw = fusion_scores(df_val, "rd_nor", cfg)
    platt = LogisticRegression(max_iter=1000, random_state=seed).fit(
        logit(raw)[:, None], df_val["Y_any"])
    return stacker, platt


def evaluate_methods(df: pd.DataFrame, cfg: FusionConfig, stacker, platt,
                     methods: Iterable[str] = tuple(FUSION_METHODS),
                     n_boot: int = 500, seed: int = 0) -> pd.DataFrame:
    rows = []
    y = df["Y_any"].to_numpy()
    for m in methods:
        p = fusion_scores(df, m, cfg, stacker, platt)
        rep = binary_report(y, p)
        _, lo, hi = bootstrap_ci(lambda a, b: roc_auc_score(a, b), y, p, n_boot=n_boot, seed=seed)
        rep["auroc_lo"], rep["auroc_hi"] = lo, hi
        chi = chi_from_p(p)
        rep["spearman_chi_vs_count"] = float(spearmanr(chi, -df["Y_count"]).correlation)
        _, _, rep["aurc"] = risk_coverage(y, p, np.abs(2 * p - 1))
        rep["method"] = m
        rep["label"] = FUSION_METHODS[m]
        rows.append(rep)
    return pd.DataFrame(rows).set_index("method")


def paired_bootstrap_delta(y, p_a, p_b, metric: Callable, n_boot=1000, seed=0):
    """CI of metric(p_a) - metric(p_b) on the same scenarios."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    d0 = metric(y, p_a) - metric(y, p_b)
    ds = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        try:
            ds.append(metric(y[i], p_a[i]) - metric(y[i], p_b[i]))
        except ValueError:
            pass
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return float(d0), float(lo), float(hi)


def with_missing(df: pd.DataFrame, modality: str) -> pd.DataFrame:
    d = df.copy()
    d[f"{modality}_present"] = False
    return d


def with_pool_swap(df: pd.DataFrame, modality: str, pool: pd.DataFrame) -> pd.DataFrame:
    """Replace a modality's outputs by those of an alternative pool (e.g. the
    same test images after corruption) keeping the same record indices and
    ground truth."""
    d = df.copy()
    sub = pool.iloc[d[f"{modality}_idx"].to_numpy()].reset_index(drop=True)
    for c in ["p", "p_raw", "conf", "cert", "conf_raw", "cert_raw", "pval"]:
        if c in sub.columns:
            d[f"{modality}_{c}"] = sub[c].to_numpy()
    return d


# ----------------------------- Crop Health Index -----------------------------
def chi_from_p(p_adverse) -> np.ndarray:
    """100 x (1 - fused probability that ANY adverse condition is present);
    used for the binary action decision, the graded CHI is `chi_expected`."""
    return 100.0 * (1.0 - np.asarray(p_adverse, dtype=float))


CHI_CATEGORIES = ("Good", "At risk", "Poor")


def chi_category(chi, t_hi, t_lo) -> np.ndarray:
    chi = np.asarray(chi)
    return np.where(chi >= t_hi, 0, np.where(chi >= t_lo, 1, 2))


def fit_chi_thresholds(chi_val, count_val, step: float = 1.0):
    """Category thresholds chosen on VALIDATION scenarios to maximise quadratic
    weighted kappa with min(Y_count, 2) (0 = none, 1 = one, 2 = >=2 adverse)."""
    target = np.minimum(np.asarray(count_val), 2)
    best = (None, None, -np.inf)
    grid = np.arange(step, 100, step)
    for t_hi in grid:
        for t_lo in grid[grid < t_hi]:
            k = cohen_kappa_score(target, chi_category(chi_val, t_hi, t_lo), weights="quadratic")
            if k > best[2]:
                best = (float(t_hi), float(t_lo), float(k))
    return best


def legacy_chi(disease_pred_class: Sequence[str], cotton_prob, climate_score,
               fusion_conf, fusion_rel) -> np.ndarray:
    """Original CHI (paper Eqs. 32-34) reproduced for comparison."""
    dmap = {"healthy": 1.00, "curl": 0.75, "blight": 0.70, "wilt": 0.65}
    d = np.array([next((v for k, v in dmap.items() if k in str(c).lower()), 0.80)
                  for c in disease_pred_class])
    cp = np.asarray(cotton_prob, dtype=float)
    s = np.where(cp >= 0.9, 1.0, np.where(cp >= 0.7, 0.8, np.where(cp >= 0.5, 0.6, 0.4)))
    fs = (np.asarray(fusion_conf) + np.asarray(fusion_rel) + np.asarray(fusion_rel)) / 3.0
    return 100 * (0.35 * d + 0.25 * s + 0.20 * np.asarray(climate_score) + 0.20 * fs)


def legacy_fusion_indicators(df: pd.DataFrame, cfg: FusionConfig):
    """Legacy fused confidence / reliability (weighted averages of the raw
    branch confidences with weights 0.4C+0.3S+0.3R, R = C)."""
    c, _ = _stack(df, "conf_raw", 0.0)
    s, _ = _stack(df, "cert_raw", 0.0)
    a, b, g = cfg.legacy_weights
    q = a * c + b * s + g * c
    w = q / np.clip(q.sum(1, keepdims=True), EPS, None)
    return (w * c).sum(1), (w * c).sum(1)


# --------------------------- Modality attribution ---------------------------
def modality_shapley(df: pd.DataFrame, cfg: FusionConfig, method: str = "rd_nor",
                     stacker=None, platt=None) -> pd.DataFrame:
    """Exact Shapley values of the fused log-odds over the three modalities.
    An absent modality contributes its prior (missing-modality semantics), so
    the attributions sum to logit(fused) - logit(all-missing)."""
    from itertools import combinations
    n_m = len(MODALITIES)
    base_pres = {m: df[f"{m}_present"].to_numpy(bool) for m in MODALITIES}
    cache = {}
    for k in range(n_m + 1):
        for S in combinations(range(n_m), k):
            d = df.copy()
            for j, m in enumerate(MODALITIES):
                d[f"{m}_present"] = base_pres[m] & (j in S)
            cache[S] = logit(fusion_scores(d, method, cfg, stacker, platt))
    phi = np.zeros((len(df), n_m))
    for j in range(n_m):
        others = [i for i in range(n_m) if i != j]
        for k in range(n_m):
            for S in combinations(others, k):
                w = math.factorial(k) * math.factorial(n_m - k - 1) / math.factorial(n_m)
                Sj = tuple(sorted(S + (j,)))
                phi[:, j] += w * (cache[Sj] - cache[tuple(sorted(S))])
    out = pd.DataFrame(phi, columns=[f"phi_{m}" for m in MODALITIES])
    out["base_logit"] = cache[()]
    out["fused_logit"] = cache[tuple(range(n_m))]
    return out


# ----------------------------- Sensitivity study -----------------------------
def sensitivity_alpha(df_val, df_test, cfg: FusionConfig, alphas=(0.01, 0.05, 0.10, 0.20, 0.30)):
    rows = []
    for a in alphas:
        c = FusionConfig(alpha=a, priors=cfg.priors, legacy_weights=cfg.legacy_weights)
        p = fusion_scores(df_test, "rd_nor", c)
        rep = binary_report(df_test["Y_any"], p)
        rep["alpha"] = a
        rows.append(rep)
    return pd.DataFrame(rows)


def sensitivity_priors(df_test, cfg: FusionConfig, scales=(0.5, 0.75, 1.0, 1.25, 1.5)):
    rows = []
    for s in scales:
        pri = {m: float(np.clip(v * s, 1e-3, 0.999)) for m, v in cfg.priors.items()}
        c = FusionConfig(alpha=cfg.alpha, priors=pri)
        p = fusion_scores(df_test, "rd_nor", c)
        rep = binary_report(df_test["Y_any"], p)
        rep["prior_scale"] = s
        rows.append(rep)
    return pd.DataFrame(rows)


def legacy_weight_sensitivity(df_test, cfg: FusionConfig, n_draws=500, conc=20.0, seed=0):
    """Dirichlet perturbation of the legacy CHI weights (35/25/20/20) and the
    resulting category-flip rate: quantifies dependence on hand-set weights."""
    rng = np.random.default_rng(seed)
    base_w = np.array([0.35, 0.25, 0.20, 0.20])
    comp = legacy_components(df_test, cfg)
    base = 100 * comp @ base_w
    base_cat = np.digitize(base, [60, 70, 80, 90])
    flips, rhos = [], []
    for _ in range(n_draws):
        w = rng.dirichlet(conc * base_w)
        chi = 100 * comp @ w
        flips.append(np.mean(np.digitize(chi, [60, 70, 80, 90]) != base_cat))
        rhos.append(spearmanr(chi, -df_test["Y_count"]).correlation)
    return {"mean_category_flip_rate": float(np.mean(flips)),
            "p95_category_flip_rate": float(np.percentile(flips, 95)),
            "spearman_vs_count_mean": float(np.mean(rhos)),
            "spearman_vs_count_range": [float(np.min(rhos)), float(np.max(rhos))]}


def legacy_components(df: pd.DataFrame, cfg: FusionConfig) -> np.ndarray:
    """Columns: disease score, soil score, climate score, fusion score."""
    cls = df["image_pred_class"].to_numpy() if "image_pred_class" in df else \
        np.where(df["image_p"] >= 0.5, "disease", "healthy")
    dmap = {"healthy": 1.00, "curl": 0.75, "blight": 0.70, "wilt": 0.65}
    d = np.array([next((v for k, v in dmap.items() if k in str(c).lower()), 0.80) for c in cls])
    cp = 1 - df["soil_p_raw"].to_numpy(float)
    s = np.where(cp >= 0.9, 1.0, np.where(cp >= 0.7, 0.8, np.where(cp >= 0.5, 0.6, 0.4)))
    c = 1 - df["climate_p_raw"].to_numpy(float)
    fc, fr = legacy_fusion_indicators(df, cfg)
    f = (fc + 2 * fr) / 3
    return np.stack([d, s, c, f], 1)


def save_json(obj, path):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (pd.Timestamp,)):
            return str(o)
        raise TypeError(type(o))
    def keys(o):
        if isinstance(o, dict):
            return {(k if isinstance(k, str) else "_".join(map(str, k)) if isinstance(k, tuple) else str(k)): keys(v)
                    for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [keys(v) for v in o]
        return o
    with open(path, "w") as f:
        json.dump(keys(obj), f, indent=2, default=conv)


def select_alpha(val_frames: Sequence[pd.DataFrame], cfg: FusionConfig,
                 grid=(0.005, 0.01, 0.02, 0.05, 0.10, 0.20)) -> Tuple[float, pd.DataFrame]:
    """Choose the conformal gate level on VALIDATION scenarios (clean plus
    validation-only corruptions) by minimum mean Brier score of RD-NOR."""
    rows = []
    for a in grid:
        c = FusionConfig(alpha=a, priors=cfg.priors, legacy_weights=cfg.legacy_weights)
        b = [np.mean((fusion_scores(d, "rd_nor", c) - d["Y_any"].to_numpy()) ** 2) for d in val_frames]
        rows.append({"alpha": a, "mean_val_brier": float(np.mean(b)), **{f"brier_{i}": v for i, v in enumerate(b)}})
    tab = pd.DataFrame(rows)
    return float(tab.loc[tab["mean_val_brier"].idxmin(), "alpha"]), tab


def confidence_inflation_test(df_val: pd.DataFrame, df_test: pd.DataFrame,
                              cfg: FusionConfig, k: float = 3.0) -> dict:
    """Reviewer 1 (comment 5): can sharper (over-confident) branch outputs raise
    health scores without any change in crop condition?

    Every branch's raw adverse logit is multiplied by k (ground truth fixed).
    Legacy CHI is recomputed from the sharpened raw confidences.  The proposed
    CHI re-fits binary temperature scaling on validation scenarios, as the
    pipeline prescribes, and is recomputed."""
    out = {}

    def legacy_from(df):
        d = df.copy()
        for m in MODALITIES:
            c, s = prob_indicators(d[f"{m}_p_raw"].to_numpy())
            d[f"{m}_conf_raw"], d[f"{m}_cert_raw"] = c, s
        return 100 * legacy_components(d, cfg) @ np.array([0.35, 0.25, 0.20, 0.20])

    def sharpen(df):
        d = df.copy()
        for m in MODALITIES:
            d[f"{m}_p_raw"] = sigmoid(k * logit(d[f"{m}_p_raw"]))
        return d

    def proposed_from(dv, dt):
        dt = dt.copy()
        for m in MODALITIES:
            T = fit_temperature(logit(dv[f"{m}_p_raw"]), dv[f"{m}_y"])
            dt[f"{m}_p"] = apply_temperature(logit(dt[f"{m}_p_raw"]), T)
        return chi_expected(dt, cfg)

    y = -df_test["Y_count"].to_numpy()
    for name, fn in [("legacy", lambda dv, dt: legacy_from(dt)), ("proposed", proposed_from)]:
        base = fn(df_val, df_test)
        infl = fn(sharpen(df_val), sharpen(df_test))
        out[name] = {"mean_chi_before": float(base.mean()), "mean_chi_after": float(infl.mean()),
                     "mean_shift": float((infl - base).mean()),
                     "max_abs_shift": float(np.abs(infl - base).max()),
                     "spearman_before": float(spearmanr(base, y).correlation),
                     "spearman_after": float(spearmanr(infl, y).correlation)}
    out["k"] = k
    return out
