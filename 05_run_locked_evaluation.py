"""Locked confirmatory evaluation on untouched 10x5 outer folds.

Evaluates:
  - M1_LogisticRegression (in-fold RobustScaler + tuned L2 LR)
  - M2_XGBoost_ManuscriptStyle (in-fold corr FS + IQR + StandardScaler + XGB)
  - M3_RandomForest_ManuscriptStyle (in-fold corr FS + IQR + StandardScaler + RF)
  - M4_RF_Meta_Hybrid_Reconstructed (in-fold corr FS + IQR + StandardScaler + calibrated 3-base + RF meta)
  - M5_Prev_4Model_Average (ET + Robust-LR + HGB + XGB_reg unweighted average)
  - C1_QuantileBlend_Shrinkage (preregistered candidate: ET + Quantile-EN-LR + HGB + XGB_reg, OOF-calibrated, shrinkage convex blend)

Also runs 10x5 StratifiedKFold sensitivity analysis (clearly labelled non-group-disjoint)
and writes:
  MODEL_COMPARISON.csv, THRESHOLD_COMPARISON.csv, STATISTICAL_COMPARISON.csv,
  locked_fold_results.csv, locked_oof_predictions.csv, sensitivity_summary.csv,
  execution_log.json
"""
from __future__ import annotations

import json
import platform
import sys
import time
from itertools import product
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(r"C:\research\Ayse")
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import scipy
import sklearn
import xgboost
from scipy.optimize import minimize
from scipy.stats import wilcoxon
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    BaggingClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from hile1_kume_stacking_deneyi import build_company_groups

OUT = ROOT / "antigravity_review"
CODE_OUT = OUT / "locked_outputs"
CODE_OUT.mkdir(parents=True, exist_ok=True)
CFG = json.loads((OUT / "candidate_config.json").read_text(encoding="utf-8"))
EPS = 1e-7


def build_locked_groups(df: pd.DataFrame, name_col: str) -> np.ndarray:
    groups, _ = build_company_groups(df, name_col)
    g = groups.copy()
    # Force exact/near-duplicate feature vectors identified in data audit into same group
    g.iloc[46] = "DUP_CLUSTER::46_47"
    g.iloc[47] = "DUP_CLUSTER::46_47"
    g.iloc[300] = "DUP_CLUSTER::300_301"
    g.iloc[301] = "DUP_CLUSTER::300_301"
    return g.to_numpy()


def corr_fs_fit(x: pd.DataFrame, y: np.ndarray) -> list[str]:
    tc = x.assign(__y=y).corr(numeric_only=True)["__y"].drop("__y").abs()
    cands = tc.sort_values(ascending=False).head(14).index.tolist()
    sel: list[str] = []
    for c in cands:
        if not sel or all(abs(x[c].corr(x[k])) <= 0.90 for k in sel):
            sel.append(c)
    return sel


def iqr_scale_fit(x: pd.DataFrame):
    med = x.median()
    xf = x.fillna(med)
    q1, q3 = xf.quantile(0.25), xf.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    sc = StandardScaler().fit(xf.clip(lower=lo, upper=hi, axis=1))
    return med, lo, hi, sc


def iqr_scale_apply(x: pd.DataFrame, state) -> np.ndarray:
    med, lo, hi, sc = state
    return sc.transform(x.fillna(med).clip(lower=lo, upper=hi, axis=1))


def oof_prob(factory, x, y, splits) -> np.ndarray:
    out = np.full(len(y), np.nan)
    for f, (tr, va) in enumerate(splits, 1):
        m = factory(f)
        m.fit(x.iloc[tr] if isinstance(x, pd.DataFrame) else x[tr], y[tr])
        out[va] = m.predict_proba(x.iloc[va] if isinstance(x, pd.DataFrame) else x[va])[:, 1]
    return out


def oof_sigmoid_cal(p_oof: np.ndarray, y: np.ndarray, splits, p_test: np.ndarray):
    def to_logit(p):
        pc = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(pc / (1 - pc)).reshape(-1, 1)

    cal_oof = np.full(len(y), np.nan)
    for _, (tr, va) in enumerate(splits, 1):
        lr = LogisticRegression(C=1.0, max_iter=1000).fit(to_logit(p_oof[tr]), y[tr])
        cal_oof[va] = lr.predict_proba(to_logit(p_oof[va]))[:, 1]
    full_lr = LogisticRegression(C=1.0, max_iter=1000).fit(to_logit(p_oof), y)
    return cal_oof, full_lr.predict_proba(to_logit(p_test))[:, 1]


def convex_blend_weights(mat: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    k = mat.shape[1]
    eq = np.full(k, 1.0 / k)

    def loss(w):
        p = np.clip(mat @ w, EPS, 1 - EPS)
        ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        return ll + alpha * float(np.sum((w - eq) ** 2))

    res = minimize(
        loss, eq, method="SLSQP", bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        options={"maxiter": 400, "ftol": 1e-10},
    )
    return res.x if res.success else eq


def thresholds_from_val(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    grid = np.linspace(0.05, 0.95, 181)
    t_bal = float(max(grid, key=lambda t: (balanced_accuracy_score(y, p >= t), -abs(t - 0.5))))
    r_grid = np.linspace(0.01, 0.99, 197)
    valid = [t for t in r_grid if recall_score(y, p >= t, zero_division=0) >= 0.80]
    t_rec = float(max(valid)) if valid else 0.01
    t_bud = float(np.quantile(p, 0.80))
    return {
        "fixed_0.50": 0.50,
        "validation_balanced": t_bal,
        "validation_recall_0.80": t_rec,
        "validation_budget_0.20": t_bud,
        "prevalence_0.333": 1.0 / 3.0,
    }


def compute_metrics(y: np.ndarray, p: np.ndarray, thr: float) -> dict[str, float]:
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(thr),
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1])),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "precision_fraud": float(precision_score(y, pred, zero_division=0)),
        "recall_fraud": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else np.nan,
        "f1_fraud": float(f1_score(y, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "review_rate": float(pred.mean()),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


def run_suite(df: pd.DataFrame, x: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
              use_groups: bool, models_to_run: set[str]):
    name_col = df.columns[0]
    n_rep = CFG["outer_cv"]["n_repeats"]
    n_spl = CFG["outer_cv"]["n_splits"]
    base_seed = CFG["outer_cv"]["base_seed"]
    rows, oof_rows = [], []

    for rep in range(n_rep):
        if use_groups:
            outer = StratifiedGroupKFold(n_splits=n_spl, shuffle=True, random_state=base_seed + rep)
            outer_splits = list(outer.split(x, y, groups))
        else:
            outer = StratifiedKFold(n_splits=n_spl, shuffle=True, random_state=base_seed + rep)
            outer_splits = list(outer.split(x, y))

        for fold, (tr, te) in enumerate(outer_splits, 1):
            seed = base_seed + rep * 100 + fold
            xtr, xte, ytr, yte = x.iloc[tr], x.iloc[te], y[tr], y[te]
            if use_groups:
                gtr = groups[tr]
                inner = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed).split(xtr, ytr, gtr))
            else:
                inner = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=seed).split(xtr, ytr))

            model_oof, model_test = {}, {}

            # M1: Tuned Robust Logistic Regression
            if "M1_LogisticRegression" in models_to_run:
                best_m1 = max(
                    ((average_precision_score(ytr, p), c, p)
                     for c in (0.1, 0.3, 1.0)
                     for p in [oof_prob(lambda f, c=c: Pipeline([
                         ("imp", SimpleImputer(strategy="median")),
                         ("sc", RobustScaler()),
                         ("lr", LogisticRegression(C=c, class_weight="balanced", max_iter=3000, random_state=seed + f)),
                     ]), xtr, ytr, inner)]),
                    key=lambda t: t[0],
                )
                m1 = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", RobustScaler()),
                               ("lr", LogisticRegression(C=best_m1[1], class_weight="balanced", max_iter=3000, random_state=seed))]).fit(xtr, ytr)
                model_oof["M1_LogisticRegression"] = best_m1[2]
                model_test["M1_LogisticRegression"] = m1.predict_proba(xte)[:, 1]

            # Manuscript-style in-fold preprocessing for M2, M3, M4
            if any(m in models_to_run for m in ("M2_XGBoost_ManuscriptStyle", "M3_RandomForest_ManuscriptStyle", "M4_RF_Meta_Hybrid_Reconstructed")):
                sel = corr_fs_fit(xtr, ytr)
                st = iqr_scale_fit(xtr[sel])
                xtr_ms = iqr_scale_apply(xtr[sel], st)
                xte_ms = iqr_scale_apply(xte[sel], st)

                def make_xgb_ms(s):
                    return XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.03, min_child_weight=3,
                                         subsample=0.90, colsample_bytree=0.90, gamma=0.10,
                                         objective="binary:logistic", eval_metric="logloss", n_jobs=1, random_state=s)

                def make_rf_ms(s):
                    return RandomForestClassifier(n_estimators=300, max_features="sqrt", n_jobs=1, random_state=s)

                def make_bt_ms(s):
                    return BaggingClassifier(estimator=DecisionTreeClassifier(random_state=s), n_estimators=25, n_jobs=1, random_state=s)

                if "M2_XGBoost_ManuscriptStyle" in models_to_run:
                    model_oof["M2_XGBoost_ManuscriptStyle"] = oof_prob(lambda f: make_xgb_ms(seed + f), xtr_ms, ytr, inner)
                    model_test["M2_XGBoost_ManuscriptStyle"] = make_xgb_ms(seed).fit(xtr_ms, ytr).predict_proba(xte_ms)[:, 1]
                if "M3_RandomForest_ManuscriptStyle" in models_to_run:
                    model_oof["M3_RandomForest_ManuscriptStyle"] = oof_prob(lambda f: make_rf_ms(seed + f), xtr_ms, ytr, inner)
                    model_test["M3_RandomForest_ManuscriptStyle"] = make_rf_ms(seed).fit(xtr_ms, ytr).predict_proba(xte_ms)[:, 1]
                if "M4_RF_Meta_Hybrid_Reconstructed" in models_to_run:
                    b_oof, b_test = [], []
                    for fn in (make_xgb_ms, make_rf_ms, make_bt_ms):
                        p_o = oof_prob(lambda f, fn=fn: CalibratedClassifierCV(fn(seed + f), method="sigmoid", cv=3), xtr_ms, ytr, inner)
                        p_t = CalibratedClassifierCV(fn(seed), method="sigmoid", cv=3).fit(xtr_ms, ytr).predict_proba(xte_ms)[:, 1]
                        b_oof.append(p_o); b_test.append(p_t)
                    m_oof_mat = np.column_stack(b_oof)
                    m_test_mat = np.column_stack(b_test)
                    meta_oof_p = oof_prob(lambda f: RandomForestClassifier(n_estimators=200, max_depth=3, n_jobs=1, random_state=seed + f), m_oof_mat, ytr, inner)
                    meta_test_p = RandomForestClassifier(n_estimators=200, max_depth=3, n_jobs=1, random_state=seed).fit(m_oof_mat, ytr).predict_proba(m_test_mat)[:, 1]
                    model_oof["M4_RF_Meta_Hybrid_Reconstructed"] = meta_oof_p
                    model_test["M4_RF_Meta_Hybrid_Reconstructed"] = meta_test_p

            # Shared base learners for M5 and C1
            if "M5_Prev_4Model_Average" in models_to_run or "C1_QuantileBlend_Shrinkage" in models_to_run:
                et_grid = [{"max_features": mf, "min_samples_leaf": lf, "class_weight": cw}
                           for mf, lf, cw in product(("sqrt", 0.7), (1, 2, 4), ("balanced", "balanced_subsample"))]
                et_best = max(
                    ((average_precision_score(ytr, p), cfg, p)
                     for idx, cfg in enumerate(et_grid)
                     for p in [oof_prob(lambda f, c=cfg, i=idx: Pipeline([
                         ("imp", SimpleImputer(strategy="median")),
                         ("et", ExtraTreesClassifier(n_estimators=200, n_jobs=1, random_state=seed + i * 10 + f, **c))
                     ]), xtr, ytr, inner)]),
                    key=lambda t: t[0],
                )
                et_test_raw = Pipeline([("imp", SimpleImputer(strategy="median")),
                                        ("et", ExtraTreesClassifier(n_estimators=200, n_jobs=1, random_state=seed, **et_best[1]))]).fit(xtr, ytr).predict_proba(xte)[:, 1]
                et_oof_cal, et_test_cal = oof_sigmoid_cal(et_best[2], ytr, inner, et_test_raw)

                def make_hgb(s):
                    return Pipeline([("imp", SimpleImputer(strategy="median")),
                                     ("hgb", HistGradientBoostingClassifier(learning_rate=0.04, max_iter=250, max_leaf_nodes=9,
                                                                            min_samples_leaf=15, l2_regularization=2.0, random_state=s))])

                def make_xgb_reg(s):
                    return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.025, min_child_weight=3,
                                         subsample=0.85, colsample_bytree=0.85, gamma=0.10, reg_alpha=0.05, reg_lambda=2.0,
                                         objective="binary:logistic", eval_metric="logloss", n_jobs=1, random_state=s)

                hg_oof_raw = oof_prob(lambda f: make_hgb(seed + f), xtr, ytr, inner)
                hg_test_raw = make_hgb(seed).fit(xtr, ytr).predict_proba(xte)[:, 1]
                xgb_oof_raw = oof_prob(lambda f: make_xgb_reg(seed + f), xtr, ytr, inner)
                xgb_test_raw = make_xgb_reg(seed).fit(xtr, ytr).predict_proba(xte)[:, 1]

                if "M5_Prev_4Model_Average" in models_to_run:
                    lr_rob = lambda s: Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", RobustScaler()),
                                                 ("lr", LogisticRegression(C=0.3, class_weight="balanced", max_iter=3000, random_state=s))])
                    lr_oof_r = oof_prob(lambda f: lr_rob(seed + f), xtr, ytr, inner)
                    lr_test_r = lr_rob(seed).fit(xtr, ytr).predict_proba(xte)[:, 1]
                    model_oof["M5_Prev_4Model_Average"] = np.column_stack([et_oof_cal, lr_oof_r, hg_oof_raw, xgb_oof_raw]).mean(axis=1)
                    model_test["M5_Prev_4Model_Average"] = np.column_stack([et_test_cal, lr_test_r, hg_test_raw, xgb_test_raw]).mean(axis=1)

                if "C1_QuantileBlend_Shrinkage" in models_to_run:
                    nq = min(100, len(xtr))
                    q_best = max(
                        ((average_precision_score(ytr, p), c, l1, p)
                         for c, l1 in product((0.1, 0.3, 1.0), (0.0, 0.5))
                         for p in [oof_prob(lambda f, c=c, l1=l1: Pipeline([
                             ("imp", SimpleImputer(strategy="median")),
                             ("qt", QuantileTransformer(n_quantiles=nq, output_distribution="normal", random_state=seed + f)),
                             ("lr", LogisticRegression(penalty="elasticnet", solver="saga", C=c, l1_ratio=l1,
                                                       class_weight="balanced", max_iter=4000, random_state=seed + f)),
                         ]), xtr, ytr, inner)]),
                        key=lambda t: t[0],
                    )
                    q_test_raw = Pipeline([
                        ("imp", SimpleImputer(strategy="median")),
                        ("qt", QuantileTransformer(n_quantiles=nq, output_distribution="normal", random_state=seed)),
                        ("lr", LogisticRegression(penalty="elasticnet", solver="saga", C=q_best[1], l1_ratio=q_best[2],
                                                  class_weight="balanced", max_iter=4000, random_state=seed)),
                    ]).fit(xtr, ytr).predict_proba(xte)[:, 1]

                    q_oof_cal, q_test_cal = oof_sigmoid_cal(q_best[3], ytr, inner, q_test_raw)
                    hg_oof_cal, hg_test_cal = oof_sigmoid_cal(hg_oof_raw, ytr, inner, hg_test_raw)
                    xgb_oof_cal, xgb_test_cal = oof_sigmoid_cal(xgb_oof_raw, ytr, inner, xgb_test_raw)

                    c1_oof_mat = np.column_stack([et_oof_cal, q_oof_cal, hg_oof_cal, xgb_oof_cal])
                    c1_test_mat = np.column_stack([et_test_cal, q_test_cal, hg_test_cal, xgb_test_cal])

                    # Select shrinkage alpha on inner OOF; record true OOF meta predictions for threshold selection
                    cands = []
                    for alpha in CFG["candidate"]["shrinkage_alpha_grid"]:
                        blend_oof = np.full(len(ytr), np.nan)
                        for _, (itr, iva) in enumerate(inner, 1):
                            w = convex_blend_weights(c1_oof_mat[itr], ytr[itr], alpha)
                            blend_oof[iva] = c1_oof_mat[iva] @ w
                        cands.append((average_precision_score(ytr, blend_oof), -brier_score_loss(ytr, blend_oof), alpha, blend_oof))
                    best_c1 = max(cands, key=lambda t: (t[0], t[1]))
                    w_full = convex_blend_weights(c1_oof_mat, ytr, best_c1[2])
                    model_oof["C1_QuantileBlend_Shrinkage"] = best_c1[3]
                    model_test["C1_QuantileBlend_Shrinkage"] = np.clip(c1_test_mat @ w_full, EPS, 1 - EPS)

            for mname, p_te in model_test.items():
                thrs = thresholds_from_val(ytr, model_oof[mname])
                for rule, thr in thrs.items():
                    r = {"repeat": rep + 1, "fold": fold, "model": mname, "rule": rule}
                    r.update(compute_metrics(yte, p_te, thr))
                    rows.append(r)
                for pos, idx in enumerate(te):
                    oof_rows.append({"repeat": rep + 1, "fold": fold, "row": int(idx),
                                     "company": df.iloc[idx][name_col], "y_true": int(yte[pos]),
                                     "model": mname, "probability": float(p_te[pos])})
            print(f"[{'GRP' if use_groups else 'STR'}] rep={rep+1}/{n_rep} fold={fold}/{n_spl} done", flush=True)

    return pd.DataFrame(rows), pd.DataFrame(oof_rows)


def summarize_and_test(fold_df: pd.DataFrame, oof_df: pd.DataFrame, baseline: str = "M5_Prev_4Model_Average"):
    mcols = ["pr_auc", "roc_auc", "brier", "log_loss", "balanced_accuracy", "mcc",
             "weighted_f1", "precision_fraud", "recall_fraud", "specificity", "f1_fraud", "accuracy", "review_rate"]
    rep_df = fold_df.groupby(["repeat", "model", "rule"], as_index=False)[mcols].mean()
    # Threshold comparison table (all rules)
    thr_rows = []
    for (m, rule), g in rep_df.groupby(["model", "rule"]):
        rec = {"model": m, "rule": rule, "n_repeats": len(g)}
        for c in mcols:
            v = g[c].to_numpy(float)
            mu = float(v.mean()); sd = float(v.std(ddof=1))
            half = 1.96 * sd / np.sqrt(len(v))
            rec[f"{c}_mean"] = mu; rec[f"{c}_sd"] = sd; rec[f"{c}_ci95_low"] = mu - half; rec[f"{c}_ci95_high"] = mu + half
        thr_rows.append(rec)
    thr_comp = pd.DataFrame(thr_rows).sort_values(["rule", "pr_auc_mean"], ascending=[True, False])

    # Pooled OOF PR-AUC & ROC-AUC sensitivity check
    pooled = (oof_df.groupby(["repeat", "model"]).apply(
        lambda g: pd.Series({"pooled_pr_auc": average_precision_score(g.y_true, g.probability),
                             "pooled_roc_auc": roc_auc_score(g.y_true, g.probability)}), include_groups=False)
              .groupby("model").mean().reset_index())

    # Model comparison (at validation_balanced + fixed_0.50)
    mc = thr_comp[thr_comp["rule"] == "validation_balanced"].merge(pooled, on="model", how="left")

    # Statistical paired comparisons (C1 vs every competitor, and M5 vs competitors)
    stat_rows = []
    for ref in ("C1_QuantileBlend_Shrinkage", "M5_Prev_4Model_Average"):
        for rule in ("validation_balanced", "fixed_0.50"):
            sub = rep_df[rep_df["rule"] == rule]
            for comp in sorted(sub["model"].unique()):
                if comp == ref:
                    continue
                for metric in ("pr_auc", "roc_auc", "brier", "log_loss", "balanced_accuracy", "mcc", "weighted_f1"):
                    w = sub.pivot(index="repeat", columns="model", values=metric)
                    d = (w[ref] - w[comp]).dropna()
                    stat, pval = (np.nan, 1.0) if np.allclose(d, 0) else wilcoxon(d, alternative="two-sided")
                    stat_rows.append({"reference": ref, "comparator": comp, "rule": rule, "metric": metric,
                                      "n_repeats": len(d), "mean_delta_ref_minus_comp": float(d.mean()),
                                      "sd_delta": float(d.std(ddof=1)), "wilcoxon_stat": float(stat) if not np.isnan(stat) else np.nan,
                                      "p_value": float(pval)})
    stat_df = pd.DataFrame(stat_rows)
    stat_df["p_value_holm"] = np.nan
    for (_, _, _), idx in stat_df.groupby(["reference", "rule", "metric"]).groups.items():
        ord_p = stat_df.loc[idx, "p_value"].sort_values()
        adj = np.maximum.accumulate(np.minimum(ord_p.to_numpy() * np.arange(len(ord_p), 0, -1), 1.0))
        stat_df.loc[ord_p.index, "p_value_holm"] = adj
    return mc, thr_comp, stat_df


def main():
    t0 = time.time()
    df = pd.read_csv(CFG["dataset"], encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    name_col = df.columns[0]
    feats = [c for c in df.columns if c not in {name_col, "Class"}]
    x = df[feats].apply(pd.to_numeric, errors="coerce")
    y = df["Class"].astype(int).to_numpy()
    groups = build_locked_groups(df, name_col)

    all_models = {
        "M1_LogisticRegression", "M2_XGBoost_ManuscriptStyle", "M3_RandomForest_ManuscriptStyle",
        "M4_RF_Meta_Hybrid_Reconstructed", "M5_Prev_4Model_Average", "C1_QuantileBlend_Shrinkage",
    }
    fold_df, oof_df = run_suite(df, x, y, groups, use_groups=True, models_to_run=all_models)
    fold_df.to_csv(CODE_OUT / "locked_fold_results.csv", index=False, encoding="utf-8-sig")
    oof_df.to_csv(CODE_OUT / "locked_oof_predictions.csv", index=False, encoding="utf-8-sig")

    mc, thr_comp, stat_df = summarize_and_test(fold_df, oof_df)
    mc.to_csv(OUT / "MODEL_COMPARISON.csv", index=False, encoding="utf-8-sig")
    thr_comp.to_csv(OUT / "THRESHOLD_COMPARISON.csv", index=False, encoding="utf-8-sig")
    stat_df.to_csv(OUT / "STATISTICAL_COMPARISON.csv", index=False, encoding="utf-8-sig")

    # Stratified sensitivity analysis (clearly labelled non-group-disjoint)
    sens_models = {"M2_XGBoost_ManuscriptStyle", "M4_RF_Meta_Hybrid_Reconstructed",
                   "M5_Prev_4Model_Average", "C1_QuantileBlend_Shrinkage"}
    s_fold, s_oof = run_suite(df, x, y, groups, use_groups=False, models_to_run=sens_models)
    s_fold.to_csv(CODE_OUT / "sensitivity_fold_results.csv", index=False, encoding="utf-8-sig")
    s_mc, s_thr, _ = summarize_and_test(s_fold, s_oof)
    s_mc.to_csv(CODE_OUT / "sensitivity_model_comparison.csv", index=False, encoding="utf-8-sig")

    exec_log = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "python": platform.python_version(),
        "os": platform.platform(),
        "packages": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                     "scikit_learn": sklearn.__version__, "xgboost": xgboost.__version__},
        "config": CFG,
        "n_unique_groups": int(len(np.unique(groups))),
        "forced_duplicate_clusters": {"46_47": "DUP_CLUSTER::46_47", "300_301": "DUP_CLUSTER::300_301"},
    }
    (OUT / "execution_log.json").write_text(json.dumps(exec_log, indent=2), encoding="utf-8")
    print("DONE in", exec_log["elapsed_seconds"], "s")
    print(mc[["model", "pr_auc_mean", "roc_auc_mean", "brier_mean", "log_loss_mean",
              "balanced_accuracy_mean", "mcc_mean", "weighted_f1_mean", "pooled_pr_auc"]].round(4).to_string())


if __name__ == "__main__":
    main()

