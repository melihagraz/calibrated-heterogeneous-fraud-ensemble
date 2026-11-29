"""Reproduce / verify previously reported results from stored artefacts.

1. Recompute fold-level probability metrics from stored OOF predictions and compare
   with stored fold_results.csv (checks reporting arithmetic).
2. Derive accuracy and weighted F1 from stored confusion counts.
3. Regenerate the outer splits (StratifiedGroupKFold, seeds 42..44, exact-name groups)
   and compare with the stored fold assignments.
4. Recompute the 0.333 / 0.500 / cross-fitted threshold results for the 10-repeat
   Extra Trees OOF file.
5. Recompute manuscript-reported weighted metrics from the confusion matrices and
   compute the most favourable exact McNemar test that the counts allow.

Nothing in C:/research/Ayse outside antigravity_review is written.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(r"C:\research\Ayse")
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from hile1_kume_stacking_deneyi import build_company_groups  # read-only import
from reviewer_revision_analysis import threshold_evaluation, repeat_level_summary  # read-only import

OUT = ROOT / "antigravity_review" / "reproduction_outputs"
OUT.mkdir(parents=True, exist_ok=True)
RO = ROOT / "revision_outputs"
DIRS = ["improvement_full", "improvement_v2_full", "improvement_v3_full", "residual_meta_full",
        "residual_meta_xgb_full", "accuracy_threshold_full", "catboost_meta_full"]


def weighted_from_counts(tp, tn, fp, fn):
    n1, n0 = tp + fn, tn + fp
    p1 = tp / (tp + fp) if tp + fp else 0.0
    r1 = tp / n1 if n1 else 0.0
    f1_1 = 2 * p1 * r1 / (p1 + r1) if p1 + r1 else 0.0
    p0 = tn / (tn + fn) if tn + fn else 0.0
    r0 = tn / n0 if n0 else 0.0
    f1_0 = 2 * p0 * r0 / (p0 + r0) if p0 + r0 else 0.0
    n = n0 + n1
    return {"accuracy": (tp + tn) / n,
            "weighted_precision": (n1 * p1 + n0 * p0) / n,
            "weighted_recall": (n1 * r1 + n0 * r0) / n,
            "weighted_f1": (n1 * f1_1 + n0 * f1_0) / n}


report: dict = {}
summary_rows = []
for d in DIRS:
    fr = pd.read_csv(RO / d / "fold_results.csv", encoding="utf-8-sig")
    oof = pd.read_csv(RO / d / "oof_predictions.csv", encoding="utf-8-sig")
    # 1. recompute probability metrics
    rec = []
    for (r, f, m), g in oof.groupby(["repeat", "fold", "model"]):
        y, p = g.y_true.to_numpy(int), g.probability.to_numpy(float)
        rec.append({"repeat": r, "fold": f, "model": m, "roc_auc_re": roc_auc_score(y, p),
                    "pr_auc_re": average_precision_score(y, p), "brier_re": brier_score_loss(y, p),
                    "log_loss_re": log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1])})
    rec = pd.DataFrame(rec)
    mg = fr.merge(rec, on=["repeat", "fold", "model"])
    diffs = {k: float((mg[k] - mg[k + "_re"]).abs().max()) for k in ["roc_auc", "pr_auc", "brier", "log_loss"]}
    # 2. accuracy / weighted metrics from counts
    w = pd.DataFrame([weighted_from_counts(*row) for row in fr[["tp", "tn", "fp", "fn"]].to_numpy()])
    fr = pd.concat([fr.reset_index(drop=True), w], axis=1)
    cols = ["roc_auc", "pr_auc", "brier", "log_loss", "accuracy", "weighted_f1", "weighted_precision",
            "balanced_accuracy", "mcc", "recall", "specificity", "precision", "f1", "review_rate"]
    rep = fr.groupby(["repeat", "model", "rule"], as_index=False)[cols].mean()
    summ = rep.groupby(["model", "rule"])[cols].mean().reset_index()
    summ.insert(0, "source_dir", d)
    summary_rows.append(summ)
    # pooled (per repeat, then averaged) PR-AUC as a sensitivity check on metric averaging
    pooled = (oof.groupby(["repeat", "model"]).apply(
        lambda g: pd.Series({"pooled_pr_auc": average_precision_score(g.y_true, g.probability),
                             "pooled_roc_auc": roc_auc_score(g.y_true, g.probability)}), include_groups=False)
              .groupby("model").mean())
    # 3. split regeneration
    df = pd.read_csv(ROOT / "ikincihile_tum.csv", encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    groups, _ = build_company_groups(df, df.columns[0])
    y = df["Class"].astype(int).to_numpy()
    x = df.drop(columns=[df.columns[0], "Class"])
    stored = oof[oof.model == oof.model.iloc[0]]
    match = True
    for r in sorted(stored.repeat.unique()):
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42 + (r - 1))
        for f, (_, te) in enumerate(sgkf.split(x, y, groups.to_numpy()), 1):
            s = set(stored[(stored.repeat == r) & (stored.fold == f)].row)
            match &= (s == set(te))
    report[d] = {"max_abs_diff_stored_vs_recomputed": diffs, "splits_regenerated_identically": bool(match),
                 "n_repeats": int(fr.repeat.nunique()), "n_folds": int(fr.fold.nunique()),
                 "pooled_metrics": pooled.round(4).to_dict()}

summary = pd.concat(summary_rows, ignore_index=True)
summary.to_csv(OUT / "existing_results_recomputed.csv", index=False, encoding="utf-8-sig")

# Verification of specific claims in the task brief / prior reports
def get(d, m, rule, col):
    s = summary[(summary.source_dir == d) & (summary.model == m) & (summary.rule == rule)]
    return float(s[col].iloc[0]) if len(s) else float("nan")

claims = [
    ("4-model avg ROC-AUC", 0.7329, get("residual_meta_xgb_full", "simple_average", "fixed_0.5", "roc_auc")),
    ("4-model avg PR-AUC", 0.6148, get("residual_meta_xgb_full", "simple_average", "fixed_0.5", "pr_auc")),
    ("4-model avg Brier", 0.1894, get("residual_meta_xgb_full", "simple_average", "fixed_0.5", "brier")),
    ("4-model avg log loss", 0.5644, get("residual_meta_xgb_full", "simple_average", "fixed_0.5", "log_loss")),
    ("4-model avg accuracy (val-accuracy thr)", 0.7156, get("accuracy_threshold_full", "simple_average", "validation_accuracy", "accuracy")),
    ("4-model avg weighted F1 (val-accuracy thr)", 0.6933, get("accuracy_threshold_full", "simple_average", "validation_accuracy", "weighted_f1")),
    ("5-model (CatBoost) ROC-AUC", 0.7323, get("catboost_meta_full", "simple_average", "fixed_0.5", "roc_auc")),
    ("5-model (CatBoost) PR-AUC", 0.6101, get("catboost_meta_full", "simple_average", "fixed_0.5", "pr_auc")),
    ("5-model (CatBoost) Brier", 0.1903, get("catboost_meta_full", "simple_average", "fixed_0.5", "brier")),
    ("5-model (CatBoost) log loss", 0.5656, get("catboost_meta_full", "simple_average", "fixed_0.5", "log_loss")),
    ("5-model (CatBoost) accuracy", 0.7148, get("catboost_meta_full", "simple_average", "validation_accuracy", "accuracy")),
    ("Residual meta accuracy", 0.7207, get("accuracy_threshold_full", "residual_shrinkage_meta", "validation_accuracy", "accuracy")),
    ("Residual meta weighted F1", 0.7046, get("accuracy_threshold_full", "residual_shrinkage_meta", "validation_accuracy", "weighted_f1")),
]

# 4. threshold analysis of the 10-repeat ET OOF file
oof10 = pd.read_csv(ROOT / "hile2_prototip_oof_tahminler.csv", encoding="utf-8-sig")
et = oof10[oof10.model == "M0_global_extra_trees"]
thr_fold = threshold_evaluation(et)
_, thr_sum = repeat_level_summary(thr_fold)
def tget(rule, metric):
    return float(thr_sum[(thr_sum.rule == rule) & (thr_sum.metric == metric)]["mean"].iloc[0])
claims += [
    ("ET thr 0.333 recall", 0.8440, tget("prevalence_0.333", "recall_fraud")),
    ("ET thr 0.333 specificity", 0.4336, tget("prevalence_0.333", "specificity")),
    ("ET thr 0.500 recall", 0.4367, tget("fixed_0.500", "recall_fraud")),
    ("ET thr 0.500 specificity", 0.8578, tget("fixed_0.500", "specificity")),
    ("ET cross-fitted recall", 0.6307, tget("cross_fitted_validation", "recall_fraud")),
    ("ET cross-fitted specificity", 0.7040, tget("cross_fitted_validation", "specificity")),
]
cl = pd.DataFrame(claims, columns=["claim", "reported", "recomputed"])
cl["abs_diff"] = (cl.reported - cl.recomputed).abs()
cl["verified_at_4dp"] = cl.abs_diff < 6e-5
cl.to_csv(OUT / "claim_verification.csv", index=False, encoding="utf-8-sig")

# 5. Manuscript arithmetic from confusion matrices
ms = {"XGBoost (manuscript)": dict(tp=24, fn=21, fp=16, tn=74),
      "RF meta-hybrid (manuscript)": dict(tp=34, fn=11, fp=21, tn=69),
      "Table 3 correlation-FS row (implied)": dict(tp=29, fn=16, fp=21, tn=69)}
ms_rows = []
for k, c in ms.items():
    w = weighted_from_counts(c["tp"], c["tn"], c["fp"], c["fn"])
    prec = c["tp"] / (c["tp"] + c["fp"]); rec = c["tp"] / (c["tp"] + c["fn"]); spec = c["tn"] / (c["tn"] + c["fp"])
    mcc_num = c["tp"] * c["tn"] - c["fp"] * c["fn"]
    mcc_den = np.sqrt((c["tp"] + c["fp"]) * (c["tp"] + c["fn"]) * (c["tn"] + c["fp"]) * (c["tn"] + c["fn"]))
    acc_ci = binomtest(c["tp"] + c["tn"], 135).proportion_ci(method="wilson")
    ms_rows.append({"model": k, **c, **w, "fraud_precision": prec, "fraud_recall": rec, "specificity": spec,
                    "fraud_f1": 2 * prec * rec / (prec + rec), "balanced_accuracy": (rec + spec) / 2,
                    "mcc": mcc_num / mcc_den, "accuracy_wilson95_low": acc_ci.low, "accuracy_wilson95_high": acc_ci.high})
pd.DataFrame(ms_rows).to_csv(OUT / "manuscript_confusion_arithmetic.csv", index=False, encoding="utf-8-sig")
# Most favourable McNemar: hybrid fixes >=10 fraud errors, introduces >=5 normal errors.
best_case = binomtest(5, 15, 0.5).pvalue
report["manuscript_mcnemar_most_favourable_exact_p"] = float(best_case)
report["claims"] = cl.round(4).to_dict(orient="records")
(OUT / "reproduction_summary.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
print(cl.round(4).to_string())
print(json.dumps({k: v for k, v in report.items() if k != "claims"}, indent=1, default=str))
print(pd.DataFrame(ms_rows).round(4).to_string())

