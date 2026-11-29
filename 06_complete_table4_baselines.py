"""Run the remaining 3 Table 4 baselines (GradientBoosting, BaggedTrees, SVM-RBF)
on the exact same 10x5 locked folds and merge with M1..M5 + C1 into COMPLETE_TABLE4_LOCKED_10x5.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(r"C:\research\Ayse")
OUT = ROOT / "antigravity_review"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT / "code"))

import numpy as np
import pandas as pd
from sklearn.ensemble import BaggingClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Reuse exact helpers from 05_run_locked_evaluation
import importlib.util
spec = importlib.util.spec_from_file_location("locked_eval", OUT / "code" / "05_run_locked_evaluation.py")
le = importlib.util.module_from_spec(spec)
spec.loader.exec_module(le)

CFG = json.loads((OUT / "candidate_config.json").read_text(encoding="utf-8"))
df = pd.read_csv(CFG["dataset"], encoding="utf-8-sig")
df.columns = [c.strip() for c in df.columns]
name_col = df.columns[0]
feats = [c for c in df.columns if c not in {name_col, "Class"}]
x = df[feats].apply(pd.to_numeric, errors="coerce")
y = df["Class"].astype(int).to_numpy()
groups = le.build_locked_groups(df, name_col)

n_rep = CFG["outer_cv"]["n_repeats"]
n_spl = CFG["outer_cv"]["n_splits"]
base_seed = CFG["outer_cv"]["base_seed"]

rows = []
for rep in range(n_rep):
    outer = StratifiedGroupKFold(n_splits=n_spl, shuffle=True, random_state=base_seed + rep)
    for fold, (tr, te) in enumerate(outer.split(x, y, groups), 1):
        seed = base_seed + rep * 100 + fold
        xtr, xte, ytr, yte = x.iloc[tr], x.iloc[te], y[tr], y[te]
        gtr = groups[tr]
        inner = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed).split(xtr, ytr, gtr))
        sel = le.corr_fs_fit(xtr, ytr)
        st = le.iqr_scale_fit(xtr[sel])
        xtr_ms = le.iqr_scale_apply(xtr[sel], st)
        xte_ms = le.iqr_scale_apply(xte[sel], st)

        factories = {
            "B1_GradientBoosting_ManuscriptStyle": lambda s: GradientBoostingClassifier(random_state=s),
            "B2_BaggedTrees_ManuscriptStyle": lambda s: BaggingClassifier(
                estimator=DecisionTreeClassifier(random_state=s), n_estimators=25, n_jobs=1, random_state=s
            ),
            "B3_SVM_RBF_ManuscriptStyle": lambda s: SVC(
                kernel="rbf", probability=True, random_state=s
            ),
        }
        for mname, fn in factories.items():
            p_oof = le.oof_prob(lambda f, fn=fn: fn(seed + f), xtr_ms, ytr, inner)
            p_te = fn(seed).fit(xtr_ms, ytr).predict_proba(xte_ms)[:, 1]
            thrs = le.thresholds_from_val(ytr, p_oof)
            for rule, thr in thrs.items():
                r = {"repeat": rep + 1, "fold": fold, "model": mname, "rule": rule}
                r.update(le.compute_metrics(yte, p_te, thr))
                rows.append(r)

b_fold = pd.DataFrame(rows)
b_fold.to_csv(OUT / "locked_outputs" / "table4_extra_baselines_fold_results.csv", index=False, encoding="utf-8-sig")

# Combine with existing locked_fold_results.csv and compute full Table 4 metrics
orig_fold = pd.read_csv(OUT / "locked_outputs" / "locked_fold_results.csv")
all_fold = pd.concat([orig_fold, b_fold], ignore_index=True)

def weighted_prec(r):
    tp, tn, fp, fn = r.tp, r.tn, r.fp, r.fn
    n1, n0 = tp + fn, tn + fp
    p1 = tp / (tp + fp) if (tp + fp) else 0.0
    p0 = tn / (tn + fn) if (tn + fn) else 0.0
    return (n1 * p1 + n0 * p0) / (n1 + n0)

all_fold["weighted_precision"] = all_fold.apply(weighted_prec, axis=1)
mcols = ["pr_auc", "roc_auc", "brier", "log_loss", "balanced_accuracy", "mcc",
         "accuracy", "weighted_precision", "weighted_f1", "precision_fraud", "recall_fraud", "specificity"]
rep_df = all_fold.groupby(["repeat", "model", "rule"], as_index=False)[mcols].mean()
summ = rep_df.groupby(["model", "rule"], as_index=False)[mcols].mean()
summ["weighted_recall"] = summ["accuracy"]
summ.to_csv(OUT / "COMPLETE_TABLE4_LOCKED_10x5.csv", index=False, encoding="utf-8-sig")

for rule in ("fixed_0.50", "validation_balanced"):
    print(f"\n=== COMPLETE TABLE 4 ({rule}) ===")
    s = summ[summ.rule == rule].sort_values("pr_auc", ascending=False).copy()
    for c in ["accuracy", "weighted_precision", "weighted_recall", "weighted_f1"]:
        s[c] = (s[c] * 100).round(2)
    for c in ["pr_auc", "roc_auc", "balanced_accuracy", "mcc"]:
        s[c] = s[c].round(4)
    print(s[["model", "accuracy", "weighted_precision", "weighted_recall", "weighted_f1",
             "pr_auc", "roc_auc", "balanced_accuracy", "mcc"]].to_string(index=False))

