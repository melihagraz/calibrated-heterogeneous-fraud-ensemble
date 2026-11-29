"""Read-only data audit for the two fraud-simulation datasets.

Outputs (written only to antigravity_review/audit_outputs):
  data_profile_<ds>.csv, name_token_by_class_<ds>.csv, exact_duplicates_<ds>.csv,
  feature_equality_pairs_<ds>.csv, nearest_neighbour_<ds>.csv, audit_summary.json
No input file is modified.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\research\Ayse")
OUT = ROOT / "antigravity_review" / "audit_outputs"
OUT.mkdir(parents=True, exist_ok=True)
DATASETS = {"ds2_depreciation": ROOT / "ikincihile_tum.csv", "ds1_first": ROOT / "birincihile_tum.csv"}


def load(path: Path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    name = df.columns[0]
    feats = [c for c in df.columns if c not in {name, "Class"}]
    x = df[feats].apply(pd.to_numeric, errors="coerce")
    return df, name, feats, x


def ascii_upper(s: str) -> str:
    s = str(s).upper().replace("İ", "I")
    s = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def name_tokens(raw: str) -> dict:
    t = ascii_upper(raw).strip()
    year = re.search(r"(?<!\d)(2019|2020|2021|2022|2023|2024)(?!\d)", t)
    return {
        "has_H_prefix": bool(re.match(r"^H[\s\-_]", t)),
        "year_token": year.group(1) if year else "none",
        "starts_with_year": bool(re.match(r"^(H[\s\-_]*)?(19|20)\d{2}", t)),
    }


def base_name(raw: str) -> str:
    t = ascii_upper(raw)
    t = re.sub(r"^H[\s\-_]*", "", t)
    t = re.sub(r"^(19|20)\d{2}[\s\-_]*", "", t)
    return re.sub(r"[^A-Z0-9]+", "", t)


summary: dict = {}
for tag, path in DATASETS.items():
    df, name, feats, x = load(path)
    y = df["Class"].astype(int).to_numpy()
    s: dict = {
        "file": str(path), "n_rows": int(len(df)), "n_features": len(feats),
        "class_counts": {str(k): int(v) for k, v in pd.Series(y).value_counts().sort_index().items()},
        "n_missing_cells": int(x.isna().sum().sum()),
        "non_numeric_cells_coerced": int((x.isna() & df[feats].notna()).sum().sum()),
        "duplicate_names": int(df[name].duplicated().sum()),
        "features": feats,
    }
    # Profile
    prof = x.describe().T
    prof["n_unique"] = x.nunique()
    prof["share_zero"] = (x == 0).mean()
    prof.to_csv(OUT / f"data_profile_{tag}.csv", encoding="utf-8-sig")

    # Name tokens by class (possible confound: period encoded in name)
    tok = pd.DataFrame([name_tokens(v) for v in df[name]])
    tok["Class"] = y
    ct = pd.crosstab([tok["year_token"]], tok["Class"]).rename(columns={0: "normal", 1: "manipulated"})
    ct.to_csv(OUT / f"name_token_by_class_{tag}.csv", encoding="utf-8-sig")
    s["year_token_by_class"] = {str(k): {str(c): int(v) for c, v in row.items()} for k, row in ct.iterrows()}
    s["H_prefix_by_class"] = {str(k): int(v) for k, v in tok.groupby("Class")["has_H_prefix"].sum().items()}

    # Base-name overlap between classes (exact normalized base name only)
    bn = df[name].map(base_name)
    clean_names = set(bn[y == 0]); fraud_names = bn[y == 1]
    s["fraud_rows_with_exact_base_name_in_normal"] = int(fraud_names.isin(clean_names).sum())
    s["distinct_base_names"] = int(bn.nunique())
    s["base_names_appearing_more_than_once"] = int((bn.value_counts() > 1).sum())

    # Exact duplicate feature vectors
    rounded = x.round(10)
    dup_mask = rounded.duplicated(keep=False)
    keys = [ "|".join(map(str, r)) for r in rounded[dup_mask].to_numpy() ]
    dups = df.loc[dup_mask, [name, "Class"]].copy()
    dups["key"] = keys
    dups.to_csv(OUT / f"exact_duplicates_{tag}.csv", index=False, encoding="utf-8-sig")
    s["rows_in_exact_duplicate_feature_vectors"] = int(dup_mask.sum())

    # Pairwise count of exactly equal feature values (evidence of copy/manipulation pairs).
    # A depreciation manipulation leaves balance-sheet liquidity ratios unchanged, so a
    # manipulated copy of a statement in the data would share many identical ratio values.
    arr = x.to_numpy(float)
    eq = np.zeros((len(df), len(df)), dtype=np.int16)
    for j in range(arr.shape[1]):
        col = arr[:, j]
        nz = ~np.isclose(col, 0.0)  # ignore trivial zero equalities
        same = np.isclose(col[:, None], col[None, :], rtol=0, atol=1e-9) & nz[:, None] & nz[None, :]
        eq += same.astype(np.int16)
    np.fill_diagonal(eq, 0)
    rows = []
    for i in range(len(df)):
        j = int(eq[i].argmax())
        rows.append({"row": i, "name": df.at[i, name], "class": int(y[i]),
                     "best_partner_row": j, "best_partner_name": df.at[j, name],
                     "best_partner_class": int(y[j]), "n_equal_nonzero_features": int(eq[i, j]),
                     "same_base_name": base_name(df.at[i, name]) == base_name(df.at[j, name])})
    pairs = pd.DataFrame(rows)
    pairs.to_csv(OUT / f"feature_equality_pairs_{tag}.csv", index=False, encoding="utf-8-sig")
    fr = pairs[pairs["class"] == 1]
    s["fraud_best_partner_equal_features_distribution"] = {
        str(k): int(v) for k, v in fr["n_equal_nonzero_features"].value_counts().sort_index().items()}
    s["fraud_rows_with_>=5_equal_features_to_a_normal_row"] = int(
        ((fr["n_equal_nonzero_features"] >= 5) & (fr["best_partner_class"] == 0)).sum())
    s["normal_rows_best_partner_equal_features_distribution"] = {
        str(k): int(v) for k, v in pairs[pairs["class"] == 0]["n_equal_nonzero_features"].value_counts().sort_index().items()}

    # Nearest neighbour in rank (quantile) space: are manipulated rows near-copies of normal rows?
    ranks = x.rank(pct=True).to_numpy()
    d = np.sqrt(((ranks[:, None, :] - ranks[None, :, :]) ** 2).mean(axis=2))
    np.fill_diagonal(d, np.inf)
    nn = d.argmin(axis=1)
    nnd = d.min(axis=1)
    nnf = pd.DataFrame({"row": np.arange(len(df)), "name": df[name], "class": y,
                        "nn_row": nn, "nn_name": df[name].to_numpy()[nn], "nn_class": y[nn],
                        "nn_rank_rmse": nnd})
    nnf.to_csv(OUT / f"nearest_neighbour_{tag}.csv", index=False, encoding="utf-8-sig")
    s["nn_rank_rmse_quantiles"] = {q: float(np.quantile(nnd, q)) for q in (0.01, 0.05, 0.5)}
    s["rows_with_nn_rank_rmse_below_0.02"] = int((nnd < 0.02).sum())
    s["nn_same_class_rate"] = float((y[nn] == y).mean())

    # Near-identical features (redundancy)
    corr = x.corr(method="spearman").abs()
    hi = [(a, b, float(corr.loc[a, b])) for i, a in enumerate(feats) for b in feats[i + 1:] if corr.loc[a, b] > 0.95]
    s["feature_pairs_spearman_gt_0.95"] = hi
    # Univariate signal (AUC per feature) to flag any single near-perfect separator (target leakage)
    from sklearn.metrics import roc_auc_score
    aucs = {f: float(max(roc_auc_score(y, x[f].fillna(x[f].median())), 1 - roc_auc_score(y, x[f].fillna(x[f].median())))) for f in feats}
    s["univariate_auc_top5"] = dict(sorted(aucs.items(), key=lambda kv: -kv[1])[:5])
    s["max_univariate_auc"] = max(aucs.values())
    summary[tag] = s

(OUT / "audit_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(summary, indent=1, ensure_ascii=False))

