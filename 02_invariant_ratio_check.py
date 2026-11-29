"""Targeted check: are manipulated rows copies of normal rows in the same file?

Depreciation understatement changes depreciation expense, operating/net profit, net
PPE, total assets and equity. It should NOT change pure liquidity ratios whose numerator
and denominator are current-asset / short-term-liability items. If the original
statement of a manipulated row were present among the normal rows, these invariant
ratios would coincide (up to 4-dp rounding). This script measures the closest match.
Read-only on inputs; writes audit_outputs/invariant_ratio_match_ds2.csv.
"""
from pathlib import Path
import re, unicodedata
import numpy as np
import pandas as pd

ROOT = Path(r"C:\research\Ayse")
OUT = ROOT / "antigravity_review" / "audit_outputs"
df = pd.read_csv(ROOT / "ikincihile_tum.csv", encoding="utf-8-sig")
df.columns = [c.strip() for c in df.columns]
name = df.columns[0]
INVARIANT = ["T.DÖN.V/ TKVY", "T.DÖN.V-Stok/ TKVY", "NAKİT/ TKVY"]  # liquidity ratios
x = df[INVARIANT].to_numpy(float)
y = df["Class"].to_numpy(int)


def base(s):
    t = str(s).upper().replace("İ", "I")
    t = "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c))
    t = re.sub(r"^H[\s\-_]*", "", t); t = re.sub(r"^(19|20)\d{2}[\s\-_]*", "", t)
    return re.sub(r"[^A-Z0-9]+", "", t)


def yr(s):
    m = re.search(r"(?<!\d)(2019|2020|2021|2022|2023|2024)(?!\d)", str(s))
    return m.group(1) if m else "none"


norm_idx = np.where(y == 0)[0]
rows = []
for i in np.where(y == 1)[0]:
    rel = np.abs(x[norm_idx] - x[i]) / np.maximum(np.abs(x[i]), 1e-4)
    worst = rel.max(axis=1)
    j = norm_idx[worst.argmin()]
    same_name = [k for k in norm_idx if base(df.at[k, name]) == base(df.at[i, name])]
    rows.append({
        "fraud_row": i, "fraud_name": df.at[i, name], "fraud_year_token": yr(df.at[i, name]),
        "closest_normal_row_on_invariant_ratios": j, "closest_normal_name": df.at[j, name],
        "max_relative_diff_invariant": float(worst.min()),
        "exact_name_match_normal_rows": "|".join(map(str, same_name)),
        "exact_name_match_year_tokens": "|".join(yr(df.at[k, name]) for k in same_name),
        "invariant_max_rel_diff_vs_name_match": "|".join(
            f"{(np.abs(x[k]-x[i])/np.maximum(np.abs(x[i]),1e-4)).max():.3f}" for k in same_name),
    })
r = pd.DataFrame(rows)
r.to_csv(OUT / "invariant_ratio_match_ds2.csv", index=False, encoding="utf-8-sig")
print("fraud rows whose 3 invariant liquidity ratios match some normal row within 0.1%:",
      int((r.max_relative_diff_invariant < 1e-3).sum()))
print("within 1%:", int((r.max_relative_diff_invariant < 1e-2).sum()))
print("quantiles of closest max-rel-diff:", r.max_relative_diff_invariant.quantile([.01, .05, .25, .5]).round(4).to_dict())
# Robustness: even if the manipulation also adjusted a current liability (e.g. tax
# payable), the STL-free quotients below are invariant: (CA-Inv)/CA and Cash/CA.
cur = df["T.DÖN.V/ TKVY"].to_numpy(float)
q = np.column_stack([df["T.DÖN.V-Stok/ TKVY"].to_numpy(float) / np.where(cur == 0, np.nan, cur),
                     df["NAKİT/ TKVY"].to_numpy(float) / np.where(cur == 0, np.nan, cur)])
best = []
for i in np.where(y == 1)[0]:
    d = np.nanmax(np.abs(q[norm_idx] - q[i]), axis=1)  # absolute diff of shares in [0,1]
    best.append(np.nanmin(d))
best = np.array(best)
r["stl_free_min_abs_diff"] = best
r.to_csv(OUT / "invariant_ratio_match_ds2.csv", index=False, encoding="utf-8-sig")
print("STL-free check: fraud rows with a normal row matching both shares within 0.0005:", int((best < 5e-4).sum()),
      "| within 0.002:", int((best < 2e-3).sum()), "| median closest:", round(float(np.median(best)), 4))
# reference: same statistic for normal rows vs other normal rows (chance coincidence level)
ref = []
for i in norm_idx:
    others = norm_idx[norm_idx != i]
    ref.append(np.nanmin(np.nanmax(np.abs(q[others] - q[i]), axis=1)))
ref = np.array(ref)
print("reference normal-vs-normal: within 0.0005:", int((ref < 5e-4).sum()), "| within 0.002:", int((ref < 2e-3).sum()))
nm = r[r.exact_name_match_normal_rows != ""]
print("fraud rows with exact name match:", len(nm))
print(nm[["fraud_name", "fraud_year_token", "exact_name_match_year_tokens", "invariant_max_rel_diff_vs_name_match"]].to_string())

