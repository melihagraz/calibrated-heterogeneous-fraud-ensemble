"""Generate proposed_firm_mapping_schema.csv for unresolved entity & manipulation fields."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
ROOT = Path(r"C:\research\Ayse")
sys.path.insert(0, str(ROOT))
import pandas as pd
from hile1_kume_stacking_deneyi import build_company_groups

df = pd.read_csv(ROOT / "ikincihile_tum.csv", encoding="utf-8-sig")
df.columns = [c.strip() for c in df.columns]
name = df.columns[0]
groups, audit = build_company_groups(df, name)

schema = pd.DataFrame({
    "row_index": audit["row"],
    "raw_label": audit["source_name"],
    "class": audit["class"],
    "current_conservative_group": groups,
    "exact_name_match_status": audit["status"],
    "best_fuzzy_candidate_do_not_auto_accept": audit["matched_clean_name"],
    "fuzzy_similarity": audit["similarity"].round(4),
    "required_firm_id": "<MISSING_FROM_SOURCE>",
    "required_fiscal_period": "<MISSING_FROM_SOURCE>",
    "required_source_normal_row_id": "<MISSING_FROM_SOURCE>",
    "required_original_ppe": "<MISSING_FOR_CLASS_1>" ,
    "required_manipulated_ppe": "<MISSING_FOR_CLASS_1>",
    "required_depreciation_adjustment": "<MISSING_FOR_CLASS_1>",
    "required_manipulation_intensity_pct": "<MISSING_FOR_CLASS_1>",
    "audit_note": ""
})
schema.loc[schema["class"] == 0, ["required_original_ppe", "required_manipulated_ppe",
    "required_depreciation_adjustment", "required_manipulation_intensity_pct"]] = "N/A (unmodified)"
schema.loc[schema["row_index"].isin([46, 47]), "audit_note"] = "EXACT_DUPLICATE_21_OF_21_RATIOS_WITH_ROW_46_OR_47"
schema.loc[schema["row_index"].isin([300, 301]), "audit_note"] = "NEAR_DUPLICATE_20_OF_21_RATIOS_WITH_ROW_300_OR_301"
schema.to_csv(ROOT / "antigravity_review" / "proposed_firm_mapping_schema.csv", index=False, encoding="utf-8-sig")
print("Wrote proposed_firm_mapping_schema.csv with", len(schema), "rows")

