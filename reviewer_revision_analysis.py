from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import (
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


EPS = 1e-7


def classification_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision_fraud": precision_score(y, pred, zero_division=0),
        "recall_fraud": recall_score(y, pred, zero_division=0),
        "f1_fraud": f1_score(y, pred, zero_division=0),
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "mcc": matthews_corrcoef(y, pred),
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1]),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "predicted_positive_rate": float(pred.mean()),
    }


def best_validation_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Choose a balanced-accuracy threshold without using the held-out fold."""
    candidates = np.unique(np.r_[np.linspace(0.05, 0.95, 91), p])
    scored = []
    for threshold in candidates:
        pred = p >= threshold
        score = balanced_accuracy_score(y, pred)
        # Stable tie-break: prefer the threshold closest to 0.5.
        scored.append((score, -abs(float(threshold) - 0.5), float(threshold)))
    return max(scored)[2]


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    ids = np.minimum(np.digitize(p, edges[1:-1], right=True), bins - 1)
    value = 0.0
    for bin_id in range(bins):
        mask = ids == bin_id
        if mask.any():
            value += mask.mean() * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(value)


def calibration_table(frame: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    rows = []
    for (repeat, model), group in frame.groupby(["repeat", "model"]):
        y = group["y_true"].to_numpy(int)
        p = group["probability"].to_numpy(float)
        edges = np.linspace(0.0, 1.0, bins + 1)
        ids = np.minimum(np.digitize(p, edges[1:-1], right=True), bins - 1)
        for bin_id in range(bins):
            mask = ids == bin_id
            if not mask.any():
                continue
            rows.append({
                "repeat": repeat, "model": model, "bin": bin_id + 1,
                "n": int(mask.sum()), "mean_probability": float(p[mask].mean()),
                "observed_rate": float(y[mask].mean()),
            })
    return pd.DataFrame(rows)


def threshold_evaluation(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (repeat, fold, model), test in frame.groupby(["repeat", "fold", "model"]):
        other = frame[
            (frame["repeat"] == repeat)
            & (frame["model"] == model)
            & (frame["fold"] != fold)
        ]
        validation_threshold = best_validation_threshold(
            other["y_true"].to_numpy(int), other["probability"].to_numpy(float)
        )
        for rule, threshold in (
            ("fixed_0.500", 0.5),
            ("prevalence_0.333", 1 / 3),
            ("cross_fitted_validation", validation_threshold),
        ):
            row = {"repeat": repeat, "fold": fold, "model": model, "rule": rule}
            row.update(classification_metrics(
                test["y_true"].to_numpy(int), test["probability"].to_numpy(float), threshold
            ))
            rows.append(row)
    return pd.DataFrame(rows)


def repeat_level_summary(fold_results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_cols = [
        "precision_fraud", "recall_fraud", "f1_fraud", "specificity",
        "balanced_accuracy", "mcc", "roc_auc", "pr_auc", "brier", "log_loss",
        "predicted_positive_rate",
    ]
    repeat_values = fold_results.groupby(["repeat", "model", "rule"], as_index=False)[metric_cols].mean()
    rows = []
    for (model, rule), group in repeat_values.groupby(["model", "rule"]):
        for metric in metric_cols:
            values = group[metric].dropna().to_numpy(float)
            mean = float(values.mean())
            if len(values) > 1:
                half = 1.96 * float(values.std(ddof=1)) / np.sqrt(len(values))
            else:
                half = np.nan
            rows.append({
                "model": model, "rule": rule, "metric": metric, "n_repeats": len(values),
                "mean": mean, "ci95_low": mean - half, "ci95_high": mean + half,
                "std_across_repeats": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
            })
    return repeat_values, pd.DataFrame(rows)


def paired_tests(repeat_values: pd.DataFrame, baseline: str) -> pd.DataFrame:
    metrics = ["balanced_accuracy", "f1_fraud", "mcc", "roc_auc", "pr_auc", "brier", "log_loss"]
    rows = []
    for rule in repeat_values["rule"].unique():
        subset = repeat_values[repeat_values["rule"] == rule]
        for model in subset["model"].unique():
            if model == baseline:
                continue
            for metric in metrics:
                wide = subset.pivot(index="repeat", columns="model", values=metric)
                if baseline not in wide or model not in wide:
                    continue
                pair = wide[[baseline, model]].dropna()
                delta = pair[model] - pair[baseline]
                if len(pair) < 2 or np.allclose(delta, 0):
                    statistic, p_value = np.nan, 1.0
                else:
                    statistic, p_value = wilcoxon(delta, alternative="two-sided")
                rows.append({
                    "rule": rule, "baseline": baseline, "model": model, "metric": metric,
                    "n_pairs": len(pair), "mean_delta_model_minus_baseline": float(delta.mean()),
                    "wilcoxon_statistic": statistic, "p_value_unadjusted": p_value,
                })
    result = pd.DataFrame(rows)
    if not result.empty:
        result["p_value_holm"] = np.nan
        for (_, metric), idx in result.groupby(["rule", "metric"]).groups.items():
            ordered = result.loc[idx, "p_value_unadjusted"].sort_values()
            adjusted = np.maximum.accumulate(
                np.minimum(ordered.to_numpy() * np.arange(len(ordered), 0, -1), 1.0)
            )
            result.loc[ordered.index, "p_value_holm"] = adjusted
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Reviewer-requested OOF reliability analyses")
    parser.add_argument("--oof", default="hile2_prototip_oof_tahminler.csv")
    parser.add_argument("--baseline", default="M0_global_extra_trees")
    parser.add_argument("--output-dir", default="revision_outputs")
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.oof, encoding="utf-8-sig")
    required = {"repeat", "fold", "row", "y_true", "model", "probability"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"OOF file is missing columns: {sorted(missing)}")

    fold_results = threshold_evaluation(frame)
    repeat_values, summary = repeat_level_summary(fold_results)
    tests = paired_tests(repeat_values, args.baseline)
    calibration = calibration_table(frame)
    calibration_metrics = []
    for (repeat, model), group in frame.groupby(["repeat", "model"]):
        y = group["y_true"].to_numpy(int)
        p = group["probability"].to_numpy(float)
        calibration_metrics.append({
            "repeat": repeat, "model": model,
            "brier": brier_score_loss(y, p),
            "log_loss": log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1]),
            "ece_10_bins": expected_calibration_error(y, p),
        })

    fold_results.to_csv(output / "threshold_fold_results.csv", index=False, encoding="utf-8-sig")
    repeat_values.to_csv(output / "threshold_repeat_results.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output / "threshold_summary_ci95.csv", index=False, encoding="utf-8-sig")
    tests.to_csv(output / "paired_wilcoxon_tests.csv", index=False, encoding="utf-8-sig")
    calibration.to_csv(output / "calibration_bins.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(calibration_metrics).to_csv(
        output / "calibration_metrics.csv", index=False, encoding="utf-8-sig"
    )

    focus = summary[
        summary["metric"].isin(["precision_fraud", "recall_fraud", "f1_fraud", "specificity",
                                  "balanced_accuracy", "mcc", "roc_auc", "pr_auc", "brier", "log_loss"])
    ]
    print(focus.sort_values(["rule", "model", "metric"]).round(4).to_string(index=False))
    print(f"\nOutputs written to {output.resolve()}")


if __name__ == "__main__":
    main()

