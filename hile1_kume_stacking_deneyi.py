from __future__ import annotations

import argparse
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, StackingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, RobustScaler


RANDOM_STATE = 42


def normalize_company(value: object) -> str:
    """Şirket adını eşleştirme için sadeleştirir; özgün adı değiştirmez."""
    text = str(value).upper().strip()
    text = text.replace("İ", "I").replace("İ", "I")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"^H[\s\-_]*", "", text)       # H- öneki
    text = re.sub(r"^(19|20)\d{2}[\s\-_]*", "", text)  # yıl öneki
    text = re.sub(r"[^A-Z0-9]+", "", text)
    return text


def build_company_groups(df: pd.DataFrame, name_col: str) -> tuple[pd.Series, pd.DataFrame]:
    """Hileli kayıtları en benzer hilesiz şirketle eşler ve denetim tablosu üretir."""
    clean = df.loc[df["Class"] == 0, name_col].astype(str)
    clean_norm = {idx: normalize_company(name) for idx, name in clean.items()}
    rows = []
    groups = pd.Series(index=df.index, dtype="object")

    for idx, row in df.iterrows():
        raw = str(row[name_col])
        norm = normalize_company(raw)
        if int(row["Class"]) == 0:
            groups.at[idx] = f"CLEAN::{norm}"
            rows.append((idx, raw, 0, raw, 1.0, 1.0, "clean"))
            continue

        scores = sorted(
            ((SequenceMatcher(None, norm, candidate).ratio(), cidx)
             for cidx, candidate in clean_norm.items()),
            reverse=True,
        )
        best_score, best_idx = scores[0]
        second_score = scores[1][0] if len(scores) > 1 else 0.0
        margin = best_score - second_score
        matched_name = str(df.at[best_idx, name_col])

        # Yalnızca adın normalleştirilmiş biçimi tam aynıysa otomatik eşleştir.
        # Bulanık sonuç sadece manuel inceleme önerisidir; yanlış şirketleri aynı
        # gruba koymaktan özellikle kaçınıyoruz.
        accepted = norm == clean_norm[best_idx]
        if accepted:
            groups.at[idx] = f"CLEAN::{clean_norm[best_idx]}"
            status = "accepted"
        else:
            groups.at[idx] = f"UNMATCHED::{idx}::{norm}"
            status = "review"
        rows.append((idx, raw, 1, matched_name, best_score, margin, status))

    audit = pd.DataFrame(
        rows,
        columns=["row", "source_name", "class", "matched_clean_name", "similarity", "margin", "status"],
    )
    return groups, audit


def make_stacking(seed: int) -> StackingClassifier:
    base = [
        ("rf", RandomForestClassifier(
            n_estimators=350, min_samples_leaf=2, class_weight="balanced_subsample",
            random_state=seed, n_jobs=-1,
        )),
        ("et", ExtraTreesClassifier(
            n_estimators=350, min_samples_leaf=2, class_weight="balanced",
            random_state=seed + 1, n_jobs=-1,
        )),
        ("lr", LogisticRegression(
            max_iter=3000, class_weight="balanced", random_state=seed,
        )),
    ]
    return StackingClassifier(
        estimators=base,
        final_estimator=LogisticRegression(
            max_iter=3000, class_weight="balanced", random_state=seed,
        ),
        stack_method="predict_proba",
        passthrough=True,
        cv=3,
        n_jobs=-1,
    )


def make_global_pipeline(seed: int) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
        ("model", make_stacking(seed)),
    ])


def choose_k(x_clean_scaled: np.ndarray, max_k: int) -> tuple[int, dict[int, float], dict[int, int]]:
    scores: dict[int, float] = {}
    min_sizes: dict[int, int] = {}
    upper = min(max_k, len(x_clean_scaled) - 1)
    for k in range(2, upper + 1):
        km = KMeans(n_clusters=k, n_init=30, random_state=RANDOM_STATE)
        labels = km.fit_predict(x_clean_scaled)
        counts = np.bincount(labels)
        scores[k] = silhouette_score(x_clean_scaled, labels)
        min_sizes[k] = int(counts.min())

    # Önce en küçük kümesi en az 20 olan çözümleri tercih et. Böyle bir çözüm
    # yoksa deneyi durdurmak yerine en az 10 gözlemli olanlara, o da yoksa bütün
    # adaylara geç. Uzman modelde yetersiz sınıf varsa ayrıca genel modele dönülür.
    eligible = [k for k in scores if min_sizes[k] >= 20]
    if not eligible:
        eligible = [k for k in scores if min_sizes[k] >= 10]
    if not eligible:
        eligible = list(scores)
    best_k = max(eligible, key=lambda candidate: scores[candidate])
    return best_k, scores, min_sizes


def metrics(y_true: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    pred = (probability >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(y_true, probability),
        "pr_auc": average_precision_score(y_true, probability),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "f1": f1_score(y_true, pred, zero_division=0),
        "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
    }


def run_experiment(df: pd.DataFrame, name_col: str, repeats: int, max_k: int) -> pd.DataFrame:
    feature_cols = [c for c in df.columns if c not in {name_col, "Class"}]
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    y = df["Class"].astype(int).to_numpy()
    groups, audit = build_company_groups(df, name_col)
    audit.to_csv("hile1_sirket_eslestirme_kontrol.csv", index=False, encoding="utf-8-sig")

    print("\nŞirket eşleştirme durumu:")
    print(audit.loc[audit["class"] == 1, "status"].value_counts().to_string())
    print("Kontrol dosyası: hile1_sirket_eslestirme_kontrol.csv")
    if (audit["status"] == "review").any():
        print("UYARI: 'review' satırlarını gözden geçirin. Deneyde bunlar bağımsız grup tutuldu.")

    all_results = []
    for repeat in range(repeats):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE + repeat)
        for fold, (train_idx, test_idx) in enumerate(cv.split(X, y, groups), start=1):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            # Karşılaştırma modeli: bütün eğitim verisinde tek stacking.
            global_model = make_global_pipeline(RANDOM_STATE + repeat * 10 + fold)
            global_model.fit(X_train, y_train)
            p_global = global_model.predict_proba(X_test)[:, 1]

            # Kümeleme dönüşümü yalnızca eğitimdeki hilesiz kayıtlarla öğrenilir.
            clean_mask = y_train == 0
            imputer = SimpleImputer(strategy="median")
            # Finansal oranlardaki çok büyük uç değerler K-Means'in tek gözlemli
            # kümeler oluşturmasına yol açabiliyor. Quantile dönüşümü yalnızca
            # eğitimdeki hilesiz kayıtlarla öğrenilir ve bu etkiyi sınırlar.
            scaler = QuantileTransformer(
                n_quantiles=min(100, int(clean_mask.sum())),
                output_distribution="normal",
                random_state=RANDOM_STATE + repeat,
            )
            x_clean = imputer.fit_transform(X_train.loc[clean_mask])
            x_clean_scaled = scaler.fit_transform(x_clean)
            x_train_scaled = scaler.transform(imputer.transform(X_train))
            x_test_scaled = scaler.transform(imputer.transform(X_test))

            k, sil_scores, min_sizes = choose_k(x_clean_scaled, max_k=max_k)
            clusterer = KMeans(n_clusters=k, n_init=50, random_state=RANDOM_STATE + repeat)
            clusterer.fit(x_clean_scaled)
            train_clusters = clusterer.predict(x_train_scaled)
            test_clusters = clusterer.predict(x_test_scaled)

            # Küçük/tek sınıflı kümelerde güvenli geri dönüş olarak genel model kullanılır.
            expert_prob = np.empty(len(test_idx), dtype=float)
            fallback_clusters = []
            for cluster_id in range(k):
                tr = train_clusters == cluster_id
                te = test_clusters == cluster_id
                if not te.any():
                    continue
                class_counts = np.bincount(y_train[tr], minlength=2)
                if class_counts.min() < 3:
                    expert_prob[te] = p_global[te]
                    fallback_clusters.append(cluster_id)
                    continue
                expert = make_stacking(RANDOM_STATE + 1000 + repeat * 10 + fold + cluster_id)
                expert.fit(x_train_scaled[tr], y_train[tr])
                expert_prob[te] = expert.predict_proba(x_test_scaled[te])[:, 1]

            for model_name, probability in [("global_stacking", p_global), ("cluster_experts", expert_prob)]:
                row = {
                    "repeat": repeat + 1,
                    "fold": fold,
                    "model": model_name,
                    "k": k,
                    "silhouette": sil_scores[k],
                    "min_clean_cluster_size": min_sizes[k],
                    "test_n": len(test_idx),
                    "fallback_clusters": ",".join(map(str, fallback_clusters)),
                }
                row.update(metrics(y_test, probability))
                all_results.append(row)
            print(
                f"Tekrar {repeat + 1}/{repeats}, fold {fold}/5 tamamlandı; "
                f"k={k}, en küçük hilesiz küme={min_sizes[k]}"
            )

    return pd.DataFrame(all_results)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hile 1 için genel ve küme-bazlı stacking karşılaştırması")
    parser.add_argument("--data", default="birincihile_tum.csv", help="CSV dosyası")
    parser.add_argument("--repeats", type=int, default=3, help="5-fold CV tekrar sayısı")
    parser.add_argument("--max-k", type=int, default=6, help="Denecek en yüksek küme sayısı")
    args = parser.parse_args()

    path = Path(args.data)
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    name_col = df.columns[0]
    if "Class" not in df.columns:
        raise ValueError("CSV içinde 'Class' sütunu bulunamadı.")

    print(f"Dosya: {path} | Gözlem: {len(df)} | Özellik: {len(df.columns) - 2}")
    print(df["Class"].value_counts().sort_index().rename("n").to_string())
    results = run_experiment(df, name_col, repeats=args.repeats, max_k=args.max_k)
    results.to_csv("hile1_cv_sonuclari.csv", index=False, encoding="utf-8-sig")

    summary = results.groupby("model")[
        ["roc_auc", "pr_auc", "balanced_accuracy", "f1", "sensitivity", "specificity"]
    ].agg(["mean", "std"])
    print("\n=== ÖZET (fold ortalaması ± std) ===")
    print(summary.round(4).to_string())

    paired = results.pivot(index=["repeat", "fold"], columns="model", values=["roc_auc", "pr_auc", "f1"])
    for metric in ["roc_auc", "pr_auc", "f1"]:
        delta = paired[(metric, "cluster_experts")] - paired[(metric, "global_stacking")]
        print(f"\n{metric} küme - genel farkı: {delta.mean():.4f} ± {delta.std():.4f}")
    print("\nAyrıntılı sonuç: hile1_cv_sonuclari.csv")


if __name__ == "__main__":
    main()

