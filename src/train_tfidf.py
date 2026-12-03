"""Clasificador supervisado TF-IDF + modelo lineal sobre AG News.

Buenas practicas de evaluacion:
1. El train se divide en train de seleccion (90%) y validacion (10%).
2. La grilla de hiperparametros y la eleccion del clasificador se hacen SOLO
   con validacion.
3. Con la mejor configuracion se reajusta el vectorizador y el modelo sobre
   todo el train.
4. El test se usa UNA sola vez, al final, para reportar el rendimiento.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cargar_dataset import LABELS  # noqa: E402
from preprocess import preprocess_corpus  # noqa: E402

GRID = [
    {"max_features": 20000, "ngram_range": (1, 1)},
    {"max_features": 50000, "ngram_range": (1, 1)},
    {"max_features": 100000, "ngram_range": (1, 1)},
    {"max_features": 20000, "ngram_range": (1, 2)},
    {"max_features": 50000, "ngram_range": (1, 2)},
    {"max_features": 100000, "ngram_range": (1, 2)},
]


def load_split(split: str, data_dir: Path) -> pd.DataFrame:
    clean = data_dir / f"ag_news_{split}_clean.csv"
    if clean.exists():
        df = pd.read_csv(clean)
        if "text_clean" not in df.columns:
            raise ValueError(f"{clean} no tiene la columna text_clean")
    else:
        df = pd.read_csv(data_dir / f"ag_news_{split}.csv")
        print(f"Preprocesando {split} ({len(df):,} documentos) ...")
        df["text_clean"] = preprocess_corpus(df["text"].fillna("").astype(str).tolist())
    df["text_clean"] = df["text_clean"].fillna("").astype(str)
    if "label_id" not in df.columns:
        from cargar_dataset import LABEL2ID
        df["label_id"] = df["label"].map(LABEL2ID)
    return df


def make_vectorizer(cfg: dict) -> TfidfVectorizer:
    return TfidfVectorizer(
        max_features=cfg["max_features"],
        ngram_range=cfg["ngram_range"],
        min_df=2,
        sublinear_tf=True,
        lowercase=False,
        token_pattern=r"\S+",
        preprocessor=None,
        dtype=np.float32,
    )


def make_classifier(name: str):
    if name == "LinearSVC":
        return LinearSVC(C=1.0, random_state=42, max_iter=5000)
    if name == "LogisticRegression":
        return LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
    if name == "MultinomialNB":
        return MultinomialNB(alpha=0.1)
    raise ValueError(f"Clasificador desconocido: {name}")


def metrics_row(y_true, y_pred, prefix: str = "") -> dict:
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)
    p_weight, r_weight, f1_weight, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0)
    values = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(p_macro),
        "recall_macro": float(r_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(p_weight),
        "recall_weighted": float(r_weight),
        "f1_weighted": float(f1_weight),
    }
    return {f"{prefix}{k}": v for k, v in values.items()}


def run_grid(X_train, y_train, X_val, y_val, output_dir: Path) -> pd.DataFrame:
    rows = []
    for i, cfg in enumerate(GRID, start=1):
        print(f"[{i}/{len(GRID)}] TF-IDF max_features={cfg['max_features']:,} "
              f"ngram_range={cfg['ngram_range']} ...")
        t0 = time.time()
        vectorizer = make_vectorizer(cfg)
        X_train_vec = vectorizer.fit_transform(X_train)
        X_val_vec = vectorizer.transform(X_val)
        vec_seconds = time.time() - t0

        clf = make_classifier("LinearSVC")
        t1 = time.time()
        clf.fit(X_train_vec, y_train)
        train_seconds = time.time() - t1
        pred = clf.predict(X_val_vec)
        metrics = metrics_row(y_val, pred, prefix="val_")
        row = {
            "max_features": cfg["max_features"],
            "ngram_range": str(cfg["ngram_range"]),
            "vocab_size": int(len(vectorizer.vocabulary_)),
            "nnz_train": int(X_train_vec.nnz),
            "vectorize_seconds": round(vec_seconds, 2),
            "train_seconds": round(train_seconds, 2),
            **{k: round(v, 4) for k, v in metrics.items()},
        }
        rows.append(row)
        print(f"    val acc={metrics['val_accuracy']:.4f} "
              f"val f1_macro={metrics['val_f1_macro']:.4f} "
              f"dim={X_train_vec.shape[1]:,} tiempo={vec_seconds + train_seconds:.1f}s")

    df = pd.DataFrame(rows).sort_values(["val_f1_macro", "val_f1_weighted"],
                                        ascending=False)
    df.to_csv(output_dir / "grid_results.csv", index=False, encoding="utf-8")
    return df


def top_features(model, vectorizer, top_n: int = 15) -> pd.DataFrame:
    names = np.asarray(vectorizer.get_feature_names_out())
    rows = []
    if hasattr(model, "coef_"):
        coefs = model.coef_
        if coefs.ndim == 1:
            coefs = coefs.reshape(1, -1)
        for class_idx, class_name in enumerate(LABELS):
            if class_idx >= coefs.shape[0]:
                break
            weights = coefs[class_idx]
            top = np.argsort(weights)[-top_n:][::-1]
            for rank, idx in enumerate(top, start=1):
                rows.append({"clase": class_name, "rank": rank,
                             "feature": names[idx], "peso": float(weights[idx])})
    elif hasattr(model, "feature_log_prob_"):
        for class_idx, class_name in enumerate(LABELS):
            weights = model.feature_log_prob_[class_idx]
            top = np.argsort(weights)[-top_n:][::-1]
            for rank, idx in enumerate(top, start=1):
                rows.append({"clase": class_name, "rank": rank,
                             "feature": names[idx], "peso": float(weights[idx])})
    return pd.DataFrame(rows)


def fit_classifiers(X_train_vec, y_train, X_val_vec, y_val):
    classifiers = {
        "LinearSVC": make_classifier("LinearSVC"),
        "LogisticRegression": make_classifier("LogisticRegression"),
        "MultinomialNB": make_classifier("MultinomialNB"),
    }
    rows, fitted = [], {}
    for name, clf in classifiers.items():
        print(f"Entrenando {name} ...")
        t0 = time.time()
        clf.fit(X_train_vec, y_train)
        train_seconds = time.time() - t0
        pred = clf.predict(X_val_vec)
        fitted[name] = (clf, train_seconds)
        metrics = metrics_row(y_val, pred, prefix="val_")
        rows.append({"modelo": name, "train_seconds": round(train_seconds, 2),
                     **{k: round(v, 4) for k, v in metrics.items()}})
        print(f"    val acc={metrics['val_accuracy']:.4f} "
              f"val f1_macro={metrics['val_f1_macro']:.4f} tiempo={train_seconds:.1f}s")
    comparison = pd.DataFrame(rows).sort_values(["val_f1_macro", "val_f1_weighted"],
                                                ascending=False)
    best_name = str(comparison.iloc[0]["modelo"])
    return best_name, fitted[best_name], comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="TF-IDF + clasificador para AG News")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--val-size", type=float, default=0.1,
                        help="Fraccion del train reservada para seleccionar hiperparametros")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-grid", action="store_true",
                        help="Reutiliza outputs/grid_results.csv y entrena solo el mejor modelo")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("Cargando datos ...")
    train = load_split("train", args.data_dir)
    test = load_split("test", args.data_dir)
    X_train_all = train["text_clean"].tolist()
    y_train_all = train["label_id"].to_numpy()
    X_test = test["text_clean"].tolist()
    y_test = test["label_id"].to_numpy()
    print(f"Train: {len(train):,} | Test: {len(test):,} | Clases: {LABELS}")

    # El test no participa de la seleccion. Se separa validacion del train.
    X_train_sel, X_val, y_train_sel, y_val = train_test_split(
        X_train_all, y_train_all, test_size=args.val_size, stratify=y_train_all,
        random_state=args.seed)
    print(f"Seleccion -> train {len(X_train_sel):,} | val {len(X_val):,}")

    if args.skip_grid and (args.output_dir / "grid_results.csv").exists():
        grid = pd.read_csv(args.output_dir / "grid_results.csv")
    else:
        grid = run_grid(X_train_sel, y_train_sel, X_val, y_val, args.output_dir)

    best = grid.iloc[0]
    ngram = tuple(int(x) for x in str(best["ngram_range"]).strip("()").split(","))
    cfg = {"max_features": int(best["max_features"]), "ngram_range": ngram}
    print(f"\nMejor configuracion (por validacion): max_features={cfg['max_features']:,} "
          f"ngram_range={cfg['ngram_range']}")

    # Comparacion de clasificadores SOLO con validacion.
    vectorizer_sel = make_vectorizer(cfg)
    X_train_sel_vec = vectorizer_sel.fit_transform(X_train_sel)
    X_val_vec = vectorizer_sel.transform(X_val)
    best_name, (_, model_sel_seconds), comparison = fit_classifiers(
        X_train_sel_vec, y_train_sel, X_val_vec, y_val)
    comparison.to_csv(args.output_dir / "classifier_comparison.csv", index=False,
                      encoding="utf-8")
    print(f"\nMejor clasificador (por validacion): {best_name}")

    best_row = comparison.iloc[0]
    validation_metrics = {k[4:]: float(best_row[k]) for k in best_row.index
                          if k.startswith("val_")}

    # Refit final: vectorizador y modelo sobre TODO el train, test una sola vez.
    vectorizer = make_vectorizer(cfg)
    t0 = time.time()
    X_train_vec = vectorizer.fit_transform(X_train_all)
    X_test_vec = vectorizer.transform(X_test)
    vec_seconds = time.time() - t0
    print(f"Vectorizacion final: {X_train_vec.shape} en {vec_seconds:.1f}s")

    model = make_classifier(best_name)
    t1 = time.time()
    model.fit(X_train_vec, y_train_all)
    model_seconds = time.time() - t1
    y_pred = model.predict(X_test_vec)

    report = classification_report(y_test, y_pred, target_names=LABELS, digits=4,
                                   zero_division=0)
    (args.output_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    print("\nEvaluacion final en test (una sola vez):")
    print(report)

    metrics = metrics_row(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(LABELS))))
    fig, ax = plt.subplots(figsize=(7.5, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=LABELS)
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(f"Matriz de confusion - {best_name}")
    fig.tight_layout()
    fig.savefig(args.output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    per_class = precision_recall_fscore_support(y_test, y_pred, labels=list(range(len(LABELS))),
                                                zero_division=0)
    per_class_df = pd.DataFrame({
        "clase": LABELS,
        "precision": per_class[0],
        "recall": per_class[1],
        "f1": per_class[2],
        "support": per_class[3],
    })
    per_class_df.to_csv(args.output_dir / "metricas_por_clase.csv", index=False,
                        encoding="utf-8")

    features = top_features(model, vectorizer, top_n=15)
    features.to_csv(args.output_dir / "top_features.csv", index=False, encoding="utf-8")

    examples = test[["text", "label", "label_id"]].head(20).copy()
    examples["prediccion_id"] = y_pred[:20]
    examples["prediccion"] = [LABELS[i] for i in examples["prediccion_id"]]
    examples.to_csv(args.output_dir / "ejemplos_predicciones.csv", index=False,
                    encoding="utf-8")

    summary = {
        "dataset": "AG News",
        "labels": LABELS,
        "selection": {
            "method": "validacion estratificada separada del train",
            "val_fraction": args.val_size,
            "train_selection_size": int(len(X_train_sel)),
            "val_size": int(len(X_val)),
            "best_config": {
                "max_features": cfg["max_features"],
                "ngram_range": list(cfg["ngram_range"]),
            },
            "best_classifier": best_name,
        },
        "train_size": int(len(train)),
        "test_size": int(len(test)),
        "vectorizer": {
            "max_features": cfg["max_features"],
            "ngram_range": list(cfg["ngram_range"]),
            "min_df": 2,
            "sublinear_tf": True,
            "lowercase": False,
            "vocab_size": int(len(vectorizer.vocabulary_)),
            "matrix_shape": [int(X_train_vec.shape[0]), int(X_train_vec.shape[1])],
        },
        "model": best_name,
        "model_train_seconds": round(model_seconds, 2),
        "vectorize_seconds": round(vec_seconds, 2),
        "validation": {k: round(v, 4) for k, v in validation_metrics.items()},
        "metrics": {k: round(v, 4) for k, v in metrics.items()},
        "per_class": per_class_df.round(4).to_dict(orient="records"),
        "classifier_comparison": comparison.round(4).to_dict(orient="records"),
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    joblib.dump({"vectorizer": vectorizer, "model": model, "labels": LABELS},
                args.output_dir / "model.joblib", compress=3)
    print(f"\nArtefactos guardados en {args.output_dir}")


if __name__ == "__main__":
    main()
