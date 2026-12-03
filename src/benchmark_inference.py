"""Mide la inferencia end-to-end del baseline: SpaCy + TF-IDF + LinearSVC."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from preprocess import preprocess_corpus  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark de inferencia del baseline TF-IDF")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--split", default="test", choices=["train", "test"])
    args = parser.parse_args()

    raw = pd.read_csv(args.data_dir / f"ag_news_{args.split}.csv")
    texts = raw["text"].fillna("").astype(str).tolist()

    t0 = time.time()
    clean = preprocess_corpus(texts)
    t1 = time.time()

    bundle = joblib.load(args.output_dir / "model.joblib")
    matrix = bundle["vectorizer"].transform(clean)
    _ = bundle["model"].predict(matrix)
    t2 = time.time()

    result = {
        "split": args.split,
        "docs": len(texts),
        "preprocess_seconds": round(t1 - t0, 3),
        "vectorize_predict_seconds": round(t2 - t1, 3),
        "total_seconds": round(t2 - t0, 3),
        "ms_per_doc": round(1000 * (t2 - t0) / len(texts), 3),
        "note": "Inferencia end-to-end: limpieza + lematizacion SpaCy + TF-IDF + LinearSVC",
    }
    (args.output_dir / "inference_benchmark.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
