"""Carga del corpus AG News desde los CSV locales.

El corpus viene con dos archivos: ag_news_train.csv y ag_news_test.csv.
Cada fila tiene una noticia (columna ``text``) y su categoria (columna
``label``). Las categorias se mantienen como texto para el EDA y se pueden
convertir a enteros para el modelado (Pre-entregas 3 y 4).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

# Orden alfabetico: es el que usa LabelEncoder y el que se documenta en los
# reportes. No cambiar el orden una vez entrenado un modelo.
LABELS = ["Business", "Sci_Tech", "Sports", "World"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"


def cargar_dataset(split: str = "train", data_dir: str | Path | None = None) -> pd.DataFrame:
    """Devuelve el split ``train`` o ``test`` como DataFrame con label e label_id.

    Parameters
    ----------
    split:
        ``"train"`` o ``"test"``.
    data_dir:
        Carpeta donde estan ``ag_news_train.csv`` y ``ag_news_test.csv``.
        Por defecto, ``data/`` junto a este archivo.
    """
    if split not in {"train", "test"}:
        raise ValueError("split debe ser 'train' o 'test'")
    data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    path = data_dir / f"ag_news_{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"No se encontro {path}")
    df = pd.read_csv(path)
    df["text"] = df["text"].fillna("").astype(str)
    df["label"] = df["label"].astype(str).str.strip()
    df["label_id"] = df["label"].map(LABEL2ID)
    if df["label_id"].isna().any():
        desconocidas = sorted(df.loc[df["label_id"].isna(), "label"].unique())
        raise ValueError(f"Etiquetas desconocidas: {desconocidas}")
    df["label_id"] = df["label_id"].astype(int)
    return df


def cargar_hf_dataset(split: str = "train", data_dir: str | Path | None = None):
    """Devuelve un ``datasets.Dataset`` de Hugging Face con columnas text/label."""
    from datasets import Dataset

    df = cargar_dataset(split, data_dir)
    return Dataset.from_pandas(df[["text", "label_id"]].rename(columns={"label_id": "label"}),
                               preserve_index=False)


if __name__ == "__main__":
    for split in ("train", "test"):
        df = cargar_dataset(split)
        print(f"{split:5s}: {len(df):6d} filas | columnas={list(df.columns)}")
        print(df["label"].value_counts().to_string())
