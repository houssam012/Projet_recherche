# dataset.py
# -*- coding: utf-8 -*-

"""
Chargement des données textuelles AG News et préparation d'un split train/test.
Colonnes attendues : ["Class Index", "Title", "Description"]
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any
import os
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class TextDataset:
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    label2id: Dict[Any, int]
    id2label: Dict[int, Any]


def load_text_data(
    dataset_path: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> TextDataset:
    """
    Charge le dataset AG News et retourne un objet TextDataset.
    """
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset introuvable: {dataset_path}")

    df = pd.read_csv(dataset_path)

    expected_cols = ["Class Index", "Title", "Description"]
    for col in expected_cols:
        if col not in df.columns:
            raise ValueError(f"Colonne manquante : {col}")

    # Fusion Title + Description
    df["text"] = df["Title"].astype(str) + " " + df["Description"].astype(str)
    df["label"] = df["Class Index"]

    df = df[["text", "label"]].dropna()

    # Encodage labels
    unique_labels = sorted(df["label"].unique().tolist())
    label2id = {lab: i for i, lab in enumerate(unique_labels)}
    id2label = {i: lab for lab, i in label2id.items()}
    df["label_id"] = df["label"].map(label2id)

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["label_id"]
    )

    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    return TextDataset(
        train_df=train_df,
        test_df=test_df,
        label2id=label2id,
        id2label=id2label
    )


def get_num_classes(dataset: TextDataset) -> int:
    return len(dataset.label2id)
