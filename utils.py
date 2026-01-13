# utils.py
# -*- coding: utf-8 -*-
"""
Fonctions utilitaires pour le projet :
- Génération d'embeddings à partir d'un LLM
- Calcul des métriques d'évaluation
- Fonctions communes utilisées dans l'entraînement
"""

from __future__ import annotations
from typing import List, Dict

import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer, AutoModel


def load_llm(model_name: str = "bert-base-uncased"):
    """
    Charge un modèle de langage pré-entraîné et son tokenizer.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    return tokenizer, model


@torch.no_grad()
def compute_llm_embeddings(
    texts: List[str],
    tokenizer,
    model,
    max_length: int = 128
) -> torch.Tensor:
    """
    Calcule les embeddings LLM pour une liste de textes.
    On utilise la représentation du token [CLS] comme embedding global.
    """
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    )

    # S'assurer que les tensors sont sur le même device que le modèle
    try:
        model_device = next(model.parameters()).device
    except StopIteration:
        model_device = torch.device("cpu")

    encoded = {k: v.to(model_device) for k, v in encoded.items()}

    outputs = model(**encoded)
    embeddings = outputs.last_hidden_state[:, 0, :]  # CLS token
    return embeddings.cpu()


def compute_metrics(
    y_true: List[int],
    y_pred: List[int]
) -> Dict[str, float]:
    """
    Calcule les métriques classiques d'évaluation.
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro")
    }
    return metrics


def set_seed(seed: int = 42):
    """
    Fixe les seeds pour la reproductibilité.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """
    Retourne le device disponible (CPU ou GPU).
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
