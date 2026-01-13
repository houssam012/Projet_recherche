# graph_construction.py
# -*- coding: utf-8 -*-
"""
Construction de graphes textuels à partir de textes.
Approche basée sur la co-occurrence de mots dans une fenêtre contextuelle.
Le graphe généré est compatible avec PyTorch Geometric.
"""

from __future__ import annotations
from typing import List, Dict, Tuple
from collections import defaultdict
import itertools

import torch
from torch_geometric.data import Data


def tokenize(text: str) -> List[str]:
    """
    Tokenisation simple du texte.
    (Peut être remplacée par une tokenisation plus avancée si nécessaire.)
    """
    return text.lower().split()


def build_cooccurrence_graph(
    text: str,
    window_size: int = 2
) -> Tuple[Dict[str, int], List[Tuple[int, int]]]:
    """
    Construit un graphe de co-occurrence à partir d'un texte.
    
    Args:
        text: texte brut
        window_size: taille de la fenêtre contextuelle

    Returns:
        node_mapping: dictionnaire mot -> index
        edges: liste de paires (source, target)
    """
    tokens = tokenize(text)
    node_mapping: Dict[str, int] = {}
    edges: List[Tuple[int, int]] = []

    current_index = 0

    for i in range(len(tokens)):
        if tokens[i] not in node_mapping:
            node_mapping[tokens[i]] = current_index
            current_index += 1

        window_tokens = tokens[i + 1:i + 1 + window_size]

        for wt in window_tokens:
            if wt not in node_mapping:
                node_mapping[wt] = current_index
                current_index += 1

            src = node_mapping[tokens[i]]
            tgt = node_mapping[wt]
            edges.append((src, tgt))
            edges.append((tgt, src))  # graphe non dirigé

    return node_mapping, edges


def graph_to_pyg_data(
    node_mapping: Dict[str, int],
    edges: List[Tuple[int, int]],
    node_features: torch.Tensor
) -> Data:
    """
    Convertit un graphe textuel en objet PyTorch Geometric Data.

    Args:
        node_mapping: dictionnaire mot -> index
        edges: liste des arêtes
        node_features: tenseur des features des nœuds (ex: embeddings LLM)

    Returns:
        data: objet PyG Data
    """
    # Nombre de nœuds attendu
    num_nodes = len(node_mapping)

    # Construire edge_index de manière sûre (cas où il n'y a pas d'arêtes)
    if len(edges) > 0:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)

    # Ajuster les features des nœuds si nécessaire
    # Cas courant: node_features peut être une seule représentation de phrase
    # (1, dim) — on la réplique pour chaque nœud. Si node_features a déjà
    # la bonne taille, on la conserve. Sinon on lève une erreur informative.
    if node_features is None:
        raise ValueError("node_features doit être fourni")

    nf = node_features
    if nf.dim() == 1:
        nf = nf.unsqueeze(0)

    if num_nodes == 0:
        # Aucun nœud trouvé : utiliser les features telles quelles
        # (utile pour textes vides ou fallback)
        final_x = nf
    elif nf.size(0) == num_nodes:
        final_x = nf
    elif nf.size(0) == 1:
        final_x = nf.repeat(num_nodes, 1)
    else:
        raise ValueError(
            f"Nombre de features ({nf.size(0)}) incompatible avec nombre de nœuds ({num_nodes})."
        )

    data = Data(x=final_x, edge_index=edge_index)

    return data


def build_text_graph(
    text: str,
    node_features: torch.Tensor,
    window_size: int = 2
) -> Data:
    """
    Pipeline complet de construction d'un graphe textuel.

    Args:
        text: texte brut
        node_features: embeddings des mots (LLM)
        window_size: taille de la fenêtre de co-occurrence

    Returns:
        data: graphe textuel sous forme PyG Data
    """
    node_mapping, edges = build_cooccurrence_graph(
        text=text,
        window_size=window_size
    )

    data = graph_to_pyg_data(
        node_mapping=node_mapping,
        edges=edges,
        node_features=node_features
    )

    return data
