# train_llm_gnn.py
# -*- coding: utf-8 -*-
"""
Script principal d'entraînement du modèle hybride LLM / GNN.
Pipeline :
1) Chargement des données
2) Calcul des embeddings LLM
3) Construction des graphes textuels
4) Apprentissage via GNN
5) Évaluation et comparaison
"""

from __future__ import annotations
import torch
import torch.nn.functional as F
from torch import nn, optim
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.loader import DataLoader

from dataset import load_text_data, get_num_classes
from graph_construction import build_text_graph
from utils import (
    load_llm,
    compute_llm_embeddings,
    compute_metrics,
    set_seed,
    get_device
)


# ============================
# Modèle GNN
# ============================

class GNNClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = global_mean_pool(x, batch)
        return self.classifier(x)


# ============================
# Entraînement
# ============================

def train_epoch(model, optimizer, data_loader, device):
    model.train()
    total_loss = 0.0

    for data in data_loader:
        data = data.to(device)

        optimizer.zero_grad()
        logits = model(data)
        loss = F.cross_entropy(logits, data.y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(data_loader)


@torch.no_grad()
def evaluate(model, data_loader, device):
    model.eval()
    y_true, y_pred = [], []

    for data in data_loader:
        data = data.to(device)

        logits = model(data)
        preds = logits.argmax(dim=1)

        y_true.extend(data.y.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())

    return compute_metrics(y_true, y_pred)


# ============================
# Pipeline principal
# ============================

def main():
    set_seed(42)
    device = get_device()
    print(f"Using device: {device}")

    # -------- Données --------
    dataset = load_text_data("data/dataset.csv")
    num_classes = get_num_classes(dataset)

    # -------- LLM --------
    tokenizer, llm_model = load_llm()
    llm_model.to(device)

    train_texts = dataset.train_df["text"].tolist()
    test_texts = dataset.test_df["text"].tolist()

    train_emb = compute_llm_embeddings(train_texts, tokenizer, llm_model)
    test_emb = compute_llm_embeddings(test_texts, tokenizer, llm_model)

    # -------- Graphes textuels --------
    train_graphs = []
    for i, text in enumerate(train_texts):
        g = build_text_graph(text, train_emb[i].unsqueeze(0))
        g.y = torch.tensor(dataset.train_df.iloc[i]["label_id"], dtype=torch.long)
        train_graphs.append(g)

    test_graphs = []
    for i, text in enumerate(test_texts):
        g = build_text_graph(text, test_emb[i].unsqueeze(0))
        g.y = torch.tensor(dataset.test_df.iloc[i]["label_id"], dtype=torch.long)
        test_graphs.append(g)

    # -------- DataLoader --------
    train_loader = DataLoader(train_graphs, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_graphs, batch_size=32)

    # -------- Modèle --------
    model = GNNClassifier(
        input_dim=train_emb.size(1),
        hidden_dim=128,
        num_classes=num_classes
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # -------- Entraînement --------
    epochs = 10
    for epoch in range(epochs):
        loss = train_epoch(model, optimizer, train_loader, device)
        print(f"Epoch {epoch+1}/{epochs} - Loss: {loss:.4f}")

    # -------- Évaluation --------
    metrics = evaluate(model, test_loader, device)
    print("Evaluation results:", metrics)


if __name__ == "__main__":
    main()
