"""Точная архитектура V5: residual embedding regressor."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import torch
from torch import nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width, width), nn.LayerNorm(width), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(width, width), nn.LayerNorm(width)
        )
        self.act = nn.GELU()
    def forward(self, x):
        return self.act(x + self.layers(x))

class V5NeuralRegressor(nn.Module):
    """Вход: x_num [B,78], x_cat [B,9]; выход: нормированный target (часы / 0.1)."""
    def __init__(self, num_numeric, category_sizes, hidden=128, blocks=2,
                 dropout=0.1, emb_scale=4):
        super().__init__()
        sizes = list(category_sizes.values()) if isinstance(category_sizes, dict) else list(category_sizes)
        self.embeddings = nn.ModuleList([
            nn.Embedding(int(size), min(32, max(4, int(round(int(size) ** 0.25 * emb_scale)))))
            for size in sizes
        ])
        emb_dim = sum(e.embedding_dim for e in self.embeddings)
        self.input = nn.Sequential(
            nn.Linear(num_numeric + emb_dim, hidden), nn.LayerNorm(hidden),
            nn.GELU(), nn.Dropout(dropout)
        )
        self.blocks = nn.Sequential(*[ResidualBlock(hidden, dropout) for _ in range(blocks)])
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1)
        )
    def forward(self, x_num, x_cat):
        embedded = [layer(x_cat[:, i]) for i, layer in enumerate(self.embeddings)]
        x = self.input(torch.cat([x_num] + embedded, dim=1))
        x = self.blocks(x)
        return F.softplus(self.head(x))

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def load_v5_checkpoint(path="models/neural_network_real_data/best_model.pth", map_location="cpu"):
    """Загружает доверенный checkpoint V5, включая препроцессинг."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Не найден V5 checkpoint: {path}")
    try:
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=map_location)
    required = {"model_state_dict", "numeric_features", "categorical_features",
                "category_sizes", "imputer", "scaler", "config"}
    missing = required.difference(ckpt)
    if missing:
        raise ValueError(f"Это не полный V5 best_model.pth; отсутствуют: {sorted(missing)}")
    hp = ckpt["config"]["hyperparameters"]
    model = V5NeuralRegressor(
        len(ckpt["numeric_features"]), ckpt["category_sizes"],
        hidden=int(hp["hidden"]), blocks=int(hp["blocks"]),
        dropout=float(hp["dropout"]), emb_scale=int(hp["emb_scale"])
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(map_location).eval()
    return model, ckpt
