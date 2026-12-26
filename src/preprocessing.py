"""Быстрая загрузка параметров предобработки V5 без torch и scikit-learn."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

DEFAULT_PREPROCESSING_PATH = Path(
    "models/neural_network_real_data/preprocessing.json"
)


class FastImputer:
    def __init__(self, medians):
        self.statistics_ = np.asarray(medians, dtype=np.float64)

    def transform(self, x):
        values = np.asarray(x, dtype=np.float64)
        missing = np.isnan(values)
        if missing.any():
            values = values.copy()
            values[missing] = np.take(self.statistics_, np.where(missing)[1])
        return values


class FastScaler:
    def __init__(self, center, scale):
        self.center_ = np.asarray(center, dtype=np.float64)
        self.scale_ = np.asarray(scale, dtype=np.float64)

    def transform(self, x):
        return (np.asarray(x, dtype=np.float64) - self.center_) / self.scale_


@lru_cache(maxsize=4)
def load_preprocessing(path=DEFAULT_PREPROCESSING_PATH):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Файл предобработки не найден: {path}")
    with path.open(encoding="utf-8") as file:
        data = json.load(file)
    return {
        "model_version": data["model_version"],
        "model_name": data["model_name"],
        "numeric_features": data["numeric_features"],
        "categorical_features": data["categorical_features"],
        "category_maps": data["category_maps"],
        "imputer": FastImputer(data["imputer_medians"]),
        "scaler": FastScaler(data["scaler_center"], data["scaler_scale"]),
        "config": {"target_scale": data["target_scale"]},
    }
