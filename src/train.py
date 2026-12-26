"""Контроль артефактов V5. Обучение повторно не запускается без исходного датасета."""
from __future__ import annotations
import argparse
from src.model import load_v5_checkpoint, count_parameters

def main():
    p=argparse.ArgumentParser(description="Проверка сохранённой V5 модели (без повторного обучения).")
    p.add_argument("--model",default="models/neural_network_real_data/best_model.pth")
    a=p.parse_args()
    model,ck=load_v5_checkpoint(a.model,"cpu")
    print("V5 checkpoint успешно загружен.")
    print("Архитектура:",ck["config"]["architecture"])
    print("Числовых признаков:",len(ck["numeric_features"]))
    print("Категориальных признаков:",len(ck["categorical_features"]))
    print("Параметров:",count_parameters(model))
    print("Метрики теста:",ck["config"].get("metrics_test",{}))
    print("Повторное обучение не выполнялось.")
if __name__=="__main__": main()
