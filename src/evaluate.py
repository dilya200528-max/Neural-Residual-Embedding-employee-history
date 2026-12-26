
"""Оценка V5 на тестовых месяцах: PyTorch vs ONNX Runtime."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from src.data import load_dataset, prepare_model_inputs, TARGET
from src.model import load_v5_checkpoint, count_parameters


def calculate_metrics(actual, predicted):
    return {
        "rows": int(len(actual)),
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
    }


def evaluate(
    data_path,
    checkpoint_path,
    onnx_path,
    output,
    year=2026,
    months=(8, 9),
    batch_size=4096,
):
    # 1. Загружаем checkpoint и модель PyTorch.
    model, ck = load_v5_checkpoint(checkpoint_path, "cpu")
    model.eval()

    # 2. Загружаем данные и формируем признаки V5.
    df = load_dataset(data_path)
    x_num, x_cat, frame = prepare_model_inputs(df, ck)

    # 3. Оставляем только август и сентябрь 2026 года.
    test_mask = (
        (frame["Год"].to_numpy() == year)
        & (frame["Месяц"].isin(months).to_numpy())
        & frame[TARGET].notna().to_numpy()
    )

    indices = np.flatnonzero(test_mask)

    if len(indices) == 0:
        raise ValueError(
            f"Нет строк с известной целевой переменной "
            f"за {year} год и месяцы {months}."
        )

    actual = frame.iloc[indices][TARGET].to_numpy(dtype=np.float32)

    # 4. Получаем предсказания PyTorch.
    pytorch_scaled = []

    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            idx = indices[start:start + batch_size]

            xn = torch.from_numpy(x_num[idx])
            xc = torch.from_numpy(x_cat[idx])

            output_pt = model(xn, xc).cpu().numpy().reshape(-1)
            pytorch_scaled.extend(output_pt.tolist())

    pytorch_scaled = np.asarray(pytorch_scaled, dtype=np.float32)

    # 5. Получаем предсказания ONNX Runtime.
    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )

    onnx_scaled = []

    for start in range(0, len(indices), batch_size):
        idx = indices[start:start + batch_size]

        feeds = {
            "x_num": x_num[idx],
            "x_cat": x_cat[idx],
        }

        output_onnx = session.run(
            ["prediction_scaled"],
            feeds,
        )[0].reshape(-1)

        onnx_scaled.extend(output_onnx.tolist())

    onnx_scaled = np.asarray(onnx_scaled, dtype=np.float32)

    # 6. Возвращаем прогнозы в исходный масштаб часов.
    target_scale = float(ck["config"].get("target_scale", 0.1))

    pytorch_pred = np.maximum(pytorch_scaled * target_scale, 0)
    onnx_pred = np.maximum(onnx_scaled * target_scale, 0)

    # 7. Сравниваем метрики.
    pytorch_metrics = calculate_metrics(actual, pytorch_pred)
    onnx_metrics = calculate_metrics(actual, onnx_pred)

    max_abs_error = float(
        np.max(np.abs(pytorch_scaled - onnx_scaled))
    )

    report = {
        "model": "V5 Neural Residual Embedding + employee history",
        "evaluation_year": year,
        "evaluation_months": list(months),
        "test_protocol": (
            "Rolling one-month-ahead; September uses actual August history"
        ),
        "rows": int(len(indices)),
        "target_scale": target_scale,
        "pytorch": pytorch_metrics,
        "onnx_runtime": onnx_metrics,
        "comparison": {
            "max_absolute_error_scaled": max_abs_error,
            "max_absolute_error_hours": float(
                np.max(np.abs(pytorch_pred - onnx_pred))
            ),
            "mae_difference": float(
                abs(pytorch_metrics["MAE"] - onnx_metrics["MAE"])
            ),
            "rmse_difference": float(
                abs(pytorch_metrics["RMSE"] - onnx_metrics["RMSE"])
            ),
            "r2_difference": float(
                abs(pytorch_metrics["R2"] - onnx_metrics["R2"])
            ),
        },
        "parameter_count": count_parameters(model),
        "onnx_providers": session.get_providers(),
    }

    # 8. Сохраняем отчёт.
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)

    report_path = out / "metrics_test_aug_sep.json"

    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nОтчёт сохранён: {report_path}")

    return report


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data", "--csv",
        dest="data_path",
        required=True,
        help="Путь к исходному CSV или XLSB",
    )

    parser.add_argument(
        "--checkpoint",
        default="models/neural_network_real_data/best_model.pth",
    )

    parser.add_argument(
        "--onnx",
        default="models/neural_network_real_data/v5_employee_history.onnx",
    )

    parser.add_argument(
        "--output",
        default="results/evaluation",
    )

    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--months", type=int, nargs="+", default=[8, 9])
    parser.add_argument("--batch-size", type=int, default=4096)

    args = parser.parse_args()

    evaluate(
        data_path=args.data_path,
        checkpoint_path=args.checkpoint,
        onnx_path=args.onnx,
        output=args.output,
        year=args.year,
        months=tuple(args.months),
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
