"""Инференс V5 через ONNX Runtime с кэшированными агрегатами SQLite."""
from __future__ import annotations

import argparse
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort

from src.data import load_dataset, prepare_model_inputs, TARGET
from src.database import DEFAULT_DB_PATH, _load_snapshot_file, load_snapshot_fast
from src.preprocessing import load_preprocessing

PREDICTION_COL = "Прогноз трудозатрат (ч./мес.)"
MODEL_VERSION = "V5"


CALAMINE_AVAILABLE = False


def calamine_available() -> bool:
    global CALAMINE_AVAILABLE
    try:
        import python_calamine  # noqa: F401
    except ImportError:
        CALAMINE_AVAILABLE = False
    else:
        CALAMINE_AVAILABLE = True
    return CALAMINE_AVAILABLE


@lru_cache(maxsize=4)
def get_onnx_session(model_path: str):
    return ort.InferenceSession(
        model_path,
        providers=["CPUExecutionProvider"],
    )


def warm_up(
    model_path="models/neural_network_real_data/v5_employee_history.onnx",
    checkpoint_path="models/neural_network_real_data/best_model.pth",
):
    """Заранее загружает предобработку и ONNX-сессию один раз на процесс."""
    prep_path = Path(checkpoint_path).parent / "preprocessing.json"
    load_preprocessing(prep_path)
    get_onnx_session(str(model_path))
    calamine_available()
    snapshots_dir = DEFAULT_DB_PATH.parent / "snapshots"
    if snapshots_dir.is_dir():
        latest = sorted(path.stem for path in snapshots_dir.glob("*.pkl"))
        if latest:
            _load_snapshot_file(latest[-1], str(DEFAULT_DB_PATH.resolve()))


def predict_from_csv(
    csv_path,
    model_path="models/neural_network_real_data/v5_employee_history.onnx",
    checkpoint_path="models/neural_network_real_data/best_model.pth",
    output_path="results/inference/predictions.csv",
    batch_size=4096,
    db_path="database/history.db",
):
    """Прогнозирует строки с пустыми трудозатратами за один будущий месяц."""
    started_at = time.perf_counter()
    timings = {}

    if batch_size <= 0:
        raise ValueError("Размер пакета должен быть положительным.")

    input_file = Path(csv_path)
    model_file = Path(model_path)
    prep_file = Path(checkpoint_path).parent / "preprocessing.json"
    db_file = Path(db_path).resolve()

    for file_path, label in (
        (input_file, "Входной файл"),
        (model_file, "ONNX-модель"),
        (prep_file, "Параметры предобработки"),
        (db_file, "База исторических данных"),
    ):
        if not file_path.exists():
            raise FileNotFoundError(f"{label} не найден: {file_path}")

    if input_file.stat().st_size == 0:
        raise ValueError("Входной файл пуст.")
    if input_file.suffix.lower() not in (".csv", ".xlsb"):
        raise ValueError("Поддерживаются только CSV и XLSB.")

    step = time.perf_counter()
    ck = load_preprocessing(prep_file)
    timings["preprocessing_load_ms"] = (time.perf_counter() - step) * 1000

    step = time.perf_counter()
    data = load_dataset(input_file)
    timings["input_file_load_ms"] = (time.perf_counter() - step) * 1000

    if data.empty:
        raise ValueError("Во входном файле нет строк с корректным периодом.")

    months = data[["Год", "Месяц"]].drop_duplicates()
    if len(months) != 1:
        raise ValueError(
            "Для ускоренного режима загружайте операции только за один месяц. "
            "Разделите файл по месяцам."
        )

    year, month = months.iloc[0].tolist()
    snapshot_period = f"{int(year):04d}-{int(month):02d}"

    step = time.perf_counter()
    snapshot = load_snapshot_fast(snapshot_period, db_file)
    timings["cache_load_ms"] = (time.perf_counter() - step) * 1000

    step = time.perf_counter()
    x_num, x_cat, frame = prepare_model_inputs(
        data,
        ck,
        cached_groups=snapshot["groups"],
    )
    timings["feature_preparation_ms"] = (time.perf_counter() - step) * 1000

    if len(data) != len(frame):
        raise ValueError("Количество строк после подготовки признаков изменилось.")

    mask = frame[TARGET].isna().to_numpy()
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        raise ValueError(f"Нет строк с пустым значением {TARGET!r} для прогноза.")

    step = time.perf_counter()
    session = get_onnx_session(str(model_file))
    timings["onnx_session_load_ms"] = (time.perf_counter() - step) * 1000

    predictions = []
    onnx_started = time.perf_counter()
    for start in range(0, len(idx), batch_size):
        batch_indices = idx[start:start + batch_size]
        outputs = session.run(
            ["prediction_scaled"],
            {
                "x_num": x_num[batch_indices].astype(np.float32, copy=False),
                "x_cat": x_cat[batch_indices].astype(np.int64, copy=False),
            },
        )[0].reshape(-1)
        predictions.extend(outputs.tolist())

    target_scale = float(ck["config"].get("target_scale", 0.1))
    predictions = np.maximum(
        np.asarray(predictions, dtype=np.float32) * target_scale, 0.0
    )
    timings["onnx_inference_ms"] = (time.perf_counter() - onnx_started) * 1000

    if len(predictions) != len(idx):
        raise RuntimeError("Число прогнозов не совпадает с числом строк.")

    result = data.iloc[idx].copy().reset_index(drop=True)
    result = result.drop(columns=["ФИО", "Табельный номер"], errors="ignore")
    result[PREDICTION_COL] = predictions

    if output_path:
        step = time.perf_counter()
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        suffix = destination.suffix.lower()
        if suffix == ".csv":
            result.to_csv(destination, index=False, encoding="utf-8-sig")
        elif suffix == ".xlsx":
            result.to_excel(destination, index=False, engine="openpyxl")
        else:
            raise ValueError("Формат выходного файла должен быть CSV или XLSX.")
        timings["output_save_ms"] = (time.perf_counter() - step) * 1000

    total_ms = (time.perf_counter() - started_at) * 1000
    result.attrs["metadata"] = {
        "model_version": MODEL_VERSION,
        "inference_version": "fast-v2",
        "xlsb_reader": (
            "calamine"
            if calamine_available()
            else "НЕТ python-calamine (XLSB читается медленно)"
        ),
        "snapshot_cache": "pkl",
        "model_name": ck["model_name"],
        "runtime": "ONNX Runtime",
        "provider": session.get_providers()[0],
        "input_rows": int(len(data)),
        "predictions_count": int(len(result)),
        "history_rows": snapshot["metadata"]["history_rows"],
        "history_database": str(db_file),
        "snapshot_period": snapshot_period,
        "inference_time_ms": round(timings["onnx_inference_ms"], 3),
        "processing_time_ms": round(total_ms, 3),
        "stage_timings": timings,
        "target_scale": target_scale,
    }
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Прогноз трудозатрат V5 ONNX с кэшем агрегатов."
    )
    parser.add_argument("--data", "--csv", dest="csv", required=True)
    parser.add_argument(
        "--model",
        default="models/neural_network_real_data/v5_employee_history.onnx",
    )
    parser.add_argument(
        "--checkpoint",
        default="models/neural_network_real_data/best_model.pth",
    )
    parser.add_argument(
        "--output",
        default="results/inference/predictions.csv",
    )
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--db", default="database/history.db")
    args = parser.parse_args()

    result = predict_from_csv(
        csv_path=args.csv,
        model_path=args.model,
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        batch_size=args.batch_size,
        db_path=args.db,
    )
    metadata = result.attrs.get("metadata", {})

    print("Прогнозирование успешно завершено.")
    print(f"Количество прогнозов: {len(result)}")
    print(f"Файл результатов: {args.output}")
    print(f"Время ONNX-инференса: {metadata.get('inference_time_ms')} мс")
    print(f"Полное время обработки: {metadata.get('processing_time_ms')} мс")
    print(f"Строк в исторической базе: {metadata.get('history_rows')}")

    print("\nВремя выполнения отдельных этапов:")
    for name, value in metadata.get("stage_timings", {}).items():
        print(f"{name}: {value:.2f} мс")

    print("\nПервые пять прогнозов:")
    print(result[[PREDICTION_COL]].head().to_string(index=False))
    print("\nСтатистика прогнозов:")
    print(result[PREDICTION_COL].describe().to_string())


if __name__ == "__main__":
    main()
