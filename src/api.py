
"""FastAPI для прогнозирования трудозатрат с помощью V5 ONNX."""
from __future__ import annotations

import logging
import tempfile
import time
from io import BytesIO
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse

from src.inference import predict_from_csv, PREDICTION_COL, MODEL_VERSION, warm_up


MODEL_PATH = Path("models/neural_network_real_data/v5_employee_history.onnx")
CHECKPOINT_PATH = Path("models/neural_network_real_data/best_model.pth")

MAX_FILE_SIZE = 200 * 1024 * 1024
MAX_PREVIEW_ROWS = 100

MODEL_NAME = "V5 Neural Residual Embedding + employee history"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger("v5_api")

app = FastAPI(
    title="API прогнозирования трудозатрат V5",
    description="Сервис прогнозирования трудозатрат производственных операций.",
    version="3.0.0",
)

warm_up(str(MODEL_PATH), str(CHECKPOINT_PATH))


@app.get("/")
def root():
    return {
        "service": "V5 API",
        "message": "Сервис прогнозирования трудозатрат",
        "api_version": app.version,
        "model_version": MODEL_VERSION,
        "documentation": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health():
    model_exists = MODEL_PATH.is_file()
    checkpoint_exists = CHECKPOINT_PATH.is_file()

    if not model_exists or not checkpoint_exists:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "unavailable",
                "model_exists": model_exists,
                "checkpoint_exists": checkpoint_exists,
            },
        )

    return {
        "status": "ok",
        "model": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "runtime": "ONNX Runtime",
        "provider": "CPUExecutionProvider",
        "model_size_bytes": MODEL_PATH.stat().st_size,
    }


async def save_upload_to_temp(file: UploadFile) -> tuple[Path, str]:
    """Проверяет загруженный файл и сохраняет его во временную папку."""
    filename = Path(file.filename or "upload").name
    suffix = Path(filename).suffix.lower()

    if suffix not in (".csv", ".xlsb"):
        raise HTTPException(
            status_code=400,
            detail="Поддерживаются только файлы CSV и XLSB.",
        )

    content = await file.read(MAX_FILE_SIZE + 1)

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Загруженный файл пуст.",
        )

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Размер файла превышает 200 МБ.",
        )

    if suffix == ".xlsb" and not content.startswith(b"PK"):
        raise HTTPException(
            status_code=400,
            detail="Файл имеет расширение XLSB, но не распознаётся как Excel.",
        )

    if suffix == ".csv" and b"\x00" in content[:4096]:
        raise HTTPException(
            status_code=400,
            detail="CSV содержит недопустимые бинарные данные.",
        )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False,
        ) as temp_file:
            temp_file.write(content)
            temp_path = Path(temp_file.name)

        # В журнал не записываем содержимое файла или персональные данные.
        logger.info(
            "Файл принят: format=%s size_bytes=%s",
            suffix,
            len(content),
        )

        return temp_path, filename

    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise


def run_prediction(temp_path: Path):
    """Запускает инференс и возвращает результат с метаданными."""
    return predict_from_csv(
        csv_path=str(temp_path),
        model_path=str(MODEL_PATH),
        checkpoint_path=str(CHECKPOINT_PATH),
        output_path=None,
    )


def build_summary(result: pd.DataFrame) -> dict:
    """Формирует краткую статистику прогнозов."""
    values = result[PREDICTION_COL]

    return {
        "count": int(len(values)),
        "mean_hours": round(float(values.mean()), 6),
        "median_hours": round(float(values.median()), 6),
        "min_hours": round(float(values.min()), 6),
        "max_hours": round(float(values.max()), 6),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Возвращает JSON с прогнозами и статистикой."""
    temp_path = None
    request_started = time.perf_counter()

    try:
        temp_path, filename = await save_upload_to_temp(file)
        result = run_prediction(temp_path)

        if PREDICTION_COL not in result.columns:
            raise ValueError("Столбец с прогнозами не сформирован.")

        metadata = result.attrs.get("metadata", {})
        preview = result.head(MAX_PREVIEW_ROWS)

        # Возвращаем только безопасные для отображения поля.
        preview = preview.drop(
            columns=["ФИО", "Табельный номер"],
            errors="ignore",
        )
        preview = preview.astype(object).where(pd.notna(preview), None)

        request_time_ms = (time.perf_counter() - request_started) * 1000

        logger.info(
            "Прогнозирование завершено: predictions=%s request_time_ms=%.2f",
            len(result),
            request_time_ms,
        )

        return {
            "status": "success",
            "model": MODEL_NAME,
            "model_version": MODEL_VERSION,
            "runtime": metadata.get("runtime", "ONNX Runtime"),
            "provider": metadata.get("provider", "CPUExecutionProvider"),
            "input_file": filename,
            "input_rows": metadata.get("input_rows"),
            "predictions_count": len(result),
            "inference_time_ms": metadata.get("inference_time_ms"),
            "processing_time_ms": metadata.get("processing_time_ms"),
            "request_time_ms": round(request_time_ms, 3),
            "summary": build_summary(result),
            "preview_limit": MAX_PREVIEW_ROWS,
            "predictions": preview.to_dict(orient="records"),
        }

    except HTTPException:
        raise

    except (ValueError, FileNotFoundError) as error:
        logger.warning("Ошибка входных данных или модели: %s", type(error).__name__)
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception("Внутренняя ошибка при прогнозировании")
        raise HTTPException(
            status_code=500,
            detail=f"Внутренняя ошибка обработки: {type(error).__name__}",
        ) from error

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        await file.close()


@app.post("/predict/xlsx")
async def predict_xlsx(file: UploadFile = File(...)):
    """Возвращает XLSX с прогнозами для скачивания."""
    temp_path = None
    request_started = time.perf_counter()

    try:
        temp_path, filename = await save_upload_to_temp(file)
        result = run_prediction(temp_path)

        if PREDICTION_COL not in result.columns:
            raise ValueError("Столбец с прогнозами не сформирован.")

        metadata = result.attrs.get("metadata", {})

        output = BytesIO()

        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            result.to_excel(
                writer,
                sheet_name="Прогнозы",
                index=False,
            )

            # Добавляем лист с информацией о модели и запуске.
            info = pd.DataFrame(
                [
                    {"Показатель": "Версия модели", "Значение": MODEL_VERSION},
                    {"Показатель": "Архитектура", "Значение": MODEL_NAME},
                    {"Показатель": "Среда выполнения", "Значение": "ONNX Runtime CPU"},
                    {
                        "Показатель": "Количество прогнозов",
                        "Значение": len(result),
                    },
                    {
                        "Показатель": "Время инференса, мс",
                        "Значение": metadata.get("inference_time_ms"),
                    },
                    {
                        "Показатель": "Количество входных строк",
                        "Значение": metadata.get("input_rows"),
                    },
                ]
            )
            info.to_excel(
                writer,
                sheet_name="Информация",
                index=False,
            )

        output.seek(0)

        download_name = "predictions_with_results.xlsx"

        request_time_ms = (time.perf_counter() - request_started) * 1000

        logger.info(
            "XLSX сформирован: predictions=%s request_time_ms=%.2f",
            len(result),
            request_time_ms,
        )

        headers = {
            "Content-Disposition": (
                'attachment; filename="predictions_with_results.xlsx"'
            ),
            "X-Model-Version": MODEL_VERSION,
            "X-Predictions-Count": str(len(result)),
            "X-Inference-Time-Ms": str(metadata.get("inference_time_ms", "")),
            "X-Request-Time-Ms": f"{request_time_ms:.3f}",
        }

        return StreamingResponse(
            output,
            media_type=(
                "application/vnd.openxmlformats-officedocument."
                "spreadsheetml.sheet"
            ),
            headers=headers,
        )

    except HTTPException:
        raise

    except (ValueError, FileNotFoundError) as error:
        logger.warning("Ошибка формирования XLSX: %s", type(error).__name__)
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception("Ошибка формирования XLSX")
        raise HTTPException(
            status_code=500,
            detail=f"Внутренняя ошибка обработки: {type(error).__name__}",
        ) from error

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        await file.close()
