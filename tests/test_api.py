from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.data import TARGET, load_dataset

client = TestClient(app)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "neural_network_real_data" / "v5_employee_history.onnx"
CHECKPOINT_PATH = PROJECT_ROOT / "models" / "neural_network_real_data" / "best_model.pth"
DB_PATH = PROJECT_ROOT / "database" / "history.db"
TEST_DATA_PATH = PROJECT_ROOT / "data" / "inference_test.csv"
PREDICTION_COL = "Прогноз трудозатрат (ч./мес.)"


@pytest.fixture(scope="module")
def september_payload():
    if not (MODEL_PATH.exists() and CHECKPOINT_PATH.exists() and DB_PATH.exists()):
        pytest.skip("Артефакты V5 или база истории не найдены")
    if not TEST_DATA_PATH.exists():
        pytest.skip("Тестовый CSV не найден")

    df = load_dataset(TEST_DATA_PATH)
    september = df[(df["Год"] == 2026) & (df["Месяц"] == 9)].head(10).copy()
    september[TARGET] = None
    return september.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["model_version"] == "V5"


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["runtime"] == "ONNX Runtime"


def test_invalid_extension_is_rejected():
    response = client.post(
        "/predict",
        files={"file": ("invalid.txt", "wrong_column\n123\n", "text/plain")},
    )

    assert response.status_code == 400
    assert "detail" in response.json()


def test_invalid_csv_is_rejected():
    response = client.post(
        "/predict",
        files={"file": ("invalid.csv", "wrong_column\n123\n", "text/csv")},
    )

    assert response.status_code == 400
    assert "detail" in response.json()


def test_prediction_endpoint(september_payload):
    response = client.post(
        "/predict",
        files={"file": ("september_10.csv", september_payload, "text/csv")},
    )

    assert response.status_code == 200
    result = response.json()

    required_fields = [
        "status",
        "model",
        "model_version",
        "runtime",
        "provider",
        "input_rows",
        "predictions_count",
        "inference_time_ms",
        "processing_time_ms",
        "request_time_ms",
        "summary",
        "preview_limit",
        "predictions",
    ]
    for field in required_fields:
        assert field in result, f"Отсутствует поле {field}"

    assert result["status"] == "success"
    assert result["model_version"] == "V5"
    assert result["predictions_count"] == 10
    assert result["summary"]["count"] == 10
    assert result["inference_time_ms"] > 0
    assert len(result["predictions"]) == 10

    for item in result["predictions"]:
        assert "Период" in item
        assert PREDICTION_COL in item
        assert item[PREDICTION_COL] >= 0
        assert "ФИО" not in item
        assert "Табельный номер" not in item


def test_prediction_xlsx_endpoint(september_payload):
    response = client.post(
        "/predict/xlsx",
        files={"file": ("september_10.csv", september_payload, "text/csv")},
    )

    assert response.status_code == 200
    assert response.headers["X-Predictions-Count"] == "10"
    assert response.content.startswith(b"PK")
