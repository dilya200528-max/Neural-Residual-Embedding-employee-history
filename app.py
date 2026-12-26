
"""Веб-приложение для прогнозирования трудозатрат с помощью Streamlit."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import tempfile

import pandas as pd
import streamlit as st

from src.inference import (
    predict_from_csv,
    PREDICTION_COL,
    calamine_available,
    warm_up,
)

MODEL_PATH = Path("models/neural_network_real_data/v5_employee_history.onnx")
CHECKPOINT_PATH = Path("models/neural_network_real_data/best_model.pth")

st.set_page_config(
    page_title="Прогнозирование трудозатрат",
    page_icon="📊",
    layout="wide",
)

warm_up(str(MODEL_PATH), str(CHECKPOINT_PATH))

if not calamine_available():
    st.warning(
        "Не установлен python-calamine: файлы XLSB читаются медленно. "
        "Выполните `pip install python-calamine==0.11.0` и перезапустите приложение."
    )

st.title("📊 Прогнозирование трудозатрат")
st.write(
    "Веб-приложение на основе модели машинного обучения V5 "
    "для прогнозирования трудозатрат на производственные операции."
)

st.divider()

# Проверка наличия файлов модели
if not MODEL_PATH.exists() or not CHECKPOINT_PATH.exists():
    st.error(
        "Не найдены файлы модели. Проверьте наличие ONNX-модели "
        "и checkpoint в папке models/neural_network_real_data."
    )
    st.stop()

st.subheader("1. Загрузка данных")

uploaded_file = st.file_uploader(
    "Выберите файл с производственными операциями",
    type=["xlsb", "csv"],
    help="Поддерживаются файлы XLSB и CSV.",
)

if uploaded_file is not None:
    st.success(f"Файл загружен: {uploaded_file.name}")
    st.caption(f"Размер файла: {uploaded_file.size / 1024:.1f} КБ")

    if st.button("Выполнить прогноз", type="primary"):
        temp_path = None

        try:
            # Сохраняем загруженный файл во временную папку
            suffix = Path(uploaded_file.name).suffix.lower()

            with tempfile.NamedTemporaryFile(
                suffix=suffix,
                delete=False,
            ) as temp_file:
                temp_file.write(uploaded_file.getvalue())
                temp_path = Path(temp_file.name)

            with st.spinner("Модель обрабатывает данные. Пожалуйста, подождите..."):
                result = predict_from_csv(
                    csv_path=temp_path,
                    model_path=MODEL_PATH,
                    checkpoint_path=CHECKPOINT_PATH,
                    output_path=None,
                )

            metadata = result.attrs.get("metadata", {})

            st.session_state["prediction_result"] = result
            st.session_state["prediction_metadata"] = metadata
            st.session_state["source_filename"] = uploaded_file.name
            st.session_state.pop("prediction_excel", None)

        except Exception as error:
            st.error(f"Не удалось выполнить прогноз: {error}")

        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

# Отображение результатов
if "prediction_result" in st.session_state:
    result = st.session_state["prediction_result"]
    metadata = st.session_state.get("prediction_metadata", {})

    st.divider()
    st.subheader("2. Результаты прогнозирования")

    prediction_count = len(result)

    if PREDICTION_COL in result.columns:
        predictions = pd.to_numeric(
            result[PREDICTION_COL],
            errors="coerce",
        ).dropna()
    else:
        predictions = pd.Series(dtype=float)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Количество прогнозов", f"{prediction_count:,}".replace(",", " "))
    col2.metric(
        "Средний прогноз",
        f"{predictions.mean():.4f}" if not predictions.empty else "—",
        help="Средние прогнозные трудозатраты в часах в месяц.",
    )
    col3.metric(
        "Минимальный прогноз",
        f"{predictions.min():.4f}" if not predictions.empty else "—",
    )
    col4.metric(
        "Максимальный прогноз",
        f"{predictions.max():.4f}" if not predictions.empty else "—",
    )

    st.markdown("### Таблица прогнозов")
    st.dataframe(
        result,
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.subheader("3. Скачивание результатов")

    # Формируем Excel-файл с результатами один раз на прогноз
    if "prediction_excel" not in st.session_state:
        excel_buffer = BytesIO()

        with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
            result.to_excel(
                writer,
                sheet_name="Прогнозы",
                index=False,
            )

            info = pd.DataFrame(
                {
                    "Параметр": [
                        "Модель",
                        "Версия",
                        "Среда выполнения",
                        "Провайдер",
                        "Количество прогнозов",
                        "Время инференса, мс",
                        "Общее время обработки, мс",
                    ],
                    "Значение": [
                        metadata.get("model_name", "V5"),
                        metadata.get("model_version", "V5"),
                        metadata.get("runtime", "ONNX Runtime"),
                        metadata.get("provider", "CPUExecutionProvider"),
                        metadata.get("predictions_count", prediction_count),
                        metadata.get("inference_time_ms", "—"),
                        metadata.get("processing_time_ms", "—"),
                    ],
                }
            )

            info.to_excel(
                writer,
                sheet_name="Информация",
                index=False,
            )

        st.session_state["prediction_excel"] = excel_buffer.getvalue()

    st.download_button(
        label="📥 Скачать результаты в Excel",
        data=st.session_state["prediction_excel"],
        file_name="predictions_with_results.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    csv_data = result.to_csv(
        index=False,
        sep=";",
    ).encode("utf-8-sig")

    st.download_button(
        label="📥 Скачать результаты в CSV",
        data=csv_data,
        file_name="predictions.csv",
        mime="text/csv",
    )

    with st.expander("Техническая информация о модели"):
        st.json(metadata)

st.divider()
st.caption(
    "Модель V5 — Neural Residual Embedding + employee history. "
    "Прогнозирование выполняется с использованием ONNX Runtime."
)
