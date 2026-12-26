"""Подготовка входов V5. Исторические агрегаты строятся только по прошлым месяцам."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

TARGET = "Трудозатраты (ч./мес.)"
PERIOD_COL = "Период"
MISSING = "__MISSING__"

BASE_GROUPS = {
    "операция": ["Операция"],
    "операция_направление": ["Операция", "Направление деятельности"],
    "операция_должность": ["Операция", "Должность"],
    "операция_отдел": ["Операция", "Отдел по штату"],
    "операция_сегмент": ["Операция", "Сегмент"],
    "операция_бе": ["Операция", "БЕ ДЗО"],
    "операция_организация": ["Операция", "Организация"],
    "операция_управление": ["Операция", "Управление"],
}
EMPLOYEE_GROUPS = {
    "исполнитель": ["_person_key"],
    "исполнитель_операция": ["_person_key", "Операция"],
    "исполнитель_операция_направление": [
        "_person_key", "Операция", "Направление деятельности"
    ],
}


def normalize_columns(df):
    df = df.copy()
    df.columns = (
        df.columns.astype(str)
        .str.replace("\ufeff", "", regex=False)
        .str.replace("\xa0", " ", regex=False)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    if df.columns.duplicated().any():
        raise ValueError("После нормализации есть повторяющиеся названия столбцов.")
    return df


def load_dataset(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(
        path,
        sep=",",
        encoding="utf-8-sig",
        dtype={"Табельный номер": "string"},
        quotechar='"',
    )
    elif path.suffix.lower() == ".xlsb":
        try:
            df = pd.read_excel(
                path, sheet_name="2026 год", header=3, engine="calamine"
            )
        except ImportError as error:
            raise ImportError(
                "Для быстрого чтения XLSB установите: pip install python-calamine==0.11.0"
            ) from error
        df = df.dropna(how="all")
    else:
        raise ValueError("Поддерживаются CSV и XLSB.")

    df = normalize_columns(df)
    if PERIOD_COL not in df:
        raise ValueError(f"Нет столбца {PERIOD_COL!r}")
    if TARGET not in df:
        df[TARGET] = np.nan

    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    period = df[PERIOD_COL].astype("string").str.strip()
    df["Месяц"] = pd.to_numeric(
        period.str.extract(r"^(\d{1,2})")[0], errors="coerce"
    )
    df["Год"] = pd.to_numeric(
        period.str.extract(r"(20\d{2})")[0], errors="coerce"
    )
    df = df.dropna(subset=["Месяц", "Год"]).copy()
    df["Месяц"] = df["Месяц"].astype(int)
    df["Год"] = df["Год"].astype(int)
    df = df[df["Месяц"].between(1, 12)].copy()
    return df.reset_index(drop=True)


def _add_group_features(frame, history, recent, groups, prefix, recent_prefix=None):
    for group_name, keys in groups.items():
        stats = ["mean", "median", "count", "std"]
        if len(history):
            agg = history.groupby(keys, dropna=False)[TARGET].agg(stats).reset_index()
            agg = agg.rename(
                columns={s: f"{prefix}{group_name}_{s}" for s in stats}
            )
            frame = frame.merge(agg, on=keys, how="left", sort=False)
        else:
            for stat in stats:
                frame[f"{prefix}{group_name}_{stat}"] = np.nan

        if recent_prefix is not None:
            recent_stats = ["mean", "median", "count"]
            if len(recent):
                agg = (
                    recent.groupby(keys, dropna=False)[TARGET]
                    .agg(recent_stats)
                    .reset_index()
                )
                agg = agg.rename(
                    columns={
                        s: f"{recent_prefix}{group_name}_{s}"
                        for s in recent_stats
                    }
                )
                frame = frame.merge(agg, on=keys, how="left", sort=False)
            else:
                for stat in recent_stats:
                    frame[f"{recent_prefix}{group_name}_{stat}"] = np.nan
    return frame


def _prepare_v5_frame(data):
    df = normalize_columns(data)
    if TARGET not in df:
        df[TARGET] = np.nan
    if PERIOD_COL not in df:
        raise ValueError(f"Нет столбца {PERIOD_COL!r}")

    period = df[PERIOD_COL].astype("string").str.strip()
    df["Месяц"] = pd.to_numeric(
        period.str.extract(r"^(\d{1,2})")[0], errors="coerce"
    )
    df["Год"] = pd.to_numeric(
        period.str.extract(r"(20\d{2})")[0], errors="coerce"
    )
    if df[["Месяц", "Год"]].isna().any().any():
        raise ValueError("В данных обнаружен некорректный период.")

    df["Месяц"] = df["Месяц"].astype(int)
    df["Год"] = df["Год"].astype(int)
    if not df["Месяц"].between(1, 12).all():
        raise ValueError("Месяц должен быть в диапазоне от 1 до 12.")

    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    if "ФИО" in df:
        person = (
            df["ФИО"].astype("string").fillna("").str.strip()
            .str.casefold().str.replace(r"\s+", " ", regex=True)
        )
    elif "Табельный номер" in df:
        person = df["Табельный номер"].astype("string").fillna("").str.strip()
    else:
        raise ValueError(
            "Для персональных исторических признаков V5 нужен столбец "
            "«ФИО» либо «Табельный номер»."
        )
    df["_person_key"] = person.replace("", np.nan)
    return df


def _add_cached_group_features(frame, cached_groups):
    """Добавляет уже рассчитанные агрегаты из SQLite без groupby по всей истории."""
    for group_name, keys in {**BASE_GROUPS, **EMPLOYEE_GROUPS}.items():
        if group_name not in cached_groups:
            raise ValueError(f"В кэше отсутствует группа {group_name!r}")

        agg = cached_groups[group_name]
        required = set(keys)
        missing = required - set(agg.columns)
        if missing:
            raise ValueError(
                f"В кэше группы {group_name} отсутствуют ключи: {sorted(missing)}"
            )

        rename = {
            "__mean": f"История_{group_name}_mean",
            "__median": f"История_{group_name}_median",
            "__count": f"История_{group_name}_count",
            "__std": f"История_{group_name}_std",
            "__recent_mean": f"Недавняя_{group_name}_mean",
            "__recent_median": f"Недавняя_{group_name}_median",
            "__recent_count": f"Недавняя_{group_name}_count",
        }
        selected = agg[keys + list(rename)].rename(columns=rename)
        frame = frame.merge(selected, on=keys, how="left", sort=False)

        # Для групп исполнителя исторические названия признаков отличаются.
        if group_name in EMPLOYEE_GROUPS:
            employee_rename = {
                f"История_{group_name}_mean": f"Сотрудник_{group_name}_mean",
                f"История_{group_name}_median": f"Сотрудник_{group_name}_median",
                f"История_{group_name}_count": f"Сотрудник_{group_name}_count",
                f"История_{group_name}_std": f"Сотрудник_{group_name}_std",
                f"Недавняя_{group_name}_mean": f"Сотрудник_последние3м_{group_name}_mean",
                f"Недавняя_{group_name}_median": f"Сотрудник_последние3м_{group_name}_median",
                f"Недавняя_{group_name}_count": f"Сотрудник_последние3м_{group_name}_count",
            }
            frame = frame.rename(columns=employee_rename)

    return frame


def build_v5_features(data, checkpoint, history=None, cached_groups=None):
    """
    Строит признаки V5.
    Для обучения cached_groups=None: статистики считаются по прошлым месяцам.
    Для инференса cached_groups содержит готовый снимок из SQLite.
    """
    df = _prepare_v5_frame(data)

    cat = checkpoint["categorical_features"]
    missing = [c for c in cat if c not in df.columns]
    if missing:
        raise ValueError("Нет категориальных столбцов: " + ", ".join(missing))

    if cached_groups is not None:
        months = df[["Год", "Месяц"]].drop_duplicates()
        if len(months) != 1:
            raise ValueError(
                "Кэшированный инференс рассчитан на один месяц в одном файле. "
                "Разделите файл по месяцам."
            )
        frame = df.copy()
        frame["_person_key"] = frame["_person_key"].astype("string")
        frame = _add_cached_group_features(frame, cached_groups)
        result = frame.drop(columns=["_person_key"], errors="ignore")
    else:
        if history is not None and len(history) > 0:
            external = _prepare_v5_frame(history)
            source = pd.concat([external, df], ignore_index=True, sort=False)
        else:
            source = df.copy()

        rowid = np.arange(len(df))
        df["_v5_rowid"] = rowid
        parts = []

        months = (
            df[["Год", "Месяц"]].drop_duplicates()
            .sort_values(["Год", "Месяц"])
            .itertuples(index=False, name=None)
        )

        for year, month in months:
            current_index = year * 12 + month
            cur = df[(df["Год"] == year) & (df["Месяц"] == month)].copy()
            hist = source[
                (source["Год"] * 12 + source["Месяц"]) < current_index
            ].copy()
            recent = hist[
                (recent_index := hist["Год"] * 12 + hist["Месяц"])
                >= current_index - 3
            ].copy()

            hist = hist[hist[TARGET].notna() & (hist[TARGET] >= 0)].copy()
            recent = recent[
                recent[TARGET].notna() & (recent[TARGET] >= 0)
            ].copy()

            cur = _add_group_features(
                cur, hist, recent, BASE_GROUPS, "История_", "Недавняя_"
            )
            cur = _add_group_features(
                cur, hist, recent, EMPLOYEE_GROUPS,
                "Сотрудник_", "Сотрудник_последние3м_"
            )
            parts.append(cur)

        result = (
            pd.concat(parts, ignore_index=True)
            .sort_values("_v5_rowid")
            .drop(columns=["_v5_rowid", "_person_key"], errors="ignore")
            .reset_index(drop=True)
        )

    for col in checkpoint["numeric_features"]:
        if col not in result.columns:
            result[col] = np.nan
    for col in checkpoint["categorical_features"]:
        result[col] = result[col].fillna(MISSING).astype(str)

    return result


def prepare_model_inputs(data, checkpoint, history=None, cached_groups=None):
    frame = build_v5_features(
        data, checkpoint, history=history, cached_groups=cached_groups
    )
    numeric_features = checkpoint["numeric_features"]
    categorical_features = checkpoint["categorical_features"]

    numeric = frame[numeric_features].apply(pd.to_numeric, errors="coerce").copy()
    for col in numeric_features:
        if col != "Месяц":
            numeric[col] = np.log1p(numeric[col].clip(lower=0))

    x_num = checkpoint["scaler"].transform(
        checkpoint["imputer"].transform(numeric)
    ).astype("float32")

    cats = []
    for col in categorical_features:
        mapping = checkpoint["category_maps"][col]
        cats.append(
            frame[col].map(mapping).fillna(0).astype("int64").to_numpy()
        )
    x_cat = np.stack(cats, axis=1).astype("int64")
    return x_num, x_cat, frame
