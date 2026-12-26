from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sqlite3
from functools import lru_cache
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data import (
    load_dataset, normalize_columns, TARGET,
    BASE_GROUPS, EMPLOYEE_GROUPS,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_DIR / "database" / "history.db"

EMPLOYEE_COL = "ФИО"
TARGET_COL = TARGET
OPERATION_COL = "Операция"
DIRECTION_COL = "Направление деятельности"


def normalize_employee_name(value: Any) -> str | None:
    if pd.isna(value):
        return None
    result = " ".join(str(value).strip().split())
    if not result or result.lower() in {"nan", "none"}:
        return None
    return result.casefold()


def json_value(value: Any) -> Any:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, np.generic):
        return value.item()
    return value


def get_period(row: pd.Series) -> str | None:
    value = row.get("Период")
    if pd.notna(value):
        text = str(value).strip()
        match = __import__("re").search(r"(20\d{2})", text)
        month_match = __import__("re").match(r"^(\d{1,2})", text)
        if match and month_match:
            month = int(month_match.group(1))
            if 1 <= month <= 12:
                return f"{int(match.group(1)):04d}-{month:02d}"
        parsed = pd.to_datetime(value, errors="coerce")
        if pd.notna(parsed):
            return parsed.strftime("%Y-%m")
    year, month = row.get("Год"), row.get("Месяц")
    if pd.notna(year) and pd.notna(month):
        try:
            return f"{int(year):04d}-{int(month):02d}"
        except (ValueError, TypeError):
            return None
    return None


def calculate_file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_database(db_path: Path = DEFAULT_DB_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as connection:
        connection.executescript("""
        CREATE TABLE IF NOT EXISTS operations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_key TEXT NOT NULL UNIQUE,
            employee_name TEXT,
            period TEXT,
            operation TEXT,
            direction TEXT,
            target_hours REAL NOT NULL,
            payload_json TEXT NOT NULL,
            imported_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_operations_employee
            ON operations(employee_name);
        CREATE INDEX IF NOT EXISTS idx_operations_period
            ON operations(period);
        CREATE INDEX IF NOT EXISTS idx_operations_employee_period
            ON operations(employee_name, period);
        CREATE TABLE IF NOT EXISTS import_batches (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_hash TEXT NOT NULL UNIQUE,
            file_name TEXT NOT NULL,
            imported_at TEXT NOT NULL,
            rows_seen INTEGER NOT NULL,
            rows_imported INTEGER NOT NULL,
            rows_without_employee INTEGER NOT NULL,
            rows_without_target INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS feature_cache_snapshots (
            snapshot_period TEXT PRIMARY KEY,
            source_max_period TEXT,
            built_at TEXT NOT NULL,
            history_rows INTEGER NOT NULL,
            aggregate_rows INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS feature_aggregates (
            snapshot_period TEXT NOT NULL,
            group_name TEXT NOT NULL,
            keys_json TEXT NOT NULL,
            mean_value REAL,
            median_value REAL,
            n INTEGER,
            std_value REAL,
            recent_mean REAL,
            recent_median REAL,
            recent_n INTEGER,
            PRIMARY KEY (snapshot_period, group_name, keys_json)
        );
        CREATE INDEX IF NOT EXISTS idx_feature_aggregates_period_group
            ON feature_aggregates(snapshot_period, group_name);
        """)


def import_history(data_path: str | Path, db_path: Path = DEFAULT_DB_PATH) -> dict:
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(data_path)
    df = load_dataset(data_path)

    required = {EMPLOYEE_COL, TARGET_COL}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Отсутствуют столбцы: {missing}")

    file_hash = calculate_file_hash(data_path)
    imported_at = datetime.now().astimezone().isoformat()
    create_database(db_path)

    with sqlite3.connect(db_path) as connection:
        existing = connection.execute(
            "SELECT id FROM import_batches WHERE file_hash = ?", (file_hash,)
        ).fetchone()
        if existing:
            print("Этот файл уже импортирован.")
            return {"status": "already_imported"}

    rows_imported = 0
    rows_without_employee = 0
    rows_without_target = 0
    occurrences = {}

    with sqlite3.connect(db_path) as connection:
        for _, row in df.iterrows():
            target = pd.to_numeric(
                pd.Series([row[TARGET_COL]]), errors="coerce"
            ).iloc[0]
            if pd.isna(target):
                rows_without_target += 1
                continue

            employee_name = normalize_employee_name(row[EMPLOYEE_COL])
            if employee_name is None:
                rows_without_employee += 1

            payload = {
                str(column): json_value(value)
                for column, value in row.items()
            }
            payload_json = json.dumps(
                payload, ensure_ascii=False, sort_keys=True, default=str
            )
            signature = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
            occurrence = occurrences.get(signature, 0)
            occurrences[signature] = occurrence + 1
            source_key = hashlib.sha256(
                f"{signature}:{occurrence}".encode("utf-8")
            ).hexdigest()

            operation = row.get(OPERATION_COL)
            direction = row.get(DIRECTION_COL)
            operation = None if pd.isna(operation) else str(operation).strip()
            direction = None if pd.isna(direction) else str(direction).strip()

            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO operations (
                    source_key, employee_name, period, operation, direction,
                    target_hours, payload_json, imported_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source_key, employee_name, get_period(row), operation,
                    direction, float(target), payload_json, imported_at,
                ),
            )
            rows_imported += cursor.rowcount

        connection.execute(
            """
            INSERT INTO import_batches (
                file_hash, file_name, imported_at, rows_seen, rows_imported,
                rows_without_employee, rows_without_target
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                file_hash, data_path.name, imported_at, len(df), rows_imported,
                rows_without_employee, rows_without_target,
            ),
        )

        # Новые факты могут изменить агрегаты для этого и всех последующих месяцев.
        if rows_imported:
            min_period = connection.execute(
                "SELECT MIN(period) FROM operations WHERE imported_at = ?",
                (imported_at,),
            ).fetchone()[0]
            if min_period:
                connection.execute(
                    "DELETE FROM feature_aggregates WHERE snapshot_period > ?",
                    (min_period,),
                )
                connection.execute(
                    "DELETE FROM feature_cache_snapshots WHERE snapshot_period > ?",
                    (min_period,),
                )

    result = {
        "status": "success",
        "rows_seen": len(df),
        "rows_imported": rows_imported,
        "rows_without_employee": rows_without_employee,
        "rows_without_target": rows_without_target,
    }
    print("\\nРезультат загрузки:")
    for key, value in result.items():
        print(f"{key}: {value}")
    return result


def _to_json_key(value):
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    return value


def build_feature_snapshot(
    snapshot_period: str,
    db_path: Path = DEFAULT_DB_PATH,
    force: bool = False,
) -> dict:
    """Предварительно рассчитывает агрегаты строго до указанного месяца."""
    try:
        snap = datetime.strptime(snapshot_period, "%Y-%m")
    except ValueError as exc:
        raise ValueError("Период должен иметь формат YYYY-MM.") from exc

    if not 1 <= snap.month <= 12:
        raise ValueError("Некорректный месяц.")

    db_path = Path(db_path)
    create_database(db_path)

    with sqlite3.connect(db_path) as connection:
        existing = connection.execute(
            "SELECT history_rows, aggregate_rows FROM feature_cache_snapshots "
            "WHERE snapshot_period = ?", (snapshot_period,)
        ).fetchone()
        if existing and not force:
            return {
                "status": "already_exists",
                "snapshot_period": snapshot_period,
                "history_rows": existing[0],
                "aggregate_rows": existing[1],
            }

        records = connection.execute(
            """
            SELECT period, target_hours, payload_json
            FROM operations
            WHERE period < ? AND target_hours IS NOT NULL AND target_hours >= 0
            ORDER BY period
            """,
            (snapshot_period,),
        ).fetchall()

    if not records:
        raise ValueError(f"Нет фактической истории до {snapshot_period}.")

    history = normalize_columns(
        pd.DataFrame([json.loads(r[2]) for r in records])
    )
    history[TARGET] = pd.to_numeric([r[1] for r in records], errors="coerce")
    periods = pd.Series([r[0] for r in records], dtype="string")
    history["Год"] = pd.to_numeric(periods.str.slice(0, 4), errors="coerce")
    history["Месяц"] = pd.to_numeric(periods.str.slice(5, 7), errors="coerce")
    history = history.dropna(subset=["Год", "Месяц", TARGET]).copy()
    history["Год"] = history["Год"].astype(int)
    history["Месяц"] = history["Месяц"].astype(int)

    if EMPLOYEE_COL not in history:
        raise ValueError("В истории отсутствует столбец ФИО.")
    history["_person_key"] = (
        history[EMPLOYEE_COL].astype("string").fillna("").str.strip()
        .str.casefold().str.replace(r"\s+", " ", regex=True)
    ).replace("", np.nan)

    history = history[history[TARGET].notna() & (history[TARGET] >= 0)].copy()
    snap_index = snap.year * 12 + snap.month
    month_index = history["Год"] * 12 + history["Месяц"]
    recent = history[month_index >= snap_index - 3].copy()

    groups = {**BASE_GROUPS, **EMPLOYEE_GROUPS}
    cache_rows = []

    for group_name, keys in groups.items():
        missing = [key for key in keys if key not in history.columns]
        if missing:
            raise ValueError(f"Для {group_name} отсутствуют поля: {missing}")

        all_stats = (
            history.groupby(keys, dropna=False)[TARGET]
            .agg(["mean", "median", "count", "std"]).reset_index()
        )
        recent_stats = (
            recent.groupby(keys, dropna=False)[TARGET]
            .agg(["mean", "median", "count"]).reset_index()
            .rename(columns={
                "mean": "recent_mean",
                "median": "recent_median",
                "count": "recent_n",
            })
        )
        merged = all_stats.merge(recent_stats, on=keys, how="left", sort=False)

        for record in merged.to_dict("records"):
            key_json = json.dumps(
                [_to_json_key(record[key]) for key in keys],
                ensure_ascii=False,
                separators=(",", ":"),
            )

            def f(name):
                value = record.get(name)
                return None if pd.isna(value) else float(value)

            def n(name):
                value = record.get(name)
                return None if pd.isna(value) else int(value)

            cache_rows.append((
                snapshot_period, group_name, key_json,
                f("mean"), f("median"), n("count"), f("std"),
                f("recent_mean"), f("recent_median"), n("recent_n"),
            ))

    source_max_period = max(r[0] for r in records)
    built_at = datetime.now().astimezone().isoformat()

    with sqlite3.connect(db_path) as connection:
        connection.execute(
            "DELETE FROM feature_aggregates WHERE snapshot_period = ?",
            (snapshot_period,),
        )
        connection.execute(
            "DELETE FROM feature_cache_snapshots WHERE snapshot_period = ?",
            (snapshot_period,),
        )
        connection.executemany(
            """
            INSERT INTO feature_aggregates (
                snapshot_period, group_name, keys_json, mean_value,
                median_value, n, std_value, recent_mean, recent_median, recent_n
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            cache_rows,
        )
        connection.execute(
            """
            INSERT INTO feature_cache_snapshots (
                snapshot_period, source_max_period, built_at,
                history_rows, aggregate_rows
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (snapshot_period, source_max_period, built_at,
             len(history), len(cache_rows)),
        )

    result = {
        "status": "success",
        "snapshot_period": snapshot_period,
        "source_max_period": source_max_period,
        "history_rows": len(history),
        "aggregate_rows": len(cache_rows),
        "groups": len(groups),
    }
    print("\\nСнимок исторических агрегатов создан:")
    for key, value in result.items():
        print(f"{key}: {value}")
    return result


def load_feature_snapshot(
    snapshot_period: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict:
    """Загружает готовые агрегаты конкретного месяца из SQLite."""
    db_path = Path(db_path)
    if not db_path.exists():
        raise FileNotFoundError(f"База данных не найдена: {db_path}")

    with sqlite3.connect(db_path) as connection:
        meta = connection.execute(
            """
            SELECT source_max_period, built_at, history_rows, aggregate_rows
            FROM feature_cache_snapshots WHERE snapshot_period = ?
            """,
            (snapshot_period,),
        ).fetchone()

        if meta is None:
            raise ValueError(
                f"Нет кэша для {snapshot_period}. "
                f"Сначала выполните --build-cache {snapshot_period}."
            )

        rows = connection.execute(
            """
            SELECT group_name, keys_json, mean_value, median_value, n,
                   std_value, recent_mean, recent_median, recent_n
            FROM feature_aggregates
            WHERE snapshot_period = ?
            """,
            (snapshot_period,),
        ).fetchall()

    groups = {**BASE_GROUPS, **EMPLOYEE_GROUPS}
    collected = {name: [] for name in groups}

    for row in rows:
        group_name, keys_json, mean, median, count, std, rmean, rmedian, rcount = row
        key_values = json.loads(keys_json)
        keys = groups[group_name]
        item = dict(zip(keys, key_values))
        item.update({
            "__mean": mean,
            "__median": median,
            "__count": count,
            "__std": std,
            "__recent_mean": rmean,
            "__recent_median": rmedian,
            "__recent_count": rcount,
        })
        collected[group_name].append(item)

    result_groups = {}
    for name, items in collected.items():
        columns = groups[name] + [
            "__mean", "__median", "__count", "__std",
            "__recent_mean", "__recent_median", "__recent_count",
        ]
        result_groups[name] = pd.DataFrame(items, columns=columns)

    return {
        "groups": result_groups,
        "metadata": {
            "snapshot_period": snapshot_period,
            "source_max_period": meta[0],
            "built_at": meta[1],
            "history_rows": int(meta[2]),
            "aggregate_rows": int(meta[3]),
        },
    }


def show_database_stats(db_path: Path = DEFAULT_DB_PATH) -> None:
    if not db_path.exists():
        print("База данных не найдена.")
        return
    with sqlite3.connect(db_path) as connection:
        total = connection.execute("SELECT COUNT(*) FROM operations").fetchone()[0]
        employees = connection.execute(
            "SELECT COUNT(DISTINCT employee_name) FROM operations "
            "WHERE employee_name IS NOT NULL"
        ).fetchone()[0]
        periods = connection.execute(
            "SELECT MIN(period), MAX(period) FROM operations"
        ).fetchone()
        batches = connection.execute(
            "SELECT COUNT(*) FROM import_batches"
        ).fetchone()[0]
        without_name = connection.execute(
            "SELECT COUNT(*) FROM operations WHERE employee_name IS NULL"
        ).fetchone()[0]
        snapshots = connection.execute(
            "SELECT COUNT(*) FROM feature_cache_snapshots"
        ).fetchone()[0]

    print("\\nСтатистика базы данных:")
    print(f"Всего фактических операций: {total}")
    print(f"Уникальных ФИО: {employees}")
    print(f"Операций без ФИО: {without_name}")
    print(f"Первый период: {periods[0]}")
    print(f"Последний период: {periods[1]}")
    print(f"Импортировано файлов: {batches}")
    print(f"Готовых снимков агрегатов: {snapshots}")


def verify_operation_code(db_path: Path, operation_code: int) -> None:
    """Проверяет наличие конкретного кода операции в импортированной базе."""
    with sqlite3.connect(db_path) as connection:
        rows = connection.execute(
            "SELECT payload_json FROM operations"
        ).fetchall()

    matched = []
    for (payload,) in rows:
        data = json.loads(payload)
        value = data.get("Код операции")

        try:
            if int(float(value)) == operation_code:
                matched.append(data)
        except (ValueError, TypeError):
            continue

    print(f"\nПроверка кода операции {operation_code}:")
    print(f"Найдено записей: {len(matched)}")

    if matched:
        periods = sorted({
            str(row.get("Период", "не указан"))
            for row in matched
        })
        print(f"Периоды: {', '.join(periods)}")
        print("Примеры операций:")
        for row in matched[:3]:
            print(
                "ФИО:", row.get("ФИО"),
                "| Операция:", row.get("Операция"),
                "| Трудозатраты:", row.get(TARGET),
            )


def _snapshot_file(period: str, db_path: Path) -> Path:
    return db_path.parent / "snapshots" / f"{period}.pkl"


@lru_cache(maxsize=8)
def _load_snapshot_file(period: str, db_path_str: str) -> dict:
    path = _snapshot_file(period, Path(db_path_str))
    if not path.is_file():
        raise ValueError(f"Нет быстрого снимка для {period}.")
    with path.open("rb") as file:
        return pickle.load(file)


def save_snapshot_file(snapshot: dict, period: str, db_path: Path = DEFAULT_DB_PATH) -> Path:
    db_path = Path(db_path)
    path = _snapshot_file(period, db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".pkl.tmp")
    with temp.open("wb") as file:
        pickle.dump(snapshot, file, protocol=pickle.HIGHEST_PROTOCOL)
    temp.replace(path)
    _load_snapshot_file.cache_clear()
    return path


def load_snapshot_fast(
    snapshot_period: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict:
    """Быстрая загрузка снимка: память → бинарный файл → SQLite."""
    db_path = Path(db_path)
    try:
        return _load_snapshot_file(snapshot_period, str(db_path))
    except ValueError:
        pass

    snapshots_dir = db_path.parent / "snapshots"
    available = sorted(
        path.stem
        for path in snapshots_dir.glob("*.pkl")
        if path.stem <= snapshot_period
    ) if snapshots_dir.is_dir() else []
    if not available:
        raise ValueError(
            f"Нет быстрого снимка для {snapshot_period}. "
            "Запустите: python -m src.database --build-fast-cache"
        )
    source_period = available[-1]
    snapshot = _load_snapshot_file(source_period, str(db_path))
    if source_period != snapshot_period:
        snapshot = {
            "groups": snapshot["groups"],
            "metadata": {
                **snapshot["metadata"],
                "snapshot_period": snapshot_period,
                "source_snapshot_period": source_period,
            },
        }
        save_snapshot_file(snapshot, snapshot_period, db_path)
    return snapshot


def build_fast_snapshots(db_path: Path = DEFAULT_DB_PATH, periods=None) -> list[str]:
    """Одним проходом строит бинарные снимки для всех доступных месяцев."""
    from src.data import _prepare_v5_frame

    db_path = Path(db_path)
    with sqlite3.connect(db_path) as connection:
        records = connection.execute(
            """
            SELECT period, target_hours, payload_json
            FROM operations
            WHERE target_hours IS NOT NULL AND target_hours >= 0
            ORDER BY period
            """
        ).fetchall()

    if not records:
        raise ValueError("В базе нет фактических операций.")

    history = normalize_columns(
        pd.DataFrame([json.loads(row[2]) for row in records])
    )
    history[TARGET] = pd.to_numeric([row[1] for row in records], errors="coerce")
    periods_series = pd.Series([row[0] for row in records], dtype="string")
    history["Год"] = pd.to_numeric(periods_series.str.slice(0, 4), errors="coerce")
    history["Месяц"] = pd.to_numeric(periods_series.str.slice(5, 7), errors="coerce")
    history = history.dropna(subset=["Год", "Месяц", TARGET]).copy()
    history["Год"] = history["Год"].astype(int)
    history["Месяц"] = history["Месяц"].astype(int)
    history = _prepare_v5_frame(history)
    month_index = history["Год"] * 12 + history["Месяц"]
    source_max_period = max(row[0] for row in records)
    max_period_index = int(source_max_period[:4]) * 12 + int(source_max_period[5:7])

    if periods is None:
        first = int(month_index.min()) + 1
        periods = [
            f"{idx // 12:04d}-{idx % 12:02d}"
            for idx in range(first, max_period_index + 3)
        ]

    groups = {**BASE_GROUPS, **EMPLOYEE_GROUPS}
    built = []
    cached_groups = None
    cached_source = None

    for period in periods:
        snap_index = int(period[:4]) * 12 + int(period[5:7])
        if snap_index <= month_index.min():
            continue
        effective_index = min(snap_index, max_period_index + 1)
        if cached_source == effective_index and cached_groups is not None:
            groups_data = cached_groups
        else:
            past = history[month_index < effective_index]
            recent = past[month_index.loc[past.index] >= effective_index - 3]
            groups_data = {}
            for group_name, keys in groups.items():
                all_stats = (
                    past.groupby(keys, dropna=False)[TARGET]
                    .agg(["mean", "median", "count", "std"])
                    .rename(columns={
                        "mean": "__mean", "median": "__median",
                        "count": "__count", "std": "__std",
                    })
                )
                recent_stats = (
                    recent.groupby(keys, dropna=False)[TARGET]
                    .agg(["mean", "median", "count"])
                    .rename(columns={
                        "mean": "__recent_mean", "median": "__recent_median",
                        "count": "__recent_count",
                    })
                )
                groups_data[group_name] = all_stats.join(
                    recent_stats, how="left"
                ).reset_index()
            cached_groups = groups_data
            cached_source = effective_index

        snapshot = {
            "groups": groups_data,
            "metadata": {
                "snapshot_period": period,
                "source_max_period": source_max_period,
                "built_at": datetime.now().astimezone().isoformat(),
                "history_rows": int(len(history[month_index < effective_index])),
                "aggregate_rows": int(sum(len(df) for df in groups_data.values())),
            },
        }
        save_snapshot_file(snapshot, period, db_path)
        built.append(period)

    return built


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str)
    parser.add_argument("--db", type=str, default=str(DEFAULT_DB_PATH))
    parser.add_argument("--stats", action="store_true")
    parser.add_argument("--build-cache", type=str)
    parser.add_argument("--force-cache", action="store_true")
    parser.add_argument("--build-fast-cache", action="store_true")
    parser.add_argument("--verify-operation", type=int)
    args = parser.parse_args()

    db_path = Path(args.db)
    create_database(db_path)

    if args.data:
        import_history(args.data, db_path=db_path)

    if args.stats:
        show_database_stats(db_path)

    if args.build_cache:
        build_feature_snapshot(
            args.build_cache, db_path=db_path, force=args.force_cache
        )

    if args.build_fast_cache:
        build_fast_snapshots(db_path=db_path)

    if args.verify_operation is not None:
        verify_operation_code(db_path, args.verify_operation)


if __name__ == "__main__":
    main()


