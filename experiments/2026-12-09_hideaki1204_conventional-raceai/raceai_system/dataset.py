from __future__ import annotations

import gzip
import os
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import (
    JRA_VENUE_NAMES,
    clean_text,
    distance_bin,
    parse_date,
    parse_float,
    parse_horse_weight,
    parse_pass_order,
    parse_sex_age,
    parse_time_to_seconds,
    race_class_from_name,
    race_no_from_race_id,
    season_from_date,
    venue_code_from_race_id,
)

TARGET_COLUMNS = ["is_win", "is_place", "finish_position"]
CURRENT_RACE_WEIGHT_FEATURES = frozenset(
    {
        "horse_weight",
        "weight_diff",
        "horse_weight_rank",
        "weight_diff_rank",
        "entry_horse_weight",
        "entry_weight_diff",
    }
)
LEAK_COLUMNS = {
    "finish_position",
    "finish_time_sec",
    "last_3f",
    "pass_first",
    "pass_last",
    "finish_position_pct",
    "time_per_100m",
    "last3f_rank_pct",
    "pass_first_pct",
    "finish_gain",
    "finish_margin",
    "margin_to_previous_lengths",
    "result_enriched_at",
    "race_lap_first3f",
    "race_lap_first4f",
    "race_lap_last3f",
    "race_lap_last4f",
    "race_lap_pace_balance",
    "is_win",
    "is_place",
    "is_longshot_place",
    "row_num",
    "time",
    "pass_order",
    "source",
}


def _atomic_write_gzip_csv(frame: pd.DataFrame, output: Path) -> None:
    temporary = output.with_name(f"{output.name}.tmp.{os.getpid()}")
    try:
        frame.to_csv(temporary, index=False, compression="gzip")
        with gzip.open(temporary, "rb") as stream:
            while stream.read(1024 * 1024):
                pass
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass


BASE_CATEGORICAL = [
    "sex",
    "circuit",
    "track_type",
    "track_direction",
    "weather",
    "track_condition",
    "venue_code",
    "venue_name",
    "distance_bin",
    "season",
    "race_class",
    "ped_1_id",
    "ped_2_id",
    "ped_3_id",
    "ped_4_id",
]

RAW_ENTITY_ID_FEATURES = frozenset({"ped_1_id", "ped_2_id", "ped_3_id", "ped_4_id"})


def _has_usable_signal(series: pd.Series, categorical: bool, row_count: int) -> bool:
    if categorical:
        values = series.fillna("").astype(str).str.strip()
        values = values[~values.isin(["", "nan", "None", "<NA>"])]
    else:
        values = (
            pd.to_numeric(series, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
    if values.empty:
        return False
    return row_count <= 1 or values.nunique(dropna=True) > 1


def connect_readonly(db_path: Path) -> sqlite3.Connection:
    uri = f"file:{db_path}?mode=ro"
    return sqlite3.connect(uri, uri=True, timeout=60.0)


def _read_sql(conn: sqlite3.Connection, sql: str) -> pd.DataFrame:
    return pd.read_sql_query(sql, conn)


def _load_clean_csv(root: Path) -> pd.DataFrame | None:
    path = root / "data" / "race_results_v2.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, dtype={"race_id": str, "umaban": str, "waku": str})
    df = df.rename(
        columns={
            "row_num": "finish_position",
            "jockey": "jockey_name",
            "up_3f": "last_3f",
            "weight": "horse_weight_raw",
        }
    )
    df["source"] = "race_results_v2.csv"
    return df


def _load_db_results(conn: sqlite3.Connection) -> pd.DataFrame:
    df = _read_sql(conn, "select * from race_results")
    df = df.rename(
        columns={"row_num": "finish_position", "horse_weight": "horse_weight_raw"}
    )
    df["source"] = "race_database.db"
    return df


def _load_id_map(conn: sqlite3.Connection) -> pd.DataFrame:
    return _read_sql(
        conn,
        """
        select race_id, umaban, horse_id, jockey_id, trainer_id
        from race_results
        """,
    )


def _load_environment(conn: sqlite3.Connection) -> pd.DataFrame:
    env = _read_sql(conn, "select * from race_environment")
    if env.empty:
        return env
    return env.rename(
        columns={
            "race_date": "env_race_date",
            "race_place_info": "env_race_place_info",
            "race_name": "env_race_name",
            "track_type": "env_track_type",
            "track_direction": "env_track_direction",
            "distance": "env_distance",
            "weather": "env_weather",
            "track_condition": "env_track_condition",
            "start_time": "env_start_time",
        }
    )


def _load_race_info(conn: sqlite3.Connection) -> pd.DataFrame:
    info = _read_sql(conn, "select * from race_info")
    if info.empty:
        return info
    return info.rename(
        columns={
            "race_name": "info_race_name",
            "course_type": "info_track_type",
            "distance": "info_distance",
            "weather": "info_weather",
            "course_condition": "info_track_condition",
            "race_date": "info_race_date",
        }
    )


def _load_pedigree(conn: sqlite3.Connection) -> pd.DataFrame:
    cols = ["horse_id", "ped_1_id", "ped_2_id", "ped_3_id", "ped_4_id"]
    try:
        return _read_sql(conn, f"select {', '.join(cols)} from horse_pedigree")
    except Exception:
        return pd.DataFrame(columns=cols)


def _load_official_entry_stats(conn: sqlite3.Connection) -> pd.DataFrame:
    try:
        return _read_sql(conn, "select * from nar_official_entry_stats")
    except Exception:
        return pd.DataFrame(columns=["race_id", "umaban"])


def _coalesce(df: pd.DataFrame, columns: list[str], default: object = "") -> pd.Series:
    out = pd.Series(pd.NA, index=df.index, dtype="object")
    for column in columns:
        if column in df.columns:
            values = df[column]
            empty = out.isna() | out.astype(str).isin(["", "nan", "None", "<NA>"])
            out.loc[empty] = values.loc[empty]
    return out.mask(out.isna(), default)


def _prepare_base(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["race_id"] = df["race_id"].astype(str)
    df["umaban"] = df["umaban"].map(clean_text)
    df["waku"] = df["waku"].map(clean_text)

    df["finish_position"] = df["finish_position"].map(parse_float)
    df["is_win"] = (df["finish_position"] == 1).astype(int)
    df["is_place"] = (df["finish_position"] <= 3).astype(int)

    if "sex_age" in df.columns:
        parsed = df["sex_age"].map(parse_sex_age)
        df["sex"] = [x[0] for x in parsed]
        df["age"] = [x[1] for x in parsed]
    else:
        df["sex"] = df.get("sex", "").map(clean_text)
        df["age"] = df.get("age", np.nan).map(parse_float)

    df["handicap"] = df.get("handicap", np.nan).map(parse_float)
    df["odds"] = df.get("odds", np.nan).map(parse_float)
    df["popularity"] = df.get("popularity", np.nan).map(parse_float)
    df["finish_time_sec"] = df.get("time", np.nan).map(parse_time_to_seconds)
    df["last_3f"] = df.get("last_3f", np.nan).map(parse_float)

    if "horse_weight_raw" not in df.columns:
        df["horse_weight_raw"] = ""
    parsed_weight = df["horse_weight_raw"].map(parse_horse_weight)
    df["horse_weight"] = [x[0] for x in parsed_weight]
    df["weight_diff"] = [x[1] for x in parsed_weight]
    for column in ["entry_horse_weight", "entry_weight_diff"]:
        if column in df:
            df[column] = np.nan

    pass_source = df.get("pass_order", pd.Series("", index=df.index)).map(clean_text)
    parsed_pass = pass_source.map(parse_pass_order)
    df["pass_first"] = [x[0] for x in parsed_pass]
    df["pass_last"] = [x[1] for x in parsed_pass]

    df["field_size"] = df.groupby("race_id")["race_id"].transform("size")
    df["race_no"] = df["race_id"].map(race_no_from_race_id)
    df["venue_code"] = df["race_id"].map(venue_code_from_race_id)
    df["venue_name"] = df["venue_code"].map(JRA_VENUE_NAMES).fillna(df["venue_code"])
    df["circuit"] = np.where(
        df["venue_code"].astype(str).isin({f"{i:02d}" for i in range(1, 11)}),
        "JRA",
        "NAR",
    )
    return df


def _merge_race_context(df: pd.DataFrame, conn: sqlite3.Connection) -> pd.DataFrame:
    env = _load_environment(conn)
    info = _load_race_info(conn)
    if not env.empty:
        df = df.merge(env, on="race_id", how="left")
    if not info.empty:
        df = df.merge(info, on="race_id", how="left")

    df["race_name"] = _coalesce(df, ["race_name", "env_race_name", "info_race_name"])
    df["track_type"] = _coalesce(
        df, ["track_type", "env_track_type", "info_track_type"]
    )
    df["track_direction"] = _coalesce(df, ["track_direction", "env_track_direction"])
    df["weather"] = _coalesce(df, ["weather", "env_weather", "info_weather"])
    df["track_condition"] = _coalesce(
        df, ["track_condition", "env_track_condition", "info_track_condition"]
    )
    df["distance"] = _coalesce(
        df, ["distance", "env_distance", "info_distance"], np.nan
    ).map(parse_float)
    df["race_date"] = _coalesce(df, ["env_race_date", "info_race_date"]).map(parse_date)
    df["distance_bin"] = df["distance"].map(distance_bin)
    df["season"] = df["race_date"].map(season_from_date)
    df["race_class"] = df["race_name"].map(race_class_from_name)
    return df


def _merge_ids_and_pedigree(df: pd.DataFrame, conn: sqlite3.Connection) -> pd.DataFrame:
    if "horse_id" not in df.columns or df["horse_id"].isna().all():
        id_map = _load_id_map(conn)
        df = df.merge(id_map, on=["race_id", "umaban"], how="left")
    else:
        id_map = _load_id_map(conn)
        id_map = id_map.rename(
            columns={
                "horse_id": "db_horse_id",
                "jockey_id": "db_jockey_id",
                "trainer_id": "db_trainer_id",
            }
        )
        df = df.merge(id_map, on=["race_id", "umaban"], how="left")
        df["horse_id"] = _coalesce(df, ["horse_id", "db_horse_id"])
        df["jockey_id"] = _coalesce(df, ["jockey_id", "db_jockey_id"])
        df["trainer_id"] = _coalesce(df, ["trainer_id", "db_trainer_id"])

    pedigree = _load_pedigree(conn)
    if not pedigree.empty:
        df = df.merge(pedigree, on="horse_id", how="left")
    official_stats = _load_official_entry_stats(conn)
    if not official_stats.empty:
        official_stats["race_id"] = official_stats["race_id"].astype(str)
        official_stats["umaban"] = official_stats["umaban"].map(clean_text)
        official_stats = official_stats.drop(
            columns=["source_url", "scraped_at"], errors="ignore"
        )
        df = df.merge(official_stats, on=["race_id", "umaban"], how="left")
    return df


def _add_rate_history(
    df: pd.DataFrame, group_cols: list[str], prefix: str
) -> pd.DataFrame:
    group_key = group_cols[0] if len(group_cols) == 1 else group_cols
    group = df.groupby(group_key, sort=False, dropna=False)
    same_date_cols = [*group_cols, "race_date"]
    same_date = df.groupby(same_date_cols, sort=False, dropna=False)
    starts = group.cumcount() - same_date.cumcount()
    df[f"{prefix}_starts"] = starts.astype(float)
    df[f"{prefix}_win_rate"] = (
        group["is_win"].cumsum() - same_date["is_win"].cumsum()
    ) / starts.replace(0, np.nan)
    df[f"{prefix}_place_rate"] = (
        group["is_place"].cumsum() - same_date["is_place"].cumsum()
    ) / starts.replace(0, np.nan)
    rolling_finish = group["finish_position"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )
    df[f"{prefix}_avg_finish_5"] = rolling_finish.groupby(
        [df[column] for column in same_date_cols], sort=False, dropna=False
    ).transform("first")
    return df


def _add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["race_date", "race_id", "umaban"]).reset_index(drop=True)
    df["horse_key"] = df["horse_id"].fillna("").astype(str)
    missing_horse = df["horse_key"].str.len() == 0
    df.loc[missing_horse, "horse_key"] = (
        df.loc[missing_horse, "horse_name"].fillna("").astype(str)
    )
    jockey_ids = df["jockey_id"] if "jockey_id" in df else pd.Series("", index=df.index)
    df["jockey_key"] = jockey_ids.fillna("").astype(str)
    missing_jockey = df["jockey_key"].str.len() == 0
    if "jockey_name" in df:
        df.loc[missing_jockey, "jockey_key"] = (
            df.loc[missing_jockey, "jockey_name"].fillna("").astype(str)
        )
    trainer_ids = (
        df["trainer_id"] if "trainer_id" in df else pd.Series("", index=df.index)
    )
    df["trainer_key"] = trainer_ids.fillna("").astype(str)
    if "trainer_name" in df:
        missing_trainer = df["trainer_key"].str.len() == 0
        df.loc[missing_trainer, "trainer_key"] = (
            df.loc[missing_trainer, "trainer_name"].fillna("").astype(str)
        )

    df = _add_rate_history(df, ["horse_key"], "horse")
    df = _add_rate_history(df, ["jockey_key"], "jockey")
    df = _add_rate_history(df, ["trainer_key"], "trainer")
    if "ped_1_id" in df.columns:
        df["ped_1_id"] = df["ped_1_id"].fillna("").astype(str)
        df = _add_rate_history(df, ["ped_1_id"], "sire")
        missing_sire = df["ped_1_id"].str.len() == 0
        df.loc[
            missing_sire,
            ["sire_starts", "sire_win_rate", "sire_place_rate", "sire_avg_finish_5"],
        ] = np.nan

    horse_group = df.groupby("horse_key", sort=False, dropna=False)
    df["horse_avg_time_5"] = horse_group["finish_time_sec"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )
    df["horse_avg_last3f_5"] = horse_group["last_3f"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )
    df["horse_avg_odds_5"] = horse_group["odds"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )
    prev_date = horse_group["race_date"].shift(1)
    df["horse_days_since"] = (df["race_date"] - prev_date).dt.days

    df["odds_rank"] = df.groupby("race_id")["odds"].rank(method="min", ascending=True)
    df["popularity_rank"] = df.groupby("race_id")["popularity"].rank(
        method="min", ascending=True
    )
    df["handicap_rank"] = df.groupby("race_id")["handicap"].rank(
        method="average", ascending=False
    )
    df["horse_weight_rank"] = df.groupby("race_id")["horse_weight"].rank(
        method="average", ascending=False
    )
    return df


def build_feature_dataset(
    root: str | Path,
    source: str = "auto",
    limit_races: int | None = None,
    output: str | Path | None = None,
) -> Path:
    root = Path(root)
    db_path = root / "data" / "race_database.db"
    if not db_path.exists():
        raise FileNotFoundError(db_path)

    with connect_readonly(db_path) as conn:
        csv_df = _load_clean_csv(root) if source in {"auto", "csv"} else None
        if csv_df is not None:
            df = csv_df
        elif source in {"auto", "db"}:
            df = _load_db_results(conn)
        else:
            raise ValueError(f"unknown source: {source}")

        if limit_races:
            race_ids = sorted(df["race_id"].astype(str).unique())[:limit_races]
            df = df[df["race_id"].astype(str).isin(race_ids)].copy()

        df = _prepare_base(df)
        df = _merge_race_context(df, conn)
        df = _merge_ids_and_pedigree(df, conn)

    df = df.dropna(subset=["race_date", "finish_position"])
    df = _add_history_features(df)

    for column in BASE_CATEGORICAL:
        if column not in df.columns:
            df[column] = ""
        df[column] = df[column].fillna("").astype(str)

    if output is None:
        out_dir = root / "data" / "ml"
        out_dir.mkdir(parents=True, exist_ok=True)
        output = out_dir / "race_features.csv.gz"
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_gzip_csv(df, output)
    return output


def load_features(
    path: str | Path,
    *,
    race_ids: set[str] | None = None,
    chunksize: int = 100_000,
) -> pd.DataFrame:
    path = Path(path)
    read_options = {
        "dtype": {
            "race_id": "string[pyarrow]",
            "umaban": "string[pyarrow]",
            "venue_code": "string[pyarrow]",
        },
        "dtype_backend": "pyarrow",
    }
    if race_ids is None:
        return pd.read_csv(path, **read_options)
    selected = {str(value) for value in race_ids}
    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        path,
        chunksize=max(1, int(chunksize)),
        **read_options,
    ):
        part = chunk[chunk["race_id"].astype("string").isin(selected)]
        if not part.empty:
            parts.append(part)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True, copy=False)


def feature_columns(
    df: pd.DataFrame,
    include_odds: bool = True,
    preweight: bool = False,
) -> tuple[list[str], list[str], list[str]]:
    blocked = set(LEAK_COLUMNS)
    blocked.update(
        {
            "horse_name",
            "jockey_name",
            "horse_key",
            "jockey_key",
            "trainer_key",
            "horse_id",
            "jockey_id",
            "trainer_id",
            "sample_weight",
            "birthday",
            "sire_id",
            "dam_id",
            "broodmare_sire_id",
            "horse_weight_raw",
            "sex_age",
            "race_name",
            "race_date",
        }
    )
    # Raw entity IDs have no ordinal meaning; use their leakage-safe historical rates instead.
    blocked.update(RAW_ENTITY_ID_FEATURES)
    blocked.update(
        {col for col in df.columns if col.startswith("env_") or col.startswith("info_")}
    )
    if not include_odds:
        blocked.update({"odds", "odds_rank", "popularity", "popularity_rank"})
    if preweight:
        blocked.update(CURRENT_RACE_WEIGHT_FEATURES)

    categorical = [
        col
        for col in BASE_CATEGORICAL
        if col in df.columns
        and col not in blocked
        and _has_usable_signal(df[col], categorical=True, row_count=len(df))
    ]
    numeric = [
        col
        for col in df.columns
        if col not in blocked
        and col not in categorical
        and pd.api.types.is_numeric_dtype(df[col])
        and _has_usable_signal(df[col], categorical=False, row_count=len(df))
    ]
    return numeric + categorical, numeric, categorical
