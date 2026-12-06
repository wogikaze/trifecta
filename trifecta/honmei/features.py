"""単勝本命モデルの特徴量（前日までの情報だけから作る 222 列）。移植元の計算式をそのまま写している。

大原則: 各行の特徴量は「そのレースより前の日」の情報だけから作る。オッズ・人気・そのレースの結果は特徴量に入れない。
前走以前のオッズ・人気は使ってよい（レース前に分かる）。集計は日単位で締める（同じ日の別レースの結果を使わない）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .binary import Binary

NOT_STARTED = [1, 2, 3]  # 出走しなかった馬（取消・除外）の異常コード
JUMP_COURSES = [2, 3]
PRIOR_TOP3 = 0.2  # 複勝率を寄せる先（固定値。データから計算すると未来が混ざる）
ENTITY_M = 20
EAST_PLACES = {"東京", "中山", "新潟", "福島"}
WEST_PLACES = {"京都", "阪神", "中京", "小倉"}
CLUB_PATTERN = (r"レーシング|レーシン|レースホース|ホースクラブ|オーナーズ|クラブ|キャロット|シルク|ラフィアン|ウイン"
                r"|ノルマンディー|ブリーダー|ユニオン|ＤＭＭ|DMM|ターファイト|広尾|ライオン")
BIG_BREEDER_PATTERN = r"ノーザンファーム|社台ファーム|社台コーポ|白老ファーム|追分ファーム"
TURN = {"札幌": "R", "函館": "R", "福島": "R", "中山": "R", "京都": "R", "阪神": "R", "小倉": "R",
        "新潟": "L", "東京": "L", "中京": "L"}
CATEGORICAL = ["place", "surface", "going", "sex", "course_flag", "affiliation", "weather", "rail", "weight_type", "color", "age_cond"]
TRAINING_WINDOW = 14
MEMBER_M = 5
PRIOR_WIN = 0.07


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df[~df["course_flag"].isin(JUMP_COURSES)]
    df = df[~df["abnormal"].isin(NOT_STARTED)].copy()
    finished = df["rank"] > 0
    df["target"] = (finished & (df["rank"] <= 3)).astype(int)
    df["win"] = (df["rank"] == 1).astype(int)
    df["finish_ratio"] = np.where(finished, df["rank"] / df["n_horses"], 1.0)
    df["td"] = np.where(finished, df["time_diff"].clip(0, 5), 5.0)
    df["td_signed"] = np.where(finished, df["time_diff"].clip(-2, 5), 5.0)
    df["last3f"] = df["last3f"].where(df["last3f"] > 0)
    df["last3f_rank"] = df.groupby("race_id")["last3f"].rank() / df["n_horses"]
    df["corner4_ratio"] = (df["corner4"] / df["n_horses"]).where(df["corner4"] > 0)
    df["pci"] = df["pci"].where(df["pci"] > 0)
    df["body_weight"] = df["body_weight"].where((df["body_weight"] > 0) & (df["body_weight"] < 900))
    df["rank_filled"] = np.where(finished, df["rank"], df["n_horses"])
    df["dist_band"] = pd.cut(df["distance"], [0, 1400, 1800, 2200, 9999], labels=False)
    df["heavy"] = df["going"].isin(["重", "不"]).astype(int)
    df["direction"] = df["place"].map(TURN)
    df["prize"] = df["prize"].fillna(0)
    early = df["corner1"]
    for c in ["corner2", "corner3", "corner4"]:
        early = early.where(early > 0, df[c])
    df["early_pos"] = (early / df["n_horses"]).where(early > 0)
    df["pos_gain"] = df["early_pos"] - df["finish_ratio"]
    df["birth_month"] = pd.to_numeric(df["birth"].astype(str).str[2:4], errors="coerce")
    df["season"] = (df["date"].dt.month % 12) // 3
    df["waku"] = waku_number(df["umaban"], df["n_horses"])
    df["pop_ratio"] = df["popularity"] / df["n_horses"]
    df["log_odds"] = np.log(df["win_odds"].where(df["win_odds"] > 0))
    inv = 1 / df["win_odds"].where(df["win_odds"] > 0)
    df["p_mkt_race"] = inv / inv.groupby(df["race_id"]).transform("sum")
    df["outperf"] = (df["popularity"] - df["rank_filled"]) / df["n_horses"]
    return df.sort_values(["date", "race_id", "umaban"]).reset_index(drop=True)


def waku_number(umaban: pd.Series, n: pd.Series) -> pd.Series:
    """馬番と頭数から枠番。8 頭以下は馬番 = 枠番。9 頭以上は各枠 n//8 頭で、余り n%8 頭分だけ外側の枠を 1 頭ずつ増やす。"""
    u, n = umaban.to_numpy(), n.to_numpy()
    base, rem = n // 8, n % 8
    waku = np.zeros(len(u))
    cum = np.zeros(len(u))
    for i in range(1, 9):
        cum = cum + base + (i > 8 - rem)
        waku = np.where((waku == 0) & (u <= cum), i, waku)
    return pd.Series(np.where(n <= 8, u, waku), index=umaban.index)


def add_race_info(df: pd.DataFrame, race_info: pd.DataFrame) -> pd.DataFrame:
    """レースの条件を結合し、ペースとスピード指数を作る（そのレースの結果から作る値は、前走以前の値にしてから使う）。"""
    df = df.merge(race_info, on=["date", "place", "race_no"], how="left")
    df["race_pace"] = df["race_l3f"] - df["race_f3f"]
    early = df["corner3"].where(df["corner3"] > 0, df["corner4"])
    front = 1 - (early / df["n_horses"]).where(early > 0)
    df["pace_burden"] = df["race_pace"] * front
    key = ["place", "course_flag", "distance"]
    rt = df.drop_duplicates("race_id")[["race_id", "date", "surface", "race_mean_time"] + key]
    rt = rt.sort_values(["date", "race_id"])
    rt["std_time"] = rt.groupby(key)["race_mean_time"].transform(lambda s: s.shift(1).expanding(min_periods=5).median())
    rt["dev_per_km"] = (rt["race_mean_time"] - rt["std_time"]) / rt["distance"] * 1000
    rt["variant_per_km"] = rt.groupby(["date", "place", "surface"])["dev_per_km"].transform("median")
    df = df.merge(rt[["race_id", "std_time", "variant_per_km"]], on="race_id", how="left")
    adjusted_std = df["std_time"] + df["variant_per_km"] * df["distance"] / 1000
    speed = (adjusted_std - df["time_sec"]) / df["distance"] * 1000 * 10
    valid = (df["rank"] > 0) & (df["time_sec"] > 0)
    df["speed"] = speed.clip(lower=-40).where(valid)
    speed_nov = (df["std_time"] - df["time_sec"]) / df["distance"] * 1000 * 10
    df["speed_nov"] = speed_nov.clip(lower=-40).where(valid)
    df["time_per_km"] = (df["time_sec"] / df["distance"] * 1000).where(valid)
    df["l3f_gap"] = df["last3f"] - df["race_top_l3f"]
    df["l3f_vs_race"] = df["last3f"] - df["race_l3f"]
    return df


def add_horse_history(df: pd.DataFrame) -> pd.DataFrame:
    """馬ごとの過去成績（前走・直近 5 走平均など）。"""
    df = df.sort_values(["horse_id", "date"])
    g = df.groupby("horse_id")
    df["n_past"] = g.cumcount()
    df["days_since_last"] = (df["date"] - g["date"].shift(1)).dt.days
    df["body_weight_diff"] = df["body_weight"] - g["body_weight"].shift(1)
    df["distance_diff"] = df["distance"] - g["distance"].shift(1)
    df["class_diff"] = df["class_code"] - g["class_code"].shift(1)
    for col in ["finish_ratio", "td", "last3f_rank", "corner4_ratio", "pci", "race_pace", "pace_burden", "speed", "l3f_gap",
                "l3f_vs_race", "td_signed", "time_per_km", "last3f", "early_pos", "pos_gain", "pop_ratio", "log_odds", "p_mkt_race",
                "outperf"]:
        prev = g[col].shift(1)
        df[f"prev1_{col}"] = prev
        df[f"avg5_{col}"] = prev.groupby(df["horse_id"]).rolling(5, min_periods=1).mean().reset_index(level=0, drop=True)
    prev_speed = g["speed"].shift(1)
    df["max5_speed"] = prev_speed.groupby(df["horse_id"]).rolling(5, min_periods=1).max().reset_index(level=0, drop=True)

    prev_fr = g["finish_ratio"].shift(1)
    df["prev1_rank"] = g["rank_filled"].shift(1)
    df["prev2_finish_ratio"] = g["finish_ratio"].shift(2)
    df["prev3_finish_ratio"] = g["finish_ratio"].shift(3)
    df["best5_finish_ratio"] = prev_fr.groupby(df["horse_id"]).rolling(5, min_periods=1).min().reset_index(level=0, drop=True)
    df["recent5_top3_rate"] = (g["target"].shift(1).groupby(df["horse_id"]).rolling(5, min_periods=1).mean()
                               .reset_index(level=0, drop=True))
    df["ewm_finish_ratio"] = prev_fr.groupby(df["horse_id"]).ewm(halflife=2).mean().reset_index(level=0, drop=True)
    prev_2to4 = g["finish_ratio"].shift(2).groupby(df["horse_id"]).rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    df["finish_trend"] = prev_fr - prev_2to4
    band = pd.cut(df["distance"], [0, 1400, 1800, 2200, 9999], labels=False)
    gc = df.groupby([df["horse_id"], df["surface"], band])
    n_cond = gc.cumcount()
    df["same_cond_finish_ratio"] = (gc["finish_ratio"].cumsum() - df["finish_ratio"]) / n_cond.replace(0, np.nan)

    prev_sp = g["speed"].shift(1)
    df["prev2_speed"] = g["speed"].shift(2)
    df["prev3_speed"] = g["speed"].shift(3)
    df["ewm_speed"] = prev_sp.groupby(df["horse_id"]).ewm(halflife=2).mean().reset_index(level=0, drop=True)
    df["prev1_speed_nov"] = g["speed_nov"].shift(1)
    df["prev1_time_per_km"] = g["time_per_km"].shift(1)

    def same_cond_mean(col: str) -> pd.Series:
        v = df[col].fillna(0)
        has = df[col].notna().astype(int)
        tmp = pd.DataFrame({"v": v, "has": has, "h": df["horse_id"], "s": df["surface"], "b": band})
        gcc = tmp.groupby(["h", "s", "b"])
        n = gcc["has"].cumsum() - has
        return (gcc["v"].cumsum() - v) / n.replace(0, np.nan)

    def by_horse(prev: pd.Series, how: str) -> pd.Series:
        gp = prev.groupby(df["horse_id"])
        out = gp.ewm(halflife=2).mean() if how == "ewm" else gp.rolling(5, min_periods=1).min()
        return out.reset_index(level=0, drop=True)

    df["same_cond_speed"] = same_cond_mean("speed")
    prev_l3r = g["last3f_rank"].shift(1)
    df["prev1_last3f"] = g["last3f"].shift(1)
    df["ewm_last3f_rank"] = by_horse(prev_l3r, "ewm")
    df["best5_last3f_rank"] = by_horse(prev_l3r, "min")
    df["same_cond_last3f_rank"] = same_cond_mean("last3f_rank")

    prev_bw = g["body_weight"].shift(1)
    df["bw_vs_avg"] = df["body_weight"] - prev_bw.groupby(df["horse_id"]).expanding().mean().reset_index(level=0, drop=True)
    df["carry_ratio"] = df["weight_carried"] / df["body_weight"]
    df["rest_bucket"] = pd.cut(df["days_since_last"], [0, 10, 24, 38, 66, 94, 182, 99999], labels=False, right=False)
    layoff = (df["days_since_last"].isna() | (df["days_since_last"] >= 90)).astype(int)
    layoff_id = layoff.groupby(df["horse_id"]).cumsum()
    df["runs_since_layoff"] = df.groupby([df["horse_id"], layoff_id]).cumcount()
    df["carry_diff"] = df["weight_carried"] - g["weight_carried"].shift(1)
    df["bw_diff_after_layoff"] = df["body_weight_diff"].where((df["runs_since_layoff"] == 0) & df["days_since_last"].notna())

    prev_td = g["td"].shift(1)
    df["prev2_td"] = g["td"].shift(2)
    df["prev3_td"] = g["td"].shift(3)
    df["ewm_td"] = by_horse(prev_td, "ewm")
    df["best5_td"] = by_horse(prev_td, "min")
    df["same_cond_td"] = same_cond_mean("td")

    def hist_mean(col: str, keys: list[str]) -> pd.Series:
        v = df[col].fillna(0)
        has = df[col].notna().astype(int)
        tmp = pd.DataFrame({"v": v, "has": has, "h": df["horse_id"], **{f"k{i}": df[k] for i, k in enumerate(keys)}})
        gk = tmp.groupby(["h"] + [f"k{i}" for i in range(len(keys))])
        n = gk["has"].cumsum() - has
        return (gk["v"].cumsum() - v) / n.replace(0, np.nan)

    df["same_place_finish_ratio"] = hist_mean("finish_ratio", ["place"])
    df["same_course_finish_ratio"] = hist_mean("finish_ratio", ["place", "surface", "distance"])
    df["same_going_finish_ratio"] = hist_mean("finish_ratio", ["surface", "heavy"])
    df["same_dir_finish_ratio"] = hist_mean("finish_ratio", ["direction"])
    df["same_cf_finish_ratio"] = hist_mean("finish_ratio", ["course_flag"])
    prev_surface = g["surface"].shift(1)
    df["surface_change"] = (df["surface"] != prev_surface).astype(float).where(prev_surface.notna())
    prev_dist = g["distance"].shift(1)
    best_fr = prev_fr.groupby(df["horse_id"]).cummin()
    best_dist = prev_dist.where(prev_fr == best_fr).groupby(df["horse_id"]).ffill()
    df["dist_from_best"] = df["distance"] - best_dist

    df["cum_prize"] = g["prize"].cumsum() - df["prize"]
    df["prize_per_start"] = df["cum_prize"] / df["n_past"].replace(0, np.nan)
    df["prev1_class"] = g["class_code"].shift(1)
    df["up_class_first"] = (df["class_diff"] > 0).astype(float).where(df["class_diff"].notna())
    df["runs_in_class"] = df.groupby(["horse_id", "class_code"]).cumcount()

    df["same_dist_finish_ratio"] = hist_mean("finish_ratio", ["dist_band"])
    df["same_season_finish_ratio"] = hist_mean("finish_ratio", ["season"])
    first_win = g["win"].cumsum().eq(1) & df["win"].eq(1)
    fw = (df["n_past"] + 1).where(first_win)
    df["runs_to_first_win"] = fw.groupby(df["horse_id"]).shift(1).groupby(df["horse_id"]).ffill()
    prev_sex = g["sex"].shift(1)
    df["first_as_gelding"] = ((df["sex"] == "セ") & (prev_sex != "セ")).astype(float).where(prev_sex.notna())

    df["age_band"] = df["age"].clip(upper=5)
    df["is_layoff"] = (df["runs_since_layoff"] == 0).astype(int)
    df["own_top3_before"] = g["target"].cumsum() - df["target"]
    prev_jockey = g["jockey_id"].shift(1)
    df["jockey_changed"] = (df["jockey_id"] != prev_jockey).astype(float).where(prev_jockey.notna())
    df["prev1_popularity"] = g["popularity"].shift(1)
    df["career_pop_ratio"] = g["pop_ratio"].shift(1).groupby(df["horse_id"]).expanding().mean().reset_index(level=0, drop=True)

    same = (df["jockey_id"] == prev_jockey).astype(int)
    streak_id = (same == 0).groupby(df["horse_id"]).cumsum()
    df["same_jockey_streak"] = same.groupby([df["horse_id"], streak_id]).cumsum()
    df["dist_change_sign"] = np.sign(df["distance_diff"]).fillna(-9)
    df["up_class_key"] = df["up_class_first"].fillna(-1)
    is_east = df["place"].isin(EAST_PLACES)
    is_west = df["place"].isin(WEST_PLACES)
    df["travel"] = np.select([(df["affiliation"] == "美") & is_west, (df["affiliation"] == "栗") & is_east, ~(is_east | is_west)],
                             [1, 1, 2], 0)
    df["is_club"] = df["owner"].astype(str).str.contains(CLUB_PATTERN).astype(int)
    df["is_big_breeder"] = df["breeder"].astype(str).str.contains(BIG_BREEDER_PATTERN).astype(int)
    for col in ["target", "win"]:
        df[f"past_{col}_rate"] = (g[col].cumsum() - df[col]) / df["n_past"].replace(0, np.nan)
    gs = df.groupby(["horse_id", "surface"])
    n_same = gs.cumcount()
    df["same_surface_top3_rate"] = (gs["target"].cumsum() - df["target"]) / n_same.replace(0, np.nan)
    df["same_surface_n"] = n_same
    return df


def add_entity_rate(df: pd.DataFrame, keys: list[str], name: str, m: int = ENTITY_M) -> pd.DataFrame:
    """騎手・調教師・種牡馬などの「前日まで」の複勝率（件数が少ないときは固定の平均に寄せる）。"""
    daily = df.groupby(keys + ["date"], as_index=False).agg(n=("target", "size"), top3=("target", "sum"))
    daily = daily.sort_values(keys + ["date"])
    gd = daily.groupby(keys)
    daily[f"{name}_n"] = gd["n"].cumsum() - daily["n"]
    top3_before = gd["top3"].cumsum() - daily["top3"]
    daily[f"{name}_top3_rate"] = (top3_before + PRIOR_TOP3 * m) / (daily[f"{name}_n"] + m)
    return df.merge(daily[keys + ["date", f"{name}_n", f"{name}_top3_rate"]], on=keys + ["date"], how="left")


def add_env(df: pd.DataFrame) -> pd.DataFrame:
    """環境。レース結果から作る値は、同じ競馬場・芝ダの「1 つ前の開催日」のものだけを使う。"""
    df["month"] = df["date"].dt.month
    df["gate_pos"] = df["umaban"] / df["n_horses"]
    df["gate_bucket"] = pd.cut(df["gate_pos"], [0, 1 / 3, 2 / 3, 1.01], labels=False)
    key = ["date", "place", "surface"]
    top3 = df[df["target"] == 1].groupby(key).agg(top_early=("early_pos", "mean"), top_gate=("gate_pos", "mean"))
    day = df.groupby(key).agg(variant=("variant_per_km", "first"), all_early=("early_pos", "mean"),
                              all_gate=("gate_pos", "mean")).join(top3)
    day["front_bias"] = day["top_early"] - day["all_early"]
    day["inner_bias"] = day["top_gate"] - day["all_gate"]
    day = day.reset_index().sort_values(["place", "surface", "date"])
    gd = day.groupby(["place", "surface"])
    for c in ["variant", "front_bias", "inner_bias"]:
        day[f"prev_day_{c}"] = gd[c].shift(1)
    df = df.merge(day[key + ["prev_day_variant", "prev_day_front_bias", "prev_day_inner_bias"]], on=key, how="left")
    ck = ["place", "course_flag", "distance"]
    races = df.drop_duplicates("race_id")[["date", "race_pace"] + ck]
    daily = races.groupby(ck + ["date"], as_index=False).agg(s=("race_pace", "sum"), n=("race_pace", "count"))
    daily = daily.sort_values(ck + ["date"])
    gc = daily.groupby(ck)
    daily["course_pace_mean"] = (gc["s"].cumsum() - daily["s"]) / (gc["n"].cumsum() - daily["n"]).replace(0, np.nan)
    df = df.merge(daily[ck + ["date", "course_pace_mean"]], on=ck + ["date"], how="left")
    return add_entity_rate(df, ["place", "course_flag", "distance", "gate_bucket"], "course_gate")


def add_entity_mean(df: pd.DataFrame, keys: list[str], col: str, name: str) -> pd.DataFrame:
    """keys ごとの col の「前日まで」の平均（欠損は数えない）。"""
    tmp = df[keys + ["date"]].assign(v=df[col].fillna(0), has=df[col].notna().astype(int))
    daily = tmp.groupby(keys + ["date"], as_index=False).agg(s=("v", "sum"), n=("has", "sum"))
    daily = daily.sort_values(keys + ["date"])
    gd = daily.groupby(keys)
    daily[name] = (gd["s"].cumsum() - daily["s"]) / (gd["n"].cumsum() - daily["n"]).replace(0, np.nan)
    return df.merge(daily[keys + ["date", name]], on=keys + ["date"], how="left")


def add_jockey_leading(df: pd.DataFrame) -> pd.DataFrame:
    d = df[["jockey_id", "date", "win"]].assign(year=df["date"].dt.year)
    daily = d.groupby(["jockey_id", "year", "date"], as_index=False)["win"].sum().sort_values(["jockey_id", "date"])
    daily["jockey_wins_ytd"] = daily.groupby(["jockey_id", "year"])["win"].cumsum() - daily["win"]
    yearly = d.groupby(["jockey_id", "year"], as_index=False)["win"].sum()
    yearly["jockey_rank_prev_year"] = yearly.groupby("year")["win"].rank(ascending=False, method="min")
    yearly["year"] += 1
    df = df.assign(year=df["date"].dt.year)
    df = df.merge(daily[["jockey_id", "date", "jockey_wins_ytd"]], on=["jockey_id", "date"], how="left")
    df = df.merge(yearly[["jockey_id", "year", "jockey_rank_prev_year"]], on=["jockey_id", "year"], how="left")
    return df.drop(columns="year")


def add_siblings_rate(df: pd.DataFrame, m: int = ENTITY_M) -> pd.DataFrame:
    daily = df.groupby(["dam", "date"], as_index=False).agg(n=("target", "size"), top3=("target", "sum"))
    daily = daily.sort_values(["dam", "date"])
    gd = daily.groupby("dam")
    daily["dam_n"] = gd["n"].cumsum() - daily["n"]
    daily["dam_top3"] = gd["top3"].cumsum() - daily["top3"]
    df = df.merge(daily[["dam", "date", "dam_n", "dam_top3"]], on=["dam", "date"], how="left")
    sib_n = df["dam_n"] - df["n_past"]
    sib_top3 = df["dam_top3"] - df["own_top3_before"]
    df["siblings_top3_rate"] = (sib_top3 + PRIOR_TOP3 * m) / (sib_n + m)
    df["siblings_n"] = sib_n
    return df


def elo_ratings(df: pd.DataFrame, player: pd.Series, order: np.ndarray, k: float, field_init: bool = False) -> np.ndarray:
    """多人数 Elo。各行に「レース前」のレートを返す。更新はその日の全レースが終わってから反映する。"""
    players = player.to_numpy()
    dates = df["date"].to_numpy()
    before = np.empty(len(df))
    ratings: dict = {}
    pending: dict = {}
    current_date = None
    starts = np.flatnonzero(df["race_id"].ne(df["race_id"].shift()).to_numpy())
    ends = np.append(starts[1:], len(df))
    for s, e in zip(starts, ends):
        if dates[s] != current_date:
            for p, d in pending.items():
                ratings[p] = ratings.get(p, d[0]) + d[1]
            pending, current_date = {}, dates[s]
        ids = players[s:e]
        r = np.array([ratings.get(p, np.nan) for p in ids])
        unknown = np.isnan(r)
        init = np.nanmean(r) if field_init and not unknown.all() else 1500.0
        r[unknown] = init
        before[s:e] = r
        n = e - s
        if n < 2:
            continue
        expected = 1 / (1 + 10 ** ((r[None, :] - r[:, None]) / 400))
        o = order[s:e]
        actual = (o[:, None] < o[None, :]).astype(float) + 0.5 * (o[:, None] == o[None, :])
        np.fill_diagonal(expected, 0)
        np.fill_diagonal(actual, 0)
        delta = k * (actual - expected).sum(axis=1) / (n - 1)
        updates: dict = {}
        for p, rv, d in zip(ids, r, delta):
            updates.setdefault(p, [rv, []])[1].append(d)
        for p, (rv, ds) in updates.items():
            pending.setdefault(p, [rv, 0.0])[1] += sum(ds) / len(ds)
    return before


def elo_engine(df: pd.DataFrame, player: np.ndarray, *, k: float = 24, k_decay: bool = False, score: str = "order",
               init: np.ndarray | None = None, market: np.ndarray | None = None, weight: np.ndarray | None = None) -> np.ndarray:
    """多人数 Elo の一般形。k_decay: K = 2k ÷ (1 + 出走数 ÷ 10)、score="time": タイム差、init: 初期値、market: 期待値を市場から、weight: 更新の重み。"""
    dates = df["date"].to_numpy()
    order = df["order"].to_numpy()
    t = df["t"].to_numpy()
    before = np.empty(len(df))
    ratings: dict = {}
    count: dict = {}
    pending: dict = {}
    current = None
    starts = np.flatnonzero(df["race_id"].ne(df["race_id"].shift()).to_numpy())
    ends = np.append(starts[1:], len(df))
    for s, e in zip(starts, ends):
        if dates[s] != current:
            for p, d in pending.items():
                ratings[p] = ratings.get(p, d[0]) + d[1]
                count[p] = count.get(p, 0) + 1
            pending, current = {}, dates[s]
        ids = player[s:e]
        r = np.array([ratings.get(p, np.nan) for p in ids])
        unknown = np.isnan(r)
        r[unknown] = init[s:e][unknown] if init is not None else 1500.0
        r[np.isnan(r)] = 1500.0
        before[s:e] = r
        n = e - s
        if n < 2:
            continue
        if market is not None:
            p = market[s:e]
            expected = p[:, None] / (p[:, None] + p[None, :])
        else:
            expected = 1 / (1 + 10 ** ((r[None, :] - r[:, None]) / 400))
        if score == "time":
            actual = 1 / (1 + np.exp((t[s:e][:, None] - t[s:e][None, :]) / 0.5))
        else:
            o = order[s:e]
            actual = (o[:, None] < o[None, :]).astype(float) + 0.5 * (o[:, None] == o[None, :])
        np.fill_diagonal(expected, 0)
        np.fill_diagonal(actual, 0)
        kk = np.array([2 * k / (1 + count.get(p, 0) / 10) for p in ids]) if k_decay else k
        delta = kk * (actual - expected).sum(axis=1) / (n - 1)
        if weight is not None:
            delta = delta * weight[s:e]
        for p, rv, d in zip(ids, r, delta):
            pending.setdefault(p, [rv, 0.0])[1] += d
    return before


def add_elo(df: pd.DataFrame) -> pd.DataFrame:
    """Elo レーティング各種（elo_v9 は負けて強しの後で add_elo_v9 が作る）。"""
    df = df.sort_values(["date", "race_id", "umaban"]).reset_index(drop=True)
    finish = np.where(df["rank"] > 0, df["rank"], 99).astype(float)
    l3f = df["last3f"].fillna(99).to_numpy(dtype=float)
    df["elo"] = elo_ratings(df, df["horse_id"], finish, k=24)
    df["elo_fi"] = elo_ratings(df, df["horse_id"], finish, k=24, field_init=True)
    df["jockey_elo"] = elo_ratings(df, df["jockey_id"], finish, k=8)
    df["l3f_elo"] = elo_ratings(df, df["horse_id"], l3f, k=24)
    df["sire_elo"] = elo_ratings(df, df["sire"].astype(str) + "_" + df["surface"].astype(str), finish, k=8)
    d = _elo_frame(df)
    horse = df["horse_id"].astype(str).to_numpy()
    inv = 1 / df["win_odds"]
    p_mkt = (inv / inv.groupby(df["race_id"]).transform("sum")).fillna(0.01).to_numpy()
    df["elo_v2"] = elo_engine(d, horse, k_decay=True)
    df["elo_v3"] = elo_engine(d, horse, score="time")
    df["elo_v4"] = elo_engine(d, horse, init=df["sire_elo"].to_numpy())
    df["elo_v8"] = elo_engine(d, horse, market=p_mkt)
    s = lambda col: df[col].astype(str).fillna("nan").to_numpy(dtype=object)
    df["elo2_sire_dist"] = elo_engine(d, s("sire") + "_" + s("surface") + "_" + s("dist_band"), k=8, k_decay=True)
    df["elo2_l3f"] = elo_engine(d.assign(order=d["last3f"].fillna(99).to_numpy()), horse, k_decay=True)
    df["elo2_pos"] = elo_engine(d.assign(order=d["early_pos"].fillna(2).to_numpy()), horse, k_decay=True)
    return df


def _elo_frame(df: pd.DataFrame) -> pd.DataFrame:
    finish = np.where(df["rank"] > 0, df["rank"], 99).astype(float)
    d = df.assign(order=finish)
    worst = d["time_sec"].where(d["time_sec"] > 0).groupby(d["race_id"]).transform("max")
    d["t"] = d["time_sec"].where(d["time_sec"] > 0, worst + 2).fillna(999)
    return d


def add_elo_v9(df: pd.DataFrame, fus: pd.DataFrame | None) -> pd.DataFrame:
    """負けて強しの p_better が 0.97 以上の大負けは、その馬の更新を 0.3 倍にする Elo（fus が無い期間は普通に更新）。"""
    df = df.sort_values(["date", "race_id", "umaban"]).reset_index(drop=True)
    d = _elo_frame(df)
    horse = df["horse_id"].astype(str).to_numpy()
    if fus is None:
        df["elo_v9"] = elo_engine(d, horse, k_decay=True)
        return df
    pb = df[["race_id", "umaban"]].merge(fus[["race_id", "umaban", "p_better"]], on=["race_id", "umaban"], how="left")["p_better"].to_numpy()
    df["elo_v9"] = elo_engine(d, horse, k_decay=True, weight=np.where(pb >= 0.97, 0.3, 1.0))
    return df


def add_race_relative(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    g = df.groupby("race_id")
    for col in cols:
        df[f"{col}_rank_in_race"] = g[col].rank(ascending=False, pct=True)
        df[f"{col}_diff_from_mean"] = df[col] - g[col].transform("mean")
    return df


# ---------------------------------------------------------------- 調教・ブリンカー・馬場


def training_table(training: pd.DataFrame, kind: str) -> pd.DataFrame:
    """調教 1 本ごとの値。異常値を外し、同じ日・同じトレセン（ウッドはコースも）の中央値との差で馬場差を補正する。"""
    t = training[training["kind"] == kind].copy()
    t = t[t["f4"].between(45, 90) & t["lap1"].between(9, 25)]
    group = ["center", "date"] + (["course"] if kind == "wood" else [])
    for c in ["f4", "lap1"]:
        t[f"rel_{c}"] = t[c] - t.groupby(group)[c].transform("median")
    t["accel"] = t["lap2"] - t["lap1"]
    t["accel_lap"] = ((t["lap4"] > t["lap3"]) & (t["lap3"] > t["lap2"]) & (t["lap2"] > t["lap1"])).astype(float)
    t = t.sort_values(["horse_id", "date", "time"]).reset_index(drop=True)
    roll = t.set_index("date").groupby("horse_id", sort=False)[["rel_f4", "rel_lap1"]].rolling("7D").min()
    t["best7_rel_f4"] = roll["rel_f4"].to_numpy()
    t["best7_rel_lap1"] = roll["rel_lap1"].to_numpy()
    t["any7_accel_lap"] = t.set_index("date").groupby("horse_id", sort=False)["accel_lap"].rolling("7D").max().to_numpy()
    return t


def add_training(df: pd.DataFrame, training: pd.DataFrame) -> pd.DataFrame:
    """調教（坂路 ch_、ウッド wd_）。レース前日までの追い切りだけを使う。"""
    race = df[["horse_id", "date"]].astype({"horse_id": str}).copy()
    race["cut"] = race["date"] - pd.Timedelta(days=1)
    race["row"] = np.arange(len(df))
    for kind, p in [("slope", "ch"), ("wood", "wd")]:
        t = training_table(training, kind)
        last = pd.merge_asof(race.sort_values("cut"), t.rename(columns={"date": "tr_date"}).sort_values(["tr_date", "time"], kind="stable"),
                             left_on="cut", right_on="tr_date", by="horse_id", direction="backward")
        last = last.sort_values("row")
        days = (last["date"] - last["tr_date"]).dt.days.to_numpy()
        assert not (days < 1).any(), "レース当日以降の調教が混ざっている"
        recent = days <= TRAINING_WINDOW
        df[f"{p}_last_days"] = days
        for c in ["rel_f4", "rel_lap1", "accel", "f4", "lap1", "accel_lap"]:
            df[f"{p}_last_{c}"] = np.where(recent, last[c], np.nan)
        for c in ["any7_accel_lap", "best7_rel_f4", "best7_rel_lap1"]:
            df[f"{p}_{c}"] = np.where(recent, last[c], np.nan)
        codes = pd.Index(pd.unique(pd.concat([race["horse_id"], t["horse_id"]])))
        day0 = pd.Timestamp("2000-01-01")
        tk = np.sort(codes.get_indexer(t["horse_id"]) * 20000 + (t["date"] - day0).dt.days.to_numpy())
        rk = codes.get_indexer(race["horse_id"]) * 20000 + (race["date"] - day0).dt.days.to_numpy()
        for w in [14, 30]:
            df[f"{p}_n{w}"] = np.searchsorted(tk, rk, "left") - np.searchsorted(tk, rk - w, "left")
    return df


def add_training_relative(df: pd.DataFrame) -> pd.DataFrame:
    for col in ["ch_last_f4", "ch_last_lap1", "ch_n14"]:
        df = add_entity_mean(df, ["horse_id"], col, f"{col}_self_mean")
        df[f"{col}_vs_self"] = df[col] - df[f"{col}_self_mean"]
    for col in ["ch_last_f4", "ch_last_lap1"]:
        df = add_entity_mean(df, ["trainer_id"], col, f"{col}_trainer_mean")
        df[f"{col}_vs_trainer"] = df[col] - df[f"{col}_trainer_mean"]
    return df


def add_blinker(df: pd.DataFrame, blinker: pd.DataFrame) -> pd.DataFrame:
    """ブリンカー（出馬表で発表されるのでそのレースの値を使ってよい）。初めて着用・外した、は前走との比較。"""
    df = df.merge(blinker, on=["race_id", "umaban"], how="left")
    prev = df.sort_values(["horse_id", "date"]).groupby("horse_id")["blinker"].shift(1)
    ever = df.sort_values(["horse_id", "date"]).groupby("horse_id")["blinker"].transform(lambda s: s.shift(1).fillna(0).cummax())
    df["blinker_first"] = ((df["blinker"] == 1) & (ever.reindex(df.index) == 0)).astype(int)
    df["blinker_on"] = ((df["blinker"] == 1) & (prev.reindex(df.index) == 0)).astype(int)
    df["blinker_off"] = ((df["blinker"] == 0) & (prev.reindex(df.index) == 1)).astype(int)
    return df


def add_track(df: pd.DataFrame, track: pd.DataFrame | None) -> pd.DataFrame:
    """クッション値（芝）とダートの含水率（当日朝の発表値）。JV-Data に無いので、無ければ欠損のまま作る。
    track は race_id・umaban・cushion・moisture の表（configs の track_csv、任意）。"""
    if track is None:
        track = pd.DataFrame({"race_id": pd.Series(dtype=str), "umaban": pd.Series(dtype="int64"),
                              "cushion": pd.Series(dtype=float), "moisture": pd.Series(dtype=float)})
    df = df.merge(track, on=["race_id", "umaban"], how="left")
    turf = pd.cut(df["cushion"], [0, 9, 10, 99], right=False, labels=["芝軟", "芝標準", "芝硬"]).astype(str)
    dirt = pd.cut(df["moisture"], [0, 5, 10, 99], right=False, labels=["ダ乾", "ダ中", "ダ湿"]).astype(str)
    df["firm_band"] = np.where(df["cushion"].notna(), turf, np.where(df["moisture"].notna(), dirt, None))
    df = add_entity_rate(df, ["sire", "firm_band"], "sire_firm")
    df = add_entity_mean(df, ["horse_id", "firm_band"], "finish_ratio", "horse_firm_finish_ratio")
    s = df.sort_values(["horse_id", "date"])
    g = s.groupby(["horse_id", "surface"], observed=True)
    df["cushion_diff_prev"] = (s["cushion"] - g["cushion"].shift(1)).reindex(df.index)
    df["moisture_diff_prev"] = (s["moisture"] - g["moisture"].shift(1)).reindex(df.index)
    return df


# ---------------------------------------------------------------- メンバーレベル・得意不得意・負けて強し・展開予想


def add_member_level(df: pd.DataFrame) -> pd.DataFrame:
    """過去のレース（前走〜3 走前）で一緒に走った相手が、その後（今回のレースの日より前に）どれだけ好走したか。"""
    s = df[["race_id", "date", "horse_id", "rank"]].copy()
    s["top3"] = ((s["rank"] >= 1) & (s["rank"] <= 3)).astype(float)
    s["win1"] = (s["rank"] == 1).astype(float)
    s = s.sort_values(["horse_id", "date"])
    g = s.groupby("horse_id")
    for j in [1, 2, 3]:
        s[f"nd{j}"] = g["date"].shift(-j)
        s[f"nt{j}"] = g["top3"].shift(-j)
    s["nw1"] = g["win1"].shift(-1)
    members = s[["race_id", "horse_id", "rank", "nd1", "nd2", "nd3", "nt1", "nt2", "nt3", "nw1"]].rename(
        columns={"horse_id": "o_horse", "rank": "o_rank"})
    for k in [1, 2, 3]:
        s[f"pr{k}"] = g["race_id"].shift(k)
        s[f"prank{k}"] = g["rank"].shift(k)
    s["prank1"] = s["prank1"].where(s["prank1"] > 0, 99)
    cur = s[["race_id", "horse_id", "date", "pr1", "pr2", "pr3", "prank1"]].reset_index()
    out = pd.DataFrame(index=df.index)
    prior = lambda num, den: (num + PRIOR_TOP3 * MEMBER_M) / (den + MEMBER_M)
    for y in sorted(cur["date"].dt.year.unique()):
        c = cur[cur["date"].dt.year == y]
        lv = {}
        for k in [1, 2, 3]:
            p = c[["index", "horse_id", "date", f"pr{k}", "prank1"]].dropna(subset=[f"pr{k}"])
            p = p.merge(members, left_on=f"pr{k}", right_on="race_id")
            p = p[p["o_horse"] != p["horse_id"]]
            known = (p["nd1"] < p["date"]).astype(float)
            agg = pd.DataFrame({"index": p["index"], "n": known, "t": known * p["nt1"].fillna(0), "w": known * p["nw1"].fillna(0)})
            if k == 1:
                kn = [(p[f"nd{j}"] < p["date"]).astype(float) for j in [1, 2, 3]]
                agg["n3"] = sum(kn)
                agg["t3"] = sum(kj * p[f"nt{j}"].fillna(0) for j, kj in zip([1, 2, 3], kn))
                behind = (p["o_rank"] > p["prank1"]) | (p["o_rank"] <= 0)
                agg["nb"], agg["tb"] = known * behind, known * behind * p["nt1"].fillna(0)
                agg["na"], agg["ta"] = known * ~behind, known * ~behind * p["nt1"].fillna(0)
            a = agg.groupby("index").sum()
            lv[k] = prior(a["t"], a["n"]).where(a["n"] > 0)
            if k == 1:
                out.loc[a.index, "lvl1_top3"] = lv[1]
                out.loc[a.index, "lvl1_win"] = ((a["w"] + PRIOR_WIN * MEMBER_M) / (a["n"] + MEMBER_M)).where(a["n"] > 0)
                out.loc[a.index, "lvl1_n"] = a["n"]
                out.loc[a.index, "lvl1_top3_n3"] = prior(a["t3"], a["n3"]).where(a["n3"] > 0)
                out.loc[a.index, "lvl1_beaten_top3"] = prior(a["tb"], a["nb"]).where(a["nb"] > 0)
                out.loc[a.index, "lvl1_ahead_top3"] = prior(a["ta"], a["na"]).where(a["na"] > 0)
        m = pd.concat([lv[k].rename(k) for k in lv], axis=1)
        out.loc[m.index, "lvlavg3_top3"] = m.mean(axis=1)
    for col in ["lvl1_top3", "lvl1_win", "lvl1_n", "lvl1_top3_n3", "lvl1_beaten_top3", "lvl1_ahead_top3", "lvlavg3_top3"]:
        df[col] = out[col] if col in out else np.nan
    return df


def add_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """馬場・展開 × その馬、得意不得意（条件の平均着順率 − 全体の平均着順率）、父の得意不得意。"""
    style = 0.5 - df["avg5_early_pos"]
    df["ix_front_fit"] = -df["prev_day_front_bias"] * style
    df["ix_inner_fit"] = -df["prev_day_inner_bias"] * (0.5 - df["gate_pos"])
    df["ix_pace_style"] = df["course_pace_mean"] * -style
    df["ix_moist_style"] = (df["moisture"] - 5) * style
    df["ix_cushion_style"] = (df["cushion"] - 9) * style
    df = add_entity_mean(df, ["horse_id"], "finish_ratio", "horse_mean_finish_ratio")
    for name, col in [("going", "same_going_finish_ratio"), ("firm", "horse_firm_finish_ratio"), ("dist", "same_dist_finish_ratio"),
                      ("place", "same_place_finish_ratio"), ("dir", "same_dir_finish_ratio"), ("cf", "same_cf_finish_ratio"),
                      ("season", "same_season_finish_ratio")]:
        df[f"apt_{name}"] = df["horse_mean_finish_ratio"] - df[col]
    df = add_entity_rate(df, ["sire"], "sire_all")
    for name, col in [("firm", "sire_firm_top3_rate"), ("going", "sire_going_top3_rate"), ("cond", "sire_cond_top3_rate")]:
        df[f"sire_{name}_rel"] = df[col] - df["sire_all_top3_rate"]
    return df


def add_fus(df: pd.DataFrame, fus: pd.DataFrame | None) -> pd.DataFrame:
    """負けて強し（前走以前の予想外度）。fus は race_id・umaban・surprise・p_better（surprise.py が作る）。"""
    cols = ["prev1_surprise", "avg3_surprise", "max3_surprise", "prev1_lost_strong"]
    if fus is None:
        return df.assign(**{c: np.nan for c in cols})
    df = df.merge(fus[["race_id", "umaban", "surprise", "p_better"]], on=["race_id", "umaban"], how="left")
    by = df.sort_values(["horse_id", "date"])
    g = by.groupby("horse_id")
    prev = g["surprise"].shift(1)
    df["prev1_surprise"] = prev.reindex(df.index)
    roll = prev.groupby(by["horse_id"])
    df["avg3_surprise"] = roll.transform(lambda x: x.rolling(3, min_periods=1).mean()).reindex(df.index)
    df["max3_surprise"] = roll.transform(lambda x: x.rolling(3, min_periods=1).max()).reindex(df.index)
    df["prev1_lost_strong"] = (g["p_better"].shift(1) >= 0.9).astype(float).where(prev.notna()).reindex(df.index)
    return df.drop(columns=["surprise", "p_better"])


PP_HORSE_POS = ["avg5_early_pos", "prev1_early_pos", "avg5_corner4_ratio", "prev1_corner4_ratio", "avg5_pos_gain",
                "elo2_pos", "distance_diff", "waku", "n_horses", "distance", "pp_surface", "pp_going", "course_flag"]
PP_HORSE_L3F = ["avg5_last3f_rank", "prev1_last3f_rank", "best5_last3f_rank", "ewm_last3f_rank", "same_cond_last3f_rank",
                "l3f_elo", "elo2_l3f", "avg5_l3f_vs_race", "avg5_l3f_gap", "avg5_early_pos", "distance_diff",
                "n_horses", "distance", "pp_surface", "pp_going", "course_flag"]
PP_FIELD = ["pp_pos_rank_in_race", "pp_n_front_in_race", "pp_pos_gap_to_mean", "pp_l3f_rank_in_race",
            "pp_l3f_elo_rank", "pp_field_l3f_mean"]


def add_position_pred(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """展開予想: 今回 4 角 4 番手以内・上がり 3 位以内になる確率。1 年ずつ、その年より前（train_end より前）のレースで学習して予想する。"""
    df["pp_surface"] = (df["surface"] == "ダ").astype(int)
    df["pp_going"] = df["going"].astype(str).map({"良": 0, "稍": 1, "重": 2, "不": 3})
    g = df.groupby("race_id")
    df["pp_pos_rank_in_race"] = g["avg5_early_pos"].rank(method="average") / df["n_horses"]
    df["pp_n_front_in_race"] = g["avg5_early_pos"].transform(lambda s: (s <= 0.25).sum())
    df["pp_pos_gap_to_mean"] = df["avg5_early_pos"] - g["avg5_early_pos"].transform("mean")
    df["pp_l3f_rank_in_race"] = g["avg5_last3f_rank"].rank(method="average") / df["n_horses"]
    df["pp_l3f_elo_rank"] = g["l3f_elo"].rank(ascending=False, method="average") / df["n_horses"]
    df["pp_field_l3f_mean"] = g["avg5_last3f_rank"].transform("mean")
    y_front = df["corner4"].between(1, 4).astype(int)
    y_l3f = (df["last3f_rank"] * df["n_horses"] <= 3.5).astype(int)
    order = df.sort_values("race_horse_id").index
    year = df["date"].dt.year
    cache = Path(cfg["cache_dir"]) if cfg.get("cache_dir") else None  # 学習の終わりの日ごとのモデルを残す（当日の作り直しを速くする）
    for name, y, feats in [("pp_front", y_front, PP_HORSE_POS + PP_FIELD[:3]),
                           ("pp_l3f", y_l3f, PP_HORSE_L3F + PP_FIELD[3:] + PP_FIELD[:1])]:
        df[name] = np.nan
        models: dict[pd.Timestamp, Binary] = {}
        for yr in sorted(year.unique()):
            if yr <= cfg["first_year"] - 1:
                continue
            end = min(pd.Timestamp(f"{yr}-01-01"), pd.Timestamp(cfg["train_end"]))
            path = cache / f"{name}_{end:%Y%m%d}.pkl" if cache else None
            if end not in models and path is not None and path.exists():
                models[end] = pd.read_pickle(path)
            if end not in models:
                tr = order[(df.loc[order, "date"] < end).to_numpy()]
                models[end] = Binary(cfg["params"]).fit(df.loc[tr, feats], y.loc[tr])
                if path is not None:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    pd.to_pickle(models[end], path)
            te = df.index[year == yr]
            df.loc[te, name] = models[end].predict_proba(df.loc[te, feats])[:, 1]
        df[f"{name}_rank"] = df.groupby("race_id")[name].rank(ascending=False, method="average") / df["n_horses"]
    return df


def add_training_response(df: pd.DataFrame) -> pd.DataFrame:
    """馬ごとの調教への反応（坂路の普段との差に対する着順の傾き。今回を含めない）。このモデルの入力ではないが移植元の作る順を保つ。"""
    x = -df["ch_last_f4_vs_self"]
    y = 0.5 - df["finish_ratio"]
    ok = x.notna() & y.notna()
    t = pd.DataFrame({"h": df["horse_id"], "d": df["date"], "n": ok.astype(float), "x": x.where(ok, 0.0), "y": y.where(ok, 0.0)},
                     index=df.index).sort_values(["h", "d"])
    t["xx"], t["xy"] = t["x"] ** 2, t["x"] * t["y"]
    cols = ["n", "x", "y", "xx", "xy"]
    prev = t.groupby("h")[cols].cumsum() - t[cols]
    n = prev["n"]
    nz = n.where(n > 0)
    varx = prev["xx"] - prev["x"] ** 2 / nz
    cov = prev["xy"] - prev["x"] * prev["y"] / nz
    beta = (cov / varx).where((n >= 2) & (varx > 1e-6), 0.0).fillna(0.0).clip(-1, 1)
    df["tr_resp_n"] = n.reindex(df.index)
    df["tr_resp_beta"] = (beta * n / (n + 5)).reindex(df.index)
    df["tr_resp_pred"] = df["tr_resp_beta"] * x.fillna(0.0)
    return df


# ---------------------------------------------------------------- 全体


def build_base(races: pd.DataFrame, race_info: pd.DataFrame, training: pd.DataFrame, blinker: pd.DataFrame,
               track: pd.DataFrame | None) -> pd.DataFrame:
    """負けて強し（surprise.py）の前までの特徴量。M8 の 31 列（負けて強しの学習に使う）はここで全部そろう。"""
    df = prepare(races)
    df = add_race_info(df, race_info.drop(columns=["race_id", "start"], errors="ignore"))
    df = add_horse_history(df)
    df = add_env(df)
    df = add_training(df, training)
    df = add_training_relative(df)
    df = add_training_response(df)
    df = add_blinker(df, blinker)
    df = add_track(df, track)
    for keys, name in [(["jockey_id"], "jockey"), (["trainer_id"], "trainer"), (["sire", "surface"], "sire_surface"),
                       (["broodmare_sire", "surface"], "bms_surface"), (["sire", "surface", "dist_band"], "sire_cond"),
                       (["broodmare_sire", "surface", "dist_band"], "bms_cond"), (["sire", "surface", "heavy"], "sire_going"),
                       (["sire", "age_band"], "sire_age"), (["sire", "place", "surface"], "sire_course")]:
        df = add_entity_rate(df, keys, name)
    df = add_siblings_rate(df)
    for keys, name in [(["jockey_id", "place", "surface"], "jockey_course"), (["jockey_id", "trainer_id"], "jt_combo"),
                       (["owner"], "owner"), (["breeder"], "breeder"), (["trainer_id", "is_layoff"], "trainer_layoff"),
                       (["jockey_id", "surface"], "jockey_surface"), (["jockey_id", "surface", "dist_band"], "jockey_dist"),
                       (["trainer_id", "dist_change_sign"], "trainer_dist_change"), (["trainer_id", "up_class_key"], "trainer_up_class")]:
        df = add_entity_rate(df, keys, name)
    df = add_entity_mean(df, ["trainer_id"], "days_since_last", "trainer_avg_interval")
    df = add_jockey_leading(df)
    by_date = df.sort_values(["horse_id", "date"])
    df["jockey_upgrade"] = df["jockey_top3_rate"] - by_date.groupby("horse_id")["jockey_top3_rate"].shift(1)
    df = add_elo(df)
    df["field_elo"] = df.groupby("race_id")["elo"].transform("mean")
    by_date = df.sort_values(["horse_id", "date"])
    df["prev1_field_elo"] = by_date.groupby("horse_id")["field_elo"].shift(1)
    df = add_member_level(df)
    df = add_interactions(df)
    return df


def build_rest(df: pd.DataFrame, fus: pd.DataFrame | None, pp_cfg: dict) -> pd.DataFrame:
    """負けて強しの後: elo_v9・負けて強しの列・展開予想・レース内の相対値・カテゴリ型。"""
    df = add_elo_v9(df, fus)
    df = add_fus(df, fus)
    df = add_position_pred(df, pp_cfg)
    df["neg_avg5_finish_ratio"] = -df["avg5_finish_ratio"]
    df["neg_avg5_td"] = -df["avg5_td"]
    df = add_race_relative(df, ["elo", "neg_avg5_finish_ratio", "neg_avg5_td", "jockey_top3_rate", "elo_fi", "jockey_elo", "l3f_elo",
                                "sire_elo", "max5_speed", "weight_carried", "body_weight"])
    df = df.rename(columns={"neg_avg5_finish_ratio_rank_in_race": "avg5_finish_ratio_rank_in_race",
                            "neg_avg5_td_rank_in_race": "avg5_td_rank_in_race"})
    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    return df
