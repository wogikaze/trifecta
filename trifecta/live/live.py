"""当日の判断（live）の道筋。速報の記録（0B15・0B14・0B11・0B30）だけから、学習と同じ特徴量の行を作る。

1. 出走表（0B15 の RA・SE）を processed の races・entries の形にする（``card``）。結果の列は空。
2. 履歴の特徴量（features_v1・history_v2・rating_v1・prerace_v1・pedigree_v1・pace_v1 の馬ごとの部分）を、
   processed の表（前日まで）+ 当日の行の作業用ディレクトリで作り直し、当日の行だけを取る（``build_static``・``build_static_g``・
   ``build_static_pace``）。本物の processed・derived のファイルは書き換えない。
3. 判断の時刻に、そのレースの 0B30 の記録のうち ``captured_at <= 判断の時刻 − latency`` のものだけで
   odds_ts_win・odds_ts_quinella_snap の形の小さな表を作り、市場の特徴量（market_v1・v2・v3）を同じコードで作る。
4. 取消（0B14 の AV）・天候と馬場（WE）・発走時刻の変更（TC）・馬体重（0B11）は、判断の時刻までに記録した分だけを反映する。

後からの道筋（processed に結果が入ってから作る学習の表）との違い:

- 馬体重: 朝の出走表には馬体重がないので前走の馬体重（weight_diff は 0）で埋めて作り、判断の時刻までに 0B11 の発表があれば
  その値で置き換える（``apply_weights``）。発表のない馬は近似のままで、そのレースは見送る（skip_imputed_horse_weight）。
- 0B30 の記録は発走 60 分前から。最初の中間オッズ・発表の数・揺れは記録した発表だけから作る。
- processed の表に入っている最後の開催日より後（例: 日曜に対する土曜）の結果は、履歴に入らない。
"""

from __future__ import annotations

import os
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from trifecta.jvdata import tables as T
from trifecta.jvdata.build import RACE_COLS
from trifecta.jvdata.layout import Layout
from trifecta.jvdata.parse import Batch

from . import parse as P

INTERMEDIATE = "1"
QSNAPS = (10, 30, 60)   # odds_ts_quinella_snap の snap（分）。build.select_snapshots と同じ選び方
NOT_STARTED = (1, 2, 3)


# --- 出走表 -----------------------------------------------------------------------

def card_records(path: Path, layouts: dict[str, Layout]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """0B15 のファイル 1 つから (RA の表, SE の表)。jvdata.tables の蓄積系と同じ変換。"""
    lines = P.read_file(path)
    ra = [x for x in lines if x[:2] == b"RA"]
    se = [x for x in lines if x[:2] == b"SE"]
    r = T.latest(T.parse_ra(Batch(layouts["RA"], ra), np.arange(len(ra))), ["race_key"])
    s = T.latest(T.parse_se(Batch(layouts["SE"], se), np.arange(len(se))), ["race_key", "horse_id"])
    return r, s


def card(path: Path, layouts: dict[str, Layout], races_schema: dict, entries_schema: dict
         ) -> tuple[pl.DataFrame, pl.DataFrame]:
    """0B15 から processed の races・entries と同じ列・型の表（結果の列は空）。"""
    r, s = card_records(path, layouts)
    r = r.with_columns(is_cancelled=pl.col("data_kubun") == "9")
    races = r.select([pl.col(c).cast(races_schema[c]) if c in r.columns else pl.lit(None, races_schema[c]).alias(c)
                      for c in RACE_COLS])
    ent = s.select([pl.col(c).cast(t) if c in s.columns else pl.lit(None, t).alias(c) for c, t in entries_schema.items()])
    return races.sort("race_key"), ent.sort("race_key", "umaban")


def impute_weight(entries_today: pl.DataFrame, entries_hist: pl.DataFrame, races_hist: pl.DataFrame) -> pl.DataFrame:
    """馬体重を前走の値で埋める（weight_diff は 0）。前走がなければ欠損のまま。埋めた馬の数を列 _hw_imputed に残す。"""
    h = (entries_hist.select("race_key", "horse_id", "sex_code", "horse_weight").drop_nulls()
         .join(races_hist.select("race_key", "date"), on="race_key").sort("date"))
    last = h.group_by("horse_id").agg(pl.col("horse_weight").last().alias("_hw"))
    # 初出走の馬（前走がない）: 直近 1 年の初出走の馬体重の中央値（性別ごと）。weight_diff は学習データと同じく欠損
    d0 = h["date"].max() - timedelta(days=365)
    debut = (h.group_by("horse_id").agg(pl.col("date").first(), pl.col("horse_weight").first(), pl.col("sex_code").first())
             .filter(pl.col("date") >= d0).group_by("sex_code").agg(_hw0=pl.col("horse_weight").median()))
    e = entries_today.join(last, on="horse_id", how="left").join(debut, on="sex_code", how="left")
    need = pl.col("horse_weight").is_null()
    return e.with_columns(
        _hw_imputed=need,
        horse_weight=pl.when(need).then(pl.coalesce("_hw", "_hw0")).otherwise(pl.col("horse_weight")).cast(pl.Int16),
        weight_diff=pl.when(need & pl.col("_hw").is_not_null()).then(pl.lit(0, pl.Int16))
        .otherwise(pl.col("weight_diff")).cast(pl.Int16),
    ).drop("_hw", "_hw0")


def apply_weights(static: pl.DataFrame, imputed: pl.DataFrame, w: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """判断の時刻までに発表された馬体重（``parse.weights_asof`` の表）で、static の馬体重の列を置き換える。

    static: race_key, umaban ごと（build_static・build_static_g）。imputed: race_key, umaban, _hw_imputed（朝に近似で埋めたか）。
    置き換えるのは、あとからの道筋で当日の馬体重から作られる列だけ:

    - horse_weight・weight_diff（features_v1、出走表の値そのまま）
    - pr_hw_vs_mean（prerace_v1: 馬体重 − 過去 5 走の馬体重の平均）。過去の平均 pr_hw_mean（build_static_g）から作り直す。
      平均がない馬（過去の馬体重がない）は、あとからの道筋と同じく欠損のまま。

    返り値: (置き換えた static, race_key・umaban・hw_imputed・hw_announced)。hw_imputed は「近似のまま」の印
    （発表があれば、計量不能などで値が欠損でも False。あとからの道筋も欠損になるため）。
    """
    k = ["race_key", "umaban"]
    ww = w.select(*k, _hw_new="horse_weight", _wd_new="weight_diff", _ann=pl.lit(True)).with_columns(
        pl.col("umaban").cast(pl.Int16))
    out = static.with_columns(pl.col("umaban").cast(pl.Int16)).join(ww, on=k, how="left").with_columns(
        _ann=pl.col("_ann").fill_null(False))
    ann = pl.col("_ann")
    upd = [pl.when(ann).then(pl.col("_hw_new")).otherwise(pl.col("horse_weight")).cast(static.schema["horse_weight"])
           .alias("horse_weight"),
           pl.when(ann).then(pl.col("_wd_new")).otherwise(pl.col("weight_diff")).cast(static.schema["weight_diff"])
           .alias("weight_diff")]
    if "pr_hw_vs_mean" in static.columns and "pr_hw_mean" in static.columns:
        upd.append(pl.when(ann).then(pl.col("_hw_new").cast(pl.Float64) - pl.col("pr_hw_mean"))
                   .otherwise(pl.col("pr_hw_vs_mean")).cast(static.schema["pr_hw_vs_mean"]).alias("pr_hw_vs_mean"))
    out = out.with_columns(upd)
    flags = (out.select(*k, hw_announced="_ann")
             .join(imputed.select(*k, "_hw_imputed").with_columns(pl.col("umaban").cast(pl.Int16)), on=k, how="left")
             .select(*k, hw_imputed=pl.col("_hw_imputed").fill_null(True) & ~pl.col("hw_announced"), hw_announced="hw_announced"))
    return out.drop("_hw_new", "_wd_new", "_ann"), flags


# --- 0B14: 天候・馬場（WE） ------------------------------------------------------------

def parse_weather(files: list[tuple[Path, datetime]], layouts: dict[str, Layout]) -> pl.DataFrame:
    """WE から (場の race_key の先頭 10 桁, 発表時刻, 最初に記録した時刻, 天候, 芝, ダート)。空白・0 は欠損。"""
    first = P._first_captures(files, "WE")
    if not first:
        return pl.DataFrame(schema={"venue_key": pl.String, "announced_at": pl.Datetime("us"),
                                    "captured_at": pl.Datetime("us"), "weather_code": pl.String,
                                    "turf_going_code": pl.String, "dirt_going_code": pl.String})
    b = Batch(layouts["WE"], list(first))
    blank = lambda a: [None if (v.strip() in ("", "0")) else v.strip() for v in a.tolist()]  # noqa: E731
    year, md = b.str("開催年"), b.str("発表月日時分")
    vk = np.char.add(np.char.add(year, b.str("開催月日")), b.str("競馬場コード"))
    ann = pl.Series([f"{y}{m}" for y, m in zip(year.tolist(), md.tolist())]).str.strptime(
        pl.Datetime("us"), "%Y%m%d%H%M", strict=False)
    return pl.DataFrame({"venue_key": vk.tolist(), "announced_at": ann,
                         "captured_at": pl.Series(list(first.values()), dtype=pl.Datetime("us")),
                         "weather_code": blank(b.str("天候状態")), "turf_going_code": blank(b.str("馬場状態・芝")),
                         "dirt_going_code": blank(b.str("馬場状態・ダート"))}).sort("announced_at", "captured_at")


def weather_asof(we: pl.DataFrame, venue_key: str, cutoff: datetime) -> dict[str, str | None]:
    """cutoff までに記録した WE を発表順に当て、項目ごとに最後の値（空白は前の値のまま）。"""
    out = {"weather_code": None, "turf_going_code": None, "dirt_going_code": None}
    for r in we.filter((pl.col("venue_key") == venue_key) & (pl.col("captured_at") <= cutoff)).iter_rows(named=True):
        for k in out:
            if r[k] is not None:
                out[k] = r[k]
    return out


# --- 履歴の特徴量（朝に 1 回） ---------------------------------------------------------

FINAL_KUBUN = ("7", "9")   # races の data_kubun: 成績（月曜）・中止


def work_dir_with_today(real: Path, work: Path, races_today: pl.DataFrame, entries_today: pl.DataFrame,
                        history_until=None, training_until=None) -> Path:
    """processed の表 + 当日の行の作業用 DATA_DIR を作る。大きくて変えない表はシンボリックリンク。

    当日より前の日だけを processed から残す（当日以降の行は入れない）。本物のファイルは書き換えない。
    history_until（日付）を渡すと、それより後の結果も入れない（再生で、当日の processed の範囲に合わせるため）。
    training_until（日付）を渡すと、調教の表もその日までにする（同じく再生用）。
    過去のレースは成績（データ区分 7）・中止（9）の版だけ。木曜以降に races まで作り直すと、前日以前の出走表だけの版
    （データ区分 1〜6）が processed に入るが、学習の履歴にはそういう行がないので入れない（2026-11-16 まではすべて 7 か 9）。
    """
    work = Path(work)
    if work.resolve() == Path(real).resolve():
        raise ValueError("作業用の DATA_DIR が本物と同じ")
    (work / "derived").mkdir(parents=True, exist_ok=True)
    day = races_today["date"].min()
    races = pl.read_parquet(real / "races.parquet").filter((pl.col("date") < day) & pl.col("data_kubun").is_in(FINAL_KUBUN))
    if history_until is not None:   # 再生で、当日に実際に持っていた processed の範囲に合わせる
        races = races.filter(pl.col("date") <= history_until)
    ent = pl.read_parquet(real / "entries.parquet").join(races.select("race_key"), on="race_key", how="semi")
    pl.concat([races, races_today.select(races.columns).cast(races.schema)]).write_parquet(work / "races.parquet")
    pl.concat([ent, entries_today.select(ent.columns).cast(ent.schema)]).write_parquet(work / "entries.parquet")
    for name in ("horses", "training_slope", "training_wood"):
        dst = work / f"{name}.parquet"
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        if training_until is not None and name.startswith("training"):
            pl.read_parquet(real / f"{name}.parquet").filter(pl.col("train_date") <= training_until).write_parquet(dst)
        else:
            os.symlink((real / f"{name}.parquet").resolve(), dst)
    return work


def build_static(work: Path, race_keys: list[str]) -> pl.DataFrame:
    """当日のレースの履歴の特徴量（features_v1・history_v2・rating_v1）。race_key, umaban ごと。"""
    from trifecta import frame as S
    from trifecta.features import hist2 as H2
    from trifecta.features import rating as FR
    from trifecta.features import v1 as F

    cfg = F.FeatureConfig.from_dict(S.FEATURE_CONFIG)
    v1 = F.load_features(cfg, work, rebuild=True)
    keys = pl.DataFrame({"race_key": race_keys})
    v1 = v1.join(keys, on="race_key", how="semi").select("race_key", "horse_id", *F.FEATURES)
    d = H2.base(work)
    today = pl.col("race_key").is_in(race_keys)
    # 当日の行は結果がない。その日の分は「前日までの累積」から引かれるだけなので 0 にしておく
    # （null のままだと _entity_prior の日ごとの集計にその日の行ができず、当日の値が欠損になる）
    d = d.with_columns(resid=pl.when(today).then(0.0).otherwise(pl.col("resid")),
                       beat_pop=pl.when(today).then(0.0).otherwise(pl.col("beat_pop")))
    h2 = H2.build(d).join(keys, on="race_key", how="semi")
    rt = FR.build(work).join(keys, on="race_key", how="semi")
    out = (v1.with_columns(pl.col("umaban").cast(pl.Int16))
           .join(h2.with_columns(pl.col("umaban").cast(pl.Int16)), on=["race_key", "umaban"], how="left")
           .join(rt.with_columns(pl.col("umaban").cast(pl.Int16)), on=["race_key", "umaban"], how="left"))
    return out.sort("race_key", "umaban")


def build_static_g(work: Path, race_keys: list[str], day) -> pl.DataFrame:
    """prerace_v1・pedigree_v1 の当日の行。race_key, umaban ごと。

    作業用の DATA_DIR（processed の表の前日まで + 当日の出走表）から、あとからの道筋と同じ関数で作る。
    prerace_v1 は build_years と同じく当日のレースだけを対象に build_covariates を呼ぶ（調教は train_date < レースの日、
    過去のレースは date < レースの日）。pedigree_v1 はレースの日より前の着順・確定オッズだけを使う（当日の行は結果が空）。
    出走表の馬体重は朝には近似なので、pr_hw_vs_mean は近似の馬体重から作られる。判断の時刻に 0B11 の発表で置き換えるため、
    過去 5 走の馬体重の平均 pr_hw_mean（= 馬体重 − pr_hw_vs_mean。モデルの特徴量ではない）も残す（``apply_weights``）。
    """
    from datetime import timedelta as _td

    from trifecta.features import pedigree as FPD
    from trifecta.features import prerace_cov as SP

    cc = SP.CovConfig()
    races, entries, slope, wood = SP.load_sources(work, start=day - _td(days=cc.train_window_days + 2))
    lo, hi = day - _td(days=cc.train_window_days + 2), day + _td(days=1)
    s = slope.filter((pl.col("train_date") >= lo) & (pl.col("train_date") < hi))
    w = wood.filter((pl.col("train_date") >= lo) & (pl.col("train_date") < hi))
    keys = [k for k in race_keys if k in set(races["race_key"].to_list())]
    cov = SP.build_covariates(races, entries, s, w, keys, resid=None, cc=cc)
    pr = prerace_rows(cov)
    pd_ = FPD.build(FPD.base(work)).filter(pl.col("race_key").is_in(race_keys)).with_columns(pl.col("umaban").cast(pl.Int16))
    k = pl.DataFrame({"race_key": race_keys})
    out = (pd_.join(k, on="race_key", how="semi")
           .join(pr, on=["race_key", "umaban"], how="full", coalesce=True))
    tl = min(s["train_date"].max() or day, w["train_date"].max() or day)
    return out.with_columns(training_last_date=pl.lit(tl, pl.Date)).sort("race_key", "umaban")


def prerace_rows(cov: pl.DataFrame) -> pl.DataFrame:
    """build_covariates の表から prerace_v1 の列（features_prerace.build_years と同じ）と、過去 5 走の馬体重の平均 pr_hw_mean。

    pr_hw_mean = 馬体重 − hw_vs_mean。hw_vs_mean = 馬体重 − 平均 は浮動小数の引き算で丸めが入らない（2 つの値が 2 倍以内）ので、
    戻した平均も元の値と同じになる。
    """
    from trifecta.features import prerace as FP
    return cov.select("race_key", pl.col("umaban").cast(pl.Int16), *[pl.col(src).alias(c) for c, (src, _) in FP.FEATURES.items()],
                      pr_hw_mean=pl.col("horse_weight") - pl.col("hw_vs_mean"))


# --- pace_v1 ------------------------------------------------------------------------
#
# features_pace.build_pace と同じ関数を、作業用の DATA_DIR（processed の表の前日まで + 当日の出走表）に当てる。
# 4 つのブロックのうち、1（馬の過去 n_hist 走の脚質）と 3（前日までのコースの傾向）は出走馬の構成によらないので朝に 1 回作る。
# 2（その日のメンバーの構成）と 4（似た展開での成績。その日の側 hi はメンバーの構成で決まる）は、判断の時刻に見えていた
# 出走馬（取消を除き、単勝オッズのある馬）で作り直す（``pace_at_decision``）。あとからの道筋は実際に出走した馬で作るので、
# 判断のあとの取消がなければ同じ値になる（あれば、そのレースは horse_set_mismatch で見送られる）。

PACE_HORSE_COLS = ("pc_early_mean", "pc_early_last", "pc_lead_rate", "pc_nige_rate", "pc_front_rate", "pc_gain_mean",
                   "pc_n_hist", "pc_course_front_adv", "pc_course_n_log", "pc_bias_front_adv", "pc_style_fit", "pc_bias_fit")
PACE_HIST_COLS = ("horse_id", "date", "race_key", "pc_fld_front_frac", "_fin")


def build_static_pace(work: Path, race_keys: list[str], pc) -> tuple[pl.DataFrame, pl.DataFrame]:
    """朝に 1 回: (当日の行の 1・3 のブロック, 当日に走る馬の過去 n_sim 走の (その日の構成の期待割合, 着順の百分位))。

    当日の行は結果が空（作業用の DATA_DIR）。build_pace はその日の結果を当日の列に使わない（tests/test_features_pace.py）。
    """
    from trifecta.features import pace as FPC

    races = pl.read_parquet(Path(work) / "races.parquet", columns=FPC.SRC_COLS["races"])
    entries = pl.read_parquet(Path(work) / "entries.parquet", columns=FPC.SRC_COLS["entries"])
    d = FPC._prepare(races, entries, pc)
    d = FPC._horse_style(d, pc)
    d = FPC._field(d)
    d = FPC._course_bias(d, pc)
    today = d.filter(pl.col("race_key").is_in(race_keys))
    day = today["date"].min()
    hist = (d.filter((pl.col("date") < day) & pl.col("horse_id").is_in(today["horse_id"].unique().implode()))
            .select(*PACE_HIST_COLS).sort("horse_id", "date", "race_key").group_by("horse_id", maintain_order=True)
            .tail(pc.n_sim))
    t = today.select("race_key", "umaban", "horse_id", "date", *PACE_HORSE_COLS).sort("race_key", "umaban")
    return t, hist


def pace_at_decision(today: pl.DataFrame, hist: pl.DataFrame, race_key: str, umaban: set[int], pc) -> pl.DataFrame:
    """判断の時刻の出走馬 umaban で、そのレースの pace_v1 の全列（race_key, umaban, FEATURES）を作る。"""
    from trifecta.features import pace as FPC

    t = today.filter((pl.col("race_key") == race_key) & pl.col("umaban").is_in(sorted(int(u) for u in umaban)))
    t = t.with_columns(_n=pl.len().over("race_key"))
    t = FPC._field(t)
    z = pl.concat([hist.select(*PACE_HIST_COLS),
                   t.select("horse_id", "date", "race_key", "pc_fld_front_frac", _fin=pl.lit(None, pl.Float64))],
                  how="vertical_relaxed")
    s = FPC._similar(z, pc).filter(pl.col("race_key") == race_key).select(
        "horse_id", "pc_sim_pos", "pc_sim_n", "pc_sim_minus_other")
    return t.join(s, on="horse_id", how="left").select("race_key", pl.col("umaban").cast(pl.Int16), *FPC.FEATURES).sort(
        "race_key", "umaban")


def relative_columns(df: pd.DataFrame) -> pd.DataFrame:
    """レース内の相対値を、判断の時点の出走馬だけで計算し直す（features.build_features・features_rating と同じ式）。"""
    g = df.groupby("race_key")
    df["n_runners"] = g["umaban"].transform("size").astype(float)
    df["umaban_rel"] = df["umaban"].astype(float) / df["n_runners"]
    df["weight_carried_rel"] = df["weight_carried"] - g["weight_carried"].transform("mean")
    for c in ("h_fig_mean3", "h_fig_max5", "h_pos_mean5", "h_l3f_mean3", "jk_win_rate", "h_prize_log"):
        df[f"{c}_z"] = (df[c] - g[c].transform("mean")) / g[c].transform(lambda v: v.std(ddof=1)).clip(lower=1e-6)
    from trifecta.features import rating as FR
    for rk, idx in df.groupby("race_key").groups.items():
        R = df.loc[idx, "rt_elo"].to_numpy(float)
        n = len(R)
        df.loc[idx, "rt_elo_rel"] = R - R.mean()
        if n > 1:
            pw = 1.0 / (1.0 + 10.0 ** ((R[None, :] - R[:, None]) / FR.SCALE))
            np.fill_diagonal(pw, np.nan)
            df.loc[idx, "rt_elo_exp"] = np.nanmean(pw, axis=1)
            df.loc[idx, "rt_elo_gap_top"] = [R[i] - np.max(np.delete(R, i)) for i in range(n)]
        else:
            df.loc[idx, "rt_elo_exp"] = 0.5
            df.loc[idx, "rt_elo_gap_top"] = np.nan
    return df


# --- 判断の時刻に見えていたオッズ --------------------------------------------------------

def race_files(raw_root: Path, date: str, race_key: str, fetch_log: dict | None, now: datetime | None = None
               ) -> list[tuple[Path, datetime]]:
    """そのレースの 0B30 の記録（パス, 記録した時刻）。now があれば、その時刻までに記録したものだけ。"""
    d = Path(raw_root) / P.ODDS_SPEC / date
    fs = [(p, P.capture_time(p, fetch_log)[1]) for p in sorted(d.glob(f"{race_key}_*.txt"))]
    if now is not None:
        fs = [x for x in fs if x[1] <= now]
    return sorted(fs, key=lambda x: x[1])


def visible(files: list[tuple[Path, datetime]], cutoff: datetime) -> list[tuple[Path, datetime]]:
    """先読みをしない規則: captured_at <= cutoff の記録だけ。"""
    return [x for x in files if x[1] <= cutoff]


def market_inputs(tables: dict[str, pl.DataFrame], cutoff: datetime) -> tuple[pl.DataFrame, pl.DataFrame]:
    """parse の表から、cutoff までに記録した版だけで odds_ts_win と odds_ts_quinella_snap の形の表を作る。

    odds_ts_win は中間オッズ（データ区分 1）の版ごと。quinella_snap の snap N は build.select_snapshots と同じく
    「中間で announced_at <= post_at − N 分の最後の発表」で、ここでは記録した版の中から選ぶ（呼ぶ側が post_at を足す）。
    """
    cap = tables["captures"].filter(pl.col("captured_at") <= cutoff)
    v1 = (cap.filter((pl.col("rtype") == "O1") & (pl.col("data_kubun") == INTERMEDIATE))
          .select("version", "announced_at", "data_kubun").unique("version"))
    win = tables["win_place"].join(v1, on="version", how="inner").drop("version")
    v2 = (cap.filter((pl.col("rtype") == "O2") & (pl.col("data_kubun") == INTERMEDIATE))
          .select("version", "announced_at", "data_kubun").unique("version"))
    q = tables["quinella"].join(v2, on="version", how="inner")
    return win, q


def quinella_snaps(q: pl.DataFrame, post_at: dict[str, datetime]) -> pl.DataFrame:
    """馬連の版から snap 10・30・60 を選ぶ（中間で announced_at <= post_at − N 分の最後の発表）。"""
    if q.height == 0:
        return q.with_columns(snap=pl.lit(None, pl.String))
    q = q.with_columns(post_at=pl.col("race_key").replace_strict(post_at, return_dtype=pl.Datetime("us")))
    ann = q.select("race_key", "version", "announced_at", "post_at").unique()
    out = []
    for n in QSNAPS:
        c = (ann.filter(pl.col("announced_at") <= pl.col("post_at") - pl.duration(minutes=n))
             .sort("race_key", "announced_at").unique("race_key", keep="last", maintain_order=True))
        out.append(q.join(c.select("version"), on="version", how="semi").with_columns(snap=pl.lit(str(n))))
    return pl.concat(out).drop("post_at")


def write_market_dir(mdir: Path, races: pl.DataFrame, win: pl.DataFrame, qsnap: pl.DataFrame) -> Path:
    """市場の特徴量のコードが読む形（races.parquet・odds_ts_win・odds_ts_quinella_snap）の小さな DATA_DIR。"""
    if mdir.exists():
        shutil.rmtree(mdir)
    (mdir / "odds_ts_win" / "year=2026").mkdir(parents=True)
    (mdir / "odds_ts_quinella_snap" / "year=2026").mkdir(parents=True)
    races.select("race_key", "post_at").write_parquet(mdir / "races.parquet")
    win.select("race_key", "announced_at", "data_kubun", "umaban", "win_odds", "win_status", "place_odds_min",
               "place_odds_max", "win_vote_total", "place_vote_total").write_parquet(
        mdir / "odds_ts_win" / "year=2026" / "part-000.parquet")
    qsnap.select("race_key", "snap", "announced_at", "data_kubun", "a", "b", "odds", "status", "vote_total").write_parquet(
        mdir / "odds_ts_quinella_snap" / "year=2026" / "part-000.parquet")
    return mdir


def market_features(mdir: Path) -> pl.DataFrame:
    """market_v1・v2・v3（決定時刻 10 分前）を、mdir の表から同じコードで作る。"""
    from trifecta.features import market as FM
    from trifecta.features import market3 as FM3

    snap = FM.snapshots(mdir)
    m1 = FM.build(snap, FM.quinella_marginal(mdir))
    m2 = FM.build_v2(snap, FM._quinella_marginals(mdir), FM._volatility(mdir))
    m3 = FM3.build_v3(snap, FM3.quinella_pairs(mdir))
    k = ["race_key", "umaban"]
    c = lambda d: d.with_columns(pl.col("umaban").cast(pl.Int16))  # noqa: E731
    return c(m1).join(c(m2), on=k, how="left").join(c(m3), on=k, how="left")


def decision_odds(win: pl.DataFrame, post_at: dict[str, datetime], minutes: int = 10) -> pl.DataFrame:
    """p_mkt に使う単勝オッズ（market_odds.pre_deadline_odds と同じ: 中間で announced_at <= post − N 分の最後の発表）。"""
    w = win.with_columns(post_at=pl.col("race_key").replace_strict(post_at, return_dtype=pl.Datetime("us")))
    w = w.filter(pl.col("announced_at") <= pl.col("post_at") - pl.duration(minutes=minutes))
    w = w.filter(pl.col("announced_at") == pl.col("announced_at").max().over("race_key"))
    return w.select("race_key", "umaban", "win_odds", "win_status", "announced_at")


# --- 予測 ---------------------------------------------------------------------------

def model_frame(X: pd.DataFrame, feats: list[str], cats: dict) -> pd.DataFrame:
    """Booster に渡す表: カテゴリは学習時の水準（Booster に保存されている）、他は float。"""
    Xf = X[feats].copy()
    for c in feats:
        if c in cats:
            Xf[c] = pd.Categorical(Xf[c].astype(object).where(Xf[c].notna(), None), categories=cats[c])
        else:
            Xf[c] = pd.to_numeric(Xf[c], errors="coerce").astype(float)
    return Xf


def _categorical() -> list[str]:
    from trifecta.features import v1 as F
    return list(F.CATEGORICAL)


def assemble(static: pl.DataFrame, market: pl.DataFrame, odds: pl.DataFrame, live_umaban: dict[str, set[int]],
             weather: dict[str, dict], k: float) -> pd.DataFrame:
    """判断の時点の出走馬の特徴量の表（search.load_frame と同じ列）。p_mkt は power_fit(k)、ctx も足す。"""
    from trifecta import frame as S
    from trifecta.features import market_odds as mo

    keep = pl.DataFrame([(rk, u) for rk, us in live_umaban.items() for u in sorted(us)],
                        schema={"race_key": pl.String, "umaban": pl.Int16}, orient="row")
    o = odds.select("race_key", pl.col("umaban").cast(pl.Int16), "win_odds")
    df = (keep.join(static, on=["race_key", "umaban"], how="left")
          .join(market, on=["race_key", "umaban"], how="left")
          .join(o, on=["race_key", "umaban"], how="left"))
    df = mo.market_probs(df, "power_fit", k=k, odds="win_odds", out="p_mkt")
    pdf = df.to_pandas()
    for rk, w in weather.items():
        m = pdf["race_key"] == rk
        if w.get("weather_code") is not None:
            pdf.loc[m, "weather_code"] = w["weather_code"]
        g = w.get("dirt_going_code") if (pdf.loc[m, "surface"] == "dirt").all() else w.get("turf_going_code")
        if g is not None:
            pdf.loc[m, "going_code"] = g
    pdf = relative_columns(pdf)
    pdf[S.RACE] = pdf["race_key"]
    return S.add_ctx(pdf)


# --- その場の判断の台帳 -----------------------------------------------------------------

LIVE_KINDS = ("decisions", "bets", "preds", "features")


class LiveLedger:
    """その場の判断の台帳。``<root>/<YYYYMMDD>/<kind>/<race_key>_N<offset>.parquet`` を 1 回だけ書く（書き換えない）。

    """

    def __init__(self, root: Path, date: str):
        self.root = Path(root) / date

    def path(self, kind: str, race_key: str, offset: int) -> Path:
        assert kind in LIVE_KINDS, kind
        return self.root / kind / f"{race_key}_N{offset:02d}.parquet"

    def has(self, kind: str, race_key: str, offset: int) -> bool:
        return self.path(kind, race_key, offset).exists()

    def write(self, kind: str, race_key: str, offset: int, df: pl.DataFrame) -> Path:
        p = self.path(kind, race_key, offset)
        if p.exists():
            raise FileExistsError(f"{p} がすでにある。台帳は書き換えない")
        p.parent.mkdir(parents=True, exist_ok=True)
        (df if df.width else pl.DataFrame(schema={"race_key": pl.String})).write_parquet(p)
        return p

    def read(self, kind: str) -> pl.DataFrame:
        fs = [pl.read_parquet(p) for p in sorted((self.root / kind).glob("*.parquet"))]
        fs = [f for f in fs if f.height]
        return pl.concat(fs, how="diagonal_relaxed") if fs else pl.DataFrame()
