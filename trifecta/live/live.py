"""当日推論（live）向けの特徴量構築パイプライン。速報データ（0B15、0B14、0B11、0B30）のみから学習時と同一形式の特徴量を生成する。

1. 出走表（0B15 の RA、SE）を processed の races・entries と同じスキーマへ変換する（``card``）。レース結果列はすべて null とする。
2. 履歴系特徴量（features_v1、history_v2、rating_v1、prerace_v1、pedigree_v1、および pace_v1 の馬単位項目）は、
   前日までの processed に当日分を結合した作業用ディレクトリ上で計算し、当日分のみを抽出する（``build_static``、``build_static_g``、
   ``build_static_pace``）。本番の processed や derived ファイルは一切変更しない。
3. 判断時刻に、対象レースの 0B30 記録のうち ``captured_at <= 判断時刻 - latency`` のファイルのみから
   odds_ts_win と odds_ts_quinella_snap 相当の小規模テーブルを組み、学習時と同じコードで市場特徴量（market_v1〜v3）を生成する。
4. 出走取消（0B14 の AV）、天候・馬場（WE）、発走時刻変更（TC）、速報馬体重（0B11）は、判断時刻までに記録された分のみを反映する。

オフライン再計算（結果確定後に生成する学習用テーブル）との差分要因:

- 馬体重: 朝の出走表時点では未発表のため前走馬体重（増減 0）で仮補完して静的特徴量を組み、判断時刻までに 0B11 が発表された馬のみ
  実測値へ差し替える（``apply_weights``）。未発表の馬が残るレースは skip_imputed_horse_weight により見送る。
- 0B30 の記録開始は発走 60 分前のため、初回中間オッズ、発表回数、オッズ変動幅は記録できた発表のみから算出する。
- processed に反映済みの最終開催日より後（例: 日曜レースに対する土曜の結果）は履歴に含まれない。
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
QSNAPS = (10, 30, 60)   # odds_ts_quinella_snap のスナップショット時点（分）。build.select_snapshots と同じ選定規則
NOT_STARTED = (1, 2, 3)


# --- 出走表 -----------------------------------------------------------------------

def card_records(path: Path, layouts: dict[str, Layout]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """0B15 ファイル 1 件から (RA DataFrame, SE DataFrame) を生成する。変換処理は jvdata.tables と共通。"""
    lines = P.read_file(path)
    ra = [x for x in lines if x[:2] == b"RA"]
    se = [x for x in lines if x[:2] == b"SE"]
    r = T.latest(T.parse_ra(Batch(layouts["RA"], ra), np.arange(len(ra))), ["race_key"])
    s = T.latest(T.parse_se(Batch(layouts["SE"], se), np.arange(len(se))), ["race_key", "horse_id"])
    return r, s


def card(path: Path, layouts: dict[str, Layout], races_schema: dict, entries_schema: dict
         ) -> tuple[pl.DataFrame, pl.DataFrame]:
    """0B15 を processed の races・entries と同一スキーマへ整形する（結果列はすべて null）。"""
    r, s = card_records(path, layouts)
    r = r.with_columns(is_cancelled=pl.col("data_kubun") == "9")
    races = r.select([pl.col(c).cast(races_schema[c]) if c in r.columns else pl.lit(None, races_schema[c]).alias(c)
                      for c in RACE_COLS])
    ent = s.select([pl.col(c).cast(t) if c in s.columns else pl.lit(None, t).alias(c) for c, t in entries_schema.items()])
    return races.sort("race_key"), ent.sort("race_key", "umaban")


def impute_weight(entries_today: pl.DataFrame, entries_hist: pl.DataFrame, races_hist: pl.DataFrame) -> pl.DataFrame:
    """未発表の馬体重を前走値で仮補完する（weight_diff は 0）。補完対象フラグを _hw_imputed 列に保持する。"""
    h = (entries_hist.select("race_key", "horse_id", "sex_code", "horse_weight").drop_nulls()
         .join(races_hist.select("race_key", "date"), on="race_key").sort("date"))
    last = h.group_by("horse_id").agg(pl.col("horse_weight").last().alias("_hw"))
    # 初出走馬（前走なし）は直近 1 年の初出走馬における性別ごとの馬体重中央値で補完する（weight_diff は学習時と同様に欠損）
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
    """判断時刻までに発表された速報馬体重（``parse.weights_asof``）を用いて、static テーブルの馬体重関連列を差し替える。

    static: race_key, umaban 単位の静的特徴量テーブル（build_static、build_static_g の結合結果）。
    imputed: race_key, umaban, _hw_imputed（朝時点で仮補完したかどうかのフラグ）。
    差し替え対象は当日馬体重に依存する以下の列のみ:

    - horse_weight、weight_diff（features_v1）
    - pr_hw_vs_mean（prerace_v1: 当日馬体重 - 過去 5 走平均馬体重）。保持しておいた過去平均 pr_hw_mean から再計算する。
      過去馬体重がない馬はオフライン再計算と同様に欠損のまま残す。

    返り値: (更新済み static, race_key・umaban・hw_imputed・hw_announced のフラグ表)。
    hw_imputed は「未発表のため仮補完のまま」を示す（発表があれば計量不能で欠損値であっても False とする）。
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
    """WE レコードから (競馬場単位キー=race_key 先頭 10 桁, 発表時刻, 初回記録時刻, 天候, 芝馬場, ダート馬場) を抽出する。空白および 0 は欠損扱い。"""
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
    """cutoff までに記録された WE を発表順に適用し、項目ごとの最新値を返す（空白項目は直前の値を維持）。"""
    out = {"weather_code": None, "turf_going_code": None, "dirt_going_code": None}
    for r in we.filter((pl.col("venue_key") == venue_key) & (pl.col("captured_at") <= cutoff)).iter_rows(named=True):
        for k in out:
            if r[k] is not None:
                out[k] = r[k]
    return out


# --- 履歴特徴量の事前構築（開催日朝に 1 回実行） ---------------------------------------

FINAL_KUBUN = ("7", "9")   # races の data_kubun: 確定成績（7）、開催中止（9）


def work_dir_with_today(real: Path, work: Path, races_today: pl.DataFrame, entries_today: pl.DataFrame,
                        history_until=None, training_until=None) -> Path:
    """前日までの processed に当日分を結合した作業用ディレクトリを構築する。変更不要な大容量テーブルはシンボリックリンクで参照する。

    processed からは当日より前の開催日のみを取り込み、本番ファイルは一切書き換えない。
    history_until を指定するとその日付までの結果のみを含める（リプレイ検証で当時の processed 範囲を再現する用途）。
    training_until を指定すると調教テーブルもその日付までに制限する（同様にリプレイ検証用）。
    過去レースは確定成績（7）と中止（9）のみを残す。木曜以降の差分更新で入った出走表データ（1〜6）は
    学習用履歴には含まれないため除外する。
    """
    work = Path(work)
    if work.resolve() == Path(real).resolve():
        raise ValueError("作業用ディレクトリと本番の processed ディレクトリが同一です")
    (work / "derived").mkdir(parents=True, exist_ok=True)
    day = races_today["date"].min()
    races = pl.read_parquet(real / "races.parquet").filter((pl.col("date") < day) & pl.col("data_kubun").is_in(FINAL_KUBUN))
    if history_until is not None:   # リプレイ検証時に、当日朝時点で保有していた processed の範囲へ合わせる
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
    """当日レースに対する履歴系特徴量（features_v1、history_v2、rating_v1）を race_key, umaban 単位で構築する。"""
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
    # 当日行には結果がないため 0 を設定しておく（日次集計で当日分は前日までの累積から差し引かれるだけだが、
    # null のままだと _entity_prior の日次グループに行が生成されず当日値が欠損になる）
    d = d.with_columns(resid=pl.when(today).then(0.0).otherwise(pl.col("resid")),
                       beat_pop=pl.when(today).then(0.0).otherwise(pl.col("beat_pop")))
    h2 = H2.build(d).join(keys, on="race_key", how="semi")
    rt = FR.build(work).join(keys, on="race_key", how="semi")
    out = (v1.with_columns(pl.col("umaban").cast(pl.Int16))
           .join(h2.with_columns(pl.col("umaban").cast(pl.Int16)), on=["race_key", "umaban"], how="left")
           .join(rt.with_columns(pl.col("umaban").cast(pl.Int16)), on=["race_key", "umaban"], how="left"))
    return out.sort("race_key", "umaban")


def build_static_g(work: Path, race_keys: list[str], day) -> pl.DataFrame:
    """当日レースに対する prerace_v1 および pedigree_v1 特徴量を race_key, umaban 単位で構築する。

    作業用ディレクトリ（前日までの processed + 当日出走表）に対し、オフライン再計算と同一の関数を適用する。
    prerace_v1 は当日レースのみを対象に build_covariates を実行する（調教は train_date < レース日、過去走は date < レース日）。
    pedigree_v1 はレース日より前の着順と確定オッズのみを参照する（当日行の結果列は null）。
    朝時点の馬体重は仮補完値のため pr_hw_vs_mean も仮値となるが、判断時刻に 0B11 で差し替えられるよう
    過去 5 走平均馬体重 pr_hw_mean（モデル特徴量外）を併せて保持する（``apply_weights`` で使用）。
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
    """build_covariates の出力から prerace_v1 の特徴量列（prerace.build_years と同一）と過去 5 走平均馬体重 pr_hw_mean を抽出する。

    pr_hw_mean = horse_weight - hw_vs_mean。2 値が近いため浮動小数点減算の丸め誤差は生じず、元の平均値を厳密に復元できる。
    """
    from trifecta.features import prerace as FP
    return cov.select("race_key", pl.col("umaban").cast(pl.Int16), *[pl.col(src).alias(c) for c, (src, _) in FP.FEATURES.items()],
                      pr_hw_mean=pl.col("horse_weight") - pl.col("hw_vs_mean"))


# --- 展開特徴量（pace_v1） -----------------------------------------------------------
#
# trifecta.features.pace.build_pace と同一の処理を作業用ディレクトリ（前日までの processed + 当日出走表）へ適用する。
# 4 ブロックのうち、1（各馬の過去 n_hist 走の脚質）と 3（前日までのコース傾向）は出走メンバーに依存しないため朝に 1 回だけ計算する。
# 2（当日メンバー構成）と 4（類似展開での成績）は、判断時刻に有効な出走馬（取消除外かつ単勝オッズ有効）のみで再計算する（``pace_at_decision``）。
# 判断時刻後の出走取消がなければオフライン再計算と一致し、取消が発生した場合は horse_set_mismatch で見送られる。

PACE_HORSE_COLS = ("pc_early_mean", "pc_early_last", "pc_lead_rate", "pc_nige_rate", "pc_front_rate", "pc_gain_mean",
                   "pc_n_hist", "pc_course_front_adv", "pc_course_n_log", "pc_bias_front_adv", "pc_style_fit", "pc_bias_fit")
PACE_HIST_COLS = ("horse_id", "date", "race_key", "pc_fld_front_frac", "_fin")


def build_static_pace(work: Path, race_keys: list[str], pc) -> tuple[pl.DataFrame, pl.DataFrame]:
    """朝に 1 回実行し、(当日行のブロック 1・3, 当日出走馬の過去 n_sim 走履歴) を返す。

    作業用ディレクトリ上の当日行は結果が null であり、build_pace は当日結果を当日特徴量に使用しない。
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
    """判断時刻に有効な出走馬集合 umaban から、対象レースの pace_v1 全特徴量を生成する。"""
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
    """レース内相対値および Elo 相対特徴量を判断時刻の出走馬集合のみで再計算する（v1.build_features、rating.build と同一式）。"""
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


# --- 判断時刻に参照可能なオッズの読み込み ------------------------------------------------

def race_files(raw_root: Path, date: str, race_key: str, fetch_log: dict | None, now: datetime | None = None
               ) -> list[tuple[Path, datetime]]:
    """対象レースの 0B30 記録を (ファイルパス, 記録時刻) の時刻順リストで返す。now 指定時は now 以前のファイルのみ。"""
    d = Path(raw_root) / P.ODDS_SPEC / date
    fs = [(p, P.capture_time(p, fetch_log)[1]) for p in sorted(d.glob(f"{race_key}_*.txt"))]
    if now is not None:
        fs = [x for x in fs if x[1] <= now]
    return sorted(fs, key=lambda x: x[1])


def visible(files: list[tuple[Path, datetime]], cutoff: datetime) -> list[tuple[Path, datetime]]:
    """リーク防止フィルタ: captured_at <= cutoff の記録のみを返す。"""
    return [x for x in files if x[1] <= cutoff]


def market_inputs(tables: dict[str, pl.DataFrame], cutoff: datetime) -> tuple[pl.DataFrame, pl.DataFrame]:
    """parse 済みテーブルから、cutoff までに記録された版のみで odds_ts_win と odds_ts_quinella_snap 相当のテーブルを作成する。

    odds_ts_win は中間オッズ（データ区分 1）の各版を保持する。
    馬連スナップショットの選定規則は build.select_snapshots と同じく「中間オッズで announced_at <= post_at - N 分の最新発表」とする。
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
    """馬連オッズの各版から snap 10、30、60 分前（中間オッズで announced_at <= post_at - N 分の最新発表）を抽出する。"""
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
    """市場特徴量モジュールが読み込める構成（races.parquet、odds_ts_win、odds_ts_quinella_snap）の一時ディレクトリを作成する。"""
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
    """一時ディレクトリ mdir のオッズから、オフラインと同一コードで market_v1〜v3（発走 10 分前）を生成する。"""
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
    """p_mkt 算出用の単勝オッズを取得する（market_odds.pre_deadline_odds と同じく中間オッズの announced_at <= post - N 分の最新発表）。"""
    w = win.with_columns(post_at=pl.col("race_key").replace_strict(post_at, return_dtype=pl.Datetime("us")))
    w = w.filter(pl.col("announced_at") <= pl.col("post_at") - pl.duration(minutes=minutes))
    w = w.filter(pl.col("announced_at") == pl.col("announced_at").max().over("race_key"))
    return w.select("race_key", "umaban", "win_odds", "win_status", "announced_at")


# --- 予測 ---------------------------------------------------------------------------

def model_frame(X: pd.DataFrame, feats: list[str], cats: dict) -> pd.DataFrame:
    """Booster 入力用の DataFrame を整形する。カテゴリ列は Booster 保存済みの学習時水準を適用し、その他は float へ変換する。"""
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
    """判断時刻に有効な出走馬の特徴量テーブルを組み立てる（trifecta.frame.load_frame と同一スキーマ）。power_fit(k) による p_mkt と ctx を付与する。"""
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


# --- 当日判定台帳（append-only） -------------------------------------------------------

LIVE_KINDS = ("decisions", "bets", "preds", "features")


class LiveLedger:
    """当日判定台帳。``<root>/<YYYYMMDD>/<kind>/<race_key>_N<offset>.parquet`` を一度だけ書き出し、上書きを禁止する。"""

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
            raise FileExistsError(f"{p} は既に存在します。判定台帳は上書きできません")
        p.parent.mkdir(parents=True, exist_ok=True)
        (df if df.width else pl.DataFrame(schema={"race_key": pl.String})).write_parquet(p)
        return p

    def read(self, kind: str) -> pl.DataFrame:
        fs = [pl.read_parquet(p) for p in sorted((self.root / kind).glob("*.parquet"))]
        fs = [f for f in fs if f.height]
        return pl.concat(fs, how="diagonal_relaxed") if fs else pl.DataFrame()
