"""事前の情報（レースの前に公表される情報）の共変量の表（prerace_v1 の材料）。

移植元の研究コードの前半（共変量の表）だけを持ってきた。以下の説明の 2〜4 は移植していない。


v1 の説明で最も大きい要因「当日の出来」は、当てはめた巡航速度（臨界速度）と事前値の比で、名前を付けた残差だった。
ここでは、その残差を、レースの前に分かる情報（共変量）で予測する。

1. **共変量の表**（`build_covariates`）: 1 行 1 出走（race_key, umaban）。
   - 当日の発表: 馬体重と増減（発走の約 1 時間前）、ブリンカー、斤量、騎手（前走からの乗り替わり）、見習い騎手、年齢、性別、
     天候・馬場状態（そのレースの発走時の発表）、距離。
   - 調教: 坂路・ウッドの追い切りのうち、**レースの日より前**（train_date < レースの日）かつ 14 日以内のもの。
   - 過去の成績（**その日より前**のレースだけ）: 間隔、出走数、前走からの距離の変化、同じ馬場状態・近い距離・同じ競馬場での相対タイム、
     sim_v1 の当てはめの「当日の出来」の過去の値（その日より前のレースの当てはめだけ）。
   そのレースの結果（タイム・着順・通過順・上がり・オッズ）と、レースの日以降の調教は使わない（tests/test_sim_prerace.py）。
2. **当日の出来の取り出し**（`replay_v1`）: sim_v1 の当てはめ（thetas.npz）から Store を日付順に作り直し、各レースの事前値を再現する。
   当日の出来 y = log(当てはめた臨界速度 / 事前値) − レースの水準（fit.update_store の form と同じ）。
3. **予測**（`fit_models`）: 前の年までで学び、次の年を予測する（ridge と LightGBM）。予測はレースの中で平均を引いてから、
   事前値の臨界速度に掛ける（`fit_v1.make_prior` の form_adj）。
4. **説明の分け方**（`split_form`）: 説明（Shapley）の「当日の出来」を、共変量の群ごとの寄与（ridge の項、LightGBM の SHAP）に
   その馬の「臨界速度 1% あたりの秒数」を掛けて分け、分けきれない分を「当日の出来の残り」とする。和は元の「当日の出来」に一致する。
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path

# 共変量の群（説明と重要度で使う）。キー = 群、値 = 列。
GROUPS = {
    "body_weight": ("wdiff", "wdiff_abs", "wdiff_na", "hw_vs_mean", "horse_weight"),
    "layoff": ("layoff_log", "first_run", "n_runs_log", "runs_90d"),
    "training": ("slope_best4f", "slope_best1f", "slope_n", "wood_best3f", "wood_best1f", "wood_n", "train_none",
                 "train_days"),
    "aptitude": ("apt_going", "apt_dist", "apt_venue", "apt_going_n", "apt_dist_n"),
    "distance_change": ("dist_change", "prev_dirt"),
    "jockey": ("jockey_change", "apprentice"),
    "gear_weight": ("blinker", "blinker_change", "wc_change"),
    "past_form": ("past_resid_mean", "past_resid_last", "past_resid_n", "trend"),
    "age_sex": ("age", "female", "gelding"),
    "race_cond": ("going", "rain", "distance_km", "n_starters"),
}
LABELS = {
    "body_weight": "馬体重の増減", "layoff": "間隔・出走数", "training": "調教（追い切り）", "aptitude": "馬場・距離・競馬場の適性",
    "distance_change": "距離の変化", "jockey": "乗り替わり", "gear_weight": "ブリンカー・斤量の変化", "past_form": "過去の当日の出来",
    "age_sex": "年齢・性別", "race_cond": "レースの条件", "form_rest": "当日の出来の残り",
}
FEATURES = tuple(c for cols in GROUPS.values() for c in cols)


@dataclass(frozen=True)
class CovConfig:
    """共変量の作り方の定数（実験の config.yaml の prerace.covariates で上書きする）。"""

    train_window_days: int = 14              # 追い切りを探す期間（レースの日の前日から何日さかのぼるか）
    train_clip: tuple = (-8.0, 15.0)         # 追い切りのタイムの差（秒）の外れ値を切る（計測の誤り・軽めの調整が混じる）
    l1_clip: tuple = (10.0, 20.0)            # 最後の 1F（秒）の外れ値を切る
    train_ref_q: float = 0.1                 # その日・そのトレセンの「速い方」の分位点（追い切りのタイムの基準）
    apt_dist_m: int = 200                    # 「近い距離」の幅
    apt_shrink_n: float = 2.0                # 適性の平均を n / (n + k) で 0 に縮める
    hw_window: int = 5                       # 馬体重の平均を取る過去の出走数
    recent_days: int = 90                    # 「最近の出走数」の期間


STARTED = (0, 3, 4, 5, 6, 7)   # 出走した（取消 1・除外 2 以外）。間隔と前走はこれで数える


# ---------- 共変量 ----------

def _runs(races, entries):
    """1 行 1 出走（取消・除外を除く全馬場）。相対タイム rel は完走馬だけ（fit.past_form と同じ定義）。"""
    import polars as pl

    r = races.select("race_key", "date", "venue_code", "surface", "distance", "turf_going_code", "dirt_going_code",
                     "weather_code", "n_starters")
    e = entries.filter(pl.col("abnormal_code").is_in(STARTED)).join(r, on="race_key")
    fin = (pl.col("abnormal_code") == 0) & (pl.col("time_sec") > 0)
    med = pl.col("time_sec").filter(fin).median().over("race_key")
    going = pl.when(pl.col("surface") == "turf").then(pl.col("turf_going_code")).otherwise(pl.col("dirt_going_code"))
    return e.with_columns(
        rel=pl.when(fin).then((pl.col("time_sec") - med) / med),
        going=going.cast(pl.Int32, strict=False).fill_null(1).clip(1, 4),
    )


def _training(slope, wood, targets, cc: CovConfig):
    """各出走の、レースの日より前 cc.train_window_days 日以内の追い切り。

    坂路は 4F、ウッドは 3F の、その日・そのトレセン（ウッドはコースも）の速い方 10% 点との差（秒、負 = 速い）。
    いちばん速かった 1 本の値と、その 1F（最後の 200 m）、本数を返す。
    """
    import polars as pl

    tg = targets.select("race_key", "umaban", "horse_id", "date").unique(["race_key", "umaban"])
    out = tg.select("race_key", "umaban")
    for name, df, tcol, keys in (("slope", slope, "total_4f", ("center",)), ("wood", wood, "total_3f", ("center", "course"))):
        w = (df.filter(pl.col(tcol) > 0)
             .with_columns(ref=pl.col(tcol).quantile(cc.train_ref_q).over("train_date", *keys))
             .with_columns(rel=(pl.col(tcol) - pl.col("ref")).clip(*cc.train_clip),
                           l1=pl.col("lap_200_0").replace(0, None).clip(*cc.l1_clip))
             .select("horse_id", "train_date", "rel", "l1"))
        j = (tg.join(w, on="horse_id")
             .filter((pl.col("train_date") < pl.col("date"))
                     & (pl.col("train_date") >= pl.col("date") - pl.duration(days=cc.train_window_days))))
        agg = (j.sort("rel").group_by("race_key", "umaban")
               .agg(pl.col("rel").first().alias(f"{name}_best{'4f' if name == 'slope' else '3f'}"),
                    pl.col("l1").first().alias(f"{name}_best1f"), pl.len().alias(f"{name}_n"),
                    (pl.col("date").first() - pl.col("train_date").first()).dt.total_days().alias(f"{name}_days")))
        out = out.join(agg, on=["race_key", "umaban"], how="left")
    days = pl.min_horizontal("slope_days", "wood_days")
    return out.with_columns(
        pl.col("slope_n").fill_null(0), pl.col("wood_n").fill_null(0),
        train_none=(pl.col("slope_n").fill_null(0) + pl.col("wood_n").fill_null(0) == 0).cast(pl.Int8),
        train_days=days.cast(pl.Float64)).drop("slope_days", "wood_days")


def build_covariates(races, entries, slope, wood, target_keys: list[str], resid=None, cc: CovConfig = CovConfig()):
    """共変量の表（1 行 1 出走、target_keys のレースの完走馬・非完走馬すべて）。

    races / entries / slope / wood は parquet と同じ列の polars.DataFrame。resid は sim_v1 の当てはめの
    当日の出来（race_key, umaban, horse_id, date, y）。使うのは、そのレースの日より前の行だけ。
    """
    import polars as pl

    runs = _runs(races, entries)
    tgt = runs.filter(pl.col("race_key").is_in(target_keys))
    hist = runs.select("horse_id", pl.col("date").alias("h_date"), pl.col("distance").alias("h_dist"),
                       pl.col("surface").alias("h_surf"), pl.col("venue_code").alias("h_venue"),
                       pl.col("going").alias("h_going"), pl.col("rel").alias("h_rel"),
                       pl.col("jockey_code").alias("h_jockey"), pl.col("blinker").alias("h_blinker"),
                       pl.col("weight_carried").alias("h_wc"), pl.col("horse_weight").alias("h_hw"))
    key = ["race_key", "umaban"]
    j = tgt.select(*key, "horse_id", "date", "distance", "venue_code", "going").join(hist, on="horse_id") \
        .filter(pl.col("h_date") < pl.col("date"))
    j = j.with_columns(h_good=(pl.col("h_going") >= 2) == (pl.col("going") >= 2))
    turf = (pl.col("h_surf") == "turf") & pl.col("h_rel").is_not_null()

    def shrunk(mask):
        return ((pl.col("h_rel").filter(turf & mask).sum() - pl.col("h_rel").filter(turf & mask).len()
                 * pl.col("h_rel").filter(turf).mean())
                / (pl.col("h_rel").filter(turf & mask).len() + cc.apt_shrink_n))

    js = j.sort("h_date")
    agg = js.group_by(key).agg(
        n_runs=pl.len(),
        last_date=pl.col("h_date").last(), prev_dist=pl.col("h_dist").last(), prev_surf=pl.col("h_surf").last(),
        prev_jockey=pl.col("h_jockey").last(), prev_blinker=pl.col("h_blinker").last(), prev_wc=pl.col("h_wc").last(),
        hw_mean=pl.col("h_hw").filter(pl.col("h_hw") > 0).tail(cc.hw_window).mean(),
        runs_90d=(pl.col("h_date") >= pl.col("date").first() - pl.duration(days=cc.recent_days)).sum(),
        apt_going=shrunk(pl.col("h_good")), apt_going_n=(turf & pl.col("h_good")).sum(),
        apt_dist=shrunk((pl.col("h_dist") - pl.col("distance")).abs() <= cc.apt_dist_m),
        apt_dist_n=(turf & ((pl.col("h_dist") - pl.col("distance")).abs() <= cc.apt_dist_m)).sum(),
        apt_venue=shrunk(pl.col("h_venue") == pl.col("venue_code")),
        trend=pl.col("h_rel").filter(turf).last() - pl.col("h_rel").filter(turf).mean(),
    )
    sex = pl.col("sex_code").cast(pl.Utf8)
    out = (tgt.join(agg, on=key, how="left")
           .with_columns(
               wdiff_na=pl.col("weight_diff").is_null() | pl.col("prev_dist").is_null(),
               first_run=pl.col("n_runs").is_null().cast(pl.Int8))
           .select(
               *key, "horse_id", "date",
               wdiff=pl.when(pl.col("wdiff_na")).then(0).otherwise(pl.col("weight_diff")).cast(pl.Float64),
               wdiff_abs=pl.when(pl.col("wdiff_na")).then(0).otherwise(pl.col("weight_diff").abs()).cast(pl.Float64),
               wdiff_na=pl.col("wdiff_na").cast(pl.Int8),
               hw_vs_mean=(pl.col("horse_weight").replace(0, None) - pl.col("hw_mean")).cast(pl.Float64),
               horse_weight=pl.col("horse_weight").replace(0, None).cast(pl.Float64),
               layoff_log=((pl.col("date") - pl.col("last_date")).dt.total_days() + 1).cast(pl.Float64).log(),
               first_run=pl.col("first_run"),
               n_runs_log=(pl.col("n_runs").fill_null(0) + 1).cast(pl.Float64).log(),
               runs_90d=pl.col("runs_90d").fill_null(0).cast(pl.Float64),
               apt_going="apt_going", apt_dist="apt_dist", apt_venue="apt_venue",
               apt_going_n=pl.col("apt_going_n").fill_null(0).cast(pl.Float64),
               apt_dist_n=pl.col("apt_dist_n").fill_null(0).cast(pl.Float64),
               dist_change=((pl.col("distance") - pl.col("prev_dist")) / 1000.0).cast(pl.Float64),
               prev_dirt=(pl.col("prev_surf") == "dirt").cast(pl.Int8),
               jockey_change=(pl.col("jockey_code") != pl.col("prev_jockey")).cast(pl.Int8),
               apprentice=(pl.col("apprentice_code").cast(pl.Utf8).fill_null("0") != "0").cast(pl.Int8),
               blinker=pl.col("blinker").cast(pl.Int8),
               blinker_change=(pl.col("blinker").cast(pl.Int8) - pl.col("prev_blinker").cast(pl.Int8)),
               wc_change=(pl.col("weight_carried") - pl.col("prev_wc")).cast(pl.Float64),
               trend="trend",
               age=pl.col("age").cast(pl.Float64), female=(sex == "2").cast(pl.Int8), gelding=(sex == "3").cast(pl.Int8),
               going=pl.col("going").cast(pl.Float64),
               rain=pl.col("weather_code").cast(pl.Utf8).is_in(["3", "4", "5", "6"]).cast(pl.Int8),
               distance_km=(pl.col("distance") / 1000.0).cast(pl.Float64),
               n_starters=pl.col("n_starters").cast(pl.Float64)))
    out = out.join(_training(slope, wood, tgt, cc), on=key, how="left")
    if resid is not None and resid.height:
        rr = resid.select("horse_id", pl.col("date").alias("r_date"), pl.col("y").alias("r_y"))
        pj = (tgt.select(*key, "horse_id", "date").join(rr, on="horse_id").filter(pl.col("r_date") < pl.col("date"))
              .sort("r_date").group_by(key)
              .agg(past_resid_mean=pl.col("r_y").mean(), past_resid_last=pl.col("r_y").last(),
                   past_resid_n=pl.len().cast(pl.Float64)))
        out = out.join(pj, on=key, how="left").with_columns(pl.col("past_resid_n").fill_null(0.0))
    else:
        out = out.with_columns(past_resid_mean=pl.lit(None, pl.Float64), past_resid_last=pl.lit(None, pl.Float64),
                               past_resid_n=pl.lit(0.0))
    return out.select(*key, "horse_id", "date", *[pl.col(c).cast(pl.Float64) for c in FEATURES]).sort(key)


def load_sources(data_dir: Path, start: dt.date | None = None):
    """parquet を読む。調教は start − 30 日以降だけ（共変量に使うのはレースの前 14 日だけなので）。"""
    import polars as pl

    races = pl.read_parquet(data_dir / "races.parquet").filter(~pl.col("is_cancelled") & pl.col("surface").is_in(["turf", "dirt"]))
    entries = pl.read_parquet(data_dir / "entries.parquet", columns=[
        "race_key", "umaban", "horse_id", "sex_code", "age", "weight_carried", "blinker", "jockey_code", "apprentice_code",
        "horse_weight", "weight_diff", "abnormal_code", "time_sec"])
    lo = (start or dt.date(1900, 1, 1)) - dt.timedelta(days=30)
    slope = pl.scan_parquet(data_dir / "training_slope.parquet").filter(pl.col("train_date") >= lo).select(
        "center", "train_date", "horse_id", "total_4f", "lap_200_0").collect()
    wood = pl.scan_parquet(data_dir / "training_wood.parquet").filter(pl.col("train_date") >= lo).select(
        "center", "course", "train_date", "horse_id", "total_3f", "lap_200_0").collect()
    return races, entries, slope, wood
