"""決定時刻（発走 N 分前）までに見えている市場の特徴量 market_v1。1 行 = 1 レースの 1 馬番。

すべて中間オッズ（データ区分 1）のうち ``announced_at <= post_at − 10 分`` の発表だけから作る。
確定オッズ・10 分前より後の発表・当日の結果は使わない。

    snapshots(data_dir) -> 10・15・20・30・60 分前と最初の中間オッズの単勝・複勝・票数（横持ち）
    quinella_marginal(data_dir) -> 10 分前の馬連オッズから作った各馬の周辺確率
    build(df_snap, df_q) -> 特徴量（列は FEATURES）
    load_market_features(data_dir) -> キャッシュつきで build まで

決定時刻は ``decision_minutes``（既定 10）で変えられる。10 のときの出力はこれまでと同じ。
N < 10 のとき:

- 「10 分前」と書いてある列はすべて「N 分前」（``announced_at <= post_at − N 分`` の最後の発表）の値になる。列名は変えない。
- さかのぼる時点は絶対の時刻のまま（15・20・30・60 分前）。馬連のスナップショットが 10・30・60 分前にしかなく、
  単勝と同じ時点で比べる特徴量（mk2_q_vs_win_30 など）があるため。
- N より前で 15 分前より後の時点（10 分前、N < 5 なら 5 分前も）との差を、列を足して持つ（FEATURES_LATE・FEATURES2_LATE）。
- 馬連は、スナップショットの名前に頼らず ``announced_at <= post_at − N 分`` を満たす最後のスナップショットを使う。
- キャッシュは ``market_v1_n<N>.parquet`` のように別の名前に書く。
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import polars as pl

from trifecta.features.market_odds import DATA_DIR, INTERMEDIATE

VERSION = "market_v1"
DECISION_MIN = 10
SNAPS = (10, 15, 20, 30, 60)
LOOKBACKS = (5, 10, 15, 20, 30, 60)  # さかのぼる時点（分、絶対の時刻）。決定時刻より前のものだけ使う
MIN_DECISION, MAX_DECISION = 1, DECISION_MIN
COLS = ("win_odds", "place_odds_min", "place_odds_max", "win_vote_total", "place_vote_total")

FEATURES: dict[str, str] = {
    "mk_logodds": "10 分前の単勝オッズの対数",
    "mk_rank": "10 分前の単勝オッズのレース内順位（1 が最低オッズ）",
    "mk_rank_frac": "順位 / 頭数",
    "mk_d15": "log(15 分前のオッズ / 10 分前のオッズ)",
    "mk_d20": "log(20 分前 / 10 分前)",
    "mk_d30": "log(30 分前 / 10 分前)",
    "mk_d60": "log(60 分前 / 10 分前)",
    "mk_dfirst": "log(その馬の最初の中間オッズ / 10 分前)",
    "mk_dprob30": "log(30 分前の比例正規化確率 / 10 分前の比例正規化確率)（全体の動きを除いた相対的な動き）",
    "mk_dprob_first": "log(最初の比例正規化確率 / 10 分前)",
    "mk_logpool": "10 分前の単勝票数合計の対数（レース単位）",
    "mk_pool_growth": "log(10 分前の単勝票数 / 30 分前)（レース単位）",
    "mk_place_win_pool": "log(複勝票数 / 単勝票数)（10 分前、レース単位）",
    "mk_mins": "10 分前のスナップショットの、発走までの分（情報の新しさ）",
    "mk_pl_min_rel": "log(複勝下限オッズ) − log(単勝オッズ)（10 分前）",
    "mk_pl_max_rel": "log(複勝上限オッズ) − log(単勝オッズ)",
    "mk_pl_vs_win": "log(複勝から作った確率 / 単勝の比例正規化確率)",
    "mk_q_vs_win": "log(馬連から作った周辺確率 / 単勝の比例正規化確率)（10 分前）",
    "mk_overround": "10 分前の単勝の Σ1/odds（レース単位）",
}


# 決定時刻が 10 分前より後のときだけある列（N 分前と、10・5 分前の差）
FEATURES_LATE: dict[str, str] = {
    "mk_d10": "log(10 分前のオッズ / N 分前のオッズ)（N < 10 のとき）",
    "mk_dprob10": "log(10 分前の比例正規化確率 / N 分前)（N < 10 のとき）",
    "mk_pool_growth10": "log(N 分前の単勝票数 / 10 分前)（N < 10 のとき、レース単位）",
    "mk_d5": "log(5 分前のオッズ / N 分前のオッズ)（N < 5 のとき）",
}


def snap_minutes(decision_minutes: int = DECISION_MIN) -> tuple[int, ...]:
    """スナップショットをとる時点（分）。先頭が決定時刻。10 のときは SNAPS と同じ。"""
    n = int(decision_minutes)
    if not MIN_DECISION <= n <= MAX_DECISION:
        raise ValueError(f"decision_minutes は {MIN_DECISION}〜{MAX_DECISION}: {decision_minutes!r}")
    return (n, *[m for m in LOOKBACKS if m > n])


def late_features(decision_minutes: int, table: dict[str, str] | None = None) -> list[str]:
    """FEATURES_LATE などのうち、その決定時刻で作る列（名前の末尾の分が N より大きいもの）。"""
    table = FEATURES_LATE if table is None else table
    n = snap_minutes(decision_minutes)[0]
    return [c for c in table if int(re.search(r"(\d+)$", c).group(1)) > n]


def cache_name(version: str, decision_minutes: int = DECISION_MIN) -> str:
    n = snap_minutes(decision_minutes)[0]
    return f"{version}.parquet" if n == DECISION_MIN else f"{version}_n{n}.parquet"


def _derived(data_dir: Path) -> Path:
    d = data_dir / "derived"
    d.mkdir(parents=True, exist_ok=True)
    return d


def snapshots(data_dir: Path = DATA_DIR, decision_minutes: int = DECISION_MIN) -> pl.DataFrame:
    """列: race_key, umaban, <col>_<tag>（tag は 10・15・20・30・60・first）, mins_10。

    decision_minutes = N < 10 のときは tag が N と、N より前の LOOKBACKS、first。mins_<N>。
    """
    snaps = snap_minutes(decision_minutes)
    now = str(snaps[0])
    post = pl.scan_parquet(data_dir / "races.parquet").select("race_key", "post_at")
    parts = []
    for ydir in sorted((data_dir / "odds_ts_win").glob("year=*")):
        lf = (pl.scan_parquet(ydir / "*.parquet")
              .filter(pl.col("data_kubun") == INTERMEDIATE)
              .select("race_key", "umaban", "announced_at", "win_status", *COLS)
              .join(post, on="race_key", how="inner")
              # 決定時刻より後の発表はここで捨てる（以後はこれより前だけを見る）
              .filter(pl.col("announced_at") <= pl.col("post_at") - pl.duration(minutes=snaps[0])))
        x = lf.collect()
        times = x.group_by("race_key").agg(
            pl.col("post_at").first(),
            **{f"t_{n}": pl.col("announced_at").filter(
                pl.col("announced_at") <= pl.col("post_at") - pl.duration(minutes=n)).max() for n in snaps})
        base = None
        for tag in map(str, snaps):
            s = (x.join(times.select("race_key", t=pl.col(f"t_{tag}")), on="race_key")
                 .filter(pl.col("announced_at") == pl.col("t"))
                 .select("race_key", "umaban",
                         *[pl.when(pl.col("win_status") == "ok").then(pl.col(c)).otherwise(None).alias(f"{c}_{tag}")
                           if c == "win_odds" else pl.col(c).alias(f"{c}_{tag}") for c in COLS],
                         *([((pl.col("post_at") - pl.col("announced_at")).dt.total_seconds() / 60).alias(f"mins_{now}")]
                           if tag == now else [])))
            base = s if base is None else base.join(s, on=["race_key", "umaban"], how="left")
        # 最初のオッズは馬ごと（発売直後は無投票の馬が多いので、その馬に初めてオッズが付いた発表）
        first = (x.filter(pl.col("win_status") == "ok").sort("announced_at")
                 .group_by("race_key", "umaban").agg(win_odds_first=pl.col("win_odds").first()))
        parts.append(base.join(first, on=["race_key", "umaban"], how="left"))
    df = pl.concat(parts, how="diagonal_relaxed")
    # 年をまたぐ前日発売で同じレースが 2 年に出ることがある: 10 分前の時刻が後のものを残す
    return df.unique(subset=["race_key", "umaban"], keep="last").sort("race_key", "umaban")


def quinella_rows(data_dir: Path, decision_minutes: int, lookbacks: tuple[int, ...] = ()) -> pl.DataFrame:
    """決定時刻 N 分前の馬連と、さかのぼる時点の馬連の行。列: race_key, snap（分）, a, b, odds, vote_total。

    決定時刻の分（snap = N）は、名前に関係なく ``announced_at <= post_at − N 分`` を満たすスナップショットのうち
    発表が最も遅いもの（同じ時刻なら名前の小さい方）。過去分では 5・2 分前のスナップショットの発表が
    発走 5〜6 分前で同じことが多い。さかのぼる時点（snap = 10・30・60）は、その名前のスナップショットで、
    発表が発走 snap 分前より後のものは捨てる。
    """
    n = snap_minutes(decision_minutes)[0]
    post = pl.scan_parquet(data_dir / "races.parquet").select("race_key", "post_at")
    q = (pl.scan_parquet(data_dir / "odds_ts_quinella_snap" / "**" / "*.parquet", hive_partitioning=True)
         .select("race_key", "snap", "announced_at", "a", "b", "odds", "status", "vote_total")
         .with_columns(pl.col("snap").cast(pl.String))
         .join(post, on="race_key", how="inner")
         # 決定時刻より後の発表はここで捨てる
         .filter(pl.col("announced_at") <= pl.col("post_at") - pl.duration(minutes=n)))
    pick = (q.select("race_key", "snap", "announced_at").unique().collect()
            .sort(["race_key", "announced_at", "snap"], descending=[False, True, False])
            .unique(subset="race_key", keep="first", maintain_order=True))
    ok = (pl.col("status") == "ok") & (pl.col("odds") > 0)
    cols = ("race_key", "snap", "a", "b", "odds", "vote_total")
    parts = [q.join(pick.lazy(), on=["race_key", "snap", "announced_at"], how="semi").filter(ok)
             .with_columns(snap=pl.lit(n, pl.Int32)).select(cols).collect()]
    for m in lookbacks:
        if m <= n:
            continue
        parts.append(q.filter((pl.col("snap") == str(m)) & ok
                              & (pl.col("announced_at") <= pl.col("post_at") - pl.duration(minutes=m)))
                     .with_columns(snap=pl.lit(m, pl.Int32)).select(cols).collect())
    return pl.concat(parts)


def quinella_marginal(data_dir: Path = DATA_DIR, decision_minutes: int = DECISION_MIN) -> pl.DataFrame:
    """10 分前の馬連オッズ: q_ij ∝ 1/o_ij をレースで正規化し、各馬の周辺 Σ_j q_ij / 2（合計 1）。"""
    if snap_minutes(decision_minutes)[0] == DECISION_MIN:
        q = (pl.scan_parquet(data_dir / "odds_ts_quinella_snap" / "**" / "*.parquet", hive_partitioning=True)
             .filter((pl.col("snap") == str(DECISION_MIN)) & (pl.col("status") == "ok") & (pl.col("odds") > 0))
             .select("race_key", "a", "b", w=1.0 / pl.col("odds")).collect())
    else:
        q = quinella_rows(data_dir, decision_minutes).select("race_key", "a", "b", w=1.0 / pl.col("odds"))
    long = pl.concat([q.select("race_key", umaban=pl.col("a").cast(pl.Int16), w="w"),
                      q.select("race_key", umaban=pl.col("b").cast(pl.Int16), w="w")])
    m = long.group_by("race_key", "umaban").agg(pl.col("w").sum())
    return m.with_columns(p_q=pl.col("w") / pl.col("w").sum().over("race_key")).select("race_key", "umaban", "p_q")


def build(snap: pl.DataFrame, qm: pl.DataFrame, decision_minutes: int = DECISION_MIN) -> pl.DataFrame:
    now = str(snap_minutes(decision_minutes)[0])  # 決定時刻の tag（既定は "10"）
    late = late_features(decision_minutes)
    lo = lambda c: pl.col(c).log()  # noqa: E731
    d = snap.join(qm, on=["race_key", "umaban"], how="left")
    inv = lambda tag: 1.0 / pl.col(f"win_odds_{tag}")  # noqa: E731
    d = d.with_columns(
        **{f"_pp_{t}": inv(t) / inv(t).sum().over("race_key") for t in dict.fromkeys((now, "30", "first", *(["10"] if late else [])))},
        _pl_mid=1.0 / ((pl.col(f"place_odds_min_{now}") + pl.col(f"place_odds_max_{now}")) / 2),
    )
    d = d.with_columns(_pl_p=pl.col("_pl_mid") / pl.col("_pl_mid").sum().over("race_key"))
    n = pl.len().over("race_key")
    out = d.select(
        "race_key", "umaban",
        mk_logodds=lo(f"win_odds_{now}"),
        mk_rank=pl.col(f"win_odds_{now}").rank("min").over("race_key").cast(pl.Float64),
        mk_rank_frac=pl.col(f"win_odds_{now}").rank("min").over("race_key").cast(pl.Float64) / n,
        **{f"mk_d{t}": lo(f"win_odds_{t}") - lo(f"win_odds_{now}") for t in ("15", "20", "30", "60")},
        mk_dfirst=lo("win_odds_first") - lo(f"win_odds_{now}"),
        mk_dprob30=lo("_pp_30") - lo(f"_pp_{now}"),
        mk_dprob_first=lo("_pp_first") - lo(f"_pp_{now}"),
        mk_logpool=lo(f"win_vote_total_{now}"),
        mk_pool_growth=lo(f"win_vote_total_{now}") - lo("win_vote_total_30"),
        mk_place_win_pool=lo(f"place_vote_total_{now}") - lo(f"win_vote_total_{now}"),
        mk_mins=pl.col(f"mins_{now}"),
        mk_pl_min_rel=lo(f"place_odds_min_{now}") - lo(f"win_odds_{now}"),
        mk_pl_max_rel=lo(f"place_odds_max_{now}") - lo(f"win_odds_{now}"),
        mk_pl_vs_win=lo("_pl_p") - lo(f"_pp_{now}"),
        mk_q_vs_win=lo("p_q") - lo(f"_pp_{now}"),
        mk_overround=inv(now).sum().over("race_key"),
        **{c: e for c, e in {
            "mk_d10": lo("win_odds_10") - lo(f"win_odds_{now}"),
            "mk_dprob10": lo("_pp_10") - lo(f"_pp_{now}"),
            "mk_pool_growth10": lo(f"win_vote_total_{now}") - lo("win_vote_total_10"),
            "mk_d5": lo("win_odds_5") - lo(f"win_odds_{now}"),
        }.items() if c in late},
    )
    return out.with_columns([pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).alias(c)
                             for c in [*FEATURES, *late]])


def load_market_features(data_dir: Path = DATA_DIR, refresh: bool = False,
                         decision_minutes: int = DECISION_MIN) -> pl.DataFrame:
    data_dir = Path(data_dir)
    out = _derived(data_dir) / cache_name(VERSION, decision_minutes)
    srcs = [data_dir / "races.parquet", *(data_dir / "odds_ts_win").glob("year=*/*.parquet"),
            *(data_dir / "odds_ts_quinella_snap").glob("year=*/*.parquet")]
    if not refresh and out.exists() and out.stat().st_mtime >= max(p.stat().st_mtime for p in srcs):
        return pl.read_parquet(out)
    df = build(snapshots(data_dir, decision_minutes), quinella_marginal(data_dir, decision_minutes), decision_minutes)
    df.write_parquet(out)
    return df


def _check_finite(df: pl.DataFrame) -> dict:
    return {c: float(np.mean(df[c].is_null().to_numpy())) for c in FEATURES}


# --- market_v2（探索 09）: 券種間の食い違いの時間変化、馬連の票数、オッズの揺れ ------------------------

VERSION2 = "market_v2"
FEATURES2: dict[str, str] = {
    "mk2_q_vs_win_30": "30 分前の log(馬連の周辺確率 / 単勝の比例正規化確率)",
    "mk2_q_vs_win_60": "60 分前の同じ値",
    "mk2_dq30": "log(10 分前の馬連の周辺確率 / 30 分前)",
    "mk2_dq_vs_win30": "10 分前と 30 分前の q_vs_win の差（食い違いが広がったか）",
    "mk2_q_pool_ratio": "log(10 分前の馬連票数 / 単勝票数)（レース単位）",
    "mk2_pl_vs_win_30": "30 分前の log(複勝から作った確率 / 単勝の確率)",
    "mk2_dpl30": "log(10 分前の複勝から作った確率 / 30 分前)",
    "mk2_vol60": "発走 60〜10 分前の発表での log 単勝オッズの標準偏差",
    "mk2_trend60": "同じ区間の log 単勝オッズの、時間（分）に対する傾き",
    "mk2_n_ann": "発走 10 分前までの中間オッズの発表数（レース単位）",
}


FEATURES2_LATE: dict[str, str] = {
    "mk2_dq10": "log(N 分前の馬連の周辺確率 / 10 分前)（N < 10 のとき）",
    "mk2_dq_vs_win10": "N 分前と 10 分前の q_vs_win の差（N < 10 のとき）",
    "mk2_dpl10": "log(N 分前の複勝から作った確率 / 10 分前)（N < 10 のとき）",
}


def _quinella_marginals(data_dir: Path, snaps=("10", "30", "60"), decision_minutes: int = DECISION_MIN) -> pl.DataFrame:
    """列: race_key, umaban, p_q_<snap>, q_pool（決定時刻の馬連票数）。N < 10 のときは snaps に N が加わる。"""
    now = str(snap_minutes(decision_minutes)[0])
    if now == str(DECISION_MIN):
        q = (pl.scan_parquet(data_dir / "odds_ts_quinella_snap" / "**" / "*.parquet", hive_partitioning=True)
             .filter(pl.col("snap").is_in(list(snaps)) & (pl.col("status") == "ok") & (pl.col("odds") > 0))
             .select("race_key", "snap", "a", "b", "vote_total", w=1.0 / pl.col("odds")).collect())
    else:
        q = (quinella_rows(data_dir, decision_minutes, tuple(int(x) for x in snaps))
             .select("race_key", pl.col("snap").cast(pl.String), "a", "b", "vote_total", w=1.0 / pl.col("odds")))
        snaps = tuple(dict.fromkeys((now, *snaps)))
    long = pl.concat([q.select("race_key", "snap", umaban=pl.col("a").cast(pl.Int16), w="w"),
                      q.select("race_key", "snap", umaban=pl.col("b").cast(pl.Int16), w="w")])
    m = (long.group_by("race_key", "snap", "umaban").agg(pl.col("w").sum())
         .with_columns(p=pl.col("w") / pl.col("w").sum().over("race_key", "snap"))
         .pivot(on="snap", index=["race_key", "umaban"], values="p"))
    m = m.rename({s: f"p_q_{s}" for s in snaps if s in m.columns})
    pool = q.filter(pl.col("snap") == now).group_by("race_key").agg(q_pool=pl.col("vote_total").max())
    return m.join(pool, on="race_key", how="left")


def _volatility(data_dir: Path, decision_minutes: int = DECISION_MIN) -> pl.DataFrame:
    n_min = snap_minutes(decision_minutes)[0]
    post = pl.scan_parquet(data_dir / "races.parquet").select("race_key", "post_at")
    parts = []
    for ydir in sorted((data_dir / "odds_ts_win").glob("year=*")):
        lf = (pl.scan_parquet(ydir / "*.parquet")
              .filter((pl.col("data_kubun") == INTERMEDIATE))
              .select("race_key", "umaban", "announced_at", "win_odds", "win_status")
              .join(post, on="race_key", how="inner")
              .filter(pl.col("announced_at") <= pl.col("post_at") - pl.duration(minutes=n_min))
              .with_columns(mins=(pl.col("post_at") - pl.col("announced_at")).dt.total_seconds() / 60))
        n_ann = lf.group_by("race_key").agg(mk2_n_ann=pl.col("announced_at").n_unique().cast(pl.Float64))
        w = (lf.filter((pl.col("mins") <= 60) & (pl.col("win_status") == "ok") & (pl.col("win_odds") > 0))
             .with_columns(lo=pl.col("win_odds").log())
             .group_by("race_key", "umaban")
             .agg(mk2_vol60=pl.col("lo").std(),
                  # 傾き: cov(lo, −mins) / var(mins)（発走に近づく向きを正）
                  mk2_trend60=pl.cov(pl.col("lo"), -pl.col("mins")) / pl.col("mins").var()))
        parts.append(w.join(n_ann, on="race_key", how="left").collect())
    df = pl.concat(parts)
    return df.unique(subset=["race_key", "umaban"], keep="last")


def build_v2(snap: pl.DataFrame, qm: pl.DataFrame, vol: pl.DataFrame,
             decision_minutes: int = DECISION_MIN) -> pl.DataFrame:
    now = str(snap_minutes(decision_minutes)[0])  # 決定時刻の tag（既定は "10"）
    late = late_features(decision_minutes, FEATURES2_LATE)
    pls = tuple(dict.fromkeys((now, "30", *(["10"] if late else []))))
    lo = lambda c: pl.col(c).log()  # noqa: E731
    inv = lambda tag: 1.0 / pl.col(f"win_odds_{tag}")  # noqa: E731
    d = snap.join(qm, on=["race_key", "umaban"], how="left").join(vol, on=["race_key", "umaban"], how="left")
    d = d.with_columns(
        **{f"_pp_{t}": inv(t) / inv(t).sum().over("race_key") for t in dict.fromkeys((now, "30", "60", *(["10"] if late else [])))},
        **{f"_plm_{t}": 1.0 / ((pl.col(f"place_odds_min_{t}") + pl.col(f"place_odds_max_{t}")) / 2) for t in pls},
    )
    d = d.with_columns(**{f"_pl_{t}": pl.col(f"_plm_{t}") / pl.col(f"_plm_{t}").sum().over("race_key") for t in pls})
    out = d.select(
        "race_key", "umaban",
        mk2_q_vs_win_30=lo("p_q_30") - lo("_pp_30"),
        mk2_q_vs_win_60=lo("p_q_60") - lo("_pp_60"),
        mk2_dq30=lo(f"p_q_{now}") - lo("p_q_30"),
        mk2_dq_vs_win30=(lo(f"p_q_{now}") - lo(f"_pp_{now}")) - (lo("p_q_30") - lo("_pp_30")),
        mk2_q_pool_ratio=lo("q_pool") - lo(f"win_vote_total_{now}"),
        mk2_pl_vs_win_30=lo("_pl_30") - lo("_pp_30"),
        mk2_dpl30=lo(f"_pl_{now}") - lo("_pl_30"),
        mk2_vol60="mk2_vol60", mk2_trend60="mk2_trend60", mk2_n_ann="mk2_n_ann",
        **{c: e for c, e in {
            "mk2_dq10": lo(f"p_q_{now}") - lo("p_q_10"),
            "mk2_dq_vs_win10": (lo(f"p_q_{now}") - lo(f"_pp_{now}")) - (lo("p_q_10") - lo("_pp_10")),
            "mk2_dpl10": lo(f"_pl_{now}") - lo("_pl_10"),
        }.items() if c in late},
    )
    return out.with_columns([pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).alias(c)
                             for c in [*FEATURES2, *late]])


def load_market_v2(data_dir: Path = DATA_DIR, refresh: bool = False,
                   decision_minutes: int = DECISION_MIN) -> pl.DataFrame:
    data_dir = Path(data_dir)
    out = _derived(data_dir) / cache_name(VERSION2, decision_minutes)
    srcs = [data_dir / "races.parquet", *(data_dir / "odds_ts_win").glob("year=*/*.parquet"),
            *(data_dir / "odds_ts_quinella_snap").glob("year=*/*.parquet")]
    if not refresh and out.exists() and out.stat().st_mtime >= max(p.stat().st_mtime for p in srcs):
        return pl.read_parquet(out)
    df = build_v2(snapshots(data_dir, decision_minutes),
                  _quinella_marginals(data_dir, decision_minutes=decision_minutes),
                  _volatility(data_dir, decision_minutes), decision_minutes)
    df.write_parquet(out)
    return df
