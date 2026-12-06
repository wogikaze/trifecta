"""生データから単勝本命モデルの学習用の表を作る（<PROCESSED>/derived/honmei/）。

    races.pkl・race_info.pkl・blinker.pkl  成績と出走表（source.build_races）
    training.pkl                            調教
    odds_win.pkl・odds_quinella.pkl         時系列オッズの N 分前の値（odds.build）
    surprise.pkl                            負けて強し（surprise.compute）
    features.pkl                            特徴量（features.build_base → build_rest）

学習（model.py）とバックテストはこれを読み、当日（live.py）は出走表の分を足して同じ関数で作り直す。
"""
from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path

import pandas as pd

from .. import paths
from . import features as F
from . import odds, source, surprise

log = logging.getLogger(__name__)
FEATURES = Path(__file__).resolve().parent / "feature_list.txt"


def out_dir() -> Path:
    d = paths.PROCESSED / "derived" / "honmei"
    d.mkdir(parents=True, exist_ok=True)
    return d


def feature_list() -> list[str]:
    """このモデルの入力 231 列（前日までの 222 列 + 6 分前までのオッズ 9 列）。"""
    base = [x.strip() for x in FEATURES.read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]
    return base + odds.ODDS_COLS + odds.QN_COLS


def load_track(cfg: dict) -> pd.DataFrame | None:
    p = cfg.get("track_csv")
    if not p:
        return None
    t = pd.read_csv(p, dtype={"race_id": str})
    return t[["race_id", "umaban", "cushion", "moisture"]]


def build_features(cfg: dict, raw: Path, races: pd.DataFrame, info: pd.DataFrame, blinker: pd.DataFrame,
                   training: pd.DataFrame, fus: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """特徴量。fus を渡さなければ作る（全期間の学習があるので数十分）。戻り値は (特徴量, 負けて強し)。"""
    t0 = time.time()
    base = F.build_base(races, info, training, blinker, load_track(cfg))
    log.info("特徴量（前半）: %s 行、%.0f 秒", f"{len(base):,}", time.time() - t0)
    if fus is None:
        fus = surprise.compute(base, cfg["surprise"])
        log.info("負けて強し: %s 頭、%.0f 秒", f"{len(fus):,}", time.time() - t0)
    pp = {**cfg["position_pred"], "cache_dir": str(out_dir() / "position_models")}  # 当日の作り直しで使い回す
    df = F.build_rest(base, fus, pp)
    log.info("特徴量: %s 行 × %d 列、%.0f 秒", f"{len(df):,}", df.shape[1], time.time() - t0)
    return df, fus


def build(cfg: dict, raw: Path | None = None, end: str | None = None, only_features: bool = False,
          keep_odds: bool = False) -> None:
    """only_features = True なら、前に書いた成績・調教・時系列オッズの表を読んで特徴量と負けて強しだけを作り直す。
    keep_odds = True なら、時系列オッズの表がもうあれば作り直さない（0B41・0B42 は過去の分が変わらないので）。"""
    raw = raw or paths.RAW
    d = out_dir()
    t0 = time.time()
    if only_features:
        races, info, blinker, training = (pd.read_pickle(d / f"{n}.pkl") for n in ("races", "race_info", "blinker", "training"))
        df, fus = build_features(cfg, raw, races, info, blinker, training)
        fus.to_pickle(d / "surprise.pkl")
        df.to_pickle(d / "features.pkl")
        return
    shutil.rmtree(d / "position_models", ignore_errors=True)  # 成績を作り直したら展開予想のモデルも作り直す
    races, info, blinker = source.build_races(raw, cfg["history_from"], end)
    log.info("成績: %s 頭・%s レース（%s〜%s）、%.0f 秒", f"{len(races):,}", f"{races['race_id'].nunique():,}",
             f"{races['date'].min():%Y-%m-%d}", f"{races['date'].max():%Y-%m-%d}", time.time() - t0)
    training = source.read_training(raw, pd.Timestamp(cfg["history_from"]).year - 1)
    log.info("調教: %s 本、%.0f 秒", f"{len(training):,}", time.time() - t0)
    for name, x in [("races", races), ("race_info", info), ("blinker", blinker), ("training", training)]:
        x.to_pickle(d / f"{name}.pkl")
    y0 = pd.Timestamp(cfg["history_from"]).year
    for kind in ("win", "quinella"):
        if keep_odds and (d / f"odds_{kind}.pkl").exists():
            continue
        o = odds.build(raw, kind, y0)
        o.to_pickle(d / f"odds_{kind}.pkl")
        log.info("時系列オッズ %s: %s 頭、%.0f 秒", kind, f"{len(o):,}", time.time() - t0)
    df, fus = build_features(cfg, raw, races, info, blinker, training)
    fus.to_pickle(d / "surprise.pkl")
    df.to_pickle(d / "features.pkl")


def with_odds(feat: pd.DataFrame, win: pd.DataFrame, quinella: pd.DataFrame) -> pd.DataFrame:
    """特徴量に 6 分前までのオッズの列を足す（学習とバックテスト用）。"""
    w = win[["race_id", "umaban", "odds_m60", "odds_m30", "odds_m10", "odds_m5"]]
    q = quinella.reindex(columns=["race_id", "umaban", "qn_top2_m5", "qn_top2_m60"])
    return odds.add_odds_cols(feat.merge(w, on=["race_id", "umaban"], how="left").merge(q, on=["race_id", "umaban"], how="left"))
