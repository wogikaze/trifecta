"""単勝基本モデルを構成する 3 種類のモデルを学習し、models/<name>/ へ保存する。

    frame     学習用テーブル（母集団 + 全特徴量 + pace_v1 + 確定単勝市場確率 p_fin）を derived/frame_<name>.parquet に出力
    residual  残差モデル（確定市場確率をオフセットにした LightGBM、seed 別）-> residual_seed<seed>.txt
    nomkt     オッズ未使用モデル（一様オフセット、seed 別）-> nomkt_seed<seed>.txt
    naive     単純なオッズ未使用モデル（8 特徴量の 2 値分類）-> naive.txt、naive_features.json
    meta      メタ情報ファイル meta.json（power_fit_k、特徴量一覧、学習条件）

学習済みの seed はスキップする（--force で再学習）。holdout 期間（holdout_from 以降）の行は学習にも early stopping にも使用しない。
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

from trifecta import config as C
from trifecta import frame as FR
from trifecta import paths
from trifecta import population as POP
from trifecta.features import pace as FPC
from trifecta.features import v1 as F

LEAK_COLS = ("o_fin", "fin_status", "s_fin", "p_fin")


def _log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def git_hash() -> str | None:
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=paths.ROOT, capture_output=True, text=True)
    return r.stdout.strip() or None


def frame_path(cfg: dict) -> Path:
    return paths.PROCESSED / "derived" / f"frame_{cfg['name']}.parquet"


def build_frame(cfg: dict) -> pd.DataFrame:
    """学習用テーブルを構築して保存する。確定単勝オッズ由来の p_fin は学習時オフセット専用であり、特徴量には含めない。"""
    pace = FPC.load_pace(FPC.PaceConfig.from_dict(cfg["pace"]))
    pdf = FR.load_frame(cfg["split"], cfg["holdout_from"], extra=[pace])
    o = (pl.read_parquet(paths.PROCESSED / "odds_final.parquet", columns=["race_key", "umaban", "win_odds", "win_status"])
         .rename({"win_odds": "o_fin", "win_status": "fin_status"}).to_pandas())
    o["umaban"] = o["umaban"].astype(pdf["umaban"].dtype)
    pdf = pdf.merge(o, on=["race_key", "umaban"], how="left", validate="1:1")
    assert (pdf["o_fin"] > 0).all() and (pdf["fin_status"] == "ok").all(), "確定オッズのない行がある"
    inv = 1.0 / pdf["o_fin"]
    pdf["s_fin"] = inv.groupby(pdf[FR.RACE]).transform("sum")
    pdf["p_fin"] = inv / pdf["s_fin"]
    pdf["p_unif"] = 1.0 / pdf.groupby(FR.RACE)["umaban"].transform("size")
    path = frame_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    pdf.to_parquet(tmp, engine="pyarrow", index=False, compression="zstd")
    tmp.replace(path)
    _log("frame", pdf.shape, pdf["split"].value_counts().to_dict())
    return pdf


def load_frame(cfg: dict) -> pd.DataFrame:
    path = frame_path(cfg)
    if not path.exists():
        return build_frame(cfg)
    return pd.read_parquet(path, engine="pyarrow")


def _with_es_years(pdf: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    """valid 期間のうち early stopping 対象外の年を別 split へ退避する（学習にも early stopping にも使用しない）。"""
    out = pdf.copy()
    out.loc[(out["split"] == "valid") & ~out["date"].dt.year.isin(set(years)), "split"] = "valid_unused"
    return out


def train_offset_model(cfg: dict, which: str, force: bool = False, pdf: pd.DataFrame | None = None) -> list[dict]:
    """residual または nomkt モデルを seed ごとに学習して保存する。"""
    mc = cfg["models"][which]
    out = C.model_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    todo = [s for s in mc["seeds"] if force or not (out / f"{which}_seed{s}.txt").exists()]
    infos = []
    if not todo:
        _log(which, "skip (all seeds exist)")
        return infos
    pdf = load_frame(cfg) if pdf is None else pdf
    feats = FR.feature_list(mc["features"], pdf)
    leak = [c for c in feats if c in LEAK_COLS or "final" in c]
    assert not leak, f"確定オッズが特徴量に入っている: {leak}"
    d = _with_es_years(pdf, mc["early_stopping_years"])
    _log(which, "features", len(feats), "train", int((d["split"] == "train").sum()), "valid", int((d["split"] == "valid").sum()))
    for s in todo:
        bs: list = []
        _, info = FR.train(d, mc, int(s), booster_out=bs)
        bs[0].save_model(str(out / f"{which}_seed{s}.txt"), num_iteration=bs[0].best_iteration)
        info = {**info, "features": feats, "git_hash": git_hash()}
        (out / f"{which}_seed{s}.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
        _log(which, "seed", s, "best_iteration", info["best_iteration"], "valid", round(info["valid_logloss_best"], 6),
             info["train_seconds"], "s")
        infos.append(info)
    return infos


def fit_naive(cfg: dict, pred_year: int) -> tuple[lgb.Booster, dict]:
    """features_v1 の 8 特徴量による勝敗 2 値分類モデルを学習する。対象は pred_year - train_window 〜 pred_year - 1 の全出走馬。"""
    mc = cfg["models"]["naive"]
    y1, w = int(pred_year), int(mc["train_window"])
    path = paths.PROCESSED / "derived" / f"{F.FEATURES_VERSION}.parquet"
    if not path.exists():
        F.load_features(F.FeatureConfig.from_dict(FR.FEATURE_CONFIG))
    f = (pl.scan_parquet(path).with_columns(year=pl.col("date").dt.year())
         .filter((pl.col("year") >= y1 - w) & (pl.col("year") <= y1 - 1))
         .select(*mc["features"], "y_win").collect())
    X = f.select(mc["features"]).to_numpy().astype(np.float32)
    y = f["y_win"].to_numpy().astype(np.float32)
    t0 = time.time()
    b = lgb.train(dict(mc["params"]), lgb.Dataset(X, y), num_boost_round=int(mc["rounds"]))
    return b, {"pred_year": y1, "train_years": [y1 - w, y1 - 1], "n_train": int(len(y)), "train_seconds": round(time.time() - t0, 1)}


def train_naive(cfg: dict, force: bool = False) -> dict | None:
    """naive モデルを学習して保存する（pred_year は設定ファイルの値を使用）。"""
    mc = cfg["models"]["naive"]
    out = C.model_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    if not force and (out / "naive.txt").exists():
        _log("naive", "skip (exists)")
        return None
    b, info = fit_naive(cfg, int(mc["pred_year"]))
    b.save_model(str(out / "naive.txt"))
    (out / "naive_features.json").write_text(json.dumps(mc["features"]), encoding="utf-8")
    info["git_hash"] = git_hash()
    (out / "naive.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    _log("naive", info)
    return info


def write_meta(cfg: dict) -> dict:
    """当日推論で参照する meta.json を出力する。power_fit_k は母集団の train 期間で推定した値（ctx および p_mkt 計算に使用）。"""
    _, pinfo = POP.load_population(cfg["split"], cfg["holdout_from"])
    out = C.model_dir(cfg)
    races = pl.read_parquet(paths.PROCESSED / "races.parquet", columns=["date"])
    meta = {"name": cfg["name"], "title": cfg["title"], "config": cfg["_path"], "power_fit_k": pinfo["power_fit_k"],
            "split": cfg["split"], "holdout_from": cfg["holdout_from"],
            "seeds": {k: cfg["models"][k]["seeds"] for k in ("residual", "nomkt")},
            "processed_last_date": str(races["date"].max()), "population": {k: v for k, v in pinfo.items() if k != "key"},
            "git_hash": git_hash()}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    _log("meta", out / "meta.json")
    return meta


def run(cfg: dict, steps: list[str], force: bool = False) -> None:
    pdf = None
    if "frame" in steps:
        pdf = build_frame(cfg)
    for which in ("residual", "nomkt"):
        if which in steps:
            train_offset_model(cfg, which, force, pdf)
    if "naive" in steps:
        train_naive(cfg, force)
    if "meta" in steps:
        write_meta(cfg)
