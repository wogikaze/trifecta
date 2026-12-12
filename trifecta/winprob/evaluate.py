"""オッズを見ない勝率モデルに列を足したときの効き目を、確定オッズの市場と同じレースで並べて測る（Issue #14）。

- 土台の列: 単勝本命モデルの前日までの 222 列（honmei/feature_list.txt。オッズは前走以前のものだけ）
- 足す版: + 補正の 37 列 / + 競馬の外の 27 列 / それぞれと同じ数の乱数の列（対照）
- モデル: レース内ソフトマックスの LightGBM（勝ち = 1）。configs/winprob.yaml の cuts の各区切りより前のデータだけで学び、
  次の区切りまでのレースを予想する（ウォークフォワード）
- 物差し（同じレースの集合で、1 レースあたりの対数尤度 = 勝ち馬に付けた確率の log の平均）:
    ll_market  確定オッズの市場（1 / オッズをレース内で合計 1）
    ll_model   モデル単体
    a          市場に足した版 p ∝ 市場^b × モデル^a の a（その期間の中で最尤）。市場が知らない情報をモデルがどれだけ持つか
    gain       市場に足した版の対数尤度 − ll_market
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .. import paths
from ..honmei import dataset as HD
from . import extra

log = logging.getLogger(__name__)


def out_dir() -> Path:
    d = paths.PROCESSED / "derived" / "winprob"
    d.mkdir(parents=True, exist_ok=True)
    return d


def base_cols() -> list[str]:
    return [x.strip() for x in HD.FEATURES.read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]


def build_extra() -> pd.DataFrame:
    """足す列（補正 37・競馬の外 27）を作って <PROCESSED>/derived/winprob/extra.parquet に書く。"""
    d = HD.out_dir()
    t0 = time.time()
    df = pd.read_pickle(d / "features.pkl")
    df = extra.add_corrections(df)
    log.info("補正の 37 列: %.0f 秒", time.time() - t0)
    df = extra.add_xdomain(df, pd.read_pickle(d / "training.pkl"))
    log.info("競馬の外の 27 列: %.0f 秒", time.time() - t0)
    x = df[["race_id", "umaban"] + extra.CORR_COLS + extra.XD_COLS]
    x.to_parquet(out_dir() / "extra.parquet", index=False)
    return x


def versions(cfg: dict) -> dict[str, list[str]]:
    b = base_cols()
    n_c, n_x = len(extra.CORR_COLS), len(extra.XD_COLS)
    return {"base": b, "corr": b + extra.CORR_COLS, "rand_corr": b + [f"noise_c{i}" for i in range(n_c)],
            "xd": b + extra.XD_COLS, "rand_xd": b + [f"noise_x{i}" for i in range(n_x)]}


def load_table(cfg: dict) -> pd.DataFrame:
    """1 行 = 1 頭。勝ち馬が 1 頭で、全頭の確定オッズがあるレースだけ。乱数の列（対照）もここで作る。"""
    feat = pd.read_pickle(HD.out_dir() / "features.pkl")
    feat = feat.merge(pd.read_parquet(out_dir() / "extra.parquet"), on=["race_id", "umaban"], how="left")
    feat = feat[feat["date"] >= cfg["train_start"]]
    ok = (feat["win_odds"] > 0).groupby(feat["race_id"]).transform("all") & (feat.groupby("race_id")["win"].transform("sum") == 1)
    feat = feat[ok].sort_values(["date", "race_id", "umaban"], kind="stable").reset_index(drop=True)
    rng = np.random.default_rng(int(cfg["noise_seed"]))
    noise = {f"noise_c{i}": rng.standard_normal(len(feat)).astype("float32") for i in range(len(extra.CORR_COLS))}
    noise |= {f"noise_x{i}": rng.standard_normal(len(feat)).astype("float32") for i in range(len(extra.XD_COLS))}
    feat = pd.concat([feat, pd.DataFrame(noise)], axis=1)
    inv = 1 / feat["win_odds"]
    feat["p_market"] = inv / inv.groupby(feat["race_id"]).transform("sum")
    return feat


def race_softmax(raw: np.ndarray, starts: np.ndarray) -> np.ndarray:
    mx = np.maximum.reduceat(raw, starts)
    sizes = np.diff(np.append(starts, len(raw)))
    e = np.exp(raw - np.repeat(mx, sizes))
    return e / np.repeat(np.add.reduceat(e, starts), sizes)


def starts_of(race_id: pd.Series) -> np.ndarray:
    return np.flatnonzero(race_id.ne(race_id.shift()).to_numpy())


def train_predict(feat: pd.DataFrame, cols: list[str], cut: str, until: str, cfg: dict) -> np.ndarray:
    m = cfg["model"]
    tr = feat[feat["date"] < cut]
    st = starts_of(tr["race_id"])

    def objective(preds: np.ndarray, data: lgb.Dataset):
        p = race_softmax(preds, st)
        return p - data.get_label(), np.maximum(p * (1 - p), 1e-6)

    b = lgb.train({**m["params"], "objective": objective}, lgb.Dataset(tr[cols], label=tr["win"].to_numpy(float)),
                  num_boost_round=int(m["num_boost_round"]))
    te = feat[(feat["date"] >= cut) & (feat["date"] < until)]
    return race_softmax(b.predict(te[cols], raw_score=True), starts_of(te["race_id"]))


def fit_ab(lm: np.ndarray, lq: np.ndarray, y: np.ndarray, starts: np.ndarray) -> tuple[float, float, float]:
    """p ∝ 市場^b × モデル^a の (a, b) を最尤で決め、(a, b, 1 レースあたりの対数尤度) を返す。"""
    def nll(w):
        s = w[0] * lq + w[1] * lm
        p = race_softmax(s, starts)
        return -np.log(np.clip(p[y == 1], 1e-300, None)).sum()
    r = minimize(nll, np.array([0.0, 1.0]), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-3})
    return float(r.x[0]), float(r.x[1]), float(-r.fun / len(starts))


def measure(x: pd.DataFrame, col: str) -> dict:
    x = x.sort_values(["race_id", "umaban"], kind="stable")
    st = starts_of(x["race_id"])
    y = x["win"].to_numpy()
    lm, lq = np.log(x["p_market"].to_numpy()), np.log(np.clip(x[col].to_numpy(), 1e-12, None))
    a, b, ll_mix = fit_ab(lm, lq, y, st)
    ll_m = float(lm[y == 1].sum() / len(st))
    return {"races": int(len(st)), "ll_market": ll_m, "ll_model": float(lq[y == 1].sum() / len(st)), "a": a, "b": b, "gain": ll_mix - ll_m}


def run(cfg: dict, only: list[str] | None = None, log_fn=print) -> dict:
    feat = load_table(cfg)
    vs = versions(cfg)
    cuts = cfg["cuts"]
    pdir = out_dir() / "preds"
    pdir.mkdir(exist_ok=True)
    keep = ["date", "race_id", "umaban", "win", "p_market"]
    for name, cols in vs.items():
        if only and name not in only:
            continue
        f = pdir / f"{name}.parquet"
        if f.exists():
            continue
        parts = []
        for cut, until in zip(cuts[:-1], cuts[1:]):
            t0 = time.time()
            p = train_predict(feat, cols, cut, until, cfg)
            te = feat[(feat["date"] >= cut) & (feat["date"] < until)][keep].copy()
            te["p"] = p
            parts.append(te)
            log_fn(f"{name} {cut}〜{until}: {len(te):,} 頭、{time.time() - t0:.0f} 秒")
        pd.concat(parts, ignore_index=True).to_parquet(f, index=False)
    return summarize(cfg)


def summarize(cfg: dict) -> dict:
    pdir = out_dir() / "preds"
    spans = cfg["periods"]
    res: dict = {"periods": spans, "versions": {}}
    for f in sorted(pdir.glob("*.parquet")):
        x = pd.read_parquet(f)
        r = {k: measure(x[(x["date"] >= a) & (x["date"] < b)], "p") for k, (a, b) in spans.items()}
        r["by_year"] = {str(y): measure(g, "p") for y, g in x.groupby(x["date"].dt.year)}
        res["versions"][f.stem] = r
    (out_dir() / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def report(s: dict) -> str:
    v = s["versions"]
    lines = ["| 版 | 期間 | レース | 市場 | モデル単体 | 土台との差 | a | 土台との差 | 市場に足した上積み |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in v.items():
        for p in s["periods"]:
            x, b = r[p], v.get("base", {}).get(p)
            d_ll = f"{x['ll_model'] - b['ll_model']:+.4f}" if b else "-"
            d_a = f"{x['a'] - b['a']:+.3f}" if b else "-"
            lines.append(f"| {name} | {p} | {x['races']:,} | {x['ll_market']:.4f} | {x['ll_model']:.4f} | {d_ll} | {x['a']:.3f} | {d_a} | {x['gain']:+.4f} |")
    if "base" in v:
        lines += ["", "年ごとの土台との差（モデル単体の対数尤度 / a）", "", "| 年 | " + " | ".join(k for k in v if k != "base") + " |",
                  "|---|" + "---:|" * (len(v) - 1)]
        for y, b in v["base"]["by_year"].items():
            cells = [f"{v[k]['by_year'][y]['ll_model'] - b['ll_model']:+.4f} / {v[k]['by_year'][y]['a'] - b['a']:+.3f}"
                     for k in v if k != "base" and y in v[k]["by_year"]]
            lines.append(f"| {y} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
