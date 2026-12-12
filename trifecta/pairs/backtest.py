"""組の確率（F）と 馬連P・枠連振替・枠連P の過去の検証（Issue #13）。

勝率は単勝本命モデルのウォークフォワードの予想（<PROCESSED>/derived/honmei/backtest/preds.parquet の p）、
2・3 着以内は topk.py の予想。どちらも、その期間より前のデータだけで学んだもの。

1. λ（2・3 着の式）と馬連P の混ぜる重みを「選ぶ期間」だけで最尤で決める
2. 全期間で買い目を選ぶ（policy.select。当日と同じ関数。しきい値は configs/pairs.yaml の移植元の値）
3. 期間ごと・年ごとの回収率（1 点 100 円、払い戻しは実際の払戻金）、当たりの上位 10% を除いた回収率、
   でたらめに同じ点数を選んだ対照（95% 点）、組の精度（勝った組に付けた確率の対数尤度）

出力: <PROCESSED>/derived/pairs/backtest/（tickets.parquet・summary.json）
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from .. import paths
from ..honmei import dataset as HD
from . import data, engine, policy

log = logging.getLogger(__name__)
STRATS = {"umaren_plain": "馬連P（枠連振替なし）", "umaren_switch": "馬連P（枠連振替つき、1 点ずつ）",
          "umaren_switch_merged": "馬連P（枠連振替つき、同じ枠の組を 1 点にまとめる）", "waku_p": "枠連P",
          "combined": "馬連P（振替・まとめ）+ 枠連P（重なりを除く）"}


def load_races(cfg: dict) -> list[dict]:
    """1 レース = 1 要素: race_id・date・umaban・p1・p2・p3・rank・qn（上三角の順の 6 分前の馬連オッズ）・waku・n_reg・pay。"""
    d = data.out_dir()
    pr = pd.read_parquet(HD.out_dir() / "backtest" / "preds.parquet", columns=["date", "race_id", "umaban", "p"])
    rk = pd.read_pickle(HD.out_dir() / "features.pkl")[["race_id", "umaban", "rank"]]
    tk = pd.read_parquet(d / "topk.parquet")
    x = pr.merge(rk, on=["race_id", "umaban"], how="left").merge(tk, on=["race_id", "umaban"], how="left")
    a, b = cfg["periods"]["select"][0], cfg["periods"]["reference"][1]
    x = x[(x["date"] >= a) & (x["date"] < b)]
    x = x[x[["p2", "p3"]].notna().all(axis=1).groupby(x["race_id"]).transform("all")]
    x = x.sort_values(["race_id", "umaban"], kind="stable")
    qn = pd.read_pickle(d / "quinella_m5.pkl")
    qn = {r: dict(zip(zip(g["a"], g["b"]), g["odds"])) for r, g in qn.groupby("race_id")}
    wk = pd.read_pickle(d / "waku_m5.pkl")
    wk = {r: (dict(zip(zip(g["a"], g["b"]), g["odds"])), int(g["n_reg"].iloc[0])) for r, g in wk.groupby("race_id")}
    pay = pd.read_pickle(d / "payouts.pkl")
    pay = {k: dict(zip(zip(g["a"], g["b"]), g["pay"] / 100)) for k, g in pay.groupby(["race_id", "bet"])}
    races = []
    for rid, g in x.groupby("race_id", sort=False):
        um = g["umaban"].to_numpy(int)
        q = qn.get(rid)
        if q is None:
            continue
        ii, jj = np.triu_indices(len(um), 1)
        odds = np.array([q.get((int(um[i]), int(um[j])), np.nan) for i, j in zip(ii, jj)], dtype=float)
        w, n_reg = wk.get(rid, ({}, 0))
        races.append({"race_id": rid, "date": g["date"].iloc[0], "umaban": um, "p1": g["p"].to_numpy(float),
                      "p2": g["p2"].to_numpy(float), "p3": g["p3"].to_numpy(float), "rank": g["rank"].to_numpy(float),
                      "qn": odds, "waku": w, "n_reg": n_reg, "pay_q": pay.get((rid, "馬連"), {}), "pay_w": pay.get((rid, "枠連"), {})})
    return races


def _in(r: dict, span: list[str]) -> bool:
    return pd.Timestamp(span[0]) <= r["date"] < pd.Timestamp(span[1])


def fit(races: list[dict], cfg: dict) -> dict:
    sel = [r for r in races if _in(r, cfg["periods"]["select"])]
    lam_races = []
    for r in sel:
        rk = r["rank"]
        if all((rk == k).sum() == 1 for k in (1, 2, 3)):
            lam_races.append((r["p1"] / r["p1"].sum(), rk))
    lam = engine.fit_lambda(lam_races)
    mix_races = []
    for r in sel:
        if len(r["pay_q"]) != 1 or not (np.isfinite(r["qn"]).all() and (r["qn"] > 0).all()):
            continue
        (a, b), = r["pay_q"].keys()
        ii, jj = np.triu_indices(len(r["umaban"]), 1)
        hit = np.flatnonzero((r["umaban"][ii] == a) & (r["umaban"][jj] == b))
        if len(hit) != 1:
            continue
        qf = engine.f_pairs(r["p1"], r["p2"], r["p3"], lam)
        mk = (1 / r["qn"]) / (1 / r["qn"]).sum()
        mix_races.append((qf, mk, int(hit[0])))
    w = engine.fit_mix(mix_races)
    log.info("λ = %s（%s レース）、混ぜる重み F %.3f・市場 %.3f（%s レース）", lam, f"{len(lam_races):,}", w[0], w[1], f"{len(mix_races):,}")
    return {"lambda": list(lam), "mix_w": list(w), "lambda_races": len(lam_races), "mix_races": len(mix_races)}


def tickets(races: list[dict], pol: policy.Policy) -> pd.DataFrame:
    rows = []
    for r in races:
        base = {"race_id": r["race_id"], "date": r["date"]}
        plain = policy.select(r["umaban"], r["p1"], r["p2"], r["p3"], r["qn"], {}, 0, pol)
        full = policy.select(r["umaban"], r["p1"], r["p2"], r["p3"], r["qn"], r["waku"], r["n_reg"], pol)
        for t in plain:
            rows.append({**base, **t, "strat": "umaren_plain"})
        for t in full:
            rows.append({**base, **t, "strat": "umaren_switch_merged" if t["strategy"] == "umaren_p" else "waku_p"})
            if t["strategy"] == "umaren_p":  # まとめる前の 1 点ずつ（元の馬連の組ごと）
                for _ in t["orig"].split(" / "):
                    rows.append({**base, **t, "strat": "umaren_switch"})
            if t["strategy"] == "umaren_p" or not t["dup"]:
                rows.append({**base, **t, "strat": "combined"})
    t = pd.DataFrame(rows)
    pay = {r["race_id"]: (r["pay_q"], r["pay_w"]) for r in races}

    def ret(row) -> float:
        pq, pw = pay[row["race_id"]]
        a, b = (int(x) for x in row["combo"].split("-"))
        return float((pq if row["bet"] == "馬連" else pw).get((a, b), 0.0))
    t["ret"] = t.apply(ret, axis=1)
    return t


def _stats(ret: np.ndarray) -> dict:
    n = len(ret)
    hits = np.sort(ret[ret > 0])[::-1]
    cut = int(np.ceil(len(hits) * 0.1))
    return {"bets": int(n), "hits": int(len(hits)), "roi": float(ret.mean()) if n else None,
            "roi_wo_top10pct_hits": float((ret.sum() - hits[:cut].sum()) / n) if n else None}


def _random_pools(races: list[dict], cfg: dict) -> dict:
    """対照の母集団: 馬連 = 6 分前 cap 倍までの全組、枠連 = 登録 9 頭以上の 6 分前 cap 倍までの全組（それぞれの払い戻し）。"""
    p = cfg["policy"]
    out: dict = {}
    for r in races:
        um = r["umaban"]
        ii, jj = np.triu_indices(len(um), 1)
        for k in np.flatnonzero(np.isfinite(r["qn"]) & (r["qn"] <= p["umaren_cap"])):
            out.setdefault(("馬連", r["race_id"]), []).append(r["pay_q"].get((int(um[ii[k]]), int(um[jj[k]])), 0.0))
        if r["n_reg"] >= p["waku_min_reg"]:
            for (a, b), o in r["waku"].items():
                if np.isfinite(o) and o <= p["waku_cap"]:
                    out.setdefault(("枠連", r["race_id"]), []).append(r["pay_w"].get((a, b), 0.0))
    return out


def _control(pool: np.ndarray, n: int, cfg: dict) -> float | None:
    if n == 0 or len(pool) < n:
        return None
    rng = np.random.default_rng(cfg["backtest"]["seed"])
    rois = [pool[rng.choice(len(pool), n, replace=False)].mean() for _ in range(int(cfg["backtest"]["n_random"]))]
    return float(np.quantile(rois, 0.95))


def accuracy(races: list[dict], pol: policy.Policy) -> pd.DataFrame:
    """勝った馬連の組に付けた確率の log: 市場（6 分前の馬連）・A（勝率だけの式）・F（2・3 着以内で直した式）・馬連P（F と市場）。"""
    rows = []
    for r in races:
        if len(r["pay_q"]) != 1 or not (np.isfinite(r["qn"]).all() and (r["qn"] > 0).all()):
            continue
        (a, b), = r["pay_q"].keys()
        um = r["umaban"]
        ii, jj = np.triu_indices(len(um), 1)
        hit = np.flatnonzero((um[ii] == a) & (um[jj] == b))
        if len(hit) != 1:
            continue
        h = int(hit[0])
        pv = np.clip(r["p1"], 1e-9, None)
        pv = pv / pv.sum()
        qa = engine.pair_matrix(engine.tensor(pv, *pol.lam))[ii, jj]
        qf = engine.f_pairs(r["p1"], r["p2"], r["p3"], pol.lam)
        mk = (1 / r["qn"]) / (1 / r["qn"]).sum()
        qp = engine.mix_probs(qf, mk, pol.mix_w)
        rows.append({"date": r["date"], "market": np.log(mk[h]), "A": np.log(qa[h] / qa.sum()), "F": np.log(qf[h] / qf.sum()),
                     "umaren_p": np.log(qp[h])})
    return pd.DataFrame(rows)


def run(cfg: dict, log_fn=print) -> dict:
    races = load_races(cfg)
    log_fn(f"レース: {len(races):,}")
    fitted = fit(races, cfg)
    pol = policy.Policy.from_cfg(cfg, fitted)
    t = tickets(races, pol)
    acc = accuracy(races, pol)
    pools = _random_pools(races, cfg)
    spans = {"select": cfg["periods"]["select"], "check": cfg["periods"]["check"], "reference": cfg["periods"]["reference"]}
    summary: dict = {"fitted": fitted, "policy": cfg["policy"], "periods": spans, "strategies": {}, "accuracy": {}}
    in_span = {key: {r["race_id"] for r in races if _in(r, span)} for key, span in spans.items()}
    pool_of = {(bet, key): np.concatenate([np.array(v) for (bt, rid), v in pools.items() if bt == bet and rid in in_span[key]] or [np.array([])])
               for bet in ("馬連", "枠連") for key in spans}
    for s, name in STRATS.items():
        g = t[t["strat"] == s]
        res = {"name": name}
        for key, (a, b) in spans.items():
            x = g[(g["date"] >= a) & (g["date"] < b)]
            st = _stats(x["ret"].to_numpy())
            if s in ("umaren_plain", "waku_p"):
                st["random_95pct"] = _control(pool_of[("馬連" if s == "umaren_plain" else "枠連", key)], len(x), cfg)
            res[key] = st
        yr = g.groupby(g["date"].dt.year)["ret"].agg(["size", "mean"])
        res["by_year"] = {str(k): {"bets": int(v["size"]), "roi": float(v["mean"])} for k, v in yr.iterrows()}
        summary["strategies"][s] = res
    for key, (a, b) in spans.items():
        x = acc[(acc["date"] >= a) & (acc["date"] < b)]
        summary["accuracy"][key] = {"races": int(len(x)), **{c: float(x[c].mean()) for c in ["market", "A", "F", "umaren_p"]}}
    yr = acc.groupby(acc["date"].dt.year)
    summary["accuracy"]["by_year"] = {str(k): {"races": int(len(g)), "F_minus_A": float((g["F"] - g["A"]).mean()),
                                               "P_minus_market": float((g["umaren_p"] - g["market"]).mean())} for k, g in yr}
    bd = data.out_dir() / "backtest"
    bd.mkdir(exist_ok=True)
    t.to_parquet(bd / "tickets.parquet", index=False)
    (bd / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


def report(s: dict) -> str:
    pct = lambda v: "-" if v is None else f"{v * 100:.1f}%"
    lines = [f"λ = {s['fitted']['lambda']}、混ぜる重み F {s['fitted']['mix_w'][0]:.3f}・市場 {s['fitted']['mix_w'][1]:.3f}", "",
             "| 買い方 | 期間 | 点数 | 的中 | 回収率 | 当たり上位 10% 除く | でたらめの 95% 点 |", "|---|---|---:|---:|---:|---:|---:|"]
    for k, v in s["strategies"].items():
        for p in ("select", "check", "reference"):
            x = v[p]
            lines.append(f"| {v['name']} | {p} | {x['bets']:,} | {x['hits']:,} | {pct(x['roi'])} | {pct(x['roi_wo_top10pct_hits'])} | "
                         f"{pct(x.get('random_95pct'))} |")
    lines += ["", "| 期間 | レース | 市場 | A | F | 馬連P |", "|---|---:|---:|---:|---:|---:|"]
    for p in ("select", "check", "reference"):
        a = s["accuracy"][p]
        lines.append(f"| {p} | {a['races']:,} | {a['market']:.4f} | {a['A']:.4f} | {a['F']:.4f} | {a['umaren_p']:.4f} |")
    return "\n".join(lines)


__all__ = ["run", "report", "paths"]
