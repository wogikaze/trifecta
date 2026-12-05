"""後からの再生（検証）。processed に結果が入った期間を、当日と同じ式（policy.wfn・policy.wfk）で再生する。

- 予測: 学習の表（frame）の行に、学習済みの 3 つのモデルを当てる（f・p_nomkt・p_naive）。
- 判断のオッズ: 発走 10 分前の単勝オッズ（中間で announced_at <= 発走 − 10 分の最後の発表、market_odds_10）。
  10 分前のオッズのある馬の全部に予測があるレースだけを使う（当日の horse_set_mismatch に当たる）。
- 選ぶ: wfn.select（当日と同じ関数）。
- 精算: 確定の払戻 + 自分の賭け金が単勝の総票数に入る影響（payout.effective_pay、控除率 win_takeout）。
  単勝の不成立・特払・返還のあるレースは落とす。
- WFN: 選ぶ段の賭け金（100 万円 × 0.1 のケリー、切り捨て）のまま。回収率と開催日ブートストラップの CI。
- WFK: 開始資金（start_loss_yen）から、発走 − decision_min_before_post 分の順に wfk.race_stakes で賭け、
  発走 + result_min_after_post 分に精算する（上限は当日と同じ）。
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

from trifecta import config as C
from trifecta import paths
from trifecta.features import market_odds as mo
from trifecta.features import v1 as F
from trifecta.live.model import softmax_by_race
from trifecta.policy import payout as PY
from trifecta.policy import wfk as K
from trifecta.policy import wfn as W


def _boosters(d: Path, prefix: str, seeds) -> list:
    return [lgb.Booster(model_file=str(d / f"{prefix}_seed{s}.txt")) for s in seeds]


def predict_rows(cfg: dict, date_from: str, date_to: str, threads: int = 4, model_dir: Path | None = None,
                 naive: lgb.Booster | None = None) -> pd.DataFrame:
    """frame の [date_from, date_to] の行の f・p_nomkt・p_naive（race_key, umaban の順）。naive を渡すとその Booster を使う。"""
    from trifecta import train as T

    md = Path(model_dir) if model_dir else C.model_dir(cfg)
    meta = json.loads((md / "meta.json").read_text(encoding="utf-8"))
    pdf = pd.read_parquet(T.frame_path(cfg), engine="pyarrow")
    pdf = pdf[(pdf["date"] >= pd.Timestamp(date_from)) & (pdf["date"] <= pd.Timestamp(date_to))]
    pdf = pdf.sort_values(["race_key", "umaban"]).reset_index(drop=True)
    race = pdf["race_key"].to_numpy()

    def raw(bs):
        feats = bs[0].feature_name()
        return np.mean([b.predict(pdf[feats], raw_score=True, num_threads=threads) for b in bs], axis=0)

    out = pdf[["race_key", "umaban", "date", "split"]].copy()
    out["umaban"] = out["umaban"].astype(np.int64)
    out["f"] = raw(_boosters(md, "residual", meta["seeds"]["residual"]))
    out["p_nomkt"] = softmax_by_race(raw(_boosters(md, "nomkt", meta["seeds"]["nomkt"])), race)
    nf = json.loads((md / "naive_features.json").read_text(encoding="utf-8"))
    fv = (pl.scan_parquet(paths.PROCESSED / "derived" / f"{F.FEATURES_VERSION}.parquet")
          .filter(pl.col("race_key").is_in(out["race_key"].unique().tolist())).select("race_key", "umaban", *nf).collect()
          .with_columns(pl.col("umaban").cast(pl.Int64)).to_pandas())
    nv = naive or lgb.Booster(model_file=str(md / "naive.txt"))
    fv["s_naive"] = nv.predict(fv[nf].to_numpy(np.float32), num_threads=threads)
    out = out.merge(fv[["race_key", "umaban", "s_naive"]], on=["race_key", "umaban"], how="left", validate="1:1")
    out["p_naive"] = out["s_naive"] / out.groupby("race_key")["s_naive"].transform("sum")
    return out.drop(columns="s_naive")


def win_payouts() -> pl.DataFrame:
    """単勝の払戻（100 円あたり）。不成立・特払・返還のあるレースは落とす。"""
    pw = pl.read_parquet(paths.PROCESSED / "payouts.parquet").filter(pl.col("bet_type") == "win")
    bad = pw.filter((pl.col("not_established") == 1) | (pl.col("special_payout") == 1) | (pl.col("refund") == 1))["race_key"]
    return pw.filter(~pl.col("race_key").is_in(bad.unique().implode()))


def win_rows(pred: pd.DataFrame) -> pd.DataFrame:
    """判断のオッズ（10 分前）・払戻・総票数を付けた単勝の行。10 分前のオッズのある馬の全部に予測があるレースだけ。"""
    keys = pred["race_key"].unique().tolist()
    o10 = (mo.pre_deadline_odds(10).filter(pl.col("race_key").is_in(keys))
           .filter((pl.col("win_status") == "ok") & (pl.col("win_odds") > 0))
           .select("race_key", pl.col("umaban").cast(pl.Int64), o10="win_odds").to_pandas())
    d = o10.merge(pred, on=["race_key", "umaban"], how="left")
    ok = d[["f", "p_nomkt", "p_naive"]].notna().all(axis=1).groupby(d["race_key"]).transform("all")
    d = d[ok & (d.groupby("race_key")["umaban"].transform("size") >= 3)].copy()
    pay = win_payouts().select("race_key", pl.col("combination").cast(pl.Int64).alias("umaban"), (pl.col("payout") / 100.0).alias("pay")).to_pandas()
    kw = pay.groupby("race_key").size().rename("k_win").reset_index()
    pool = (pl.read_parquet(paths.PROCESSED / "odds_final.parquet", columns=["race_key", "win_vote_total"])
            .group_by("race_key").agg(pool=pl.col("win_vote_total").max()).to_pandas())
    races = pl.read_parquet(paths.PROCESSED / "races.parquet", columns=["race_key", "post_at"]).to_pandas()
    d = d.merge(kw, on="race_key", how="inner").merge(pay, on=["race_key", "umaban"], how="left")
    d["hit"] = d["pay"].notna()
    d["pay"] = d["pay"].fillna(0.0)
    d = d[d.groupby("race_key")["hit"].transform("any")]
    d = d.merge(pool, on="race_key", how="left").merge(races, on="race_key", how="left")
    return d.sort_values(["post_at", "race_key", "umaban"]).reset_index(drop=True)


def select_all(rows: pd.DataFrame, sp: W.WFNSpec, unit_cut: bool = True) -> pd.DataFrame:
    """レースごとに wfn.select を当て、選んだ馬の行（p・p_o・ev・stake_wfn）を返す。"""
    out = []
    for _, g in rows.groupby("race_key", sort=False):
        s = W.select(g["o10"].to_numpy(float), g["f"].to_numpy(float), g["p_nomkt"].to_numpy(float),
                     g["p_naive"].to_numpy(float), sp, unit_cut)
        if s["sel"].any():
            x = g[s["sel"]].copy()
            for k in ("p", "p_o", "ev", "stake_wfn", "kelly_frac"):
                x[k] = s[k][s["sel"]]
            out.append(x)
    return pd.concat(out, ignore_index=True) if out else rows.iloc[:0]


def settle(bets: pd.DataFrame, stake_col: str, takeout: float) -> np.ndarray:
    st = bets[stake_col].to_numpy(float)
    S = pd.Series(st).groupby(bets["race_key"].to_numpy()).transform("sum").to_numpy()
    return st * PY.effective_pay(bets["pay"].to_numpy(), st, S, bets["pool"].to_numpy(float), bets["k_win"].to_numpy(float),
                                 np.full(len(st), takeout))


def _ci(x, level=0.95):
    a = (1 - level) / 2
    return [float(np.nanquantile(x, a)), float(np.nanquantile(x, 1 - a))]


def roi_stats(bets: pd.DataFrame, stake_col: str, ret_col: str, days: np.ndarray, n_boot: int, rng) -> dict:
    st, ret = bets[stake_col].to_numpy(float), bets[ret_col].to_numpy(float)
    st_pos = st > 0
    out = {"n_bets": int(st_pos.sum()), "hits": int((bets["hit"].to_numpy() & st_pos).sum()), "stake_yen": float(st.sum()),
           "return_yen": float(ret.sum())}
    if st.sum() <= 0:
        return out
    out["roi"] = float(ret.sum() / st.sum() - 1)
    out["profit_yen"] = float(ret.sum() - st.sum())
    for k in (5, 10):
        m = np.ones(len(ret), bool)
        m[np.argsort(-ret)[:k]] = False
        out[f"roi_drop_top{k}"] = float(ret[m].sum() / st.sum() - 1)
    day = bets["date"].dt.strftime("%Y-%m-%d").to_numpy()
    sd = pd.Series(st).groupby(day).sum().reindex(days, fill_value=0).to_numpy()
    rd = pd.Series(ret).groupby(day).sum().reindex(days, fill_value=0).to_numpy()
    ii = rng.integers(0, len(days), size=(n_boot, len(days)))
    out["roi_ci95"] = _ci(rd[ii].sum(1) / sd[ii].sum(1) - 1)
    return out


def schedule_counts(date_from: str, date_to: str) -> pd.DataFrame:
    """その日の、このレースの発走以後の（中止でない）レースの数（このレースを含む）。"""
    r = (pl.read_parquet(paths.PROCESSED / "races.parquet", columns=["race_key", "date", "post_at", "is_cancelled"])
         .filter(pl.col("date").is_between(pd.Timestamp(date_from).date(), pd.Timestamp(date_to).date()) & ~pl.col("is_cancelled"))
         .sort("date", "post_at", "race_key").to_pandas())
    r["n_rem"] = r.groupby("date").cumcount(ascending=False) + 1
    return r[["race_key", "n_rem"]]


def simulate_wfk(sel: pd.DataFrame, spec: K.WFKSpec, decision_min: float, result_min: float, n_rem: pd.DataFrame,
                 takeout: float) -> tuple[pd.DataFrame, dict]:
    """開始資金から順に賭ける。返り値: (馬ごとの stake_wfk・ret_wfk, 要約)。"""
    sel = sel.merge(n_rem, on="race_key", how="left").sort_values(["post_at", "race_key", "umaban"]).reset_index(drop=True)
    sel["stake_wfk"] = 0.0
    sel["ret_wfk"] = 0.0
    pend: list[tuple[pd.Timestamp, float, float]] = []   # (精算の時刻, 払戻, 賭け金)
    settled = pending = 0.0
    cur_day, spent = None, 0.0
    min_room, n_skip = spec.start_loss_limit, 0
    for rk, g in sel.groupby("race_key", sort=False):
        t_dec = g["post_at"].iloc[0] - pd.Timedelta(minutes=decision_min)
        day = g["date"].iloc[0]
        if day != cur_day:
            cur_day, spent = day, 0.0
            done, pend = pend, []
        else:
            done = [x for x in pend if x[0] <= t_dec]
            pend = [x for x in pend if x[0] > t_dec]
        for _, r, s in done:
            settled += r - s
            pending -= s
        room = spec.start_loss_limit + settled - pending
        n = int(g["n_rem"].iloc[0]) if pd.notna(g["n_rem"].iloc[0]) else 1
        st = K.race_stakes(spec, g["p"].to_numpy(), g["p_o"].to_numpy(), g["o10"].to_numpy(), room=room, spent_today=spent,
                           n_remaining=max(n, 1))
        tot = float(st.sum())
        if tot <= 0 or settled - pending - tot < -spec.start_loss_limit:
            n_skip += tot > 0
            continue
        sel.loc[g.index, "stake_wfk"] = st
        ret = settle(sel.loc[g.index], "stake_wfk", takeout)
        sel.loc[g.index, "ret_wfk"] = ret
        spent += tot
        pending += tot
        min_room = min(min_room, spec.start_loss_limit + settled - pending)
        pend.append((g["post_at"].iloc[0] + pd.Timedelta(minutes=result_min), float(ret.sum()), tot))
    for _, r, s in pend:
        settled += r - s
        pending -= s
    return sel, {"start_yen": spec.start_loss_limit, "final_yen": round(spec.start_loss_limit + settled),
                 "pnl_yen": round(settled), "max_deficit_with_pending_yen": round(min(min_room - spec.start_loss_limit, 0.0)),
                 "n_skip_loss": int(n_skip)}


def run(cfg: dict, date_from: str, date_to: str) -> dict:
    bc = cfg["backtest"]
    rng = np.random.default_rng(bc["seed"])
    pred = predict_rows(cfg, date_from, date_to)
    rows = win_rows(pred)
    days = np.unique(rows["date"].dt.strftime("%Y-%m-%d").to_numpy())
    sp = W.WFNSpec.from_cfg(cfg)
    sel = select_all(rows, sp)
    sel["ret_wfn"] = settle(sel, "stake_wfn", bc["win_takeout"])
    res = {"period": [date_from, date_to], "counts": {"rows": int(len(rows)), "races": int(rows["race_key"].nunique()),
                                                      "days": int(len(days))},
           "WFN": roi_stats(sel, "stake_wfn", "ret_wfn", days, bc["n_boot"], rng)}
    spec = K.WFKSpec.from_cfg(cfg)
    sk, info = simulate_wfk(sel, spec, bc["decision_min_before_post"], bc["result_min_after_post"],
                            schedule_counts(date_from, date_to), bc["win_takeout"])
    res["WFK"] = {**roi_stats(sk, "stake_wfk", "ret_wfk", days, bc["n_boot"], rng), **info}
    res["_bets"] = sk
    return res


def calibrate_mu_adj(cfg: dict, year: int, model_dir: Path | None = None) -> dict:
    """WFK の mu_adj: その年の（中止でない）全レースあたりの、WFN の馬の目減り補正後のケリーの比の和の平均。次の年の設定に使う。

    その年に実際に使えたもので作る: naive はその年を予測する学習（year − train_window 〜 year − 1）、
    目減りの係数はその年向け（calibrate_drift(year)）。WFN の馬は選ぶ段の切り（100 円）の前の全部
    （ev > ev_gt かつ 2 つのフィルタ）。
    """
    from trifecta import train as T

    a, b = f"{year}-01-01", f"{year}-12-31"
    nv, _ = T.fit_naive(cfg, year)
    rows = win_rows(predict_rows(cfg, a, b, model_dir=model_dir, naive=nv))
    sel = select_all(rows, W.WFNSpec.from_cfg(cfg), unit_cut=False)
    d = calibrate_drift(cfg, year, model_dir=model_dir)
    spec = K.WFKSpec.from_cfg(cfg)
    spec = K.WFKSpec(**{**spec.__dict__, "drift": K.DriftStake.from_dict(d)})
    f_adj = K.kelly_adj(spec, sel["p"].to_numpy(), sel["p_o"].to_numpy(), sel["o10"].to_numpy())
    n_races = len(schedule_counts(a, b))
    return {"year": year, "mu_adj": float(f_adj.sum() / n_races), "n_races": n_races, "n_wfn": int(len(sel))}


def calibrate_drift(cfg: dict, target_year: int, last_date: str | None = None, model_dir: Path | None = None) -> dict:
    """目減りの見込み δ の係数（wfk.drift）を作る。target_year − 2・− 1 年の勝ち馬で、log(確定オッズ / 10 分前のオッズ) を
    x = (clip(edge), log O, clip(edge)·log O, (log O)²) にリッジ回帰（標準化、切片は罰しない）。
    trend = (target_year − 当てはめた年の平均) × (前年 − 前々年の、勝ち馬の log(確定/10 分前) の年の平均の差)。"""
    dc = cfg["policy"]["wfk"]["drift_fit"]
    fit_years = [target_year - 2, target_year - 1]
    last = last_date or f"{target_year - 1}-12-31"
    rows = win_rows(predict_rows(cfg, f"{fit_years[0]}-01-01", f"{fit_years[1]}-12-31", model_dir=model_dir))
    fin = (pl.read_parquet(paths.PROCESSED / "odds_final.parquet", columns=["race_key", "umaban", "win_odds"])
           .select("race_key", pl.col("umaban").cast(pl.Int64), o_fin="win_odds").to_pandas())
    rows = rows.merge(fin, on=["race_key", "umaban"], how="left")
    ok = (rows["o_fin"] > 0).groupby(rows["race_key"]).transform("all")
    rows = rows[ok].sort_values(["race_key", "umaban"]).reset_index(drop=True)
    o = rows["o10"].to_numpy(float)
    _, p, po = zip(*[W.residual_ev(x["o10"].to_numpy(float), x["f"].to_numpy(float)) for _, x in rows.groupby("race_key", sort=True)])
    p, po = np.concatenate(p), np.concatenate(po)
    edge, lo = np.log(p) - np.log(po), np.log(o)
    lr = np.log(rows["o_fin"].to_numpy(float) / o)
    ec = dc["edge_clip"]

    def design(e_, lo_):
        e_ = np.clip(e_, ec[0], ec[1])
        return np.column_stack([e_, lo_, e_ * lo_, lo_ ** 2])

    tr = rows["hit"].to_numpy(bool) & np.isfinite(lr)
    X = design(edge[tr], lo[tr])
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    beta = np.linalg.solve(Z.T @ Z + dc["ridge_l2"] * np.diag([0.0, 1, 1, 1, 1]), Z.T @ lr[tr])
    # 市場の傾き: 勝ち馬の log(確定 / 10 分前) の年の平均
    m10 = mo.pre_deadline_odds(10).select("race_key", pl.col("umaban").cast(pl.Int64),
                                          pl.when(pl.col("win_status") == "ok").then(pl.col("win_odds")).alias("o10"))
    pw = win_payouts().select("race_key", pl.col("combination").cast(pl.Int64).alias("umaban"))
    wy = (m10.join(pl.from_pandas(fin), on=["race_key", "umaban"]).join(pw, on=["race_key", "umaban"])
          .filter((pl.col("o10") > 0) & (pl.col("o_fin") > 0) & (pl.col("race_key").str.slice(0, 8) <= last.replace("-", "")))
          .with_columns(year=pl.col("race_key").str.slice(0, 4).cast(pl.Int32), lr=(pl.col("o_fin") / pl.col("o10")).log())
          .group_by("year").agg(pl.col("lr").mean()).to_pandas())
    slope = dict(zip(wy["year"], wy["lr"]))
    s = slope[target_year - 1] - slope[target_year - 2]
    trend = (target_year - float(np.mean(fit_years))) * s
    return {"target_year": target_year, "fit_years": fit_years, "n_fit": int(tr.sum()), "mu": mu.tolist(), "sd": sd.tolist(),
            "beta": beta.tolist(), "edge_clip": ec, "trend": float(trend), "market_slope": {int(k): float(v) for k, v in slope.items()}}
