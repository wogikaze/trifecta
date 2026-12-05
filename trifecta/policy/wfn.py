"""買い目選定モジュール（WFN）。発走 10 分前単勝オッズ、残差モデルの補正スコア f、およびオッズ未使用 2 モデルのフィルタで馬を選定する。

1 レースの判定フロー（``decide``）:

1. 判断時刻 = 発走時刻 - 10 分（判断時刻より前に記録された発走時刻変更を反映する）。
   参照する単勝オッズは captured_at <= 判断時刻 - latency のうち最新の記録に限定し、未来情報のリークを防ぐ。
2. 見送り条件: オッズ未取得、オッズ鮮度切れ（max_age_sec 超）、発表時刻が判断時刻より後、予測確率欠損、
   出走馬集合とオッズ対象馬集合の不一致、馬体重補完馬の存在、調教テーブルの鮮度切れ。
3. 期待値計算: S = Σ(1 / O)、p_O = (1 / O) / S、Z = Σ(p_O * exp(f)) として、EV = exp(f) / (S * Z) = p * O。
4. 選定条件: EV > ev_gt、かつ log(p_nomkt) - log(p_O) > nomkt_gt、かつ log(p_naive) - log(p_O) <= naive_le
   （p_nomkt、p_naive は対象馬集合内で合計 1 に正規化する）。
5. 最低賭け金による足切り: kelly_bankroll * kelly_lambda * (EV - 1) / (O - 1) を unit 単位に切り捨て、unit 未満の馬は除外する。
   実際の投票額は後段の wfk モジュールで再計算する。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from trifecta.live import parse as P

RTYPE = {v: k for k, v in P.ODDS_TABLES.items()}  # テーブル名 -> レコード種別
POLICY_ID = "WFN"


@dataclass(frozen=True)
class WFNSpec:
    offset_min: int
    ev_gt: float
    nomkt_gt: float
    naive_le: float
    kelly_bankroll: float
    kelly_lambda: float
    unit: float
    skip_imputed_weight: bool
    max_training_gap_days: int

    @classmethod
    def from_cfg(cls, cfg: dict) -> "WFNSpec":
        w, d = cfg["policy"]["wfn"], cfg["decision"]
        return cls(offset_min=int(d["minutes_before"]), ev_gt=float(w["ev_gt"]), nomkt_gt=float(w["nomkt_gt"]),
                   naive_le=float(w["naive_le"]), kelly_bankroll=float(w["kelly_bankroll_yen"]),
                   kelly_lambda=float(w["kelly_lambda"]), unit=float(w["unit_yen"]),
                   skip_imputed_weight=bool(d["skip_imputed_horse_weight"]),
                   max_training_gap_days=int(d["max_training_gap_days"]))


# --- 判定時刻と時点スナップショット取得 ---------------------------------------------

def decision_times(schedule: pl.DataFrame, post_changes: pl.DataFrame | None, offset_min: int,
                   latency_sec: float = 0.0) -> pl.DataFrame:
    """レースごとの発走時刻（判定時点で判明している値）、判断時刻、オッズ参照締切時刻（cutoff）を算出する。"""
    ch: dict[str, list[tuple[datetime, datetime]]] = {}
    if post_changes is not None and post_changes.height:
        for r in post_changes.filter(pl.col("post_at_new").is_not_null()).sort("captured_at").iter_rows(named=True):
            ch.setdefault(r["race_key"], []).append((r["captured_at"], r["post_at_new"]))
    off = timedelta(minutes=offset_min)
    rows = []
    for r in schedule.iter_rows(named=True):
        post = r["post_at"]
        for cap, new in ch.get(r["race_key"], []):
            if cap <= post - off:      # 判断時刻より前に把握できた変更のみ反映
                post = new
        rows.append((r["race_key"], post, post - off, post - off - timedelta(seconds=latency_sec)))
    return pl.DataFrame(rows, schema={"race_key": pl.String, "post_at": pl.Datetime("us"),
                                      "decision_at": pl.Datetime("us"), "cutoff": pl.Datetime("us")}, orient="row")


def pick_versions(captures: pl.DataFrame, rtype: str, cutoff: pl.DataFrame) -> pl.DataFrame:
    """レースごとに captured_at <= cutoff の最新記録（race_key, version, captured_at, announced_at, data_kubun）を取得する。"""
    c = (captures.filter(pl.col("rtype") == rtype).join(cutoff.select("race_key", "cutoff"), on="race_key")
         .filter(pl.col("captured_at") <= pl.col("cutoff")).sort("race_key", "captured_at")
         .unique("race_key", keep="last", maintain_order=True))
    return c.select("race_key", "version", "captured_at", "announced_at", "data_kubun")


def odds_asof(tables: dict[str, pl.DataFrame], name: str, cutoff: pl.DataFrame) -> pl.DataFrame:
    """テーブル name（win_place など）から cutoff 時点で参照可能だった最新オッズを取り出し、captured_at と announced_at を付与する。"""
    v = pick_versions(tables["captures"], RTYPE[name], cutoff)
    if name not in tables or v.height == 0:
        return pl.DataFrame()
    return tables[name].join(v.drop("race_key"), on="version", how="inner")


def scratched_asof(scratches: pl.DataFrame | None, cutoff: pl.DataFrame) -> dict[str, set[int]]:
    out: dict[str, set[int]] = {}
    if scratches is None or scratches.height == 0:
        return out
    s = scratches.join(cutoff.select("race_key", "cutoff"), on="race_key").filter(pl.col("captured_at") <= pl.col("cutoff"))
    for rk, u in s.select("race_key", "umaban").iter_rows():
        out.setdefault(rk, set()).add(int(u))
    return out


def _by_race(df: pl.DataFrame) -> dict[str, pl.DataFrame]:
    return {k[0]: v for k, v in df.partition_by("race_key", as_dict=True).items()} if df.height else {}


def _age(a: datetime | None, b: datetime | None) -> float | None:
    return None if a is None or b is None else (a - b).total_seconds()


# --- 期待値・選定計算 ---------------------------------------------------------------

def residual_ev(odds: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(EV, p, p_O) を算出する。S = Σ(1 / O)、p_O = (1 / O) / S、Z = Σ(p_O * exp(f))、p = p_O * exp(f) / Z、EV = exp(f) / (S * Z)。"""
    inv = 1.0 / np.asarray(odds, float)
    s = inv.sum()
    p_o = inv / s
    e = np.exp(np.asarray(f, float))
    z = (p_o * e).sum()
    return e / (s * z), p_o * e / z, p_o


def marketless_keep(p_nomkt: np.ndarray, p_naive: np.ndarray, p_o: np.ndarray, nomkt_gt: float, naive_le: float
                    ) -> np.ndarray:
    """オッズ未使用モデルによるフィルタ判定。p_nomkt と p_naive は対象馬集合内で合計 1 に正規化してから p_O と比較する。"""
    probs = np.column_stack([p_nomkt, p_naive]).astype(float)
    delta = np.log(probs / probs.sum(axis=0)) - np.log(np.asarray(p_o, float)[:, None])
    return (delta[:, 0] > nomkt_gt) & (delta[:, 1] <= naive_le)


def kelly_stakes(ev: np.ndarray, odds: np.ndarray, bankroll: float, lam: float, unit: float
                 ) -> tuple[np.ndarray, np.ndarray]:
    """(ケリー比率 w, 基準賭け金) を返す。w = (EV - 1) / (O - 1)、賭け金 = floor(bankroll * λ * w / unit) * unit。"""
    w = (np.asarray(ev, float) - 1.0) / (np.asarray(odds, float) - 1.0)
    return w, np.floor(bankroll * lam * w / unit) * unit


def select(odds: np.ndarray, f: np.ndarray, p_nomkt: np.ndarray, p_naive: np.ndarray, sp: WFNSpec,
           unit_cut: bool = True) -> dict:
    """1 レース分の買い目選定を行う（馬の並び順は入力を保持）。返り値キー: ev, p, p_o, sel（選定フラグ）, kelly_frac, stake_wfn。

    unit_cut=False を指定すると unit 未満の足切りを省略する（mu_adj のキャリブレーション専用）。
    """
    ev, p, p_o = residual_ev(odds, f)
    sel = (ev > sp.ev_gt) & marketless_keep(p_nomkt, p_naive, p_o, sp.nomkt_gt, sp.naive_le)
    kw, st = np.full(len(ev), np.nan), np.zeros(len(ev))
    with np.errstate(divide="ignore", invalid="ignore"):
        kw[sel], st[sel] = kelly_stakes(ev[sel], odds[sel], sp.kelly_bankroll, sp.kelly_lambda, sp.unit)
    if unit_cut:
        sel = sel & (st >= sp.unit)
    return {"ev": ev, "p": p, "p_o": p_o, "sel": sel, "kelly_frac": kw, "stake_wfn": st}


def skip_reason(pr: pl.DataFrame, sp: WFNSpec) -> str | None:
    """予測確率の欠損・非有限値、馬体重補完馬の存在、調教テーブルの鮮度切れをチェックし、該当すれば見送り理由コードを返す。"""
    for c in ("f", "p_nomkt", "p_naive"):
        if c not in pr.columns or pr[c].null_count() > 0 or not np.isfinite(pr[c].to_numpy().astype(float)).all():
            return "no_probs"
    if (pr["p_nomkt"] <= 0).any() or (pr["p_naive"] <= 0).any():
        return "no_probs"
    if sp.skip_imputed_weight and "hw_imputed" in pr.columns and bool(pr["hw_imputed"].any()):
        return "imputed_horse_weight"
    if sp.skip_imputed_weight and "training_last_date" in pr.columns and pr["training_last_date"].null_count() == 0:
        rd = datetime.strptime(str(pr["race_key"][0])[:8], "%Y%m%d").date()
        if (rd - pr["training_last_date"].max()).days > sp.max_training_gap_days:
            return "stale_training"
    return None


def decide(tables: dict[str, pl.DataFrame], preds: pl.DataFrame | None, sp: WFNSpec, *, latency_sec: float,
           max_age_sec: float, mode: str = "live", meta: dict | None = None) -> dict[str, pl.DataFrame]:
    """レース単位の買い目判定を実行する。返り値は {"decisions": レースごとの判定結果, "bets": 選定された買い目}。

    tables: parse モジュールで構築した captures、win_place、schedule（および任意の post_changes）。
    preds: race_key, umaban, f, p_nomkt, p_naive（および任意の p_mkt, hw_imputed, training_last_date）。
    """
    meta = meta or {}
    N = sp.offset_min
    by_pred = _by_race(preds) if preds is not None else {}
    dt = decision_times(tables["schedule"], tables.get("post_changes"), N, latency_sec)
    win = _by_race(odds_asof(tables, "win_place", dt))
    decs, bets = [], []
    for r in dt.sort("post_at", "race_key").iter_rows(named=True):
        rk = r["race_key"]
        w = win.get(rk)
        d = {"race_key": rk, "policy_id": POLICY_ID, "offset_min": N, "post_at": r["post_at"], "decision_at": r["decision_at"],
             "mode": mode, "status": "ok", "n_horses": None,
             "win_captured_at": w["captured_at"][0] if w is not None else None,
             "win_announced_at": w["announced_at"][0] if w is not None else None,
             "n_bets": 0, "stake": 0.0, **meta}
        d["win_age_sec"] = _age(r["decision_at"], d["win_captured_at"])
        decs.append(d)
        if w is None:
            d["status"] = "no_odds"
            continue
        if d["win_age_sec"] > max_age_sec:
            d["status"] = "stale_odds"
            continue
        if d["win_announced_at"] > r["decision_at"]:
            d["status"] = "announced_after_decision"
            continue
        pr = by_pred.get(rk)
        if pr is None:
            d["status"] = "no_probs"
            continue
        pr = pr.sort("umaban")
        u = pr["umaban"].to_numpy().astype(np.int64)
        d["n_horses"] = len(u)
        wo = w.filter(pl.col("win_status") == "ok")
        if set(wo["umaban"].to_list()) != set(u.tolist()):
            d["status"] = "horse_set_mismatch"
            continue
        why = skip_reason(pr, sp)
        if why is not None:
            d["status"] = why
            continue
        om = dict(zip(wo["umaban"].to_list(), wo["win_odds"].to_list()))
        o = np.array([om[int(x)] for x in u], float)
        if not (np.isfinite(o).all() and (o > 0).all()):
            d["status"] = "no_odds"
            continue
        f = pr["f"].to_numpy().astype(float)
        s = select(o, f, pr["p_nomkt"].to_numpy().astype(float), pr["p_naive"].to_numpy().astype(float), sp)
        pm = pr["p_mkt"].to_numpy().astype(float) if "p_mkt" in pr.columns else np.full(len(u), np.nan)
        for i in np.flatnonzero(s["sel"]):
            c = f"{int(u[i]):02d}"
            bets.append({"bet_id": f"{rk}-{POLICY_ID}-{c}", "policy_id": POLICY_ID, "race_key": rk, "offset_min": N,
                         "post_at": r["post_at"], "decision_at": r["decision_at"], "mode": mode, **meta,
                         "bet_type": "win", "combination": c, "p": float(s["p"][i]), "p_mkt": float(pm[i]),
                         "p_10": float(s["p_o"][i]), "f": float(f[i]), "odds_decision": float(o[i]), "ev": float(s["ev"][i]),
                         "stake": float(s["stake_wfn"][i]), "kelly_frac": float(s["kelly_frac"][i]),
                         "captured_at": d["win_captured_at"], "announced_at": d["win_announced_at"]})
            d["n_bets"] += 1
            d["stake"] += float(s["stake_wfn"][i])
    return {"decisions": pl.DataFrame(decs, infer_schema_length=None),
            "bets": pl.DataFrame(bets, infer_schema_length=None)}
