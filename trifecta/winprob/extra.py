"""勝率モデルに足す 2 つの列のまとまり（Issue #14）。移植元で、オッズを見ない勝率モデルに足して効いたもの。

どちらも単勝本命モデルの特徴量の表（<PROCESSED>/derived/honmei/features.pkl、1 行 = 1 頭）に足す。
使う列はその表にある「そのレースの結果」（speed・last3f・pci・rank・finish_ratio・early_pos・race_pace・pace_burden）と
前走以前の値（ewm_speed・avg5_last3f・avg5_pci・avg5_early_pos）。そのレースの結果は「その日より前のレース」の分しか使わない
（今日の行は、今日の結果を壊しても値が変わらない。tests/test_winprob.py と scripts/winprob.py leakcheck で確かめる）。

1. add_corrections（37 列）: スピード・上がり・PCI を「その日の条件」で直した値の 前走・5 走平均・5 走最良・指数加重平均
   q_s_* / q_l_*   馬場・ペースのずれ（出走馬の「いつもの自分」との差のレース内の平均、3 頭以上）を引いたスピード・上がり（ベイヤー式）
   o1_* / o2_adj / o12_adj  前走・2 走前の相手が、その後（今日より前）の次走で出したスピードで補正したスピード
   cw_* / cwb_best5  斤量を 55kg にそろえたスピード（1kg = 0.1 秒 / 1000m、固定値）
   cp_*  馬場・ペースのずれで補正した PCI、cc_*  クラス × 芝ダの その日より前の平均スピード（30 頭以上）との差
   pe_* / pl_*  ペースの負担・レースのペースの分を引いたスピード・上がり（係数は年ごとに その年より前の行だけで最小二乗）
2. add_xdomain（27 列）: 競馬の外の分野から作った列
   xd_*  展開の運（野球のセイバーメトリクス）、ld_*  調教とレースの負荷（スポーツ科学）、ts_*  TrueSkill、
   kf_*  スピードのカルマンフィルター、jam_inner・wide_outer・nb_front  詰まり（交通工学）、daylen・dl_*・dlc_*  日の長さ（時間生物学）
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..honmei import features as HF

CORR_KG = 1.0  # 斤量 1kg あたりのスピード（0.1 秒 / 1000m）。目安の固定値（データから決めない）
CORR_COLS = ["q_s_prev1", "q_s_avg5", "q_s_best5", "q_s_ewm", "q_s_prev1_var", "q_l_prev1", "q_l_avg5", "q_l_best5", "q_l_ewm", "q_l_prev1_var",
             "o1_field_next", "o1_adj", "o1_beaten_next", "o1_ahead_next", "o1_n", "o2_adj", "o12_adj",
             "cw_prev1", "cw_avg5", "cw_ewm", "cw_today", "cwb_best5", "cp_prev1", "cp_avg5", "cp_ewm", "cp_var",
             "cc_prev1", "cc_avg5", "cc_best5", "pe_prev1", "pe_avg5", "pe_best5", "pe_ewm", "pl_prev1", "pl_avg5", "pl_best5", "pl_ewm"]
XD_COLS = ["xd_prev1_luck", "xd_avg3_luck", "xd_prev1_fin_adj", "xd_avg3_fin_adj", "ld_fit", "ld_fat", "ld_form", "ld_acwr", "ld_hard7",
           "ld_hard_acwr", "ld_race90", "ts_mu", "ts_sigma", "ts_cons", "ts_mu_rank", "ts_sigma_gap", "kf_level", "kf_slope", "kf_sd",
           "jam_inner", "wide_outer", "nb_front", "daylen", "dl_change", "dl_fem", "dlc_fem", "dlc_young"]
LAT = {"札幌": 43.06, "函館": 41.77, "福島": 37.76, "新潟": 37.92, "東京": 35.66, "中山": 35.73,
       "中京": 35.07, "京都": 34.91, "阪神": 34.78, "小倉": 33.85}
DAY0 = pd.Timestamp("2000-01-01")


# ---------------------------------------------------------------- 1. 補正の 37 列


def _corr_seq(key: pd.DataFrame, val: np.ndarray, pre: str, best: str = "max", extra: dict | None = None) -> pd.DataFrame:
    """val（各レースの補正値、そのレースの結果を含む）を馬ごとに並べ、その日より前のレースの 前走・5 走平均・5 走最良・指数加重平均
    （と extra の前走の値）を返す。key = date・race_id・horse_id（行の並びは df と同じ）。戻り値の行も df と同じ並び。"""
    x = key.assign(v=val)
    for k, s in (extra or {}).items():
        x[k] = s
    v = x[x["v"].notna()].sort_values(["horse_id", "date", "race_id"], kind="stable")
    g = v.groupby("horse_id")["v"]
    st = pd.DataFrame({"horse_id": v["horse_id"].to_numpy(), "date": v["date"].to_numpy(), f"{pre}_prev1": v["v"].to_numpy(),
                       f"{pre}_avg5": g.transform(lambda s: s.rolling(5, min_periods=1).mean()).to_numpy(),
                       f"{pre}_best5": g.transform(lambda s: getattr(s.rolling(5, min_periods=1), best)()).to_numpy(),
                       f"{pre}_ewm": g.transform(lambda s: s.ewm(alpha=0.4).mean()).to_numpy()})
    for k in (extra or {}):
        st[f"{pre}_{k}"] = v[k].to_numpy()
    st = st.sort_values("date", kind="stable").drop_duplicates(["horse_id", "date"], keep="last")
    left = key[["date", "horse_id"]].reset_index(drop=True).reset_index().sort_values("date", kind="stable")
    m = pd.merge_asof(left, st, on="date", by="horse_id", allow_exact_matches=False)  # その日より前のレースだけ
    return m.set_index("index").sort_index().drop(columns=["date", "horse_id"])


def add_corrections(df: pd.DataFrame) -> pd.DataFrame:
    key = pd.DataFrame({"date": df["date"].to_numpy(), "race_id": df["race_id"].to_numpy(), "horse_id": df["horse_id"].astype(str).to_numpy()})
    rank = pd.Series(df["rank"].to_numpy(dtype=float))
    ok = (rank > 0) & (pd.Series(df["abnormal"].to_numpy()) == 0) & ~pd.Series(df["course_flag"].to_numpy()).isin([2, 3])
    s = lambda c: pd.Series(df[c].to_numpy(dtype=float))
    rid = key["race_id"]
    speed, l3f = s("speed"), s("last3f")
    out = []
    # 馬場・ペースのずれ
    for k, r, v in (("s", (speed - s("ewm_speed")).where(ok), speed.where(ok)),
                    ("l", (l3f - s("avg5_last3f")).where(ok & (l3f > 0)), l3f.where(ok & (l3f > 0)))):
        g = r.groupby(rid)
        var = g.transform("mean").where(g.transform("count") >= 3)
        q = _corr_seq(key, (v - var).to_numpy(), f"q_{k}", best="max" if k == "s" else "min", extra={"var": (var.where(v.notna())).to_numpy()})
        out.append(q.rename(columns={f"q_{k}_var": f"q_{k}_prev1_var"}))
    # 後から分かった相手の強さ
    okv = ok & speed.notna()
    v = pd.DataFrame({"date": key["date"], "race_id": rid, "horse_id": key["horse_id"], "speed": speed, "rank": rank})[okv]
    v = v.sort_values(["horse_id", "date", "race_id"], kind="stable").reset_index(drop=True)
    gv = v.groupby("horse_id")
    v["next_speed"], v["next_date"] = gv["speed"].shift(-1), gv["date"].shift(-1)
    v["race_mean"] = v.groupby("race_id")["speed"].transform("mean")
    v["prev_race"] = gv["race_id"].shift(1)
    tgt = key[["date", "horse_id"]].reset_index(drop=True).reset_index().rename(columns={"index": "row"})
    last = v[["horse_id", "date", "race_id", "speed", "rank", "race_mean", "prev_race"]].rename(
        columns={"race_id": "r1", "speed": "s1", "rank": "k1", "race_mean": "m1", "prev_race": "r2"})
    last = last.sort_values("date", kind="stable").drop_duplicates(["horse_id", "date"], keep="last")
    t = pd.merge_asof(tgt.sort_values("date", kind="stable"), last, on="date", by="horse_id", allow_exact_matches=False)
    t = t.merge(v[["race_id", "horse_id", "speed", "race_mean"]].rename(columns={"race_id": "r2", "speed": "s2", "race_mean": "m2"}),
                on=["r2", "horse_id"], how="left")
    opp = v[["race_id", "horse_id", "rank", "next_speed", "next_date"]].dropna(subset=["next_speed"])

    def field(rcol, scol, mcol, kcol, pre):
        x = t[["row", "date", "horse_id", rcol, scol, mcol] + ([kcol] if kcol else [])].dropna(subset=[rcol])
        p = x.merge(opp.rename(columns={"race_id": rcol, "horse_id": "opp", "rank": "ok_rank"}), on=rcol, how="inner")
        p = p[(p["opp"] != p["horse_id"]) & (p["next_date"] < p["date"])]  # 今日より前に分かった次走だけ
        a = p.groupby("row")["next_speed"].agg(["mean", "size"]).rename(columns={"mean": f"{pre}_field_next", "size": f"{pre}_n"})
        o = x.set_index("row")[[scol, mcol] + ([kcol] if kcol else [])].join(a)
        o[f"{pre}_adj"] = o[scol] - o[mcol] + o[f"{pre}_field_next"]
        if kcol:
            o[f"{pre}_beaten_next"] = p[p["ok_rank"] > p[kcol]].groupby("row")["next_speed"].mean()
            o[f"{pre}_ahead_next"] = p[p["ok_rank"] < p[kcol]].groupby("row")["next_speed"].mean()
        return o.drop(columns=[scol, mcol] + ([kcol] if kcol else []))

    o = pd.DataFrame(index=range(len(df))).join(field("r1", "s1", "m1", "k1", "o1")).join(field("r2", "s2", "m2", None, "o2")[["o2_adj"]])
    o["o12_adj"] = o[["o1_adj", "o2_adj"]].mean(axis=1)
    out.append(o[["o1_field_next", "o1_adj", "o1_beaten_next", "o1_ahead_next", "o1_n", "o2_adj", "o12_adj"]])
    # 斤量・PCI・クラス
    wc = s("weight_carried")
    sw = (speed + CORR_KG * (wc - 55)).where(ok)
    w = _corr_seq(key, sw.to_numpy(), "cw")
    w["cw_today"] = w["cw_ewm"] - CORR_KG * (wc - 55).to_numpy()
    w = w.drop(columns=["cw_best5"]).join(_corr_seq(key, sw.to_numpy(), "cwb")[["cwb_best5"]])
    pci = s("pci")
    r = (pci - s("avg5_pci")).where(ok & pci.notna())
    gr = r.groupby(rid)
    var = gr.transform("mean").where(gr.transform("count") >= 3)
    p = _corr_seq(key, (pci - var).where(ok).to_numpy(), "cp", extra={"var": var.where(ok).to_numpy()})[["cp_prev1", "cp_avg5", "cp_ewm", "cp_var"]]
    surf = np.where(df["course_flag"].to_numpy() == 1, "ダ", "芝")
    ckey = pd.Series(df["class_code"].astype(str).to_numpy()) + "_" + surf
    sv = speed.where(ok)
    day = pd.DataFrame({"key": ckey, "date": key["date"], "s": sv}).groupby(["key", "date"])["s"].agg(["sum", "count"]).reset_index()
    day = day.sort_values(["key", "date"])
    day[["cs", "cn"]] = day.groupby("key")[["sum", "count"]].cumsum() - day[["sum", "count"]].to_numpy()  # その日より前の合計
    day["par"] = (day["cs"] / day["cn"]).where(day["cn"] >= 30)
    par = pd.DataFrame({"key": ckey, "date": key["date"]}).merge(day[["key", "date", "par"]], on=["key", "date"], how="left")["par"].to_numpy()
    c = _corr_seq(key, (sv - par).to_numpy(), "cc")[["cc_prev1", "cc_avg5", "cc_best5"]]
    out += [w, p, c]
    # ペースと位置。係数は年ごとに、その年より前の行だけで決める
    year = key["date"].dt.year.to_numpy()

    def coef(y: pd.Series, X: pd.DataFrame) -> pd.DataFrame:
        res = {}
        m0 = y.notna() & X.notna().all(axis=1)
        for yr in np.unique(year):
            m = m0 & (year < yr)
            if m.sum() >= 10000:
                Z = np.c_[np.ones(int(m.sum())), X[m].to_numpy(float)]
                res[yr] = np.linalg.lstsq(Z, y[m].to_numpy(float), rcond=None)[0][1:]
        return pd.DataFrame(res, index=X.columns).T

    pb, rp = s("pace_burden"), s("race_pace")
    cb = coef((speed - s("ewm_speed")).where(ok), pd.DataFrame({"pace_burden": pb}))
    beta = pd.Series(year).map(cb["pace_burden"]).to_numpy() if len(cb) else np.full(len(df), np.nan)
    e3 = (speed - beta * pb).where(ok)
    okl = ok & (l3f > 0)
    cl = coef((l3f - s("avg5_last3f")).where(okl), pd.DataFrame({"race_pace": rp, "pace_burden": pb}))
    g1 = pd.Series(year).map(cl["race_pace"]).to_numpy() if len(cl) else np.full(len(df), np.nan)
    g2 = pd.Series(year).map(cl["pace_burden"]).to_numpy() if len(cl) else np.full(len(df), np.nan)
    e6 = (l3f - g1 * rp - g2 * pb).where(okl)
    out += [_corr_seq(key, e3.to_numpy(), "pe"), _corr_seq(key, e6.to_numpy(), "pl", best="min")]
    new = pd.concat(out, axis=1)[CORR_COLS].astype("float32")
    new.index = df.index
    return pd.concat([df.drop(columns=[c for c in CORR_COLS if c in df.columns]), new], axis=1)


# ---------------------------------------------------------------- 2. 競馬の外の 27 列


def _decayed_sum(ev_key: np.ndarray, ev_day: np.ndarray, ev_w: np.ndarray, ev_anchor: np.ndarray,
                 q_key: np.ndarray, q_day: np.ndarray, q_anchor: np.ndarray, tau: float) -> np.ndarray:
    """各問い合わせ（馬・日）について、その日より前の出来事の重みを exp(−経過日数 / tau) で減らした合計。
    ev_key / q_key = 馬の連番 × 20000 + 日数（ev は昇順に並べておく）。anchor = 馬ごとの最初の日（桁あふれ防止）。"""
    x = ev_w * np.exp(np.minimum((ev_day - ev_anchor) / tau, 700))
    horse = ev_key // 20000
    cum = pd.Series(x).groupby(horse).cumsum().to_numpy()
    idx = np.searchsorted(ev_key, q_key, "left") - 1
    ok = (idx >= 0) & (horse[np.clip(idx, 0, None)] == q_key // 20000)
    return np.where(ok, cum[np.clip(idx, 0, None)] * np.exp(-np.minimum((q_day - q_anchor) / tau, 700)), 0.0)


def add_xdomain(df: pd.DataFrame, training: pd.DataFrame) -> pd.DataFrame:
    """training = 単勝本命モデルの調教の表（<PROCESSED>/derived/honmei/training.pkl）。戻り値は date・race_id・馬番の順に並べ直した表。"""
    import trueskill
    df = df.sort_values(["date", "race_id", "umaban"], kind="stable").reset_index(drop=True)
    hid = df["horse_id"].astype(str)
    rday = (df["date"] - DAY0).dt.days.to_numpy()

    # 展開の運: レースごとに「着順率 ~ 道中の位置」の傾き b を出し、同じ場・コース・距離の前日までの平均（10 レース分 0.4 に寄せる）と比べる
    v = df["early_pos"].notna()
    r = df[v].groupby("race_id").agg(n=("early_pos", "size"), me=("early_pos", "mean"), mf=("finish_ratio", "mean"))
    t = df[v].merge(r, left_on="race_id", right_index=True)
    t["cov"] = (t["early_pos"] - t["me"]) * (t["finish_ratio"] - t["mf"])
    t["var"] = (t["early_pos"] - t["me"]) ** 2
    rr = t.groupby("race_id").agg(cov=("cov", "sum"), var=("var", "sum"), n=("n", "first"), me=("me", "first"))
    rr["b"] = (rr["cov"] / rr["var"]).where((rr["n"] >= 5) & (rr["var"] > 0))
    info = df.drop_duplicates("race_id").set_index("race_id")[["date", "place", "course_flag", "distance"]]
    rr = rr.join(info)
    key = ["place", "course_flag", "distance"]
    dayagg = rr.dropna(subset=["b"]).groupby(key + ["date"], observed=True)["b"].agg(["sum", "count"]).reset_index()
    dayagg = dayagg.sort_values(key + ["date"])
    gk = dayagg.groupby(key, observed=True)
    dayagg["cs"] = gk["sum"].cumsum() - dayagg["sum"]  # 前日まで
    dayagg["cn"] = gk["count"].cumsum() - dayagg["count"]
    rr = rr.reset_index().merge(dayagg[key + ["date", "cs", "cn"]], on=key + ["date"], how="left").set_index("race_id")
    rr["b_typ"] = (rr["cs"].fillna(0) + 10 * 0.4) / (rr["cn"].fillna(0) + 10)
    df = df.merge(rr[["b", "b_typ", "me"]].rename(columns={"me": "race_mean_early"}), left_on="race_id", right_index=True, how="left")
    luck = -(df["b"] - df["b_typ"]) * (df["early_pos"] - df["race_mean_early"])  # プラス = 位置取りで得をした
    df["_luck"] = luck
    df["_fin_adj"] = df["finish_ratio"] + luck  # 運の分を戻した着順率
    by = df.sort_values(["horse_id", "date"], kind="stable")
    gh = by.groupby("horse_id")
    for c, name in [("_luck", "luck"), ("_fin_adj", "fin_adj")]:
        prev = gh[c].shift(1)
        df[f"xd_prev1_{name}"] = prev.reindex(df.index)
        df[f"xd_avg3_{name}"] = prev.groupby(by["horse_id"]).transform(lambda s: s.rolling(3, min_periods=1).mean()).reindex(df.index)
    df = df.drop(columns=["b", "b_typ", "race_mean_early", "_luck", "_fin_adj"])

    # 負荷: 出来事 = 調教 1 本（重み 1、同じ日・同じ場所の中央値より 4F が 1 秒以上速いものは「強い調教」）とレース（重み 3）
    tr = pd.concat([HF.training_table(training, "slope")[["horse_id", "date", "rel_f4"]],
                    HF.training_table(training, "wood")[["horse_id", "date", "rel_f4"]]])
    ev = pd.concat([tr.assign(w=1.0, hard=(tr["rel_f4"] <= -1.0).astype(float)),
                    pd.DataFrame({"horse_id": hid, "date": df["date"], "w": 3.0, "hard": 0.0})])
    codes = pd.Index(pd.unique(pd.concat([hid, ev["horse_id"].astype(str)])))
    ev["code"] = codes.get_indexer(ev["horse_id"].astype(str))
    ev["day"] = (ev["date"] - DAY0).dt.days
    ev = ev.sort_values(["code", "day"], kind="stable").reset_index(drop=True)
    anchor = ev.groupby("code")["day"].transform("min").to_numpy()
    ek = ev["code"].to_numpy() * 20000 + ev["day"].to_numpy()
    qc = codes.get_indexer(hid)
    qk = qc * 20000 + rday
    qa = ev.groupby("code")["day"].min().reindex(qc).fillna(0).to_numpy()
    ew, eday = ev["w"].to_numpy(), ev["day"].to_numpy()
    df["ld_fit"] = _decayed_sum(ek, eday, ew, anchor, qk, rday, qa, 42.0)
    df["ld_fat"] = _decayed_sum(ek, eday, ew, anchor, qk, rday, qa, 7.0)
    df["ld_form"] = df["ld_fit"] - df["ld_fat"]
    keys = lambda m: np.sort(ev.loc[m, "code"].to_numpy() * 20000 + ev.loc[m, "day"].to_numpy())
    trk, hk, rk = keys(ev["w"] == 1.0), keys(ev["hard"] == 1.0), keys(ev["w"] == 3.0)
    cnt = lambda ks, w: np.searchsorted(ks, qk, "left") - np.searchsorted(ks, qk - w, "left")  # [その日 − w, その日) の数
    n7, n28 = cnt(trk, 7), cnt(trk, 28)
    h7, h28 = cnt(hk, 7), cnt(hk, 28)
    df["ld_acwr"] = np.where(n28 > 0, n7 / np.where(n28 > 0, n28 / 4, 1), np.nan)
    df["ld_hard7"] = h7
    df["ld_hard_acwr"] = np.where(h28 > 0, h7 / np.where(h28 > 0, h28 / 4, 1), np.nan)
    df["ld_race90"] = cnt(rk, 90)

    # TrueSkill（初期値 25 ± 8.33）。休んだ日数に応じて不確かさを足す（1 年で 2.0）。更新はその日の全レースの後
    env = trueskill.TrueSkill(draw_probability=0.0)
    rating: dict = {}
    last_day: dict = {}
    pending: dict = {}
    cur = None
    mu_b, sg_b = np.empty(len(df)), np.empty(len(df))
    hv = hid.to_numpy()
    order = np.where(df["rank"] > 0, df["rank"], 99).astype(float) + df["umaban"].to_numpy() / 100  # 同着・中止は馬番順
    starts = np.flatnonzero(df["race_id"].ne(df["race_id"].shift()).to_numpy())
    ends = np.append(starts[1:], len(df))
    for s, e in zip(starts, ends):
        if rday[s] != cur:
            rating.update(pending)
            pending, cur = {}, rday[s]
        rs = []
        for i in range(s, e):
            m, sg = rating.get(hv[i], (25.0, 25.0 / 3))
            if hv[i] in last_day:
                sg = float(np.sqrt(sg ** 2 + 4.0 * (rday[i] - last_day[hv[i]]) / 365))
            mu_b[i], sg_b[i] = m, sg
            rs.append((env.create_rating(mu=m, sigma=sg),))
        if e - s >= 2:
            ranks = list(np.argsort(np.argsort(order[s:e])))
            for i, (nr,) in zip(range(s, e), env.rate(rs, ranks=ranks)):
                pending[hv[i]] = (nr.mu, nr.sigma)
        for i in range(s, e):
            last_day[hv[i]] = rday[i]
    df["ts_mu"], df["ts_sigma"] = mu_b, sg_b
    df["ts_cons"] = df["ts_mu"] - 3 * df["ts_sigma"]
    g = df.groupby("race_id")
    df["ts_mu_rank"] = g["ts_mu"].rank(ascending=False, method="average") / df["n_horses"]
    df["ts_sigma_gap"] = df["ts_sigma"] - g["ts_sigma"].transform("mean")

    # カルマンフィルター: 状態 = (実力, 1 走あたりの傾き)。観測 = スピード（誤差 8）。30 日あたりの揺らぎ: 実力 2、傾き 0.3
    R, QL, QS = 8.0 ** 2, 2.0 ** 2, 0.3 ** 2
    by = df.sort_values(["horse_id", "date"], kind="stable")
    sp, hh, dd = by["speed"].to_numpy(dtype=float), by["horse_id"].astype(str).to_numpy(), (by["date"] - DAY0).dt.days.to_numpy()
    lv, sl, sd = np.empty(len(by)), np.empty(len(by)), np.empty(len(by))
    prev_h = None
    x0 = x1 = p00 = p01 = p11 = 0.0
    pday = 0
    for i in range(len(by)):
        if hh[i] != prev_h:
            x0, x1, p00, p01, p11, prev_h, pday = 0.0, 0.0, 15.0 ** 2, 0.0, 1.0, hh[i], dd[i]
        else:
            q = max((dd[i] - pday) / 30, 0.5)
            x0 = x0 + x1
            p00, p01, p11 = p00 + 2 * p01 + p11 + QL * q, p01 + p11, p11 + QS * q
        lv[i], sl[i], sd[i] = x0, x1, np.sqrt(p00)  # レース前の予想（今回の結果はまだ使わない）
        if not np.isnan(sp[i]):
            s_ = p00 + R
            k0, k1 = p00 / s_, p01 / s_
            y = sp[i] - x0
            x0, x1 = x0 + k0 * y, x1 + k1 * y
            p00, p01, p11 = (1 - k0) * p00, (1 - k0) * p01, p11 - k1 * p01
        pday = dd[i]
    first_race = by.groupby("horse_id").cumcount().to_numpy() == 0
    df.loc[by.index, "kf_level"] = np.where(first_race, np.nan, lv)
    df.loc[by.index, "kf_slope"] = np.where(first_race, np.nan, sl)
    df.loc[by.index, "kf_sd"] = np.where(first_race, np.nan, sd)

    # 詰まり: 前走までの脚質（avg5_early_pos、大きいほど後ろ）と枠、頭数、先行馬の数
    closer = (df["avg5_early_pos"] - 0.5).clip(lower=0)
    dens = df["n_horses"] / 18
    df["jam_inner"] = closer * (0.5 - df["gate_pos"]).clip(lower=0) * dens * df["pp_n_front_in_race"]
    df["wide_outer"] = closer * (df["gate_pos"] - 0.5).clip(lower=0) * dens
    s = df.sort_values(["race_id", "umaban"], kind="stable")
    gs = s.groupby("race_id")
    nb = pd.concat([gs["avg5_early_pos"].shift(1), gs["avg5_early_pos"].shift(-1)], axis=1)
    df["nb_front"] = (0.5 - nb).mean(axis=1).reindex(df.index)

    # 日の長さ（時間）と 2 週間での変化。牝馬・3 歳以下との掛け合わせで 1 頭ごとの値にする
    n = df["date"].dt.dayofyear.to_numpy()
    lat = np.radians(df["place"].astype(str).map(LAT).to_numpy(dtype=float))
    dl = lambda nn: 2 * np.degrees(np.arccos(-np.tan(lat) * np.tan(np.radians(23.44 * np.sin(2 * np.pi * (284 + nn) / 365))))) / 15
    df["daylen"] = dl(n)
    df["dl_change"] = dl(n + 7) - dl(n - 7)
    fem = (df["sex"].astype(str) == "牝").astype(float)
    df["dl_fem"] = fem * (df["daylen"] - 12)
    df["dlc_fem"] = fem * df["dl_change"]
    df["dlc_young"] = (df["age"] <= 3).astype(float) * df["dl_change"]
    return df
