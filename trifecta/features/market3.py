"""決定時刻（発走 10 分前）の馬連・複勝のオッズから逆算した各馬の強さ market_v3。1 行 = 1 レースの 1 馬番。

market_v1 の ``mk_q_vs_win`` は馬連の確率を馬ごとに足しただけの周辺確率だった。
周辺確率は「2 着以内に来る確率」に近く、勝つ強さそのものではない。
ここでは割引つき Harville（``betting/combos.py`` と同じ式）を逆に解く。

    馬連: 強さ s（合計 1）から作った馬連の確率 Q_ij(s) が、オッズから作った確率 q_ij ∝ 1/o_ij に
          最も近くなる s を、レースごとに KL(q‖Q) の最小化で求める（Fisher スコアリング）。
    複勝: Harville の「k 着以内の確率」が、複勝オッズから作った確率（合計 k）に一致する s を反復で求める。

使う発表は ``announced_at <= post_at − N 分``（N = 10・30）のものだけ。
馬連のスナップショットは snap の名前に頼らず、announced_at を予定の発走時刻と比べて捨てる。
γ（2・3 着の割引）は定数で、betting-policies 実験が train の着順から当てはめた市場の値を丸めたもの。

    quinella_pairs(data_dir) -> 10・30 分前の馬連の組番ごとの 1/オッズ
    fit_quinella(q) -> 1 つの頭数のレースをまとめて当てはめる
    fit_place(target, k) -> 同じく複勝
    build_v3(snap, pairs) -> 特徴量（列は FEATURES3）
    load_market_v3(data_dir) -> キャッシュつきで build_v3 まで

決定時刻は ``decision_minutes``（既定 10）で変えられる。10 のときの出力はこれまでと同じ。
N < 10 のときは「10 分前」の列が N 分前の値になり（馬連は ``features_market.quinella_rows`` が選ぶ、
``announced_at <= post_at − N 分`` の最後のスナップショット）、10 分前との差の列（FEATURES3_LATE）が加わる。
30 分前の列はそのまま。キャッシュは ``market_v3_n<N>.parquet``。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from trifecta.features.market import DECISION_MIN, _derived, cache_name, late_features, quinella_rows, snap_minutes, snapshots
from trifecta.features.market_odds import DATA_DIR

VERSION3 = "market_v3"
SNAPS3 = (10, 30)  # 分。先頭が決定時刻
G2, G3 = 0.86, 0.76  # 2・3 着の割引（betting-policies の market_train: 0.859・0.757 を丸めた定数）
Q_ITERS = 25  # 馬連の当てはめの反復の上限
Q_TOL = 1e-7  # 勾配の最大絶対値がこれ未満なら収束
PL_ITERS = 60  # 複勝の当てはめの反復の上限
PL_STEP = 0.7  # 複勝の反復の歩幅（logit の差に掛ける）
PL_CLIP = (1e-5, 0.95)  # 複勝の確率の目標の範囲（上限を超える人気馬は上限に止め、残りを他の馬に配る）
PLACE_K3_MIN, PLACE_K2_MIN = 8, 5  # 複勝が 3 着まで・2 着までになる頭数の下限
BATCH = 1500  # 1 度に当てはめるレース数（メモリ: BATCH × n³ × 8 バイト）
EPS = 1e-300

FEATURES3: dict[str, str] = {
    "mk3_q_log_s": "10 分前の馬連から逆算した強さ s の対数",
    "mk3_q_s_vs_win": "log(s / 単勝の比例正規化確率)（10 分前）",
    "mk3_q_s_rank": "s のレース内順位（1 が最も強い）",
    "mk3_q_s_vs_marg": "log(s / 馬連の周辺確率)（逆算で周辺確率からどれだけ動いたか）",
    "mk3_q_log_s_30": "30 分前の馬連から逆算した強さの対数",
    "mk3_q_s_vs_win_30": "30 分前の log(s / 単勝の比例正規化確率)",
    "mk3_q_ds30": "log(10 分前の s / 30 分前の s)",
    "mk3_q_dvs_win30": "10 分前と 30 分前の q_s_vs_win の差",
    "mk3_q_resid": "その馬を含む組番の Σ q log(q/Q) / Σ q（当てはめの残差。馬連がその馬について Harville と食い違う度合い）",
    "mk3_q_absdev": "その馬を含む組番の Σ|q − Q| / Σ q",
    "mk3_q_partner": "相手の log s の平均の、実際（q の重み）− 当てはめ（Q の重み）。正なら強い馬との組が多く買われている",
    "mk3_q_kl": "レース全体の KL(q‖Q)（10 分前、レース単位）",
    "mk3_pl_s_vs_win": "log(10 分前の複勝から逆算した強さ / 単勝の比例正規化確率)",
    "mk3_pl_s_vs_q": "log(複勝から逆算した強さ / 馬連から逆算した強さ)（10 分前）",
    "mk3_pl_s_vs_win_30": "30 分前の log(複勝から逆算した強さ / 単勝の比例正規化確率)",
    "mk3_pl_ds30": "log(10 分前の複勝から逆算した強さ / 30 分前)",
}

# 決定時刻が 10 分前より後のときだけある列
FEATURES3_LATE: dict[str, str] = {
    "mk3_q_ds10": "log(N 分前の s / 10 分前の s)（N < 10 のとき）",
    "mk3_q_dvs_win10": "N 分前と 10 分前の q_s_vs_win の差（N < 10 のとき）",
    "mk3_pl_ds10": "log(N 分前の複勝から逆算した強さ / 10 分前)（N < 10 のとき）",
}


# --- 割引つき Harville（頭数ごとにまとめて計算。配列は [レース, 馬]） ---------------------------------

def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _exacta(theta: np.ndarray, g2: float):
    """馬単の確率 E[r, i, j] = s_i t_j / (1 − t_i)（t = s^g2 を正規化、対角は 0）。"""
    s, t = _softmax(theta), _softmax(g2 * theta)
    E = s[:, :, None] * t[:, None, :] / np.clip(1.0 - t, 1e-12, None)[:, :, None]
    i = np.arange(theta.shape[1])
    E[:, i, i] = 0.0
    return s, t, E


def _q_loss(q: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """−Σ_{i<j} q log Q（q・Q は対称な [r, i, j]、対角 0）。"""
    return -0.5 * np.sum(q * np.log(np.clip(Q, EPS, None)), axis=(1, 2))


def fit_quinella(q: np.ndarray, g2: float = G2, iters: int = Q_ITERS, tol: float = Q_TOL) -> dict[str, np.ndarray]:
    """馬連の確率 q[r, i, j]（対称、対角 0、Σ_{i<j} = 1）に Harville の馬連を当てはめる。

    θ（s = softmax θ）について −Σ q log Q(θ) を Fisher スコアリング（Levenberg 型の減衰つき）で最小化する。
    返り値: theta, s, Q（当てはめた馬連の確率）, kl, converged。
    """
    R, n = q.shape[:2]
    eye = np.eye(n)
    marg = q.sum(axis=2) / 2.0
    theta = np.log(np.clip(marg, 1e-12, None))
    theta -= theta.mean(axis=1, keepdims=True)
    lam = np.full(R, 1e-6)
    s, t, E = _exacta(theta, g2)
    Q = E + E.transpose(0, 2, 1)
    loss = _q_loss(q, Q)
    conv = np.zeros(R, dtype=bool)
    for _ in range(iters):
        # 勾配: ∂L/∂E_ij = −q_ij / Q_ij
        GE = -q / np.clip(Q, EPS, None) * E
        A, B = GE.sum(axis=2), GE.sum(axis=1)
        c = t / np.clip(1.0 - t, 1e-12, None)
        BC = B + A * c
        grad = (A - s * A.sum(axis=1, keepdims=True)) + g2 * (BC - t * BC.sum(axis=1, keepdims=True))
        conv = np.abs(grad).max(axis=1) < tol
        if conv.all():
            break
        # Fisher 情報: Σ_{i<j} (∂Q_ij/∂θ)(∂Q_ij/∂θ)ᵀ / Q_ij
        # ∂E_ij/∂θ_k = E_ij [(δ_ik − s_k) + g2 (δ_jk − t_k) + g2 c_i (δ_ik − t_k)]
        J = E[:, :, :, None] * (eye[None, :, None, :] * (1.0 + g2 * c)[:, :, None, None]
                                + g2 * eye[None, None, :, :]
                                - s[:, None, None, :]
                                - g2 * t[:, None, None, :] * (1.0 + c)[:, :, None, None])
        dQ = J + J.transpose(0, 2, 1, 3)
        X = (dQ / np.sqrt(np.clip(Q, EPS, None))[:, :, :, None]).reshape(R, n * n, n)
        H = 0.5 * X.transpose(0, 2, 1) @ X
        d = np.einsum("rii->ri", H)
        # θ に定数を足しても変わらないので、その向きを 11ᵀ で埋める
        Hd = H + (lam[:, None] * (d + 1e-12))[:, :, None] * eye[None] + 1.0 / n
        step = np.linalg.solve(Hd, -grad[:, :, None])[:, :, 0]
        step -= step.mean(axis=1, keepdims=True)
        th2 = theta + np.where(conv[:, None], 0.0, step)
        s2, t2, E2 = _exacta(th2, g2)
        Q2 = E2 + E2.transpose(0, 2, 1)
        loss2 = _q_loss(q, Q2)
        ok = (loss2 <= loss + 1e-14) & np.isfinite(loss2)
        lam = np.where(ok, np.maximum(lam / 10.0, 1e-9), lam * 100.0)
        m = ok[:, None]
        theta, s, t = np.where(m, th2, theta), np.where(m, s2, s), np.where(m, t2, t)
        E, Q = np.where(m[:, :, None], E2, E), np.where(m[:, :, None], Q2, Q)
        loss = np.where(ok, loss2, loss)
    ent = 0.5 * np.sum(np.where(q > 0, q * np.log(np.clip(q, EPS, None)), 0.0), axis=(1, 2))
    return {"theta": theta, "s": s, "Q": Q, "kl": ent + loss, "converged": conv}


def harville_place(theta: np.ndarray, k: int, g2: float = G2, g3: float = G3) -> np.ndarray:
    """k 着以内（k = 2・3）に入る確率 [r, i]。"""
    s, t2, E = _exacta(theta, g2)
    top = s + E.sum(axis=1)
    if k == 3:
        t3 = _softmax(g3 * theta)
        W = E / np.clip(1.0 - t3[:, :, None] - t3[:, None, :], 1e-12, None)  # 対角は E = 0 なので 0
        top = top + t3 * (W.sum(axis=(1, 2))[:, None] - W.sum(axis=2) - W.sum(axis=1))
    return top


def fit_place(target: np.ndarray, k: int, g2: float = G2, g3: float = G3, iters: int = PL_ITERS,
              step: float = PL_STEP) -> dict[str, np.ndarray]:
    """k 着以内の確率 target[r, i]（合計 k）に一致する強さを、θ += step × (logit 目標 − logit 現在) の反復で求める。"""
    lg = lambda p: np.log(p) - np.log1p(-p)  # noqa: E731
    tg = np.clip(target, *PL_CLIP)
    theta = np.log(tg)
    theta -= theta.mean(axis=1, keepdims=True)
    for _ in range(iters):
        p = np.clip(harville_place(theta, k, g2, g3), 1e-12, 1 - 1e-12)
        theta = theta + step * (lg(tg) - lg(p))
        theta -= theta.mean(axis=1, keepdims=True)
    p = harville_place(theta, k, g2, g3)
    return {"theta": theta, "s": _softmax(theta), "err": np.abs(p - tg).max(axis=1)}


def place_target(v: np.ndarray, k: int, cap: float = PL_CLIP[1]) -> np.ndarray:
    """1/複勝オッズ v[r, i] を、合計 k・各馬 cap 以下の確率にする。

    単に k / Σv を掛けると、複勝オッズが下限（1.1 倍など）に張り付いた人気馬で 1 を超える。
    超えた馬を cap に止め、残りの確率を他の馬に比例で配る（c を Σ min(c v, cap) = k になるように決める）。
    """
    c = k / v.sum(axis=1, keepdims=True)
    for _ in range(v.shape[1]):
        capped = c * v >= cap
        c2 = (k - cap * capped.sum(axis=1, keepdims=True)) / np.clip(np.where(capped, 0.0, v).sum(axis=1, keepdims=True),
                                                                   1e-300, None)
        if np.allclose(c2, c, rtol=1e-13, atol=0.0):
            break
        c = c2
    return np.minimum(c * v, cap)


# --- データの読み込みと特徴量 ------------------------------------------------------------------------

def snaps3(decision_minutes: int = DECISION_MIN) -> tuple[int, ...]:
    """当てはめる時点（分）。先頭が決定時刻。10 のときは SNAPS3、N < 10 のときは (N, 30, 10)。"""
    n = snap_minutes(decision_minutes)[0]
    return SNAPS3 if n == SNAPS3[0] else (n, *SNAPS3[1:], SNAPS3[0])


def quinella_pairs(data_dir: Path = DATA_DIR, snaps=SNAPS3, decision_minutes: int = DECISION_MIN) -> pl.DataFrame:
    """列: race_key, snap（分）, a, b, w = 1/オッズ。発表が発走 snap 分前より後の行は捨てる。"""
    n = snap_minutes(decision_minutes)[0]
    if n != DECISION_MIN:
        sn = snaps3(n)
        return (quinella_rows(data_dir, n, tuple(sn[1:]))
                .select("race_key", "snap", pl.col("a").cast(pl.Int16), pl.col("b").cast(pl.Int16),
                        w=1.0 / pl.col("odds")))
    post = pl.scan_parquet(data_dir / "races.parquet").select("race_key", "post_at")
    return (pl.scan_parquet(data_dir / "odds_ts_quinella_snap" / "**" / "*.parquet", hive_partitioning=True)
            .filter(pl.col("snap").is_in([str(s) for s in snaps]) & (pl.col("status") == "ok") & (pl.col("odds") > 0))
            .select("race_key", "announced_at", "a", "b", "odds", snap=pl.col("snap").cast(pl.Int32))
            .join(post, on="race_key", how="inner")
            # snap の名前を信じず、発表の時刻で確かめる（決定時刻より後の発表はここで落ちる）
            .filter(pl.col("announced_at") <= pl.col("post_at") - pl.duration(minutes=pl.col("snap")))
            .select("race_key", "snap", pl.col("a").cast(pl.Int16), pl.col("b").cast(pl.Int16), w=1.0 / pl.col("odds"))
            .collect())


def _fit_pairs(pairs: pl.DataFrame) -> pl.DataFrame:
    """（レース, snap）ごとに馬連を当てはめる。列: race_key, snap, umaban, s, marg, resid, absdev, partner, kl。"""
    cols = {"s": pl.Float64, "marg": pl.Float64, "resid": pl.Float64, "absdev": pl.Float64, "partner": pl.Float64,
            "kl": pl.Float64}
    if pairs.height == 0:
        return pl.DataFrame(schema={"race_key": pl.String, "snap": pl.Int32, "umaban": pl.Int16, **cols})
    key = ["race_key", "snap"]
    horses = (pl.concat([pairs.select(*key, umaban="a"), pairs.select(*key, umaban="b")]).unique()
              .sort(*key, "umaban")
              .with_columns(pos=pl.col("umaban").cum_count().over(key) - 1, n=pl.len().over(key)))
    groups = horses.group_by(key, maintain_order=True).agg(n=pl.col("n").first()).with_row_index("g")
    p = (pairs.join(horses.select(*key, a="umaban", ia="pos"), on=[*key, "a"])
         .join(horses.select(*key, b="umaban", ib="pos"), on=[*key, "b"])
         .join(groups, on=key))
    g_p, ia, ib, n_p = (p[c].to_numpy().astype(np.int64) for c in ("g", "ia", "ib", "n"))
    w = p["w"].to_numpy()
    n_g = groups["n"].to_numpy().astype(np.int64)
    start = np.concatenate([[0], np.cumsum(n_g)[:-1]])  # horses の行番号 = start[g] + pos
    out = {c: np.full(horses.height, np.nan) for c in cols}
    for n in np.unique(n_g):
        if n < 3:  # 2 頭では組番が 1 つで、強さが決まらない
            continue
        gs = np.flatnonzero(n_g == n)
        local = np.full(len(n_g), -1)
        local[gs] = np.arange(len(gs))
        sel = n_p == n
        q = np.zeros((len(gs), n, n))
        q[local[g_p[sel]], ia[sel], ib[sel]] = w[sel]
        q = q + q.transpose(0, 2, 1)
        q /= q.sum(axis=(1, 2), keepdims=True) / 2.0
        for b0 in range(0, len(gs), BATCH):
            qb = q[b0:b0 + BATCH]
            f = fit_quinella(qb)
            Q, s = f["Q"], f["s"]
            qs = qb.sum(axis=2)
            ls = np.log(np.clip(s, 1e-300, None))
            ratio = np.where(qb > 0, qb * (np.log(np.clip(qb, EPS, None)) - np.log(np.clip(Q, EPS, None))), 0.0)
            rows = (start[gs[b0:b0 + BATCH]][:, None] + np.arange(n)[None, :]).ravel()
            vals = {"s": s, "marg": qs / 2.0, "resid": ratio.sum(axis=2) / qs,
                    "absdev": np.abs(qb - Q).sum(axis=2) / qs,
                    "partner": (qb @ ls[:, :, None])[:, :, 0] / qs
                    - (Q @ ls[:, :, None])[:, :, 0] / np.clip(Q.sum(axis=2), EPS, None),
                    "kl": np.repeat(f["kl"][:, None], n, axis=1)}
            for c, v in vals.items():
                out[c][rows] = v.ravel()
    return horses.select(*key, "umaban").with_columns(**{c: pl.Series(v) for c, v in out.items()})


def _fit_place_snap(snap: pl.DataFrame, tag: str) -> pl.DataFrame:
    """複勝オッズ（下限と上限の中点）から作った確率に Harville の k 着以内の確率を合わせる。列: race_key, umaban, s_pl。"""
    lo_c, hi_c = f"place_odds_min_{tag}", f"place_odds_max_{tag}"
    d = (snap.select("race_key", "umaban", lo_c, hi_c)
         .filter((pl.col(lo_c) > 0) & (pl.col(hi_c) > 0))
         .sort("race_key", "umaban")
         .with_columns(n=pl.len().over("race_key"), v=2.0 / (pl.col(lo_c) + pl.col(hi_c))))
    n_all, v_all = d["n"].to_numpy().astype(np.int64), d["v"].to_numpy()
    out = np.full(d.height, np.nan)
    for n in np.unique(n_all):
        if n < PLACE_K2_MIN:
            continue
        k = 3 if n >= PLACE_K3_MIN else 2
        rows = np.flatnonzero(n_all == n).reshape(-1, n)  # レースで並べてあるので n 行ずつが 1 レース
        v = v_all[rows]
        f = fit_place(place_target(v, k), k)
        out[rows.ravel()] = f["s"].ravel()
    return d.select("race_key", "umaban").with_columns(s_pl=pl.Series(out))


def build_v3(snap: pl.DataFrame, pairs: pl.DataFrame, decision_minutes: int = DECISION_MIN) -> pl.DataFrame:
    """snap は features_market.snapshots() の出力、pairs は quinella_pairs() の出力（同じ decision_minutes で作る）。"""
    lo = lambda c: pl.col(c).log()  # noqa: E731
    tags = tuple(str(s) for s in snaps3(decision_minutes))  # 決定時刻、30 分前（、N < 10 なら 10 分前）
    t0, t1 = tags[:2]
    late = late_features(decision_minutes, FEATURES3_LATE)
    fq = _fit_pairs(pairs)
    d = snap.select("race_key", "umaban", *[f"win_odds_{t}" for t in tags])
    for tag in tags:
        x = fq.filter(pl.col("snap") == int(tag)).drop("snap")
        d = d.join(x.rename({c: f"{c}_{tag}" for c in x.columns if c not in ("race_key", "umaban")}),
                   on=["race_key", "umaban"], how="left")
        d = d.join(_fit_place_snap(snap, tag).rename({"s_pl": f"s_pl_{tag}"}), on=["race_key", "umaban"], how="left")
    inv = lambda tag: 1.0 / pl.col(f"win_odds_{tag}")  # noqa: E731
    d = d.with_columns(**{f"_pp_{t}": inv(t) / inv(t).sum().over("race_key") for t in tags})
    out = d.select(
        "race_key", "umaban",
        mk3_q_log_s=lo(f"s_{t0}"),
        mk3_q_s_vs_win=lo(f"s_{t0}") - lo(f"_pp_{t0}"),
        mk3_q_s_rank=pl.col(f"s_{t0}").rank("min", descending=True).over("race_key").cast(pl.Float64),
        mk3_q_s_vs_marg=lo(f"s_{t0}") - lo(f"marg_{t0}"),
        mk3_q_log_s_30=lo(f"s_{t1}"),
        mk3_q_s_vs_win_30=lo(f"s_{t1}") - lo(f"_pp_{t1}"),
        mk3_q_ds30=lo(f"s_{t0}") - lo(f"s_{t1}"),
        mk3_q_dvs_win30=(lo(f"s_{t0}") - lo(f"_pp_{t0}")) - (lo(f"s_{t1}") - lo(f"_pp_{t1}")),
        mk3_q_resid=pl.col(f"resid_{t0}"),
        mk3_q_absdev=pl.col(f"absdev_{t0}"),
        mk3_q_partner=pl.col(f"partner_{t0}"),
        mk3_q_kl=pl.col(f"kl_{t0}"),
        mk3_pl_s_vs_win=lo(f"s_pl_{t0}") - lo(f"_pp_{t0}"),
        mk3_pl_s_vs_q=lo(f"s_pl_{t0}") - lo(f"s_{t0}"),
        mk3_pl_s_vs_win_30=lo(f"s_pl_{t1}") - lo(f"_pp_{t1}"),
        mk3_pl_ds30=lo(f"s_pl_{t0}") - lo(f"s_pl_{t1}"),
        **{c: e for c, e in {
            "mk3_q_ds10": lo(f"s_{t0}") - lo("s_10"),
            "mk3_q_dvs_win10": (lo(f"s_{t0}") - lo(f"_pp_{t0}")) - (lo("s_10") - lo("_pp_10")),
            "mk3_pl_ds10": lo(f"s_pl_{t0}") - lo("s_pl_10"),
        }.items() if c in late},
    )
    return out.with_columns([pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).alias(c)
                             for c in [*FEATURES3, *late]])


def load_market_v3(data_dir: Path = DATA_DIR, refresh: bool = False,
                   decision_minutes: int = DECISION_MIN) -> pl.DataFrame:
    data_dir = Path(data_dir)
    out = _derived(data_dir) / cache_name(VERSION3, decision_minutes)
    srcs = [data_dir / "races.parquet", *(data_dir / "odds_ts_win").glob("year=*/*.parquet"),
            *(data_dir / "odds_ts_quinella_snap").glob("year=*/*.parquet")]
    if not refresh and out.exists() and out.stat().st_mtime >= max(p.stat().st_mtime for p in srcs):
        return pl.read_parquet(out)
    df = build_v3(snapshots(data_dir, decision_minutes), quinella_pairs(data_dir, decision_minutes=decision_minutes),
                  decision_minutes)
    df.write_parquet(out)
    return df
