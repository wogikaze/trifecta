"""勝率モデルに足す列（trifecta/winprob）の単体テスト: その日より前の値だけを使うこと、物差しの計算。"""
import numpy as np
import pandas as pd

from trifecta.winprob import evaluate, extra


def test_corr_seq_uses_only_earlier_days():
    key = pd.DataFrame({"date": pd.to_datetime(["2020-01-01", "2020-02-01", "2020-02-01", "2020-03-01"]),
                        "race_id": ["r1", "r2", "r3", "r4"], "horse_id": ["h", "h", "g", "h"]})
    x = extra._corr_seq(key, np.array([10.0, 20.0, 5.0, 30.0]), "v")
    assert np.isnan(x.loc[0, "v_prev1"])                                # 初めてのレースは値なし
    assert x.loc[1, "v_prev1"] == 10.0                                  # 同じ日の自分の値（20）は入らない
    assert x.loc[3, "v_prev1"] == 20.0 and np.isclose(x.loc[3, "v_avg5"], 15.0) and x.loc[3, "v_best5"] == 20.0
    assert np.isnan(x.loc[2, "v_prev1"])                                # 別の馬の値は入らない


def test_decayed_sum_counts_only_before_the_day():
    ev_key = np.array([0 * 20000 + 10, 0 * 20000 + 20])
    ev_day, ev_w, anchor = np.array([10, 20]), np.array([1.0, 3.0]), np.array([10, 10])
    q_key, q_day, q_anchor = np.array([0 * 20000 + 20, 0 * 20000 + 27]), np.array([20, 27]), np.array([10, 10])
    s = extra._decayed_sum(ev_key, ev_day, ev_w, anchor, q_key, q_day, q_anchor, 7.0)
    assert np.isclose(s[0], np.exp(-10 / 7))                            # 20 日目の出来事（同じ日）は入らない
    assert np.isclose(s[1], np.exp(-17 / 7) + 3 * np.exp(-7 / 7))


def test_fit_ab_recovers_market_weight():
    rng = np.random.default_rng(0)
    n_race, n = 3000, 10
    lm, lq, y = [], [], []
    for _ in range(n_race):
        m = rng.dirichlet(np.ones(n) * 2)
        q = rng.dirichlet(np.ones(n) * 2)
        p = m ** 1.0 * q ** 0.3
        p /= p.sum()
        w = np.zeros(n)
        w[rng.choice(n, p=p)] = 1
        lm.append(np.log(m))
        lq.append(np.log(q))
        y.append(w)
    starts = np.arange(0, n_race * n, n)
    a, b, _ = evaluate.fit_ab(np.concatenate(lm), np.concatenate(lq), np.concatenate(y), starts)
    assert abs(a - 0.3) < 0.08 and abs(b - 1.0) < 0.1
