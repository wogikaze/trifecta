"""組の確率の部品（trifecta/pairs）の式・買い目・生データの読み取りの単体テスト。"""
import numpy as np

from trifecta import config as C
from trifecta import paths
from trifecta.pairs import data, engine, policy

CFG = C.load(paths.ROOT / "configs" / "pairs.yaml")
POL = policy.Policy.from_cfg(CFG, {"lambda": [0.8, 0.68], "mix_w": [0.78, 0.24]})


def test_shift_to_sum_hits_target():
    raw = np.array([-1.0, 0.0, 0.5, 2.0, -3.0])
    for k in (2, 3):
        assert np.isclose(engine.shift_to_sum(raw, k).sum(), k, atol=1e-6)


def test_tensor_is_a_distribution_with_win_margin():
    pv = np.array([0.4, 0.3, 0.2, 0.1])
    T = engine.tensor(pv, 0.8, 0.68)
    assert np.isclose(T.sum(), 1.0)
    assert np.allclose(T.sum(axis=(1, 2)), pv)
    assert T[0, 0, 1] == 0 and T[0, 1, 1] == 0 and T[1, 0, 1] == 0      # 同じ馬は 2 つの着に入らない


def test_rake_tensor_matches_top2_top3():
    pv = np.array([0.4, 0.3, 0.2, 0.1])
    p2 = np.array([0.6, 0.6, 0.5, 0.3])
    p3 = np.array([0.8, 0.8, 0.8, 0.6])
    T = engine.rake_tensor(engine.tensor(pv, 0.8, 0.68), pv, p2, p3, iters=200)
    assert np.allclose(T.sum(axis=(1, 2)), pv, atol=1e-3)
    assert np.allclose(T.sum(axis=(1, 2)) + T.sum(axis=(0, 2)), p2, atol=1e-3)
    assert np.allclose(T.sum(axis=(1, 2)) + T.sum(axis=(0, 2)) + T.sum(axis=(0, 1)), p3, atol=1e-3)


def test_pair_and_wide_matrix():
    T = engine.tensor(np.array([0.4, 0.3, 0.2, 0.1]), 1.0, 1.0)
    Q, W = engine.pair_matrix(T), engine.wide_matrix(T)
    assert np.isclose(np.triu(Q, 1).sum(), 1.0)                         # 馬連の全組で 1
    assert np.isclose(np.triu(W, 1).sum(), 3.0)                         # ワイドは 1 レース 3 組が当たる


def test_frame_of_jra_rule():
    assert list(engine.frame_of(np.arange(1, 9), 8)) == list(range(1, 9))
    assert list(engine.frame_of(np.arange(1, 17), 16)) == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8]
    assert list(engine.frame_of(np.arange(1, 13), 12)) == [1, 2, 3, 4, 5, 5, 6, 6, 7, 7, 8, 8]
    assert list(engine.frame_of(np.arange(1, 19), 18)) == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 7, 8, 8, 8]
    assert list(engine.frame_of(np.arange(1, 18), 17)) == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 8]


def test_fit_mix_recovers_weights():
    rng = np.random.default_rng(0)
    races = []
    for _ in range(400):
        f = rng.dirichlet(np.ones(28))
        m = rng.dirichlet(np.ones(28))
        p = engine.mix_probs(f, m, (0.7, 0.3))
        races.append((f, m, int(rng.choice(28, p=p))))
    w = engine.fit_mix(races)
    assert abs(w[0] - 0.7) < 0.15 and abs(w[1] - 0.3) < 0.15


def _race(n: int = 10):
    um = np.arange(1, n + 1)
    p1 = np.linspace(2, 1, n)
    p1 = p1 / p1.sum()
    p2 = engine.shift_to_sum(np.log(p1 * 2 / (1 - p1 * 2 + 1e-9)), 2)
    p3 = engine.shift_to_sum(np.log(p1 * 3 / (1 - p1 * 3 + 1e-9)), 3)
    ii, jj = np.triu_indices(n, 1)
    return um, p1, p2, p3, ii, jj


def test_select_umaren_threshold_and_cap():
    um, p1, p2, p3, ii, jj = _race()
    pol = policy.Policy((0.8, 0.68), (1.0, 0.0), 1.2, 1e9, 1.2, 1e9, 9)  # 市場の重み 0 = F だけ
    q = engine.f_pairs(p1, p2, p3, pol.lam)
    odds = np.full(len(q), 1.0)                                         # ほかの組は期待値 1 未満
    odds[0], odds[1] = 1.3 / q[0], 1.1 / q[1]                           # 期待値 1.3（買う）・1.1（買わない）
    t = policy.select(um, p1, p2, p3, odds, {}, 0, pol)
    assert [x["combo"] for x in t] == [f"{um[ii[0]]:02d}-{um[jj[0]]:02d}"] and t[0]["bet"] == "馬連"
    assert np.isclose(t[0]["ev"], 1.3)
    capped = policy.Policy(pol.lam, pol.mix_w, 1.2, odds[0] * 0.99, 1.2, 1e9, 9)
    assert policy.select(um, p1, p2, p3, odds, {}, 0, capped) == []     # オッズの上限を超える組は買わない


def test_select_switch_merge_and_waku_p():
    um, p1, p2, p3, ii, jj = _race(10)                                  # 10 頭: 1〜6 番は 1 頭枠、7・8 番が 7 枠、9・10 番が 8 枠
    pol = policy.Policy((0.8, 0.68), (1.0, 0.0), 1.2, 1e9, 1.2, 1e9, 9)  # 上限なし・市場の重み 0
    q = engine.f_pairs(p1, p2, p3, pol.lam)
    k1 = int(np.flatnonzero((um[ii] == 1) & (um[jj] == 7))[0])          # 1-7 と 1-8 はどちらも枠 1-7
    k2 = int(np.flatnonzero((um[ii] == 1) & (um[jj] == 8))[0])
    k3 = int(np.flatnonzero((um[ii] == 2) & (um[jj] == 3))[0])          # 1 頭枠どうし: 枠 2-3 の確率 = 組 2-3 の確率
    odds = np.full(len(q), 1.0)                                         # ほかの組は期待値 1 未満で買わない
    odds[k1], odds[k2] = 1.5 / q[k1], 1.5 / q[k2]
    waku = {(1, 7): 1.6 / (q[k1] + q[k2]), (2, 3): 1.25 / q[k3]}
    t = policy.select(um, p1, p2, p3, odds, waku, 10, pol)
    sw = [x for x in t if x["strategy"] == "umaren_p"]
    assert len(sw) == 1 and sw[0]["bet"] == "枠連" and sw[0]["combo"] == "01-07" and sw[0]["orig"] == "01-07 / 01-08"
    assert np.isclose(sw[0]["ev"], 1.6)
    wp = {x["combo"]: x for x in t if x["strategy"] == "waku_p"}
    assert wp["01-07"]["dup"] is True                                   # 枠連振替と同じ組は印つき
    assert wp["02-03"]["dup"] is False and np.isclose(wp["02-03"]["ev"], 1.25)
    p8 = [x[:8] / x[:8].sum() * s for x, s in ((p1, 1), (p2, 2), (p3, 3))]
    t8 = policy.select(um[:8], *p8, np.full(28, 100.0), waku, 8, pol)
    assert t8 and all(x["bet"] == "馬連" for x in t8)                   # 登録 8 頭以下は枠連にしない


def _o1(odds_waku: dict, kind: bytes, hhmm: bytes, n_reg: int = 10) -> bytes:
    ln = bytearray(b" " * 960)
    ln[0:3] = b"O1" + kind
    ln[11:27] = b"2026" + b"1212" + b"05" + b"05" + b"04" + b"11"
    ln[27:35] = b"1212" + hhmm
    ln[35:37] = f"{n_reg:02d}".encode()
    for i, ((a, b), o) in enumerate(odds_waku.items()):
        ln[603 + 9 * i: 612 + 9 * i] = f"{a}{b}{int(o * 10):05d}01".encode()
    return bytes(ln)


def test_waku_m5_rows_picks_6min_announcement():
    lines = [_o1({(1, 2): 9.9}, b"1", b"1520"), _o1({(1, 2): 12.3}, b"1", b"1534"), _o1({(1, 2): 15.0}, b"1", b"1539"),
             _o1({(1, 2): 16.0}, b"3", b"1540")]
    rows = data.waku_m5_rows(lines)
    assert rows == [{"race_id": rows[0]["race_id"], "a": 1, "b": 2, "odds": 12.3, "n_reg": 10}]


def test_payout_rows_reads_umaren_and_waku():
    ln = bytearray(b" " * 717)
    ln[0:2] = b"HR"
    ln[11:27] = b"2026" + b"1212" + b"05" + b"05" + b"04" + b"11"
    ln[206:219] = b"37" + b"000001230" + b"05"
    ln[245:261] = b"0108" + b"000004560" + b"012"
    rows = data.payout_rows(bytes(ln))
    assert {(r["bet"], r["a"], r["b"], r["pay"]) for r in rows} == {("枠連", 3, 7, 1230), ("馬連", 1, 8, 4560)}
