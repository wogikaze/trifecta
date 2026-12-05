"""買い目選定（WFN）、賭け金計算（WFK）、払戻計算（payout）の単体テスト。期待値は実投票で稼働中の移植元コードの出力に基づく。"""
import numpy as np
import pytest

from trifecta import config as C
from trifecta.policy import payout as PY
from trifecta.policy import wfk as K
from trifecta.policy import wfn as W

O = np.array([2.4, 5.6, 8.1, 15.0, 32.5, 70.2])
F = np.array([0.05, 0.12, -0.03, 0.21, 0.4, -0.2])
CFG = C.load()


def test_residual_ev():
    ev, p, po = W.residual_ev(O, F)
    np.testing.assert_allclose(ev, [1.1693955129091755, 1.2541862547170615, 1.0794881133576442, 1.3722983468879613,
                                    1.6594512238399783, 0.910726141173853], rtol=1e-12)
    np.testing.assert_allclose(p, [0.4872481303788232, 0.2239618311994753, 0.133270137451561, 0.09148655645919741,
                                   0.051060037656614723, 0.01297330685432839], rtol=1e-12)
    np.testing.assert_allclose(ev, p * O, rtol=1e-12)          # EV = p · O
    assert abs(p.sum() - 1) < 1e-12 and abs(po.sum() - 1) < 1e-12


def test_kelly_stakes():
    ev, _, _ = W.residual_ev(O, F)
    w, st = W.kelly_stakes(ev, O, 1e6, 0.1, 100)
    np.testing.assert_allclose(st, [12000, 5500, 1100, 2600, 2000, -200])


def test_marketless_keep_uses_normalized_probs():
    po = np.array([0.5, 0.3, 0.2])
    # 合計が 1 でない確率を渡しても、内部で正規化してから比較されることを確認
    keep = W.marketless_keep(np.array([1.0, 0.9, 0.1]) * 3, np.array([0.5, 0.2, 0.3]), po, -0.3, 0.0)
    a_nomkt = np.log(np.array([1.0, 0.9, 0.1]) / 2.0) - np.log(po)
    a_naive = np.log(np.array([0.5, 0.2, 0.3])) - np.log(po)
    np.testing.assert_array_equal(keep, (a_nomkt > -0.3) & (a_naive <= 0.0))


def test_select_applies_threshold_filter_and_unit():
    sp = W.WFNSpec.from_cfg(CFG)
    s = W.select(O, F, np.full(6, 1 / 6), np.full(6, 1 / 6), sp)
    ev = s["ev"]
    keep = W.marketless_keep(np.full(6, 1 / 6), np.full(6, 1 / 6), s["p_o"], sp.nomkt_gt, sp.naive_le)
    assert (s["sel"] <= ((ev > sp.ev_gt) & keep)).all()
    assert (s["stake_wfn"][s["sel"]] >= sp.unit).all()


def test_drift_delta():
    spec = K.WFKSpec.from_cfg(CFG)
    _, p, po = W.residual_ev(O, F)
    np.testing.assert_allclose(spec.drift.delta(p, po, O),
                               [-0.05358768792352303, -0.09917271100723636, -0.07793855389372, -0.0752462631274727,
                                -0.017807456818277546, 0.23529320397253567], rtol=1e-12)


@pytest.mark.parametrize("room,spent,n_rem,expected", [
    (30000, 0, 24, [2600, 1000, 0, 600, 600, 100]),
    (180000, 5000, 3, [5200, 2000, 0, 1300, 1200, 100]),
    (500000, 19000, 10, [500, 200, 0, 100, 100, 0]),     # 当日の残り上限 1,000 円に収まるよう縮小
    (-100, 0, 5, [0, 0, 0, 0, 0, 0]),                     # 資金余力がない場合は購入しない
])
def test_race_stakes(room, spent, n_rem, expected):
    spec = K.WFKSpec.from_cfg(CFG)
    _, p, po = W.residual_ev(O, F)
    st = K.race_stakes(spec, p, po, O, room=room, spent_today=spent, n_remaining=n_rem)
    np.testing.assert_array_equal(st, expected)
    assert st.sum() <= spec.race_limit and spent + st.sum() <= spec.day_limit
    assert (st % spec.unit == 0).all()


def test_race_stakes_rejects_bad_inputs():
    spec = K.WFKSpec.from_cfg(CFG)
    with pytest.raises(ValueError):
        K.race_stakes(spec, [0.5], [0.5], [1.0], room=30000, spent_today=0, n_remaining=1)
    with pytest.raises(ValueError):
        K.race_stakes(spec, [0.5], [0.5], [3.0], room=30000, spent_today=0, n_remaining=0)


def test_remaining():
    sched = {"a": 3, "b": 1, "c": 2}
    assert K.remaining(sched, "b") == 3 and K.remaining(sched, "a") == 1 and K.remaining(sched, "x") == 0


def test_effective_pay():
    out = PY.effective_pay(np.array([3.4, 0, 12.5]), np.array([1000, 500, 200]), np.array([1700, 1700, 200]),
                           np.array([5e7, 5e7, 1e6]), np.array([1, 1, 2]), np.array([0.2, 0.2, 0.2]))
    np.testing.assert_allclose(out, [3.3998266147377474, 0.0, 12.424844720496894], rtol=1e-12)
