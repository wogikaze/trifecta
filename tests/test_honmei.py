"""単勝本命モデル（trifecta/honmei）の判定・金額・時系列オッズの取り出し・投票台帳とのつなぎの単体テスト。"""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from trifecta import config as C
from trifecta import paths
from trifecta.honmei import odds, policy, source
from trifecta.honmei.model import race_softmax
from trifecta.vote import book as B

CFG = C.load(paths.ROOT / "configs" / "honmei.yaml")
POL = policy.Policy.from_cfg(CFG)
STAKE = policy.Stake.from_cfg(CFG)


def test_race_softmax_sums_to_one_per_race():
    p = race_softmax(np.array([0.0, 1.0, 2.0, 0.5, 0.5]), np.array([0, 3]))
    assert np.allclose([p[:3].sum(), p[3:].sum()], 1.0)
    assert np.allclose(p[3:], 0.5)


def test_select_zero_f_is_market_times_shrink():
    o = np.array([2.0, 4.0, 8.0, 16.0])
    s = policy.select(np.zeros(4), o, POL)
    assert np.allclose(s["p"], s["p_m5"]) and np.allclose(s["ev"], POL.shrink)
    assert not s["sel"].any()                       # f = 0 なら見込み 0.8 で買わない


def test_select_band_and_threshold():
    o = np.array([2.0, 4.0, 8.0, 12.0])
    f = np.array([0.0, 0.6, 0.6, 0.9])
    s = policy.select(f, o, POL)
    ev = s["p"] / s["p_m5"] * POL.shrink
    assert np.allclose(s["ev"], ev)
    want = (o >= POL.odds_lo) & (o < POL.odds_hi) & (ev >= POL.ev_ge)
    assert (s["sel"] == want).all() and not s["sel"][0] and not s["sel"][3]   # 2 倍・12 倍は帯の外


def test_select_rejects_missing_odds():
    with pytest.raises(ValueError):
        policy.select(np.zeros(2), np.array([3.0, np.nan]), POL)


def test_stake_kelly_rounding_and_minimum():
    room = STAKE.start_loss_limit
    yen = STAKE.race_stakes([1.3, 1.21], [4.0, 9.5], room=room, spent_today=0)
    k = np.array([0.3 / 3.0, 0.21 / 8.5])
    want = np.maximum(np.round(STAKE.stake_frac * room * k / 100) * 100, 100)
    assert (yen == want).all()


def test_stake_grows_with_bank_but_not_below_start():
    lo = STAKE.race_stakes([1.5], [4.0], room=STAKE.start_loss_limit * 0.5, spent_today=0)
    base = STAKE.race_stakes([1.5], [4.0], room=STAKE.start_loss_limit, spent_today=0)
    hi = STAKE.race_stakes([1.5], [4.0], room=STAKE.start_loss_limit * 2, spent_today=0)
    assert lo[0] == base[0] and hi[0] > base[0]     # 減っても元の資金で計算（上限は今の資金）、増えたら増やす


def test_stake_caps():
    yen = STAKE.race_stakes([3.0, 3.0, 3.0], [3.0, 3.5, 4.0], room=10_000_000, spent_today=0)
    assert yen.sum() <= STAKE.race_limit and (yen % 100 == 0).all()
    left = STAKE.race_stakes([3.0, 3.0], [3.0, 3.5], room=10_000_000, spent_today=STAKE.day_limit - 500)
    assert left.sum() <= 500


def test_book_uses_honmei_stake_and_policy_id(tmp_path):
    now = datetime(2026, 12, 6, 10, 0, tzinfo=B.JST)
    post = (now + timedelta(minutes=5)).replace(tzinfo=None).isoformat()
    rep = {"date": "20261206", "mode": "live", "races": [{"race_key": "2026120605050101", "post_at": post, "n_remaining": 0,
           "tickets": [{"horse": "03", "yen_wfn": 100, "odds": 4.0, "ev": 1.3, "p": 0.27, "p_10": 0.2}]}]}
    with B.open_book(tmp_path / "b.sqlite3") as c:
        rows, skipped, _ = B.reserve(c, rep, now, STAKE)
    want = STAKE.race_stakes([1.3], [4.0], room=STAKE.start_loss_limit, spent_today=0)[0]
    assert rows == [("2026120605050101", "03", int(want))] and not skipped
    assert B.policy_kw(STAKE) == {"policy_id": policy.POLICY_ID}


def test_race_key16_roundtrip():
    line = b"SE7" + b"20261205" + b"2026" + b"1206" + b"05" + b"05" + b"02" + b"11"
    d, rid = source.key(line)
    assert rid == "05265211"                        # 場 2 + 年 2 + 回 1 + 日目 1（16 進）+ R 2
    assert source.race_key16(d, rid) == "2026120605050211"


def _o1(kubun: str, mmddhhmm: str, odds_by_umaban: dict[int, float]) -> bytes:
    head = b"O1" + kubun.encode() + b"20261206" + b"2026" + b"1206" + b"05" + b"05" + b"02" + b"11" + mmddhhmm.encode()
    head = head.ljust(43, b"0")
    body = b"".join(f"{u:02d}{int(o * 10):04d}{i + 1:02d}".encode() for i, (u, o) in enumerate(sorted(odds_by_umaban.items())))
    ln = (head + body).ljust(927, b" ") + b"00000012345"
    return ln


def test_win_rows_picks_m5_from_live_captures():
    post = datetime(2026, 12, 6, 15, 45)
    lines = [_o1("1", "12061520", {1: 5.0, 2: 3.0}), _o1("1", "12061539", {1: 4.0, 2: 3.5}),
             _o1("1", "12061539", {1: 4.0, 2: 3.5}),          # 同じ発表を 2 回記録
             _o1("1", "12061544", {1: 3.0, 2: 4.0})]          # 1 分前の発表は使わない
    rows = {r["umaban"]: r for r in odds.win_rows(odds._sorted_unique(lines), post)}
    assert rows[1]["odds_m5"] == 4.0 and rows[2]["odds_m5"] == 3.5
    assert rows[1]["odds_m10"] == 5.0 and pd.Timestamp(rows[1]["time_m5"]) == pd.Timestamp("2026-12-06 15:39")
