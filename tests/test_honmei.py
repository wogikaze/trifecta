"""単勝本命モデル（trifecta/honmei）の判定・金額・時系列オッズの取り出し・投票台帳とのつなぎの単体テスト。"""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from trifecta import config as C
from trifecta import paths
from trifecta.honmei import odds, policy, source, stats, surprise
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


def test_sorted_unique_keeps_both_o1_and_o2():
    """同一発表時刻の O1（単勝）と O2（馬連）を _sorted_unique に渡しても O2 が落ちない。"""
    o1 = _o1("1", "12061539", {1: 4.0, 2: 3.5})
    o2 = b"O2120261206202612060505021112061539".ljust(2040, b" ")
    out = odds._sorted_unique([o1, o2, o1, o2])
    assert [ln[:2] for ln in out] == [b"O1", b"O2"]


def test_parse_win_accepts_both_lf_and_crlf(tmp_path):
    """0B41 ファイルが LF 改行（jv_timeseries.py）でも CRLF 改行でも同様に読める。"""
    rec = [_o1("1", "12061539", {1: 4.0, 2: 3.5}), _o1("3", "12061545", {1: 3.8, 2: 3.6})]
    p_lf = tmp_path / "lf.txt"
    p_crlf = tmp_path / "crlf.txt"
    p_lf.write_bytes(b"\n".join(rec) + b"\n")
    p_crlf.write_bytes(b"\r\n".join(rec) + b"\r\n")
    r_lf = {r["umaban"]: r["odds_m5"] for r in odds.parse_win(p_lf)}
    r_crlf = {r["umaban"]: r["odds_m5"] for r in odds.parse_win(p_crlf)}
    assert r_lf == r_crlf == {1: 4.0, 2: 3.5}


def test_read_se_filters_non_jra_and_cancelled(tmp_path):
    """非 JRA 競馬場コードと中止区分（SE9）が read_se で除外される。"""
    def _se(kubun: str, made: str, ymd: str, jyo: str, uma: str, hid: str) -> bytes:
        buf = bytearray(b" " * 560)
        buf[0:3] = f"SE{kubun}".encode()
        buf[3:11] = made.encode()
        buf[11:19] = ymd.encode()
        buf[19:21] = jyo.encode()
        buf[21:27] = b"010704"
        buf[28:30] = uma.encode()
        buf[30:40] = f"20{hid}".encode()
        buf[78:79] = b"1"
        buf[82:84] = b"03"
        buf[84:85] = b"1"
        buf[288:291] = b"550"
        return bytes(buf)

    p = tmp_path / "race.txt"
    p.write_bytes(b"\n".join([
        _se("7", "20260110", "20260110", "05", "01", "23100001"),  # JRA 有効
        _se("9", "20260110", "20260110", "05", "02", "23100002"),  # JRA 中止
        _se("7", "20260110", "20260110", "45", "01", "23100003"),  # 地方競馬（非 JRA）
    ]) + b"\n")
    se, _ = source.read_se([p])
    assert len(se) == 1 and se.iloc[0]["horse_id"] == "23100001"


def test_surprise_simulate_append_invariant():
    """末尾に未来レースを追加しても（同じ頭数・異なる頭数のいずれでも）過去レースの surprise が完全に一致する。"""
    past = pd.DataFrame([
        {"race_id": "05251101", "umaban": 1, "pred": 0.5, "rank_ok": 2, "field": 3},
        {"race_id": "05251101", "umaban": 2, "pred": 0.3, "rank_ok": 1, "field": 3},
        {"race_id": "05251101", "umaban": 3, "pred": 0.2, "rank_ok": 3, "field": 3},
        {"race_id": "05251102", "umaban": 1, "pred": 0.4, "rank_ok": 1, "field": 4},
        {"race_id": "05251102", "umaban": 2, "pred": 0.3, "rank_ok": 2, "field": 4},
        {"race_id": "05251102", "umaban": 3, "pred": 0.2, "rank_ok": 4, "field": 4},
        {"race_id": "05251102", "umaban": 4, "pred": 0.1, "rank_ok": 3, "field": 4},
    ])
    future = pd.DataFrame([
        {"race_id": "05251100", "umaban": 1, "pred": 0.6, "rank_ok": 1, "field": 3},
        {"race_id": "05251100", "umaban": 2, "pred": 0.25, "rank_ok": 2, "field": 3},
        {"race_id": "05251100", "umaban": 3, "pred": 0.15, "rank_ok": 3, "field": 3},
        {"race_id": "05261211", "umaban": 1, "pred": 0.5, "rank_ok": 2, "field": 2},
        {"race_id": "05261211", "umaban": 2, "pred": 0.5, "rank_ok": 1, "field": 2},
    ])
    res_past = surprise.simulate(past, seed=0, n_sim=500).sort_values(["race_id", "umaban"]).reset_index(drop=True)
    combined = pd.concat([past, future], ignore_index=True).sample(frac=1.0, random_state=7)
    res_all = surprise.simulate(combined, seed=0, n_sim=500)
    res_sub = res_all[res_all["race_id"].isin(past["race_id"])].sort_values(["race_id", "umaban"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(res_past, res_sub, check_exact=True)


def test_stats_prob_calibration_and_betting():
    """stats モジュールの確率評価・購入対象較正・開催日ブロック CI・DD・連敗数が正しく動く。"""
    rows = []
    dates = pd.date_range("2025-01-05", periods=20, freq="7D")
    for idx, dt in enumerate(dates):
        rid = f"0525{idx:04d}"
        win_u = 1 if idx % 3 == 0 else 2
        for u, o5, of, p_val, sel in [
            (1, 4.0, 3.6, 0.32, True),
            (2, 2.0, 2.1, 0.48, False),
            (3, 6.0, 6.0, 0.20, False),
        ]:
            inv = 1 / o5
            rows.append({
                "date": dt, "start": "1530", "race_id": rid, "umaban": u, "period": "2025-01-01〜2026-01-01",
                "win": int(u == win_u), "win_odds": of, "odds_m5": o5, "pool_final": 100000.0,
                "f": 0.2 if u == 1 else -0.1, "p_m5": inv / (1 / 4.0 + 1 / 2.0 + 1 / 6.0),
                "p": p_val, "ev": 1.25 if sel else 0.8, "sel": sel,
                "yen": 200.0 if sel else np.nan, "ret_yen": (200.0 * of if u == win_u else 0.0) if sel else np.nan,
            })
    df = pd.DataFrame(rows)
    pm = stats.prob_metrics(df, n_boot=500, seed=0)
    assert pm["n_races"] == 20 and pm["n_days"] == 20
    assert pm["model"]["logloss"] > 0 and pm["final"]["brier"] > 0
    assert pm["delta_vs_m5"]["ci95"][0] <= pm["delta_vs_m5"]["delta"] <= pm["delta_vs_m5"]["ci95"][1]
    cal = stats.selected_calibration(df)
    assert cal["overall"]["n"] == 20 and cal["overall"]["hits"] == 7
    assert np.isclose(cal["overall"]["odds_ratio_median"], 0.9)
    bm = stats.betting_metrics(df, n_boot=500, seed=0)
    assert bm["bets"] == 20 and bm["hits"] == 7
    assert bm["max_losing_streak"] == 2
    assert bm["max_drawdown_yen"] >= 200
    assert bm["roi_ci95"][0] <= bm["roi"] <= bm["roi_ci95"][1]
    assert 0.0 <= bm["p_value_gt100"] <= 1.0
