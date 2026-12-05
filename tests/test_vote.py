"""投票台帳（予約、上限チェック、精算）および IPATGO 連携フォーマットの単体テスト。"""
from datetime import datetime, timedelta

import pytest

from trifecta import config as C
from trifecta.policy import wfk as K
from trifecta.vote import book as B
from trifecta.vote import history as H
from trifecta.vote import ipatgo as IG

SPEC = K.WFKSpec.from_cfg(C.load())
DAY = "20261206"
NOW = datetime(2026, 12, 6, 10, 0, tzinfo=B.JST)


def report(post_min=20, n_remaining=12, odds=(4.0, 9.0)):
    post = (NOW + timedelta(minutes=post_min)).replace(tzinfo=None).isoformat()
    tickets = [{"horse": "03", "yen_wfn": 1000, "odds": odds[0], "ev": 1.3, "p": 0.33, "p_10": 0.25},
               {"horse": "07", "yen_wfn": 500, "odds": odds[1], "ev": 1.2, "p": 0.13, "p_10": 0.11}]
    return {"date": DAY, "mode": "live", "races": [{"race_key": f"{DAY}05050101", "post_at": post, "tickets": tickets,
                                                     "n_remaining": n_remaining}]}


def test_target_rows_skips_races_too_close_to_post():
    assert B.target_rows(report(post_min=20), NOW) == [(f"{DAY}05050101", "03"), (f"{DAY}05050101", "07")]
    assert B.target_rows(report(post_min=1), NOW) == []


def test_reserve_once_and_respects_room(tmp_path):
    book = tmp_path / "b.sqlite3"
    with B.open_book(book) as c:
        rows, skipped, st = B.reserve(c, report(), NOW, SPEC)
    assert rows and all(s % 100 == 0 and s > 0 for _, _, s in rows)
    assert sum(s for *_, s in rows) <= SPEC.race_limit
    with B.open_book(book) as c:
        rows2, skipped2, _ = B.reserve(c, report(), NOW, SPEC)
    assert rows2 == [] and skipped2 == {f"{DAY}05050101": "出力済み"}


def test_reserve_skips_when_over_purchase_limit(tmp_path):
    with B.open_book(tmp_path / "b.sqlite3") as c:
        rows, skipped, _ = B.reserve(c, report(), NOW, SPEC, balance=100)
    assert rows == [] and skipped[f"{DAY}05050101"] == "即PATの購入限度額"


def test_reconcile_after_post(tmp_path):
    book = tmp_path / "b.sqlite3"
    with B.open_book(book) as c:
        rows, _, _ = B.reserve(c, report(), NOW, SPEC)
    paid = sum(s for *_, s in rows)
    with pytest.raises(ValueError):
        with B.open_book(book) as c:
            B.reconcile(c, f"{DAY}05050101", paid, 0, NOW)             # 発走前は精算記録できない
    with B.open_book(book) as c:
        B.reconcile(c, f"{DAY}05050101", paid, 2500, NOW + timedelta(hours=1))
        st = B.balance_state(c, DAY)
    assert st["settled_pnl_yen"] == 2500 - paid and st["unreconciled_yen"] == 0


def test_ipatgo_rows():
    assert B.ipatgo_rows([("2026120605050111", "03", 1200)]) == [("20261206", "TOKYO", 11, "TANSYO", "NORMAL", "", "03", 1200)]
    with pytest.raises(ValueError):
        B.ipatgo_rows([("2026120611050111", "03", 100)])


def test_read_credentials(tmp_path):
    p = tmp_path / ".env"
    p.write_text("INET-ID: AB12CD34\n加入者番号=12345678\n暗証番号 1234\nP-ARS番号：5678\n", encoding="utf-8")
    assert IG.read_credentials(p) == ["AB12CD34", "12345678", "1234", "5678"]
    p.write_text("INET-ID: AB12CD34\n", encoding="utf-8")
    with pytest.raises(ValueError):
        IG.read_credentials(p)


def test_match_receipt():
    receipts = [["JRA", "0001", "x", "2", "0"]]
    results = [["0001", "x", "東京(日)11R", "単勝", "03", "1", "1,200", "5"],
               ["0001", "x", "東京(日)11R", "単勝", "07", "1", "300", "6"]]
    paid, returned = H.match_receipt(receipts, results, "0001", "2026120605050111", [("03", 1200), ("07", 300)])
    assert paid == 1500 and returned == 0
    with pytest.raises(ValueError):
        H.match_receipt(receipts, results, "0001", "2026120605050111", [("03", 1200)])
