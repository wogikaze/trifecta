"""投票台帳（SQLite）と投票候補の管理。判定台帳の WFN 選定馬に対し、WFK の賭け金を算出して 1 レース 1 回のみ予約する。

- ``proposals(day, ledger_root, schedule)``: 当日の判定台帳（bets）から WFN の選定馬をレース単位で集約する。
- ``target_rows(report, now)``: 発走 1 分前より前のレースに属する買い目行を抽出する。
- ``reserve(connection, report, now, spec, balance)``: 資金余力（累計赤字上限 + 精算済み損益 - 未確定の投票額）から
  WFK の賭け金を計算し、上限（1 レース、1 日、累計赤字、即PAT 購入限度額）を検証したうえで orders テーブルへ予約登録する。
  未確定の投票額は全額損失として保守的に計上する。
- ``reconcile(connection, race_key, paid, returned, now)``: 即PAT の投票履歴で確定した購入額と払戻額を台帳へ記録する。
"""
from __future__ import annotations

import csv
import os
import re
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from datetime import datetime, timedelta
from itertools import groupby
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl

from trifecta.policy import wfk as K
from trifecta.policy import wfn as W

JST = ZoneInfo("Asia/Tokyo")
IPATGO_VENUES = "SAPPORO HAKODATE FUKUSHIMA NIIGATA TOKYO NAKAYAMA CHUKYO KYOTO HANSHIN KOKURA".split()


@contextmanager
def open_book(path: Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, isolation_level="IMMEDIATE")) as connection, connection:
        yield connection


def init_book(connection) -> None:
    connection.execute("""CREATE TABLE IF NOT EXISTS orders (
        race_key TEXT PRIMARY KEY, reserved INTEGER NOT NULL, post_at TEXT NOT NULL,
        paid INTEGER, returned INTEGER, reconciled_at TEXT)""")
    connection.execute("""CREATE TABLE IF NOT EXISTS submissions (
        race_key TEXT PRIMARY KEY, tickets TEXT NOT NULL, receipt_id TEXT)""")


def proposals(day: str, ledger_root: Path, schedule: dict[str, object] | None = None, mode: str = "live",
              policy_id: str = W.POLICY_ID) -> dict:
    """当日の判定台帳から選定馬（policy_id の買い目）を読み込み、レースごとの tickets（馬番、基準額、p、p_10、オッズ、EV）にまとめる。"""
    folder = Path(ledger_root) / day / "bets"
    frames = []
    for path in folder.glob(f"{day}*_N*.parquet"):
        frame = pl.read_parquet(path)
        if frame.height:
            frames.append(frame.filter((pl.col("policy_id") == policy_id) & (pl.col("bet_type") == "win")
                                       & (pl.col("mode") == mode)))
    bets = pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()
    races = []
    if bets.height:
        if bets["bet_id"].n_unique() != bets.height:
            raise ValueError("台帳に同じ買い目が複数あります")
        for (key,), group in bets.sort("post_at", "race_key", "combination").group_by("race_key", maintain_order=True):
            tickets = [{"horse": r["combination"], "yen_wfn": int(r["stake"]), "odds": float(r["odds_decision"]),
                        "ev": float(r["ev"]), "p": float(r["p"]), "p_10": float(r["p_10"])}
                       for r in group.iter_rows(named=True)]
            race = {"race_key": key, "post_at": group["post_at"][0].isoformat(), "tickets": tickets}
            if schedule is not None:
                race["n_remaining"] = K.remaining(schedule, key)
            races.append(race)
    return {"date": day, "mode": mode, "races": races}


def target_rows(report: dict, now: datetime) -> list[tuple]:
    """当日開催かつ発走 1 分前より前のレースについて、(race_key, 馬番) のリストを返す。"""
    if report["date"] != now.strftime("%Y%m%d"):
        raise ValueError("当日の台帳を指定してください")
    rows = []
    for race in report["races"]:
        post = datetime.fromisoformat(race["post_at"]).replace(tzinfo=JST)
        if now >= post - timedelta(minutes=1):
            continue
        key = race["race_key"]
        if not re.fullmatch(report["date"] + r"[0-9]{8}", key):
            raise ValueError("レースIDを確認できません")
        for ticket in race["tickets"]:
            horse = ticket["horse"]
            if not re.fullmatch(r"0[1-9]|1[0-8]", horse):
                raise ValueError(f"{key}: 馬番を確認できません")
            rows.append((key, horse))
    return rows


def limit_reason(stake: float, spent_today: float, spec: K.WFKSpec) -> str | None:
    if stake > spec.race_limit:
        return "1レースの上限"
    if spent_today + stake > spec.day_limit:
        return "1開催日の上限"
    return None


def policy_kw(spec) -> dict:
    """proposals に渡す policy_id（WFKSpec は WFN、それ以外は spec.policy_id）。"""
    return {} if isinstance(spec, K.WFKSpec) else {"policy_id": spec.policy_id}


def race_stakes(spec, tickets: list[dict], room: float, spent: float, n_remaining: int) -> list[float]:
    """1 レースの tickets の賭け金。spec が WFKSpec なら WFK、それ以外（単勝本命モデルの honmei.policy.Stake など）は spec.race_stakes(見込み, オッズ)。"""
    if isinstance(spec, K.WFKSpec):
        return list(K.race_stakes(spec, [t["p"] for t in tickets], [t["p_10"] for t in tickets], [t["odds"] for t in tickets],
                                  room=room, spent_today=spent, n_remaining=n_remaining))
    return list(spec.race_stakes([t["ev"] for t in tickets], [t["odds"] for t in tickets], room=room, spent_today=spent))


def size_tickets(race: dict, rows: list[tuple], spec, room: float, spent: float) -> list[tuple]:
    """(race_key, 馬番) のリストに賭け金を付与し、(race_key, 馬番, 円) のリストを返す（0 円の馬は除外）。"""
    by_horse = {t["horse"]: t for t in race["tickets"]}
    chosen = [by_horse[h] for _, h in rows]
    stakes = race_stakes(spec, chosen, room, spent, race.get("n_remaining", 0))
    return [(k, h, int(s)) for (k, h), s in zip(rows, stakes) if s > 0]


def balance_state(connection, day: str) -> dict:
    records = connection.execute("SELECT race_key, reserved, paid, returned FROM orders").fetchall()
    settled = sum(returned - paid for _, _, paid, returned in records if paid is not None)
    pending = sum(reserved for _, reserved, paid, _ in records if paid is None)
    spent = sum(reserved if paid is None else paid for key, reserved, paid, _ in records if key.startswith(day))
    return {"existing": {r[0] for r in records}, "settled_pnl_yen": settled, "unreconciled_yen": pending,
            "reserved_or_spent_today_yen": spent}


def reserve(connection, report: dict, now: datetime, spec: K.WFKSpec, balance: int | None = None
            ) -> tuple[list[tuple], dict, dict]:
    """各レースを 1 回のみ予約登録する。返り値: (買い目行 (race_key, 馬番, 円), 見送りレースと理由, 残高状態)。"""
    init_book(connection)
    candidates = target_rows(report, now)
    by_key = {race["race_key"]: race for race in report["races"]}
    connection.execute("BEGIN IMMEDIATE")
    st = balance_state(connection, report["date"])
    settled, pending, spent = st["settled_pnl_yen"], st["unreconciled_yen"], st["reserved_or_spent_today_yen"]
    output, skipped = [], {}
    for key, rows in groupby(candidates, key=lambda row: row[0]):
        rows = list(rows)
        if key in st["existing"]:
            skipped[key] = "出力済み"
            continue
        try:
            tickets = size_tickets(by_key[key], rows, spec, spec.start_loss_limit + settled - pending, spent)
        except (KeyError, ValueError) as exc:
            skipped[key] = f"賭け金を決められない: {exc}"
            continue
        stake = sum(t[2] for t in tickets)
        reason = "賭け金0円" if not tickets else limit_reason(stake, spent, spec)
        if reason is None and settled - pending - stake < -spec.start_loss_limit:
            reason = "開始時からの累計赤字の上限"
        if reason is None and balance is not None and stake > balance:
            reason = "即PATの購入限度額"
        if reason:
            skipped[key] = reason
            continue
        connection.execute("INSERT INTO orders (race_key, reserved, post_at) VALUES (?, ?, ?)",
                           (key, stake, by_key[key]["post_at"]))
        pending += stake
        spent += stake
        output.extend(tickets)
    return output, skipped, {"settled_pnl_yen": settled, "unreconciled_yen": pending, "reserved_or_spent_today_yen": spent}


def reconcile(connection, race_key: str, paid: int, returned: int, now: datetime) -> None:
    """即PAT の投票履歴で確認した購入額および払戻・返還合計額を台帳へ記録する。"""
    if not re.fullmatch(r"[0-9]{16}", race_key) or paid < 0 or paid % 100 or returned < 0 or (not paid and returned):
        raise ValueError("レースIDと実際の購入・払戻額を確認してください")
    connection.execute("BEGIN IMMEDIATE")
    record = connection.execute("SELECT reserved, paid, post_at FROM orders WHERE race_key = ?", (race_key,)).fetchone()
    if record is None or record[1] is not None or paid > record[0]:
        raise ValueError("未精算の出力記録がないか、購入額が予約額を超えています")
    if now <= datetime.fromisoformat(record[2]).replace(tzinfo=JST):
        raise ValueError("発走後に即PATの投票履歴を確認してから記録してください")
    connection.execute("UPDATE orders SET paid = ?, returned = ?, reconciled_at = ? WHERE race_key = ?",
                       (paid, returned, now.isoformat(), race_key))


def ipatgo_rows(rows: list[tuple]) -> list[tuple]:
    """(race_key, 馬番, 円) を IPATGO の投票 CSV 行（日付, 競馬場, レース番号, TANSYO, NORMAL, "", 馬番, 円）へ変換する。"""
    output = []
    for key, horse, stake in rows:
        venue, race = int(key[8:10]), int(key[-2:])
        if not (1 <= venue <= len(IPATGO_VENUES) and 1 <= race <= 12):
            raise ValueError(f"{key}: 競馬場またはレース番号を確認できません")
        output.append((key[:8], IPATGO_VENUES[venue - 1], race, "TANSYO", "NORMAL", "", horse, stake))
    return output


def publish_csv(path: Path, rows: list[tuple]) -> None:
    """IPATGO 用の投票 CSV（cp932）を書き終えてからアトミックに配置する（書き込み途中のファイルが読まれないようにする）。"""
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        temp = Path(directory) / path.name
        with temp.open("w", encoding="cp932", newline="") as file:
            csv.writer(file).writerows(ipatgo_rows(rows))
        os.link(temp, path)
