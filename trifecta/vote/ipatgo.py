"""IPATGO 経由の即PAT 自動投票モジュール。会員本人の端末（WSL）から本人の即PAT 口座で単勝馬券を購入する。

ポーリングループ（12 秒間隔）の処理手順:
1. 当日の判定台帳から WFN 選定馬を読み込む（未予約のレースのみ対象）。
2. 未精算の注文がある場合は IPATGO の投票履歴と照合し、確定した払戻額を投票台帳へ記録する。
   受付番号が未確認の注文や前開催日の未精算分が残っている場合は安全のため停止する（手動で確認する）。
3. 発走 1 分前より前のレースを 1 件選び、WFK で賭け金を算出して上限・購入限度額を検証したうえで予約・送信する。
4. 送信後に投票履歴を再取得し、新しい受付番号がちょうど 1 件追加され、内容が予約と完全一致することを検証する。一致しない場合は再送せず停止する。

認証情報（INET-ID、加入者番号、暗証番号、P-ARS番号）は --env-file で指定した外部ファイルから読み込み、リポジトリやログには出力しない。
"""
from __future__ import annotations

import configparser
import json
import re
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

from trifecta.policy import wfk as K

from . import book as B
from . import notify as NT
from .history import match_receipt, number, read_csv

JST = B.JST
CREDENTIAL_FIELDS = (
    ("INET-ID", r"[A-Za-z0-9]{8}"),
    ("加入者番号", r"[0-9]{8}"),
    ("暗証番号", r"[0-9]{4}"),
    ("P-ARS番号", r"[0-9]{4}"),
)


def read_credentials(path: Path) -> list[str]:
    fields = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        for label, pattern in CREDENTIAL_FIELDS:
            match = re.fullmatch(rf"\s*{re.escape(label)}\s*[:：=]?\s*({pattern})\s*", line)
            if match:
                if label in fields:
                    raise ValueError("認証情報の項目が重複しています")
                fields[label] = match[1]
    if len(fields) != len(CREDENTIAL_FIELDS):
        raise ValueError("認証情報の4項目を確認してください")
    return [fields[label] for label, _ in CREDENTIAL_FIELDS]


def fingerprint(path: Path):
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_mtime_ns, stat.st_size


class Ipatgo:
    def __init__(self, exe: Path, credentials: list[str]):
        self.exe = exe.resolve(strict=True)
        self.credentials = credentials

    def call(self, command: str, *args) -> int:
        try:
            return subprocess.run([str(self.exe), command, *self.credentials, *args], cwd=self.exe.parent,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=25).returncode
        except (OSError, subprocess.TimeoutExpired):
            raise RuntimeError("IPATGOの応答を確認できません") from None

    def status(self, day: str) -> tuple[int, int]:
        path = self.exe.with_name("stat.ini")
        before = fingerprint(path)
        if self.call("stat") != 0 or fingerprint(path) in (None, before):
            raise RuntimeError("購入状況を照会できません")
        cfg = configparser.ConfigParser()
        cfg.read(path, encoding="utf-8-sig")
        stat = cfg["stat"]
        if stat["date"].replace("/", "") != day:
            raise RuntimeError("購入状況の照会日が一致しません")
        return number(stat["limit_vote_amount"]), number(stat["limit_vote_count"])

    def history(self, day: str):
        log = self.exe.with_name(f"{day}.log")
        paths = [self.exe.with_name(name) for name in ("receipt.csv", "result.csv")]
        before = [fingerprint(path) for path in (*paths, log)]
        code = self.call("history")
        after = [fingerprint(path) for path in (*paths, log)]
        if code == 0 and all(new is not None and new != old for old, new in zip(before[:2], after[:2])):
            return tuple(read_csv(path) for path in paths)
        if code == 1 and after[2] is not None and after[2] != before[2]:
            raw = log.read_bytes()
            marker = "投票履歴がありません"
            if any(marker in raw.decode(encoding, errors="ignore").splitlines()[-1]
                   for encoding in ("utf-8", "cp932") if raw):
                return [], []
        raise RuntimeError("当日の投票履歴を確認できません")

    def submit(self, rows: list[tuple]) -> int:
        with tempfile.TemporaryDirectory(dir=self.exe.parent) as directory:
            path = Path(directory) / "race.csv"
            B.publish_csv(path, rows)
            winpath = subprocess.check_output(["wslpath", "-w", str(path)], text=True).strip()
            return self.call("file", winpath)


def receipt_ids(history) -> set[str]:
    receipts, _ = history
    ids = [row[1] for row in receipts if len(row) == 5 and row[0] == "JRA"]
    if len(ids) != len(set(ids)) or any(not re.fullmatch(r"[0-9]+", value) for value in ids):
        raise RuntimeError("受付番号を一意に確認できません")
    return set(ids)


def pending_orders(book: Path) -> list[tuple]:
    with B.open_book(book) as connection:
        B.init_book(connection)
        return connection.execute("""
            SELECT orders.race_key, submissions.tickets, submissions.receipt_id
            FROM orders LEFT JOIN submissions USING (race_key)
            WHERE orders.paid IS NULL ORDER BY orders.race_key""").fetchall()


def check_pending(book: Path, history, records, now: datetime) -> None:
    for race, tickets, receipt in records:
        if not receipt:
            raise RuntimeError(f"{race}: 受付結果が未確認です。自動送信を停止しました")
        if not race.startswith(now.strftime("%Y%m%d")):
            raise RuntimeError(f"{race}: 前開催日の未精算分を確認してください")
        expected = [tuple(ticket) for ticket in json.loads(tickets)]
        paid, returned = match_receipt(*history, receipt, race, expected)
        if returned is not None:
            with B.open_book(book) as connection:
                B.reconcile(connection, race, paid, returned, now)
            NT.result(race, paid, returned)


def run_once(api: Ipatgo, ledger_root: Path, book: Path, spec: K.WFKSpec, schedule, now: datetime) -> None:
    day = now.strftime("%Y%m%d")
    report = B.proposals(day, ledger_root, schedule(day), **B.policy_kw(spec))
    pending = pending_orders(book)
    if any(not receipt or not race.startswith(day) for race, _, receipt in pending):
        check_pending(book, ([], []), pending, now)
    with B.open_book(book) as connection:
        B.init_book(connection)
        existing = {row[0] for row in connection.execute("SELECT race_key FROM orders")}
    report["races"] = [row for row in report["races"] if row["race_key"] not in existing]
    candidates = B.target_rows(report, now)
    if not candidates and not pending:
        return
    history = api.history(day)
    check_pending(book, history, pending, now)
    if not candidates:
        return
    receipt_before = receipt_ids(history)
    balance, count = api.status(day)
    reserved: list[tuple] = []
    race_report: dict = {}
    race = ""
    tickets: list[tuple] = []
    for candidate in report["races"]:
        race = candidate["race_key"]
        race_report = {**report, "races": [candidate]}
        rows = B.target_rows(race_report, datetime.now(JST))
        if not rows or count < len(rows):
            continue
        with B.open_book(book) as connection:
            reserved, _, _ = B.reserve(connection, race_report, datetime.now(JST), spec, balance)
            if not reserved:
                continue
            tickets = [(h, s) for _, h, s in reserved]
            connection.execute("INSERT INTO submissions (race_key, tickets) VALUES (?, ?)", (race, json.dumps(tickets)))
        break
    if not reserved:
        return
    if not B.target_rows(race_report, datetime.now(JST)):
        raise RuntimeError(f"{race}: 締切までに送信できなかったため停止しました")
    api.submit(reserved)
    new_receipts: set[str] = set()
    for attempt in range(3):
        if attempt:
            time.sleep(2)
        try:
            history = api.history(day)
            new_receipts = receipt_ids(history) - receipt_before
        except RuntimeError:
            continue
        if new_receipts:
            break
    if len(new_receipts) != 1:
        raise RuntimeError(f"{race}: 受付番号を確認できません。再送せず停止しました")
    receipt = new_receipts.pop()
    match_receipt(*history, receipt, race, tickets)
    with B.open_book(book) as connection:
        connection.execute("UPDATE submissions SET receipt_id = ? WHERE race_key = ?", (receipt, race))
    print(f"{race}: 受付を照合しました", flush=True)
    NT.purchase(race, reserved)
