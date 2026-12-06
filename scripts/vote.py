"""即PAT（IPATGO 経由）による自動投票 CLI。判定台帳の WFN 選定馬を WFK で算出した賭け金で購入する。

    uv run python scripts/vote.py preview 20261206                         # 当日の買い目候補と現在の資金余力に基づく賭け金を確認（投票なし）
    uv run python scripts/vote.py check --exe <ipatgo.exe> --env-file <認証>  # 即PAT の購入状況および投票履歴の照会テスト
    uv run python scripts/vote.py run --exe <ipatgo.exe> --env-file <認証>    # 本人の端末から自動投票を起動（プロンプトで START を入力）
    uv run python scripts/vote.py run ... --unattended                      # 事前承認済みの設定で対話入力なしに起動（常駐サービス用）
    uv run python scripts/vote.py reconcile <race_key> <購入円> <払戻円>      # 目視で確認した投票結果を投票台帳へ手動記録

投票上限（1 レース、1 日、開始時点からの累計赤字）は configs の limits で定義する。投票台帳の保存先は <TRIFECTA_STATE>/vote_book.sqlite3。
"""
from __future__ import annotations

import argparse
import configparser
import fcntl
import json
import sqlite3
import time
from datetime import datetime

from trifecta import config as C
from trifecta import paths
from trifecta.jvdata.layout import load_layouts
from trifecta.live import parse as P
from trifecta.policy import wfk as K
from trifecta.vote import book as B
from trifecta.vote import ipatgo as IG

BOOK = paths.STATE / "vote_book.sqlite3"
LEDGER = paths.STATE / "ledger"


def setup(cfg: dict):
    """設定ごとの賭け金の決まりと台帳の場所。configs に state: {ledger, vote_book} があればそれを使う（単勝本命モデルは別の台帳）。"""
    global BOOK, LEDGER
    st = cfg.get("state", {})
    BOOK = paths.STATE / st.get("vote_book", "vote_book.sqlite3")
    LEDGER = paths.STATE / st.get("ledger", "ledger")
    if "wfk" in cfg.get("policy", {}):
        return K.WFKSpec.from_cfg(cfg)
    from trifecta.honmei.policy import Stake
    return Stake.from_cfg(cfg)


class Schedule:
    """出走表（0B15）から取得した race_key と発走時刻の対応表。最新ファイルが更新されたときのみ再読み込みする。"""

    def __init__(self):
        self.key, self.value, self.layouts = None, {}, None

    def __call__(self, day: str) -> dict:
        root = paths.RAW / "realtime" / P.CARD_SPEC / day
        files = sorted(root.glob(f"{day}_*.txt")) if root.is_dir() else []
        key = (day, str(files[-1]), files[-1].stat().st_mtime_ns) if files else (day, None, None)
        if key != self.key:
            if files and self.layouts is None:
                self.layouts = load_layouts(paths.SPEC)
            self.key, self.value = key, K.day_schedule(root, day, self.layouts) if files else {}
        return self.value


def cmd_preview(a, spec) -> None:
    sched = Schedule()
    report = B.proposals(a.date, LEDGER, sched(a.date), **B.policy_kw(spec))
    with B.open_book(BOOK) as connection:
        B.init_book(connection)
        st = B.balance_state(connection, a.date)
        connection.rollback()
    room = spec.start_loss_limit + st["settled_pnl_yen"] - st["unreconciled_yen"]
    for race in report["races"]:
        try:
            stakes = B.race_stakes(spec, race["tickets"], room, st["reserved_or_spent_today_yen"], race.get("n_remaining", 0))
            for t, s in zip(race["tickets"], stakes):
                t["yen_wfk_now"] = int(s)
        except ValueError as exc:
            race["error"] = str(exc)
    st.pop("existing")
    print(json.dumps({**report, "balance": {**st, "room_yen": room}}, ensure_ascii=False, indent=1, default=str))


def cmd_reconcile(a, spec) -> None:
    with B.open_book(BOOK) as connection:
        B.reconcile(connection, a.race_key, int(a.paid), int(a.returned), datetime.now(B.JST))
    print("確認済みの投票結果を記録しました")


def cmd_check(a, spec) -> None:
    api = IG.Ipatgo(a.exe, IG.read_credentials(a.env_file))
    day = datetime.now(B.JST).strftime("%Y%m%d")
    api.status(day)
    api.history(day)
    print("即PATの購入状況・履歴を照会できました")


def cmd_run(a, spec) -> None:
    api = IG.Ipatgo(a.exe, IG.read_credentials(a.env_file))
    if not a.unattended and input("本人の即PATで自動投票を開始する場合は START と入力してください: ") != "START":
        return
    BOOK.parent.mkdir(parents=True, exist_ok=True)
    sched = Schedule()
    with (BOOK.parent / "vote.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print("起動しました。対象の買い目が出るまで待機します。", flush=True)
        while True:
            IG.run_once(api, LEDGER, BOOK, spec, sched, datetime.now(B.JST))
            time.sleep(12)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("preview")
    s.add_argument("date")
    s = sub.add_parser("reconcile")
    s.add_argument("race_key")
    s.add_argument("paid")
    s.add_argument("returned")
    for name in ("check", "run"):
        s = sub.add_parser(name)
        s.add_argument("--exe", type=IG.Path, required=True)
        s.add_argument("--env-file", type=IG.Path, required=True)
        if name == "run":
            s.add_argument("--unattended", action="store_true", help="事前承認済みの設定で対話入力なしに自動投票を起動する")
    a = ap.parse_args()
    spec = setup(C.load(a.config))
    try:
        {"preview": cmd_preview, "reconcile": cmd_reconcile, "check": cmd_check, "run": cmd_run}[a.cmd](a, spec)
    except KeyboardInterrupt:
        print("停止しました。受付未確認の買い目は再送されません。")
    except RuntimeError as exc:
        ap.exit(1, f"{exc}\n")
    except (ValueError, OSError, KeyError, sqlite3.Error, configparser.Error) as exc:
        # IPATGO の例外メッセージには認証情報の引数が含まれる可能性があるため、詳細は出力しない
        ap.exit(1, f"照会または台帳の照合に失敗しました（{type(exc).__name__}）。自動送信は停止しています。\n")


if __name__ == "__main__":
    main()
