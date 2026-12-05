"""自動投票の Discord 通知（任意）。環境変数 TRIFECTA_DISCORD_WEBHOOK が設定されている場合のみ送信する。

Webhook URL はファイル、ログ、リポジトリに記載しない。通知失敗によって投票処理を中断させないため、例外は内部で捕捉する。
"""
from __future__ import annotations

import json
import os
import urllib.request

VENUES = {"01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京", "06": "中山", "07": "中京", "08": "京都",
          "09": "阪神", "10": "小倉"}


def label(race_key: str) -> str:
    return f"{race_key[4:6]}/{race_key[6:8]} {VENUES.get(race_key[8:10], '?')}{int(race_key[-2:])}R"


def send(text: str) -> None:
    url = os.environ.get("TRIFECTA_DISCORD_WEBHOOK")
    if not url:
        return
    try:
        req = urllib.request.Request(url, data=json.dumps({"content": text[:1900]}).encode("utf-8"),
                                     headers={"Content-Type": "application/json", "User-Agent": "trifecta"})
        urllib.request.urlopen(req, timeout=10).close()
    except Exception as exc:  # noqa: BLE001
        print(f"通知に失敗しました: {type(exc).__name__}", flush=True)


def purchase(race_key: str, tickets: list[tuple]) -> None:
    lines = [f"購入 {label(race_key)}"] + [f"  単勝 {h} {s:,} 円" for _, h, s in tickets]
    send("\n".join(lines))


def result(race_key: str, paid: int, returned: int) -> None:
    send(f"結果 {label(race_key)} 購入 {paid:,} 円 払戻 {returned:,} 円（{returned - paid:+,} 円）")
