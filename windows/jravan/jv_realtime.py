"""開催日の速報を、時刻つきで記録する（ポーリング版）。

計画（docs/data-acquisition.md「開催日の速報」）のうち、まずポーリングで取れるものを記録する。
払戻の 0B12 も開催日単位でポーリングできる。

- 0B15（出走表）から当日のレース一覧と発走時刻を得る。
- 0B14（天候馬場・取消・変更）を --interval ごとに丸ごと取り直す。
- 0B11（速報馬体重、WH。発走の約 1 時間前に発表）を開催日単位（key = YYYYMMDD）で --weight-interval ごとに丸ごと取り直す
  （--weight-interval 0 で取らない）。
- 各レースの全券種オッズ（--odds-spec、既定 0B30）を、発走 60 分前から 5 分おき、15 分前から 1 分おきに取る。
- --fast を付けると、発走 --fast-from 分前〜--fast-to 分前（既定 6〜1 分前）のレースだけ、同じオッズを --fast-interval 秒
  （既定 15 秒、最小 5 秒）おきに取る。それ以外の時刻・レースの間隔は変えない。
  JV-Link は 1 本の COM で順に呼ぶ（並列にしない）。待ちは次に取るべき時刻まで（最大 20 秒、最小 1 秒）。
- 取得時刻をファイル名に付ける。同じ key・同じ秒のファイルがすでにあれば、上書きせずに飛ばす。

例:
  python jv_realtime.py 20261115
  python jv_realtime.py 20261115 --fast            # 発走 6〜1 分前は 15 秒おき
出力: raw\\realtime\\<dataspec>\\<YYYYMMDD>\\<key>_<取得時刻>.txt、ログは logs\\realtime_<YYYYMMDD>.jsonl
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time
from dataclasses import dataclass

import jvcommon as jc

# RA の発走時刻（JV-Data 仕様書「フォーマット」2. レース詳細の項目「発走時刻」）。
# 0 や空欄のときは発走時刻不明として、全レースを同じ間隔で取る。
RA_START_TIME_POS: int | None = 874  # 発走時刻 hhmm（仕様書 2. レース詳細 項番44）


TICK_S = 20.0          # 通常の待ち（秒）。--fast なしのときは毎回これだけ待つ（変更前と同じ）
MIN_SLEEP_S = 1.0      # --fast のときの待ちの下限
FAST_MIN_INTERVAL_S = 5
FAST_TOLERANCE_S = 1.0  # 速い記録の間隔の判定の余裕（待ちの丸め・処理時間の揺れ）


def stamp(now: dt.datetime | None = None) -> str:
    return (now or dt.datetime.now()).strftime("%H%M%S")


def record(jv, ds: str, key: str, date: str, log_path, now: dt.datetime | None = None) -> dict:
    out = jc.RAW / "realtime" / ds / date / f"{key}_{stamp(now)}.txt"
    if out.exists():
        # 同じ秒に 2 回取った（rt_fetch は先に消すので、上書きになる）。先のファイルを残して飛ばす
        e = {"dataspec": ds, "key": key, "out": str(out), "fetched_at": jc.now_iso(), "status": "skipped_duplicate"}
    elif ds == "0B12":
        # ダッシュボードが読む .txt は、取得が完了してから公開する。
        tmp = out.with_suffix(f".{os.getpid()}.part")
        try:
            e = jc.rt_fetch(jv, ds, key, tmp)
            if e["status"] == "ok" and e.get("by_type", {}).get("HR"):
                tmp.replace(out)
            e["out"] = str(out)
        finally:
            tmp.unlink(missing_ok=True)
    else:
        e = jc.rt_fetch(jv, ds, key, out)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(e, ensure_ascii=False) + "\n")
    return e


def races_of_day(date: str) -> dict[str, dt.datetime | None]:
    """0B15 を取った最新ファイルから、当日のレース key と発走時刻を得る。"""
    d = jc.RAW / "realtime" / "0B15" / date
    files = sorted(d.glob(f"{date}_*.txt")) if d.exists() else []
    races: dict[str, dt.datetime | None] = {}
    if not files:
        return races
    with open(files[-1], "rb") as f:
        for line in f:
            if not line.startswith(b"RA"):
                continue
            key = line[11:27].decode("ascii")
            start = None
            if RA_START_TIME_POS:
                hhmm = line[RA_START_TIME_POS - 1:RA_START_TIME_POS + 3].decode("ascii", errors="replace")
                if hhmm.isdigit():
                    start = dt.datetime.strptime(date + hhmm, "%Y%m%d%H%M")
            races[key] = start
    return races


def due(start: dt.datetime | None, last: dt.datetime | None, now: dt.datetime, default_every: int) -> bool:
    if start is None:
        every = default_every
    else:
        to_post = (start - now).total_seconds() / 60
        if to_post > 60 or to_post < -5:
            return False
        every = 1 if to_post <= 15 else 5
    return last is None or (now - last).total_seconds() >= every * 60 - 5


@dataclass(frozen=True)
class Fast:
    """締切前の速い記録。発走 from_min 分前〜to_min 分前（両端含む）に interval_s 秒おき。"""

    interval_s: float = 15.0
    from_min: float = 6.0
    to_min: float = 1.0

    def window(self, start: dt.datetime) -> tuple[dt.datetime, dt.datetime]:
        return start - dt.timedelta(minutes=self.from_min), start - dt.timedelta(minutes=self.to_min)

    def in_window(self, start: dt.datetime | None, now: dt.datetime) -> bool:
        if start is None:
            return False
        lo, hi = self.window(start)
        return lo <= now <= hi

    def due(self, start: dt.datetime | None, last: dt.datetime | None, now: dt.datetime) -> bool:
        return self.in_window(start, now) and (
            last is None or (now - last).total_seconds() >= self.interval_s - FAST_TOLERANCE_S)

    def next_at(self, start: dt.datetime | None, last: dt.datetime | None, now: dt.datetime) -> dt.datetime | None:
        """このレースの次の速い記録の時刻（窓が終わっていれば None）。"""
        if start is None:
            return None
        lo, hi = self.window(start)
        if now > hi:
            return None
        t = lo if last is None else max(lo, last + dt.timedelta(seconds=self.interval_s))
        return t if t <= hi else None


def odds_due(start, last, now, default_every: int, fast: Fast | None) -> bool:
    """このループでオッズを取るか。1 ループで 1 レース 1 回だけ（通常と速い記録が重なっても 1 回）。"""
    return due(start, last, now, default_every) or (fast is not None and fast.due(start, last, now))


def sleep_seconds(races: dict, last_odds: dict, now: dt.datetime, fast: Fast | None) -> float:
    """次のループまでの待ち。--fast なしは常に TICK_S（変更前と同じ）。"""
    if fast is None:
        return TICK_S
    nexts = [t for k, s in races.items() if (t := fast.next_at(s, last_odds.get(k), now)) is not None]
    if not nexts:
        return TICK_S
    return min(TICK_S, max(MIN_SLEEP_S, (min(nexts) - now).total_seconds()))


def run(jv, a, log_path, clock=dt.datetime.now, sleep=time.sleep) -> None:
    """記録のループ。clock・sleep はテストで差し替える。"""
    fast = Fast(a.fast_interval, a.fast_from, a.fast_to) if a.fast else None
    end = dt.datetime.strptime(a.date + a.until, "%Y%m%d%H%M")
    if a.payout_only:
        while True:
            now = clock()
            record(jv, "0B12", a.date, a.date, log_path, now)
            if a.once or now >= end:
                return
            sleep(a.payout_interval)
    record(jv, "0B15", a.date, a.date, log_path, clock())
    races = races_of_day(a.date)
    jc.log.info("%s: %d レース%s", a.date, len(races),
                f"（発走 {a.fast_from:g}〜{a.fast_to:g} 分前は {a.fast_interval:g} 秒おき）" if fast else "")
    last_odds: dict[str, dt.datetime] = {}
    last_change: dt.datetime | None = None
    last_weight: dt.datetime | None = None
    last_payout: dt.datetime | None = None
    while True:
        now = clock()
        if last_change is None or (now - last_change).total_seconds() >= a.interval * 60:
            record(jv, "0B14", a.date, a.date, log_path, clock())
            last_change = now
        if a.weight_interval > 0 and (last_weight is None or (now - last_weight).total_seconds() >= a.weight_interval * 60 - 5):
            # 発表前は -1（該当データなし）が返り、ファイルは書かれない（ログに no_data）
            record(jv, "0B11", a.date, a.date, log_path, clock())
            last_weight = now
        for key, start in races.items():
            if odds_due(start, last_odds.get(key), now, a.interval, fast):
                record(jv, a.odds_spec, key, a.date, log_path, clock())
                last_odds[key] = now
        if a.payout_interval and (last_payout is None or (now - last_payout).total_seconds() >= a.payout_interval):
            record(jv, "0B12", a.date, a.date, log_path, clock())
            last_payout = now
        if a.once or now >= end:
            break
        sleep(sleep_seconds(races, last_odds, clock(), fast))
    jc.log.info("終了: %s", a.date)


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("date", help="YYYYMMDD")
    p.add_argument("--until", default="1730", help="この時刻（HHMM）で終わる")
    p.add_argument("--interval", type=int, default=5, help="0B14 と、発走時刻不明のレースのオッズの間隔（分）")
    p.add_argument("--weight-interval", type=int, default=3, help="0B11（馬体重）の間隔（分）。0 なら取らない")
    p.add_argument("--odds-spec", default="0B30")
    p.add_argument("--payout-interval", type=int, default=0, help="0B12（払戻）の取得間隔（秒）。0 なら取らない")
    p.add_argument("--payout-only", action="store_true", help="0B12 だけ取得する（間隔の既定は60秒）")
    p.add_argument("--fast", action="store_true", help="発走前の数分だけオッズを --fast-interval 秒おきに取る")
    p.add_argument("--fast-interval", type=float, default=15.0, help=f"速い記録の間隔（秒、{FAST_MIN_INTERVAL_S} 以上）")
    p.add_argument("--fast-from", type=float, default=6.0, help="速い記録を始める時刻（発走の何分前）")
    p.add_argument("--fast-to", type=float, default=1.0, help="速い記録を終える時刻（発走の何分前）")
    p.add_argument("--once", action="store_true", help="1 巡だけ取って終わる（動作確認用）")
    a = p.parse_args(argv)
    if a.payout_interval < 0 or 0 < a.payout_interval < 30:
        p.error("--payout-interval は 0 または 30 秒以上")
    if a.payout_only and not a.payout_interval:
        a.payout_interval = 60
    if a.fast_interval < FAST_MIN_INTERVAL_S:
        p.error(f"--fast-interval は {FAST_MIN_INTERVAL_S} 秒以上")
    if a.fast_from <= a.fast_to:
        p.error("--fast-from は --fast-to より大きく")
    return a


def main() -> None:
    a = parse_args()
    jc.setup_logging(f"realtime_{a.date}")
    jv = jc.open_jvlink()
    prefix = "payout" if a.payout_only else "realtime"
    run(jv, a, jc.LOGS / f"{prefix}_{a.date}.jsonl")


if __name__ == "__main__":
    main()
