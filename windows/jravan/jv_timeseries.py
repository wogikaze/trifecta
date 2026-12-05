"""時系列オッズ（0B41: 単複枠、0B42: 馬連）をレース単位で JVRTOpen から取得するスクリプト。

対象レースの key はセットアップ取得済みの RA（raw\\RACE\\<年>.txt）等から収集する。
JRA の 10 競馬場（コード 01〜10）のみを対象とし、新しい年から古い年へ向かって遡って取得する。
同一 key を複数回開くと古い版が返る既知事例（jrvltsql #288）があるため、各 key は 1 回のみ取得する。

実行例:
  python jv_timeseries.py 2026 2003                  # 2026 年から 2003 年へ遡って取得
  python jv_timeseries.py 2025 2025 --since 20251113 # 指定日以降のレースのみ取得
出力先: raw\\0B41\\<年>\\<key>.txt、raw\\0B42\\<年>\\<key>.txt。取得ログ: logs\\timeseries_<年>.jsonl。
"""

from __future__ import annotations

import argparse
import datetime as dt
import json

import jvcommon as jc

JRA_JYO = {f"{i:02d}" for i in range(1, 11)}
# RA のバイト位置（1 始まり、JV-Data 仕様書「フォーマット」2. レース詳細）
#   開催年 12-15、開催月日 16-19、競馬場 20-21、開催回 22-23、開催日目 24-25、レース番号 26-27
KEY_SLICE = slice(11, 27)
JYO_SLICE = slice(19, 21)
KUBUN_POS = 2  # データ区分（3 バイト目）。0: 削除、9: 中止


def race_keys(year: int) -> list[str]:
    path = jc.RAW / "RACE" / f"{year}.txt"
    if not path.exists():
        raise FileNotFoundError(f"{path} が見つかりません。先に jv_setup.py RACE を実行してください")
    # セットアップ年ファイルに加え、日次差分（raw\\RACE\\update）および開催日速報（raw\\realtime\\0B15）の RA も走査する
    # （セットアップ後に追加された最新レースを取りこぼさないため）
    files = [path, *sorted((jc.RAW / "RACE" / "update").glob("*.txt")),
             *sorted((jc.RAW / "realtime" / "0B15").glob(f"{year}*/*.txt"))]
    keys: set[str] = set()
    for p in files:
        with open(p, "rb") as f:
            for line in f:
                if not line.startswith(b"RA"):
                    continue
                if line[KUBUN_POS:KUBUN_POS + 1] == b"0":
                    continue
                if line[JYO_SLICE].decode("ascii", errors="replace") not in JRA_JYO:
                    continue
                key = line[KEY_SLICE].decode("ascii")
                # 年ファイルは「提供された年」で分かれていて、前年末のレースも入るのでそのまま使う。
                # 差分・速報のファイルは年をまたぐので、開催年で絞る
                if p == path or key[:4] == str(year):
                    keys.add(key)
    return sorted(keys, reverse=True)


def done_keys(year: int) -> set[tuple[str, str]]:
    path = jc.LOGS / f"timeseries_{year}.jsonl"
    done: set[tuple[str, str]] = set()
    if path.exists():
        for line in open(path, encoding="utf-8"):
            m = json.loads(line)
            # no_data も「開いた」ので再度は開かない（同じ key を何度も開かない方針）
            if m.get("status") in ("ok", "no_data"):
                done.add((m["dataspec"], m["key"]))
    return done


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("start", type=int, help="取得開始年（新しい方の年）")
    p.add_argument("end", type=int, help="取得終了年（古い方の年）")
    p.add_argument("--since", help="この日付（YYYYMMDD）以降のレースのみ取得")
    p.add_argument("--until", help="この日付（YYYYMMDD）以前のレースのみ取得（既定: 前日）")
    p.add_argument("--specs", default="0B41,0B42")
    p.add_argument("--stop-at", help="指定時刻（HHMM）で途中終了する（開催日速報との競合回避用。次回は続きから再開）")
    p.add_argument("--stop-after-nodata", type=int, default=200,
                   help="no_data がこの件数連続した場合に該当年の取得を打ち切る")
    a = p.parse_args()

    jc.setup_logging("timeseries")
    jv = jc.open_jvlink()
    specs = a.specs.split(",")
    until = a.until or (dt.date.today() - dt.timedelta(days=1)).strftime("%Y%m%d")
    stop_at = None
    if a.stop_at:
        stop_at = dt.datetime.combine(dt.date.today(), dt.datetime.strptime(a.stop_at, "%H%M").time())
        if stop_at <= dt.datetime.now():
            stop_at += dt.timedelta(days=1)
        jc.log.info("%s に止める", stop_at)
    for year in range(a.start, a.end - 1, -1):
        keys = [k for k in race_keys(year) if k[:8] <= until and (not a.since or k[:8] >= a.since)]
        done = done_keys(year)
        log_path = jc.LOGS / f"timeseries_{year}.jsonl"
        ok = nodata = streak = 0
        jc.log.info("%d 年: %d レース（済み %d 件）", year, len(keys), len(done))
        stopped = False
        for i, key in enumerate(keys, 1):
            if stop_at and dt.datetime.now() >= stop_at:
                jc.log.info("--stop-at に達したので終える（%d 年の途中、次回は続きから）", year)
                stopped = True
                break
            for ds in specs:
                if (ds, key) in done:
                    continue
                e = jc.rt_fetch(jv, ds, key, jc.RAW / ds / str(year) / f"{key}.txt")
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
                if e["status"] == "ok":
                    ok += 1
                    streak = 0
                elif e["status"] == "no_data":
                    nodata += 1
                    streak += 1
                else:
                    jc.log.warning("error %s %s: %s", ds, key, e)
            if i % 200 == 0:
                jc.log.info("%d 年: %d/%d レース（ok %d, no_data %d）", year, i, len(keys), ok, nodata)
            if streak >= a.stop_after_nodata:
                jc.log.warning("%d 年: no_data が %d 件続いたので打ち切る", year, streak)
                break
        if stopped:
            return
        jc.manifest_append({"kind": "timeseries", "unit": str(year), "races": len(keys), "ok": ok,
                            "no_data": nodata, "status": "ok", "finished_at": jc.now_iso()})
        jc.log.info("%d 年: 完了 ok %d, no_data %d / %d レース", year, ok, nodata, len(keys))


if __name__ == "__main__":
    main()
