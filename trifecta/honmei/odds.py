"""時系列オッズ（0B41 = O1 単複枠、0B42 = O2 馬連）から、締切 N 分前の値を取り出す。

締切 = 最終（データ区分 3）の発表時刻（過去のデータでは発走時刻と同じ）。当日はまだ最終が無いので、発走時刻を締切として渡す。
「N 分前」= 締切の N 分前以前で最後の中間オッズ（データ区分 1）。JV-Data の中間オッズは締切の約 6 分前と約 1 分前にしか
発表されないので、「5 分前」は 6 分前の発表になる。

オッズ・人気は特徴量（前日までの 222 列）には入れない。5 分前以前の値だけを、このモデルの入力（ODDS_COLS・QN_COLS）と買い目の判断に使う。
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .codes import HEX

MINUTES_BEFORE = [60, 30, 10, 5]
ODDS_COLS = ["win_log_odds_m5", "win_p_m5", "win_pop_m5", "mv60", "mv30", "mv10"]
QN_COLS = ["qn_lp_top2_m5", "qn_disc_m5", "qnmv60"]


def stamp(year: int, race_mmdd: str, mmddhhmm: str) -> datetime:
    """発表月日時分に年を付ける（年をまたぐ前日発売に対応）。"""
    y = year - 1 if mmddhhmm[:2] == "12" and race_mmdd[:2] == "01" else year
    return datetime(y, int(mmddhhmm[:2]), int(mmddhhmm[2:4]), int(mmddhhmm[4:6]), int(mmddhhmm[6:8]))


def _records(path: Path, kind: bytes, width: int) -> list[bytes]:
    return [ln for ln in path.read_bytes().splitlines() if ln[:2] == kind and len(ln) >= width]


def _race_id(h: bytes) -> str:
    return h[19:21].decode() + h[13:15].decode() + HEX[int(h[21:23])] + HEX[int(h[23:25])] + h[25:27].decode()


def _pick(lines: list[bytes], close_at: datetime | None) -> tuple[dict, datetime | None]:
    h = lines[0]
    year, mmdd = int(h[11:15]), h[15:19].decode()
    snaps = [(ln[2:3].decode(), stamp(year, mmdd, ln[27:35].decode()), ln) for ln in lines]
    pick = {}
    for kind, key in [("2", "pre"), ("3", "final"), ("4", "fixed")]:
        hit = [s for s in snaps if s[0] == kind]
        if hit:
            pick[key] = hit[-1]
    mids = [s for s in snaps if s[0] == "1"]
    close = pick["final"][1] if "final" in pick else (mids[-1][1] if mids else None)
    if close_at is not None:
        close = close_at
    if close is not None:
        for m in MINUTES_BEFORE:
            hit = [s for s in mids if s[1] <= close - timedelta(minutes=m)]
            if hit:
                pick[f"m{m}"] = hit[-1]
    return pick, close


def parse_win(path: Path, close_at: datetime | None = None) -> list[dict]:
    """O1: 1 頭ごとの odds_<時点>・pop_<時点>・pool_<時点>・time_<時点> と複勝の最低・最高オッズ。"""
    return win_rows(_records(path, b"O1", 938), close_at)


def parse_quinella(path: Path, close_at: datetime | None = None) -> list[dict]:
    """O2: 1 頭ごとの「馬連の市場が見る 2 着以内の確率」qn_top2_<時点>（その馬を含む組の 1/オッズの和 ÷ 全組の和 × 2）。"""
    return quinella_rows(_records(path, b"O2", 2040), close_at)


def _sorted_unique(lines: list[bytes]) -> list[bytes]:
    """同じ発表が何度も記録されていても 1 つにし、発表時刻・データ区分・種別の順に並べる（当日の 0B30 の記録用）。"""
    seen = {}
    for ln in lines:
        seen.setdefault(ln[:3] + ln[27:35], ln)
    return [seen[k] for k in sorted(seen, key=lambda k: (k[3:], k[2:3], k[:2]))]


def win_rows(lines: list[bytes], close_at: datetime | None = None) -> list[dict]:
    lines = [ln for ln in lines if ln[:2] == b"O1" and len(ln) >= 938]
    if not lines:
        return []
    pick, close = _pick(lines, close_at)
    race_id = _race_id(lines[0])
    rows: dict[int, dict] = {}
    for key, (_, t, ln) in pick.items():
        pool = int(ln[927:938]) if ln[927:938].isdigit() else np.nan
        for i in range(28):
            rec = ln[43 + 8 * i: 51 + 8 * i]
            if not rec[:2].strip(b" 0"):
                continue
            o = int(rec[2:6]) / 10 if rec[2:6].isdigit() and int(rec[2:6]) > 0 else np.nan
            p = int(rec[6:8]) if rec[6:8].isdigit() and int(rec[6:8]) > 0 else np.nan
            r = rows.setdefault(int(rec[:2]), {"race_id": race_id, "umaban": int(rec[:2]), "close_time": close})
            r[f"odds_{key}"], r[f"pop_{key}"], r[f"pool_{key}"], r[f"time_{key}"] = o, p, pool, t
        for i in range(28):
            rec = ln[267 + 12 * i: 279 + 12 * i]
            if not rec[:2].strip(b" 0"):
                continue
            lo = int(rec[2:6]) / 10 if rec[2:6].isdigit() and int(rec[2:6]) > 0 else np.nan
            hi = int(rec[6:10]) / 10 if rec[6:10].isdigit() and int(rec[6:10]) > 0 else np.nan
            r = rows.setdefault(int(rec[:2]), {"race_id": race_id, "umaban": int(rec[:2]), "close_time": close})
            r[f"fuku_lo_{key}"], r[f"fuku_hi_{key}"] = lo, hi
    return list(rows.values())


def quinella_rows(lines: list[bytes], close_at: datetime | None = None) -> list[dict]:
    lines = [ln for ln in lines if ln[:2] == b"O2" and len(ln) >= 2040]
    if not lines:
        return []
    pick, close = _pick(lines, close_at)
    race_id = _race_id(lines[0])
    horses: dict[int, dict] = {}
    for key, (_, t, ln) in pick.items():
        pr = {}
        for i in range(153):
            rec = ln[40 + 13 * i: 53 + 13 * i]
            if not rec[:4].strip(b" 0"):
                continue
            o = rec[4:10]
            pr[(int(rec[:2]), int(rec[2:4]))] = int(o) / 10 if o.isdigit() and int(o) > 0 else np.nan
        inv = {k: 1 / o for k, o in pr.items() if o == o}
        total = sum(inv.values())
        for (a, b) in pr:
            for uma in (a, b):
                r = horses.setdefault(uma, {"race_id": race_id, "umaban": uma, "qn_close_time": close})
                r[f"qn_top2_{key}"] = r.get(f"qn_top2_{key}", 0.0) + (inv[(a, b)] / total if (a, b) in inv else 0.0)
        if total == 0:
            for r in horses.values():
                r[f"qn_top2_{key}"] = np.nan
    return list(horses.values())


def _chunk(args: tuple[list[str], str]) -> list[dict]:
    files, kind = args
    fn = parse_win if kind == "win" else parse_quinella
    out = []
    for f in files:
        out += fn(Path(f))
    return out


def build(raw: Path, kind: str, from_year: int, jobs: int | None = None) -> pd.DataFrame:
    """全レースの時系列オッズ表（kind = win は 0B41、quinella は 0B42）。"""
    spec = "0B41" if kind == "win" else "0B42"
    files = sorted(str(p) for y in sorted((raw / spec).iterdir()) if y.is_dir() and y.name.isdigit() and int(y.name) >= from_year
                   for p in y.glob("*.txt"))
    parts = [(files[i:i + 500], kind) for i in range(0, len(files), 500)]
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=jobs or max(1, (os.cpu_count() or 2) - 2)) as ex:
        for r in ex.map(_chunk, parts):
            rows += r
    return pd.DataFrame(rows).drop_duplicates(["race_id", "umaban"], keep="last")


def add_odds_cols(df: pd.DataFrame) -> pd.DataFrame:
    """odds_m60/m30/m10/m5・qn_top2_m5/m60 から、このモデルの入力の 9 列を作る。"""
    inv = 1 / df["odds_m5"]
    df["win_log_odds_m5"] = np.log(df["odds_m5"])
    df["win_p_m5"] = inv / inv.groupby(df["race_id"]).transform("sum")
    df["win_pop_m5"] = df.groupby("race_id")["odds_m5"].rank(method="min")
    for m in [60, 30, 10]:
        df[f"mv{m}"] = np.log(df[f"odds_m{m}"] / df["odds_m5"])
    p_win = inv / inv.groupby(df["race_id"]).transform("sum")
    df["qn_disc_m5"] = np.log(p_win) - np.log(df["qn_top2_m5"] / 2)
    df["qnmv60"] = np.log(df["qn_top2_m5"] / df["qn_top2_m60"])
    df["qn_lp_top2_m5"] = np.log(df["qn_top2_m5"] / 2)
    df[QN_COLS] = df[QN_COLS].replace([np.inf, -np.inf], np.nan)
    return df
