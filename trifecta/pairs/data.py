"""組の券の 6 分前のオッズと払い戻しを生データから作る（<PROCESSED>/derived/pairs/）。

    quinella_m5.pkl  1 行 = 1 レースの馬連の 1 組: race_id・a・b（馬番 a < b）・odds（6 分前）（0B42 = O2）
    waku_m5.pkl      1 行 = 1 レースの枠連の 1 組: race_id・a・b（枠番 a ≤ b）・odds（6 分前）・n_reg（登録頭数）（0B41 = O1）
    payouts.pkl      1 行 = 1 つの当たり: race_id・bet（馬連 / 枠連）・a・b・pay（100 円あたり）（RACE の HR）

「6 分前」は単勝本命モデルと同じ選び方（honmei.odds._pick の m5 = 締切の 5 分前以前で最後の中間オッズ = 6 分前の発表）。
JV レコードの位置は 0 始まりのバイト（移植元で払い戻しと突き合わせて確かめたもの）:
  O1: 35-36 登録頭数 / 603- 枠連 36 組 × 9（組 2 + オッズ 5（0.1 倍）+ 人気 2）
  O2: 40- 馬連 153 組 × 13（組 4 + オッズ 6（0.1 倍）+ 人気 3）
  HR: 206- 枠連 3 件 × 13（組 2 + 払戻 9 + 人気 2）/ 245- 馬連 3 件 × 16（組 4 + 払戻 9 + 人気 3）
"""
from __future__ import annotations

import logging
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .. import paths
from ..honmei import odds as HO
from ..honmei import source

log = logging.getLogger(__name__)


def out_dir() -> Path:
    d = paths.PROCESSED / "derived" / "pairs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _num(b: bytes) -> float:
    return int(b) / 10 if b.isdigit() and int(b) > 0 else np.nan


def quinella_m5_rows(lines: list[bytes], close_at=None) -> list[dict]:
    """O2 のレコード（1 レース分）から 6 分前の馬連オッズ。"""
    lines = [ln for ln in lines if ln[:2] == b"O2" and len(ln) >= 2040]
    if not lines:
        return []
    pick, _ = HO._pick(lines, close_at)
    if "m5" not in pick:
        return []
    ln, rid = pick["m5"][2], HO._race_id(lines[0])
    out = []
    for i in range(153):
        rec = ln[40 + 13 * i: 53 + 13 * i]
        if not rec[:4].strip(b" 0") or not rec[:4].isdigit():
            continue
        out.append({"race_id": rid, "a": int(rec[:2]), "b": int(rec[2:4]), "odds": _num(rec[4:10])})
    return out


def waku_m5_rows(lines: list[bytes], close_at=None) -> list[dict]:
    """O1 のレコード（1 レース分）から 6 分前の枠連オッズと登録頭数。"""
    lines = [ln for ln in lines if ln[:2] == b"O1" and len(ln) >= 938]
    if not lines:
        return []
    pick, _ = HO._pick(lines, close_at)
    if "m5" not in pick:
        return []
    h, ln, rid = lines[0], pick["m5"][2], HO._race_id(lines[0])
    n_reg = int(h[35:37]) if h[35:37].isdigit() else 0
    out = []
    for i in range(36):
        rec = ln[603 + 9 * i: 612 + 9 * i]
        if not rec[:2].strip(b" 0") or not rec[:2].isdigit():
            continue
        out.append({"race_id": rid, "a": int(rec[0:1]), "b": int(rec[1:2]), "odds": _num(rec[2:7]), "n_reg": n_reg})
    return out


def payout_rows(ln: bytes) -> list[dict]:
    """HR のレコードから馬連・枠連の当たり（同着なら複数）。"""
    rid = HO._race_id(ln)
    out = []
    for i in range(3):
        rec = ln[206 + 13 * i: 219 + 13 * i]
        kumi, pay = rec[:2], rec[2:11]
        if kumi.strip(b" 0") and kumi.isdigit() and pay.strip().isdigit() and int(pay) > 0:
            out.append({"race_id": rid, "bet": "枠連", "a": int(kumi[:1]), "b": int(kumi[1:2]), "pay": int(pay)})
    for i in range(3):
        rec = ln[245 + 16 * i: 261 + 16 * i]
        kumi, pay = rec[:4], rec[4:13]
        if kumi.strip(b" 0") and kumi.isdigit() and pay.strip().isdigit() and int(pay) > 0:
            out.append({"race_id": rid, "bet": "馬連", "a": int(kumi[:2]), "b": int(kumi[2:4]), "pay": int(pay)})
    return out


def _chunk(args: tuple[list[str], str]) -> list[dict]:
    files, kind = args
    rec, width, fn = (b"O2", 2040, quinella_m5_rows) if kind == "quinella" else (b"O1", 938, waku_m5_rows)
    out = []
    for f in files:
        out += fn(HO._records(Path(f), rec, width))
    return out


def _odds_table(raw: Path, kind: str, from_year: int, jobs: int | None) -> pd.DataFrame:
    spec = "0B42" if kind == "quinella" else "0B41"
    files = sorted(str(p) for y in sorted((raw / spec).iterdir()) if y.is_dir() and y.name.isdigit() and int(y.name) >= from_year
                   for p in y.glob("*.txt"))
    parts = [(files[i:i + 500], kind) for i in range(0, len(files), 500)]
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=jobs or max(1, (os.cpu_count() or 2) - 2)) as ex:
        for r in ex.map(_chunk, parts):
            rows += r
    return pd.DataFrame(rows).drop_duplicates(["race_id", "a", "b"], keep="last")


def build(raw: Path | None = None, from_year: int = 2014, jobs: int | None = None) -> None:
    raw = raw or paths.RAW
    d = out_dir()
    for kind, name in (("quinella", "quinella_m5"), ("waku", "waku_m5")):
        t = _odds_table(raw, kind, from_year, jobs)
        t.to_pickle(d / f"{name}.pkl")
        log.info("%s: %s 組・%s レース", name, f"{len(t):,}", f"{t['race_id'].nunique():,}")
    last: dict[str, bytes] = {}  # 同じレースの HR が何度もあれば、後のファイルの方（新しい版）だけを使う
    for ln in source.lines(source.race_files(raw, from_year), (b"HR",)):
        if len(ln) >= 717:
            last[HO._race_id(ln)] = ln
    pay = pd.DataFrame([r for ln in last.values() for r in payout_rows(ln)])
    pay.to_pickle(d / "payouts.pkl")
    log.info("払い戻し: %s 件（%s レース）", f"{len(pay):,}", f"{pay['race_id'].nunique():,}")
