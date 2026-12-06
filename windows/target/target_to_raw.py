"""TARGET frontier JV が保存した JV-Data を、本リポジトリの生データの置き方（TRIFECTA_RAW）に並べ直す。

TARGET を使っている人は、JV-Link で一から取り直す（数日かかる）代わりにこれで生データを作れる。
TARGET のフォルダは読むだけで、書き換えない。標準ライブラリだけで動く（Windows の 64 bit Python で可）。

    python windows/target/target_to_raw.py --target C:\\TFJV --out data\\raw\\jra-van [--extra <フォルダ> ...] [--from-year 2004]

読むもの → 書く先:
  SE_DATA\\<年>\\SR*.DAT・SU*.DAT・SH*.DAT（RA・SE・HR レコードそのもの） → RACE\\<年>.txt
  UM_DATA\\<年>\\UM*.DAT（UM レコードそのもの）                       → DIFN\\all.txt
  CK_DATA\\<年>\\<年月>\\HC*.DAT・WC*.DAT（先頭 11 バイトを省いた形）  → SLOP\\<年>.txt・WOOD\\all.txt（レコードの形に戻す）
  RT_DATA\\JI_<年>\\<月日>\\JT*.DAT・JU*.DAT（O1・O2 の時系列）        → 0B41\\<年>\\<レースキー>.txt・0B42\\<年>\\<レースキー>.txt
  --extra のフォルダ（JV-Link で直接取った JV レコードのファイル。種別は各行の先頭 2 バイトで見分ける）
      RA・SE・HR → RACE\\update\\<元のファイル名>.txt、HC → SLOP\\update\\、WC → WOOD\\update\\、UM → DIFN\\update\\、
      O1・O2 → 0B41・0B42 の同じレースのファイルの後ろに足す（同じ発表は build_dataset が 1 つにする）

すでに作ったファイルは、元のファイルの大きさと更新時刻が前回と同じなら作り直さない（_target_state.json）。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

RACE_PREFIX = ("SR", "SU", "SH")  # RA・SE・HR
# TARGET の調教ファイルは、JV レコードの先頭 11 バイト（種別 2 + データ区分 1 + 作成日 8）を省いて保存している
TRAIN_KIND = {"HC": 60 - 2, "WC": 105 - 2}  # 改行を除いたレコード長


def _sig(files: list[Path]) -> list:
    return [[str(f), f.stat().st_size, f.stat().st_mtime_ns] for f in files]


def _lines(path: Path):
    with open(path, "rb") as f:
        for line in f:
            line = line.rstrip(b"\r\n")
            if line:
                yield line


def _write_concat(dest: Path, files: list[Path], state: dict, key: str, keep=None, fix=None) -> int:
    """files の行を順に dest へ書く。keep で行を選び、fix で行を直す。元が前回と同じなら何もしない。"""
    sig = _sig(files)
    if state.get(key) == sig and dest.exists():
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    n = 0
    with open(tmp, "wb") as out:
        for f in files:
            for line in _lines(f):
                if keep and not keep(line):
                    continue
                line = fix(line) if fix else line
                if line is None:
                    continue
                out.write(line + b"\r\n")
                n += 1
    os.replace(tmp, dest)
    if n:  # 0 行のときは記録しない（次の実行で作り直す）
        state[key] = sig
    return n


def race(target: Path, out: Path, state: dict, from_year: int) -> None:
    for ydir in sorted(p for p in (target / "SE_DATA").iterdir() if p.is_dir() and p.name.isdigit()):
        if int(ydir.name) < from_year:
            continue
        files = sorted(f for f in ydir.glob("*.DAT") if f.name[:2] in RACE_PREFIX)
        n = _write_concat(out / "RACE" / f"{ydir.name}.txt", files, state, f"RACE/{ydir.name}", keep=lambda ln: ln[:2] in (b"RA", b"SE", b"HR"))
        if n:
            print(f"  RACE/{ydir.name}.txt: {n:,} 行", flush=True)


def horses(target: Path, out: Path, state: dict) -> None:
    files = sorted((target / "UM_DATA").glob("*/UM*.DAT"))
    n = _write_concat(out / "DIFN" / "all.txt", files, state, "DIFN/all", keep=lambda ln: ln[:2] == b"UM")
    if n:
        print(f"  DIFN/all.txt: {n:,} 行（UM）", flush=True)


def _train_fix(kind: str):
    """TARGET の行（トレセン区分から後ろ）を JV レコードに戻す。作成日は分からないので調教年月日を入れる。"""
    width = TRAIN_KIND[kind] - 11  # 種別 2・データ区分 1・作成日 8 を除いた長さ

    def fix(line: bytes) -> bytes | None:
        if len(line) != width or not line[1:9].isdigit():
            return None
        return kind.encode() + b"1" + line[1:9] + line

    return fix


def training(target: Path, out: Path, state: dict, from_year: int) -> None:
    by_year: dict[str, list[Path]] = defaultdict(list)
    wood: list[Path] = []
    for f in sorted((target / "CK_DATA").glob("*/*/*.DAT")):
        if f.name[:2] == "HC" and int(f.parent.parent.name) >= from_year:
            by_year[f.parent.parent.name].append(f)
        elif f.name[:2] == "WC":
            wood.append(f)
    for y, files in sorted(by_year.items()):
        n = _write_concat(out / "SLOP" / f"{y}.txt", files, state, f"SLOP/{y}", fix=_train_fix("HC"))
        if n:
            print(f"  SLOP/{y}.txt: {n:,} 行", flush=True)
    n = _write_concat(out / "WOOD" / "all.txt", wood, state, "WOOD/all", fix=_train_fix("WC"))
    if n:
        print(f"  WOOD/all.txt: {n:,} 行", flush=True)


KEY_RE = re.compile(rb"^O[12]\d\d{8}(\d{16})")


def timeseries(target: Path, out: Path, state: dict, from_year: int) -> None:
    done = state.setdefault("ts", {})
    copied = 0
    for ydir in sorted((target / "RT_DATA").glob("JI_*")):
        year = ydir.name[3:]
        if not year.isdigit() or int(year) < from_year:
            continue
        for f in ydir.glob("*/*.DAT"):
            spec = {"JT": "0B41", "JU": "0B42"}.get(f.name[:2])
            if spec is None or len(f.stem) != 18:
                continue
            st = f.stat()
            sig = [st.st_size, st.st_mtime_ns]
            dest = out / spec / f.stem[2:6] / f"{f.stem[2:]}.txt"
            if done.get(str(f)) == sig and dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, dest)
            done[str(f)] = sig
            copied += 1
            if copied % 5000 == 0:
                print(f"  時系列オッズ {copied:,} ファイル", flush=True)
    print(f"  時系列オッズ: {copied:,} ファイルを写した", flush=True)


def extra(src: Path, out: Path, state: dict) -> None:
    """JV-Link で直接取ったファイル（JV レコード）を、行の種別ごとに振り分ける。"""
    done = state.setdefault("extra", {})
    ts_add: dict[Path, list[bytes]] = defaultdict(list)
    n_files = 0
    for f in sorted(p for p in src.rglob("*") if p.is_file() and p.suffix.upper() in (".DAT", ".TXT")):
        st = f.stat()
        sig = [st.st_size, st.st_mtime_ns]
        if done.get(str(f)) == sig:
            continue
        groups: dict[str, list[bytes]] = defaultdict(list)
        # 調教は TARGET と同じ省いた形で保存していることがある（ファイル名が HC・WC で始まり、行が種別で始まらない）
        train_fix = _train_fix(f.name[:2]) if f.name[:2] in TRAIN_KIND else None
        for line in _lines(f):
            if train_fix and line[:2] != f.name[:2].encode():
                line = train_fix(line) or b""
            t = line[:2]
            if t in (b"RA", b"SE", b"HR"):
                groups["RACE"].append(line)
            elif t == b"HC":
                groups["SLOP"].append(line)
            elif t == b"WC":
                groups["WOOD"].append(line)
            elif t == b"UM":
                groups["DIFN"].append(line)
            elif t in (b"O1", b"O2"):
                m = KEY_RE.match(line)
                if m:
                    key = m.group(1).decode()
                    ts_add[out / ("0B41" if t == b"O1" else "0B42") / key[:4] / f"{key}.txt"].append(line)
        name = f"{f.parent.name}_{f.stem}.txt"
        for g, lines in groups.items():
            d = out / g / "update" / name
            d.parent.mkdir(parents=True, exist_ok=True)
            d.write_bytes(b"".join(x + b"\r\n" for x in lines))
        done[str(f)] = sig
        n_files += 1
    for dest, lines in ts_add.items():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "ab") as fh:
            fh.write(b"".join(x + b"\r\n" for x in lines))
    print(f"  {src}: {n_files:,} ファイル（時系列 {len(ts_add):,} レースに足した）", flush=True)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--target", type=Path, default=Path(r"C:\TFJV"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--extra", type=Path, nargs="*", default=[])
    ap.add_argument("--from-year", type=int, default=2004, help="成績・坂路・時系列をこの年から（馬とウッドは全部）")
    ap.add_argument("--only", nargs="*", default=["race", "horses", "training", "timeseries", "extra"])
    a = ap.parse_args()
    if a.out.resolve().is_relative_to(a.target.resolve()):
        sys.exit("--out を TARGET のフォルダの中にしないでください")
    a.out.mkdir(parents=True, exist_ok=True)
    state_path = a.out / "_target_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    try:
        for name, fn in [("race", lambda: race(a.target, a.out, state, a.from_year)), ("horses", lambda: horses(a.target, a.out, state)),
                         ("training", lambda: training(a.target, a.out, state, a.from_year)),
                         ("timeseries", lambda: timeseries(a.target, a.out, state, a.from_year))]:
            if name in a.only:
                print(f"[{name}]", flush=True)
                fn()
        if "extra" in a.only:
            for src in a.extra:
                print(f"[extra] {src}", flush=True)
                extra(src, a.out, state)
    finally:
        state_path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
