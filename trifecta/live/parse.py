"""速報データ（``raw/realtime/<dataspec>/<YYYYMMDD>/<key>_<HHMMSS>.txt``）を Polars テーブルへ変換するパーサ。

入力ファイルは ``windows/jravan/jv_realtime.py`` が出力する。
0B30 の 1 ファイルには 1 レース分の O1〜O6（単複枠、馬連、ワイド、馬単、3連複、3連単）が各 1 レコード含まれる。
レコード形式は蓄積系の O1〜O6 と同一であるため、パース処理には ``jvdata.tables`` を再利用する。

時刻列は 2 種類を区別して扱う。

- ``captured_at``: ローカルで記録した時刻（ファイル名の HHMMSS と親ディレクトリの日付）。**判断時刻に参照可能かの判定には必ずこの時刻を使う。**
- ``announced_at``: レコード内の発表月日時分（JRA がオッズを発表した時刻）。

同一発表が複数回ポーリングされるため、内容が同一のレコードは SHA-1 先頭 16 桁の ``version`` 単位で重複排除し、
オッズ本体は version ごとに 1 回のみ保持する。各記録時刻にどの版が観測されたかは ``captures`` テーブルで管理する。

    parse_day(date, raw_root, layouts) -> {テーブル名: DataFrame}
    write_day(tables, out_root, date)       # <out_root>/<YYYYMMDD>/<テーブル名>.parquet へ保存
    read_day(out_root, date) -> {テーブル名: DataFrame}

出力テーブル一覧:

- ``captures``: race_key, rtype, captured_at, announced_at, data_kubun, version, file
- ``win_place``（O1）: version, race_key, umaban, win_odds, win_status, place_odds_min, place_odds_max, place_status, …
- ``bracket``（O1 の枠連）: version, race_key, combination, a, b, odds, pop, status, vote_total
- ``quinella`` / ``wide`` / ``exacta`` / ``trio`` / ``trifecta``（O2〜O6）: version, race_key, combination, a, b[, c],
  odds（ワイドは odds_min、odds_max）, pop, status, vote_total
- ``schedule``（0B15 の RA）: race_key, post_at（出走表の発走時刻）, captured_at
- ``post_changes``（0B14 の TC）: race_key, post_at_new, post_at_old, announced_at, captured_at（初回記録時刻）
- ``scratches``（0B14 の AV）: race_key, umaban, reason_code, announced_at, captured_at
- ``horse_weights``（0B11 の WH）: race_key, umaban, horse_weight, weight_diff, announced_at, captured_at（初回記録時刻）
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

from trifecta.jvdata import tables as T
from trifecta.jvdata.layout import Layout
from trifecta.jvdata.parse import Batch

ODDS_SPEC = "0B30"
CHANGE_SPEC = "0B14"
CARD_SPEC = "0B15"
WEIGHT_SPEC = "0B11"
ODDS_TABLES = {"O1": "win_place", "O2": "quinella", "O3": "wide", "O4": "exacta", "O5": "trio", "O6": "trifecta"}
BRACKET = "bracket"
_NAME_RE = re.compile(r"^(?P<key>\d{8,16})_(?P<hms>\d{6})$")
CAPTURE_SCHEMA = {"race_key": pl.String, "rtype": pl.String, "captured_at": pl.Datetime("us"),
                  "announced_at": pl.Datetime("us"), "data_kubun": pl.String, "version": pl.String, "file": pl.String}


def capture_time(path: Path, fetch_log: dict[str, datetime] | None = None) -> tuple[str, datetime]:
    """ファイル名から (key, 記録時刻) を取得する。日付は親ディレクトリ名（YYYYMMDD）を用いる。

    前日夜に取得されたファイルでは親ディレクトリの日付と実記録日がずれるため、取得ログ（fetch_log）に該当があればそちらを優先する。
    """
    m = _NAME_RE.match(path.stem)
    if not m:
        raise ValueError(f"速報の記録のファイル名でない: {path.name}")
    if fetch_log and path.name in fetch_log:
        return m["key"], fetch_log[path.name]
    return m["key"], datetime.strptime(path.parent.name + m["hms"], "%Y%m%d%H%M%S")


def load_fetch_log(path: Path) -> dict[str, datetime]:
    """jv_realtime.py のログ（logs/realtime_<YYYYMMDD>.jsonl）から ファイル名 -> fetched_at（naive 現地時刻）の対応表を作る。"""
    out: dict[str, datetime] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(line)
            name = re.split(r"[\\/]", e["out"])[-1]
            out[name] = datetime.fromisoformat(e["fetched_at"]).replace(tzinfo=None)
        except (KeyError, ValueError):
            continue
    return out


def _version(line: bytes) -> str:
    return hashlib.sha1(line).hexdigest()[:16]


def read_file(path: Path) -> list[bytes]:
    with open(path, "rb") as f:
        return [x.rstrip(b"\r\n") for x in f if len(x) > 2]


def _announced(b: Batch) -> pl.DataFrame:
    """レコードごとの race_key・データ区分・発表時刻。"""
    return T.announced_at(pl.DataFrame({"race_key": T.race_key(b), "data_kubun": b.str("データ区分"),
                                        "announced_mdhm": b.str("発表月日時分")}))


def parse_bracket(b: Batch) -> pl.DataFrame:
    """O1 の枠連オッズを (レコード, 組番) の縦持ち形式へ変換する。組番が空白の枠は除外する。"""
    g = "枠連オッズ"
    cnum = b.num(f"{g}.組番", None)
    keep = ~np.isnan(cnum) & (cnum > 0)
    rec = np.repeat(np.arange(len(b)), cnum.shape[1]).reshape(cnum.shape)[keep]
    code = T._status_codes(b, f"{g}.オッズ")[keep]
    ok = code == 0
    cv = cnum[keep].astype(np.int64)
    return pl.DataFrame({
        "_order": pl.Series(rec, dtype=pl.Int64),
        "race_key": T.race_key(b)[rec],
        "combination": pl.Series(b.raw(f"{g}.組番", None)[keep]).cast(pl.String),
        "a": pl.Series(cv // 10, dtype=pl.Int8), "b": pl.Series(cv % 10, dtype=pl.Int8),
        "odds": T._ser("odds", np.where(ok, b.num(f"{g}.オッズ", None)[keep] / 10, np.nan), pl.Float64),
        "pop": T._ser("pop", np.where(ok, b.num(f"{g}.人気順", None)[keep], np.nan), pl.Int16),
        "status": T._status_series("status", code),
        "vote_total": T._ser("vote_total", b.num("枠連票数合計", 0, 100.0)[rec], pl.Int64),
    })


def parse_odds_records(rtype: str, layout: Layout, lines: list[bytes], with_bracket: bool = True
                       ) -> dict[str, pl.DataFrame]:
    """同一レコード種別（O1〜O6）のレコード群を version 単位のテーブルへ変換する。O1 は win_place と bracket の 2 テーブルを返す。"""
    b = Batch(layout, lines)
    order = np.arange(len(b))
    ver = pl.DataFrame({"_order": pl.Series(order, dtype=pl.Int64), "version": [_version(x) for x in lines]})
    out = {}
    if rtype == "O1":
        df = T.parse_o1(b, order).drop("announced_mdhm", "created_date", "_rank", "data_kubun",
                                       "_place_umaban_mismatch")
        out[ODDS_TABLES[rtype]] = df
        if with_bracket and "枠連オッズ.組番" in layout.fields:
            out[BRACKET] = parse_bracket(b)
    else:
        out[ODDS_TABLES[rtype]] = T.parse_exotic(b, rtype, order).drop("created_date", "_rank", "data_kubun",
                                                                       "sale_flag")
    return {k: v.join(ver, on="_order", how="left").drop("_order").select("version", pl.exclude("version"))
            for k, v in out.items()}


def parse_odds_files(files: list[tuple[Path, datetime]], layouts: dict[str, Layout]) -> dict[str, pl.DataFrame]:
    """0B30 ファイル一覧から captures と各券種オッズのテーブルを生成する。

    レイアウト未定義の種別や、ファイル名の key とレコード内の race_key が一致しないレコードは除外する。
    """
    uniq: dict[str, dict[str, bytes]] = {r: {} for r in ODDS_TABLES}
    caps: list[tuple] = []
    for path, cap in files:
        key = _NAME_RE.match(path.stem)["key"]
        for line in read_file(path):
            rtype = line[:2].decode("ascii", errors="replace")
            if rtype not in ODDS_TABLES or rtype not in layouts or line[11:27].decode("ascii", "replace") != key:
                continue
            v = _version(line)
            uniq[rtype].setdefault(v, line)
            caps.append((key, rtype, cap, v, path.name))
    out: dict[str, pl.DataFrame] = {}
    ann = []
    for rtype, d in uniq.items():
        if not d:
            continue
        lines = list(d.values())
        out |= parse_odds_records(rtype, layouts[rtype], lines)
        a = _announced(Batch(layouts[rtype], lines)).with_columns(version=pl.Series(list(d)), rtype=pl.lit(rtype))
        ann.append(a.select("rtype", "version", "data_kubun", "announced_at"))
    cap_df = pl.DataFrame(caps, schema=["race_key", "rtype", "captured_at", "version", "file"], orient="row",
                          schema_overrides={"captured_at": pl.Datetime("us")})
    if ann:
        cap_df = cap_df.join(pl.concat(ann), on=["rtype", "version"], how="left")
    else:
        cap_df = cap_df.with_columns(data_kubun=pl.lit(None, pl.String), announced_at=pl.lit(None, pl.Datetime("us")))
    out["captures"] = cap_df.select(list(CAPTURE_SCHEMA)).cast(CAPTURE_SCHEMA).sort("race_key", "rtype", "captured_at")
    return out


def _first_captures(files: list[tuple[Path, datetime]], rtype: str) -> dict[bytes, datetime]:
    """レコード本体 -> 初回記録時刻の対応表を作る（0B14 は毎回全件取得されるため重複レコードをまとめる）。"""
    first: dict[bytes, datetime] = {}
    for path, cap in sorted(files, key=lambda x: x[1]):
        for line in read_file(path):
            if line[:2] == rtype.encode() and line not in first:
                first[line] = cap
    return first


def _hhmm_at(race_key: pl.Expr, hhmm: pl.Expr) -> pl.Expr:
    return (race_key.str.slice(0, 8) + hhmm).str.strptime(pl.Datetime("us"), "%Y%m%d%H%M", strict=False)


def parse_changes(files: list[tuple[Path, datetime]], layouts: dict[str, Layout]) -> dict[str, pl.DataFrame]:
    """0B14 から発走時刻変更（TC）と出走取消・競走除外（AV）を抽出する。captured_at には各レコードの初回記録時刻を入れる。"""
    out = {}
    first = _first_captures(files, "TC")
    b = Batch(layouts["TC"], list(first))
    tc = _announced(b).with_columns(new=pl.Series(b.str("変更後発走時刻"), dtype=pl.String),
                                    old=pl.Series(b.str("変更前発走時刻"), dtype=pl.String),
                                    captured_at=pl.Series(list(first.values()), dtype=pl.Datetime("us")))
    out["post_changes"] = tc.select("race_key", post_at_new=_hhmm_at(pl.col("race_key"), pl.col("new")),
                                    post_at_old=_hhmm_at(pl.col("race_key"), pl.col("old")),
                                    announced_at="announced_at", captured_at="captured_at").sort("captured_at", "race_key")
    first = _first_captures(files, "AV")
    b = Batch(layouts["AV"], list(first))
    av = _announced(b).with_columns(umaban=T._ser("umaban", b.num("馬番"), pl.Int16),
                                    reason_code=pl.Series(b.str("事由区分"), dtype=pl.String),
                                    captured_at=pl.Series(list(first.values()), dtype=pl.Datetime("us")))
    out["scratches"] = av.select("race_key", "umaban", "reason_code", "announced_at", "captured_at").sort(
        "captured_at", "race_key")
    return out


def parse_schedule(path: Path, captured_at: datetime, layouts: dict[str, Layout]) -> pl.DataFrame:
    """0B15 の RA から race_key と出走表の発走時刻。"""
    lines = [x for x in read_file(path) if x[:2] == b"RA"]
    b = Batch(layouts["RA"], lines)
    hhmm = pl.Series(b.str("発走時刻"), dtype=pl.String)
    df = pl.DataFrame({"race_key": T.race_key(b), "hhmm": hhmm,
                       "n_registered": T._ser("n_registered", b.num("登録頭数"), pl.Int16)})
    df = df.with_columns(post_at=_hhmm_at(pl.col("race_key"), pl.col("hhmm")),
                         captured_at=pl.lit(captured_at, dtype=pl.Datetime("us")))
    return df.filter(pl.col("hhmm") != "0000").select("race_key", "post_at", "n_registered", "captured_at").sort(
        "post_at", "race_key")


WEIGHT_SCHEMA = {"race_key": pl.String, "umaban": pl.Int16, "horse_weight": pl.Int16, "weight_diff": pl.Int16,
                 "announced_at": pl.Datetime("us"), "captured_at": pl.Datetime("us")}


def parse_weights(files: list[tuple[Path, datetime]], layouts: dict[str, Layout]) -> pl.DataFrame:
    """0B11（速報馬体重）の WH レコードから馬ごとの馬体重と増減を抽出する。captured_at は初回記録時刻。

    WH は 1 レース 1 レコード（馬体重情報 × 18 枠）で、発表のたびに追加・更新される。
    数値変換規則は蓄積系 SE と共通（``tables.body_weight``: 999=計量不能、000=出走取消は欠損）。
    馬番または馬体重欄が空白（未発表）の枠は出力しない。
    """
    first = _first_captures(files, "WH")
    if not first:
        return pl.DataFrame(schema=WEIGHT_SCHEMA)
    lines = list(first)
    b = Batch(layouts["WH"], lines)
    g = "馬体重情報"
    um = b.num(f"{g}.馬番", None)
    hw_raw = b.str(f"{g}.馬体重", None)
    keep = ~np.isnan(um) & (um > 0) & (hw_raw != "")
    hw, diff = T.body_weight(b.num(f"{g}.馬体重", None), b.str(f"{g}.増減符号", None), b.num(f"{g}.増減差", None))
    rec = np.repeat(np.arange(len(b)), um.shape[1]).reshape(um.shape)[keep]
    ann = _announced(b)
    caps = np.array(list(first.values()), dtype="datetime64[us]")
    df = pl.DataFrame({
        "race_key": ann["race_key"].to_numpy()[rec],
        "umaban": T._ser("umaban", um[keep], pl.Int16),
        "horse_weight": T._ser("horse_weight", hw[keep], pl.Int16),
        "weight_diff": T._ser("weight_diff", diff[keep], pl.Int16),
        "announced_at": ann["announced_at"].to_numpy()[rec],
        "captured_at": caps[rec],
    })
    return df.cast(WEIGHT_SCHEMA).sort("race_key", "umaban", "captured_at")


def weights_asof(w: pl.DataFrame | None, cutoff: datetime) -> pl.DataFrame:
    """リーク防止フィルタ: captured_at <= cutoff かつ発表時刻 <= cutoff の記録のみから、馬ごとの最新馬体重を取得する。"""
    if w is None or w.height == 0:
        return pl.DataFrame(schema=WEIGHT_SCHEMA)
    v = w.filter((pl.col("captured_at") <= cutoff)
                 & (pl.col("announced_at").is_null() | (pl.col("announced_at") <= cutoff)))
    return (v.sort("race_key", "umaban", "announced_at", "captured_at", nulls_last=False)
            .unique(["race_key", "umaban"], keep="last", maintain_order=True))


def _files(d: Path, fetch_log: dict[str, datetime] | None) -> list[tuple[Path, datetime]]:
    fs = [(p, capture_time(p, fetch_log)[1]) for p in sorted(d.glob("*.txt"))] if d.is_dir() else []
    return sorted(fs, key=lambda x: (x[0].stem.split("_")[0], x[1]))


def parse_day(date: str, raw_root: Path, layouts: dict[str, Layout], fetch_log: dict[str, datetime] | None = None,
              odds_spec: str = ODDS_SPEC) -> dict[str, pl.DataFrame]:
    """1 開催日（YYYYMMDD）の速報記録をまとめてテーブル化する。raw_root には ``raw/realtime`` を指定する。"""
    out = parse_odds_files(_files(raw_root / odds_spec / date, fetch_log), layouts)
    ch = _files(raw_root / CHANGE_SPEC / date, fetch_log)
    if ch:
        out |= parse_changes(ch, layouts)
    cards = _files(raw_root / CARD_SPEC / date, fetch_log)
    if cards:
        out["schedule"] = parse_schedule(*cards[-1], layouts)
    wh = _files(raw_root / WEIGHT_SPEC / date, fetch_log)
    if wh:
        out["horse_weights"] = parse_weights(wh, layouts)
    return out


def write_day(tables: dict[str, pl.DataFrame], out_root: Path, date: str) -> dict[str, int]:
    d = Path(out_root) / date
    d.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.write_parquet(d / f"{name}.parquet", compression="zstd")
    return {k: v.height for k, v in tables.items()}


def read_day(out_root: Path, date: str, names: list[str] | None = None) -> dict[str, pl.DataFrame]:
    d = Path(out_root) / date
    return {p.stem: pl.read_parquet(p) for p in sorted(d.glob("*.parquet")) if names is None or p.stem in names}
