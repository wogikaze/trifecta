"""生データ（TRIFECTA_RAW の JV レコード）から、特徴量の元になる表を作る。

- races: 1 行 = 1 頭（出走表の列 + 結果の列）。障害レースは除く
- race_info: 1 行 = 1 レース（天候・仮柵・重量・年齢条件・ラップ・勝ちタイムなど）
- training: 1 行 = 1 本の追い切り（坂路 HC・ウッド WC）
- blinker: 馬ごとのブリンカー使用区分（SE レコード）

JV レコードの位置は 0 始まりのバイト（移植元で成績 CSV と突き合わせて確かめたもの）:
  共通の鍵 11-14 開催年 / 15-18 月日 / 19-20 場 / 21-22 回 / 23-24 日目 / 25-26 R
  SE: 28-29 馬番 / 30-39 血統登録番号 / 40-75 馬名 / 78 性別 / 80-81 毛色 / 82-83 馬齢 / 84 東西所属 / 85-89 調教師コード /
      90-97 調教師名 / 98-103 馬主コード / 104-167 馬主名 / 288-290 負担重量 / 294 ブリンカー / 296-300 騎手コード / 306-313 騎手名 /
      324-326 馬体重 / 331 異常区分 / 332-333 入線順位 / 334-335 確定着順 / 338-341 走破タイム / 351-358 1〜4 角 /
      359-362 単勝オッズ / 363-364 人気 / 365-372 本賞金 / 390-392 上がり 3F
  RA: 614 グレード / 616-617 競走種別 / 618-620 競走記号 / 621 重量種別 / 634-636 競走条件 / 697-700 距離 / 705-706 トラック /
      709-710 コース区分 / 873-876 発走時刻 / 881-882 登録頭数 / 887 天候 / 888 芝の馬場 / 889 ダートの馬場 /
      890-964 ハロンタイム / 969 前 3F / 972 前 4F / 975 後 3F / 978 後 4F
  UM: 13-20 血統登録番号の下 8 桁 / 40-45 生年月 / 214-249 父 / 260-295 母 / 398-433 母父 / 890-961 生産者名
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from . import codes as C

RESULT_SE = {"abnormal": (331, 332), "arrival_order": (332, 334), "rank": (334, 336), "time_raw": (338, 342),
             "corner1": (351, 353), "corner2": (353, 355), "corner3": (355, 357), "corner4": (357, 359),
             "odds_raw": (359, 363), "popularity": (363, 365), "prize_raw": (365, 373), "l3f_raw": (390, 393)}


# ---------------------------------------------------------------- 生データのファイル


def _year_files(d: Path, from_year: int) -> list[Path]:
    return sorted(p for p in d.glob("*.txt") if not p.stem.isdigit() or int(p.stem) >= from_year)


def race_files(raw: Path, from_year: int) -> list[Path]:
    """RACE/<年>.txt（年の順）→ RACE/update/*.txt（名前の順）。後のファイルほど新しい版として扱う。"""
    return _year_files(raw / "RACE", from_year) + sorted((raw / "RACE" / "update").glob("*.txt"))


def lines(files: list[Path], kinds: tuple[bytes, ...]) -> Iterator[bytes]:
    for f in files:
        with open(f, "rb", buffering=1 << 22) as fh:
            for ln in fh:
                if ln[:2] in kinds:
                    yield ln.rstrip(b"\r\n")


def _s(b: bytes) -> str:
    return b.decode("cp932", errors="replace").strip("　 ")


def _name18(s: str) -> str:
    """成績 CSV と同じ形（馬主・生産者）: 全角の空白を除き、全角英数を半角にし、cp932 で 18 バイトまでで切る。"""
    s = re.sub(r"(?<=[A-Za-zＡ-Ｚａ-ｚ.．])　(?=[A-Za-zＡ-Ｚａ-ｚ])", " ", s)
    s = unicodedata.normalize("NFKC", s.replace("　", ""))
    out, n = "", 0
    for ch in s:
        w = len(ch.encode("cp932", errors="replace"))
        if n + w > 18:
            break
        out, n = out + ch, n + w
    return out.rstrip()


def key(ln: bytes) -> tuple[pd.Timestamp, str]:
    date = pd.Timestamp(ln[11:19].decode())
    race_id = (ln[19:21] + ln[13:15]).decode() + C.HEX[int(ln[21:23])] + C.HEX[int(ln[23:25])] + ln[25:27].decode()
    return date, race_id


def race_key16(date: pd.Timestamp, race_id: str) -> str:
    """race_id → JV のレースキー（年月日 8 + 場 2 + 回 2 + 日目 2 + R 2）。"""
    return f"{date:%Y%m%d}{race_id[:2]}{C.HEX.index(race_id[4]):02d}{C.HEX.index(race_id[5]):02d}{race_id[6:8]}"


# ---------------------------------------------------------------- SE・RA・UM

KUBUN_ORDER = {**{str(i): i for i in range(1, 8)}, "9": 8, "0": 9}


def read_se(files: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """出走表の列（JRA 中央 10 場、中止・削除区分を除く最新版）と、確定成績（データ区分 7）の結果の列。"""
    rows, res = [], []
    for ln in lines(files, (b"SE",)):
        if len(ln) < 553 or not ln[28:30].isdigit():
            continue
        jyo = ln[19:21].decode(errors="replace")
        if jyo not in C.PLACE:
            continue
        date, race_id = key(ln)
        kubun = ln[2:3].decode()
        rows.append({"kubun": kubun, "kord": KUBUN_ORDER.get(kubun, 0), "made": ln[3:11].decode(), "date": date, "race_id": race_id,
                     "place": C.PLACE[jyo], "kai": int(ln[21:23]), "nichi": int(ln[23:25]), "race_no": int(ln[25:27]),
                     "umaban": int(ln[28:30]), "horse_id": ln[32:40].decode(), "horse_name": _s(ln[40:76]),
                     "sex": C.SEX.get(ln[78:79].decode()), "color_code": ln[80:82].decode(), "age": int(ln[82:84]),
                     "affiliation": C.AFFILIATION.get(ln[84:85].decode()), "trainer_id": ln[85:90].decode(), "trainer": _s(ln[90:98]),
                     "owner_code": ln[98:104].decode(), "owner": _s(ln[104:168]), "weight_carried": int(ln[288:291]) / 10,
                     "blinker": ln[294:295].decode(), "jockey_id": ln[296:301].decode(), "jockey": _s(ln[306:314]),
                     "body_weight": int(ln[324:327]) if ln[324:327].strip().isdigit() else 0})
        if ln[:3] == b"SE7":
            r = {"made": ln[3:11].decode(), "race_horse_id": race_id + ln[28:30].decode()}
            for k, (a, b) in RESULT_SE.items():
                r[k] = ln[a:b].decode(errors="replace")
            res.append(r)
    se = pd.DataFrame(rows)
    if se.empty:
        return se, _results(pd.DataFrame(res))
    # 同じ馬・同じ開催日・同じレースは最新版（削除 0・中止 9 を優先）を残し、削除・中止は除外する
    se = se.sort_values(["made", "kord"], kind="stable").drop_duplicates(["date", "race_id", "horse_id"], keep="last")
    se = se[~se["kubun"].isin(["0", "9"])]
    se = se.sort_values(["date", "made", "kord"], kind="stable").drop_duplicates(["race_id", "horse_id"], keep="last").drop(columns="kord")
    numbered = se.groupby("race_id")["umaban"].transform("max") > 0
    se = se[~(numbered & (se["umaban"] == 0))]
    return se, _results(pd.DataFrame(res))


def _results(d: pd.DataFrame) -> pd.DataFrame:
    if d.empty:
        return pd.DataFrame(columns=["race_horse_id"])
    d = d.sort_values("made").drop_duplicates("race_horse_id", keep="last")
    num = lambda s: pd.to_numeric(s.str.strip(), errors="coerce")
    t = d["time_raw"]
    d["time_sec"] = (num(t.str[0]) * 60 + num(t.str[1:3]) + num(t.str[3]) / 10).where(num(t) > 0)
    d["win_odds"] = (num(d["odds_raw"]) / 10).where(num(d["odds_raw"]) > 0)
    d["prize"] = (num(d["prize_raw"]).fillna(0) / 100).astype(int)
    d["last3f"] = (num(d["l3f_raw"]) / 10).where(num(d["l3f_raw"]) > 0)
    for c in ["abnormal", "arrival_order", "rank", "corner1", "corner2", "corner3", "corner4", "popularity"]:
        d[c] = num(d[c]).fillna(0).astype(int)
    return d[["race_horse_id", "abnormal", "arrival_order", "rank", "time_sec", "corner1", "corner2", "corner3", "corner4",
              "win_odds", "popularity", "prize", "last3f"]]


def read_ra(files: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """レースの条件（JRA 中央 10 場、中止・削除を除く最新版）と、確定成績（データ区分 7）のラップの列。"""
    rows, res = [], []
    for ln in lines(files, (b"RA",)):
        if len(ln) < 885:
            continue
        jyo = ln[19:21].decode(errors="replace")
        if jyo not in C.PLACE:
            continue
        date, race_id = key(ln)
        kubun = ln[2:3].decode()
        trk = int(ln[705:707]) if ln[705:707].isdigit() else 0
        rows.append({"kubun": kubun, "kord": KUBUN_ORDER.get(kubun, 0), "made": ln[3:11].decode(), "date": date, "race_id": race_id,
                     "grade": ln[614:615].decode().strip(),
                     "title": _s(ln[32:92]), "kind": ln[616:618].decode(), "mark": ln[618:621].decode(), "wtype": ln[621:622].decode(),
                     "cond": ln[634:637].decode(), "distance": int(ln[697:701]), "track": trk, "rail_code": _s(ln[709:711]),
                     "start": ln[873:877].decode(), "n_horses": int(ln[881:883]), "weather_code": ln[887:888].decode(),
                     "turf_going": ln[888:889].decode(), "dirt_going": ln[889:890].decode()})
        if ln[:3] == b"RA" + b"7" and len(ln) >= 985:
            laps = [int(ln[890 + 3 * i: 893 + 3 * i]) / 10 for i in range(25) if ln[890 + 3 * i: 893 + 3 * i].isdigit()]
            laps = [x for x in laps if x > 0]
            t3 = lambda a: int(ln[a:a + 3]) / 10 if ln[a:a + 3].isdigit() and int(ln[a:a + 3]) > 0 else np.nan
            res.append({"made": ln[3:11].decode(), "race_id": race_id, "race_f3f": t3(969), "race_f4f": t3(972),
                        "race_l3f": t3(975), "race_l4f": t3(978), "race_f5f": round(sum(laps[:5]), 1) if len(laps) >= 5 else np.nan,
                        "race_l5f": round(sum(laps[-5:]), 1) if len(laps) >= 5 else np.nan})
    ra = pd.DataFrame(rows)
    if not ra.empty:
        ra = ra.sort_values(["made", "kord"], kind="stable").drop_duplicates(["date", "race_id"], keep="last")
        ra = ra[~ra["kubun"].isin(["0", "9"])]
        ra = ra.sort_values(["date", "made", "kord"], kind="stable").drop_duplicates("race_id", keep="last").drop(columns=["kubun", "kord"])
        ra["surface"] = np.select([ra["track"].between(10, 22), ra["track"].between(23, 29)], ["芝", "ダ"], "障")
        ra["course_flag"] = np.select([ra["track"].isin([12, 13, 14, 16, 18, 19, 20]), ra["track"].between(23, 29), ra["track"] >= 51],
                                      [8, 1, 2], 0)
        gcode = np.where(ra["surface"] == "芝", ra["turf_going"], ra["dirt_going"])
        ra["going"] = pd.Series(gcode, index=ra.index).map(C.GOING)
    lap = pd.DataFrame(res)
    if not lap.empty:
        lap = lap.sort_values("made").drop_duplicates("race_id", keep="last").drop(columns="made")
    return ra, lap


def read_um(raw: Path) -> pd.DataFrame:
    files = [raw / "DIFN" / "all.txt"] + sorted((raw / "DIFN" / "update").glob("*.txt"))
    rows = []
    for ln in lines([f for f in files if f.exists()], (b"UM",)):
        if len(ln) < 960:
            continue
        rows.append({"horse_id": ln[13:21].decode(), "birth": ln[40:46].decode(), "sire": _s(ln[214:250]),
                     "dam": _s(ln[260:296]), "broodmare_sire": _s(ln[398:434]), "breeder": _s(ln[890:962]),
                     "um_color_code": ln[202:204].decode(), "um_owner": _s(ln[988:1052])})
    return pd.DataFrame(rows).drop_duplicates("horse_id", keep="last")


# ---------------------------------------------------------------- races・race_info


def build_races(raw: Path, start: str, end: str | None = None, extra: list[Path] | None = None,
                results_before: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """start 以降（end より前）のレースの races・race_info と、ブリンカー（race_id・umaban・blinker）を返す。
    結果がまだのレース（出走表だけ）も rank = 0 で入る。
    extra = 後から足す出走表のファイル（当日の 0B15）。results_before を渡すと、その日以降のレースの結果を使わない（やり直しの検証用）。"""
    start = pd.Timestamp(start)
    files = race_files(raw, start.year)
    se, res = read_se(files)
    ra, lap = read_ra(files)
    if results_before is not None:  # その日以降は、生データのどの版（結果・確定後の馬場など）も使わない
        cut = pd.Timestamp(results_before)
        later = set(se.loc[se["date"] >= cut, "race_id"]) | set(ra.loc[ra["date"] >= cut, "race_id"])
        se, ra = se[~se["race_id"].isin(later)], ra[~ra["race_id"].isin(later)]
        res = res[~res["race_horse_id"].str[:8].isin(later)] if len(res) else res
        lap = lap[~lap["race_id"].isin(later)] if len(lap) else lap
    if extra:
        se_x, _ = read_se(list(extra))
        ra_x, _ = read_ra(list(extra))
        se = pd.concat([se, se_x]).sort_values(["made", "kubun"], kind="stable").drop_duplicates(["race_id", "horse_id"], keep="last")
        ra = pd.concat([ra, ra_x]).sort_values("made", kind="stable").drop_duplicates("race_id", keep="last")
    um = read_um(raw)
    keep = (se["date"] >= start) & ((se["date"] < pd.Timestamp(end)) if end else True)
    e = se[keep].merge(ra.drop(columns=["made", "date"]), on="race_id", how="left")
    e = e[e["surface"] != "障"].merge(um, on="horse_id", how="left")
    e["breeder"] = e["breeder"].map(lambda s: _name18(s) if isinstance(s, str) else s)
    for c in ["sire", "dam", "broodmare_sire"]:      # 成績 CSV の表記（全角数字 → 半角）にそろえる
        e[c] = e[c].map(lambda s: unicodedata.normalize("NFKC", s) if isinstance(s, str) else s)
    # 馬主・毛色は成績 CSV と同じく競走馬マスタ（UM）の今の値（無い馬だけレース当時の SE の値）
    e["owner"] = e["um_owner"].where(e["um_owner"].fillna("") != "", e["owner"]).map(_name18)
    e["color_code"] = e["um_color_code"].where(e["um_color_code"].fillna("").str.strip() != "", e["color_code"])
    gc = e["grade"] + "|" + e["cond"]
    out = pd.DataFrame({
        "kai": e["kai"], "place": e["place"], "nichi": e["nichi"], "race_no": e["race_no"],
        "class_code": gc.map(C.CLASS_CODE), "surface": e["surface"], "course_flag": e["course_flag"], "distance": e["distance"],
        "going": e["going"], "horse_name": e["horse_name"], "sex": e["sex"], "age": e["age"], "jockey": e["jockey"],
        "weight_carried": e["weight_carried"], "n_horses": e["n_horses"], "umaban": e["umaban"],
        "body_weight": e["body_weight"], "trainer": e["trainer"], "affiliation": e["affiliation"], "horse_id": e["horse_id"],
        "jockey_id": e["jockey_id"], "trainer_id": e["trainer_id"], "race_horse_id": e["race_id"] + e["umaban"].map("{:02d}".format),
        "owner": e["owner"], "breeder": e["breeder"], "sire": e["sire"], "dam": e["dam"], "broodmare_sire": e["broodmare_sire"],
        "color": e["color_code"].map(C.COLOR), "birth": e["birth"], "date": e["date"], "race_id": e["race_id"]})
    for c in ["class_code", "distance", "n_horses", "age", "course_flag"]:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0).astype(int)
    # 改名した騎手・調教師はコードごとに一番新しい名前にそろえる（成績 CSV と同じ。名前で集計する特徴量が途切れない）
    for name, code in [("jockey", "jockey_id"), ("trainer", "trainer_id")]:
        latest = out.sort_values("date", kind="stable").drop_duplicates(code, keep="last").set_index(code)[name]
        out[name] = out[code].map(latest).fillna(out[name])
    blinker = pd.DataFrame({"race_id": e["race_id"], "umaban": e["umaban"], "blinker": pd.to_numeric(e["blinker"], errors="coerce")})

    ri = e.drop_duplicates("race_id")
    info = pd.DataFrame({"date": ri["date"], "place": ri["place"], "race_no": ri["race_no"], "race_id": ri["race_id"],
                         "weather": ri["weather_code"].map(C.WEATHER), "rail": ri["rail_code"].map(C.RAIL).fillna("なし"),
                         "weight_type": ri["wtype"].map(C.WEIGHT_TYPE).fillna("不明"), "age_cond": ri["kind"].map(C.AGE_COND),
                         "filly_only": ri["mark"].map(C.FILLY_ONLY).fillna(0).astype(int), "mixed": ri["mark"].map(C.MIXED).fillna(0).astype(int),
                         "start": ri["start"]})
    out, info = _attach(out, info, res, lap)
    return out, info, blinker


def _attach(out: pd.DataFrame, info: pd.DataFrame, res: pd.DataFrame, lap: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """結果の列（成績 CSV と同じ決まり）を足す。結果の無い馬は rank 0・タイムなし。"""
    out = out.merge(res, on="race_horse_id", how="left")
    for c in ["abnormal", "arrival_order", "rank", "corner1", "corner2", "corner3", "corner4", "popularity", "prize"]:
        out[c] = out[c].fillna(0).astype(int)
    ok = (out["rank"] > 0) & out["time_sec"].notna()
    win = out["race_id"].map(out[ok & (out["rank"] == 1)].groupby("race_id")["time_sec"].min())
    sec = out["race_id"].map(out[ok & (out["rank"] == 2)].groupby("race_id")["time_sec"].min())
    out["time_diff"] = np.where(out["rank"] == 1, win - sec, out["time_sec"] - win)
    out["time_diff"] = pd.Series(out["time_diff"]).where(ok, 999.9).round(1)
    out["pci"] = (((out["time_sec"] - out["last3f"]) / ((out["distance"] - 600) / 200)) / (out["last3f"] / 3) * 100 - 50).round(1).fillna(0.0)
    out["time_sec"] = out["time_sec"].round(1).fillna(0.0)
    out["last3f"] = out["last3f"].where(out["last3f"] < 90).fillna(0.0)
    agg = out[ok].groupby("race_id").agg(race_win_time=("time_sec", lambda s: s[out.loc[s.index, "rank"] == 1].min()))
    # 完走馬の平均タイムは成績 CSV と同じく小数 2 桁に四捨五入（0.1 秒単位の整数で計算して丸めの誤差を避ける）
    tenths = (out.loc[ok, "time_sec"] * 10).round().astype("int64")
    s, n = tenths.groupby(out.loc[ok, "race_id"]).sum(), tenths.groupby(out.loc[ok, "race_id"]).size()
    agg["race_mean_time"] = ((s * 20 + n) // (2 * n)) / 100
    agg["race_top_l3f"] = out[out["last3f"] > 0].groupby("race_id")["last3f"].min()
    info = info.merge(lap, on="race_id", how="left") if not lap.empty else info
    info = info.merge(agg, on="race_id", how="left")
    for c in ["race_f3f", "race_f4f", "race_f5f", "race_l5f", "race_l4f", "race_l3f", "race_win_time", "race_mean_time", "race_top_l3f"]:
        if c not in info:
            info[c] = np.nan
    return out.sort_values(["date", "race_id", "umaban"]).reset_index(drop=True), info.sort_values(["date", "place", "race_no"]).reset_index(drop=True)


# ---------------------------------------------------------------- 調教


def _fixed(files: list[Path], kind: bytes, width: int) -> np.ndarray:
    """HC・WC レコードの先頭 11 バイト（種別・データ区分・作成日）を除いた固定長の文字配列。"""
    rows = [ln[11:] for ln in lines([f for f in files if f.exists()], (kind,)) if len(ln) == width + 11]
    if not rows:
        return np.zeros((0, width), dtype="S1")
    return np.frombuffer(b"".join(rows), dtype="S1").reshape(-1, width)


def _num(a: np.ndarray, s: int, e: int, scale: float = 1.0) -> np.ndarray:
    v = a[:, s:e].copy().view(f"S{e - s}").ravel()
    return pd.to_numeric(pd.Series(v.astype(str)), errors="coerce").to_numpy(dtype=float) / scale


def _common(a: np.ndarray, kind: str) -> pd.DataFrame:
    date = a[:, 1:9].copy().view("S8").ravel().astype(str)
    hid = a[:, 13:23].copy().view("S10").ravel().astype(str)
    return pd.DataFrame({"kind": kind, "center": _num(a, 0, 1).astype(int), "date": pd.to_datetime(date, format="%Y%m%d"),
                         "time": _num(a, 9, 13).astype(int), "horse_id10": hid, "horse_id": [h[2:] for h in hid]})


def read_training(raw: Path, from_year: int) -> pd.DataFrame:
    """坂路（kind = slope）とウッド（wood）の追い切り。0 は計測なしとして欠損にする。"""
    hc = _fixed(_year_files(raw / "SLOP", from_year) + sorted((raw / "SLOP" / "update").glob("*.txt")), b"HC", 47)
    h = _common(hc, "slope")
    for name, (s, e) in {"f4": (23, 27), "lap4": (27, 30), "f3": (30, 34), "lap3": (34, 37),
                         "f2": (37, 41), "lap2": (41, 44), "lap1": (44, 47)}.items():
        h[name] = _num(hc, s, e, 10)
    wc = _fixed([raw / "WOOD" / "all.txt"] + sorted((raw / "WOOD" / "update").glob("*.txt")), b"WC", 92)
    w = _common(wc, "wood")
    w["course"], w["direction"] = _num(wc, 23, 24).astype(int), _num(wc, 24, 25).astype(int)
    for i, f in enumerate(range(10, 1, -1)):
        s = 26 + 7 * i
        w[f"f{f}"], w[f"lap{f}"] = _num(wc, s, s + 4, 10), _num(wc, s + 4, s + 7, 10)
    w["lap1"] = _num(wc, 89, 92, 10)
    df = pd.concat([h, w], ignore_index=True).drop_duplicates(["kind", "horse_id10", "date", "time"], keep="last")
    lap_cols = [c for c in df.columns if c.startswith(("f", "lap")) and c[-1].isdigit()]
    df[lap_cols] = df[lap_cols].where(df[lap_cols] > 0)
    return df.sort_values(["horse_id", "date", "time"]).reset_index(drop=True)
