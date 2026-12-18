import re
from datetime import datetime

import pandas as pd
from bs4 import BeautifulSoup, UnicodeDammit

from .utils import clean_text, parse_float, parse_horse_weight, parse_sex_age


def now_text() -> str:
    return datetime.now().isoformat(timespec="seconds")


def decode_html_payload(payload: bytes) -> str:
    decoded = UnicodeDammit(payload, is_html=True)
    if decoded.unicode_markup is None or decoded.contains_replacement_characters:
        raise ValueError(
            "SOURCE_ENCODING_ERROR: HTML cannot be decoded without data loss"
        )
    return decoded.unicode_markup


def _id_from_link(node, pattern: str) -> str:
    link = node.find("a", href=re.compile(pattern))
    if not link:
        return ""
    match = re.search(pattern, link.get("href", ""))
    return match.group(1) if match else ""


def _text_by_class(node, pattern: str) -> str:
    cell = node.find(["td", "span", "div"], class_=re.compile(pattern, re.I))
    return cell.get_text(" ", strip=True) if cell else ""


def _card_headers(table):
    if table is None:
        return {}, 0
    rows = [
        row
        for row in table.find_all("tr")
        if row.find_parent("table") is table and row.find("th")
    ]
    occupied = {}
    mapping = {}
    for r, row in enumerate(rows):
        col = 0
        for cell in row.find_all("th"):
            if cell.find_parent("tr") is not row:
                continue
            while (r, col) in occupied:
                col += 1
            height, width = int(cell.get("rowspan", 1)), int(cell.get("colspan", 1))
            if not 1 <= height <= len(rows) - r or not 1 <= width <= 20:
                raise ValueError("CARD_SCHEMA_ERROR: invalid header span")
            label = re.sub(r"\s+", "", cell.get_text())
            for rr in range(r, r + height):
                for cc in range(col, col + width):
                    if (rr, cc) in occupied:
                        raise ValueError("CARD_SCHEMA_ERROR: overlapping headers")
                    occupied[rr, cc] = label
            if width == 1:
                if label in mapping and mapping[label] != col:
                    raise ValueError("CARD_SCHEMA_ERROR: duplicate leaf header")
                mapping[label] = col
            col += width
    return mapping, max((col + 1 for _, col in occupied), default=0)


def parse_race_card(
    html: str, race_id: str, source_url: str
) -> tuple[dict, list[dict]]:
    soup = BeautifulSoup(html, "html.parser")
    page_text = soup.get_text(" ", strip=True)

    race_name = ""
    for selector in [".RaceName", ".RaceList_NameBox h1", "h1"]:
        tag = soup.select_one(selector)
        if tag:
            race_name = tag.get_text(" ", strip=True)
            break

    race_data = ""
    for selector in [".RaceData01", "div.RaceData01", "p.racedata"]:
        tag = soup.select_one(selector)
        if tag:
            race_data = tag.get_text(" ", strip=True)
            break

    race_place_info = ""
    for selector in [".RaceData02", "p.smalltxt"]:
        tag = soup.select_one(selector)
        if tag:
            race_place_info = tag.get_text(" ", strip=True)
            break

    track_type = ""
    if "芝" in race_data:
        track_type = "芝"
    elif "ダート" in race_data or "ダ" in race_data:
        track_type = "ダート"
    elif "障" in race_data:
        track_type = "障害"

    distance_match = re.search(r"(\d{3,4})m", race_data)
    direction_match = re.search(r"\((右|左|直線|外|内)[^)]*\)", race_data)
    weather_match = re.search(r"天候\s*[:：]\s*([^\s/]+)", race_data)
    condition_match = re.search(
        r"(?:芝|ダート|ダ|障害|馬場)\s*[:：]\s*([^\s/]+)", race_data
    )
    start_match = re.search(r"(\d{1,2}:\d{2})\s*発走", race_data)
    date_match = re.search(r"(\d{4})年\s*(\d{1,2})月\s*(\d{1,2})日", page_text)
    prize_match = re.search(r"本賞金[:：]?\s*([^。]+)", race_place_info)

    info = {
        "race_id": race_id,
        "race_date": (
            f"{date_match.group(1)}-{int(date_match.group(2)):02d}-{int(date_match.group(3)):02d}"
            if date_match
            else ""
        ),
        "race_place_info": race_place_info,
        "race_name": race_name,
        "track_type": track_type,
        "track_direction": direction_match.group(1) if direction_match else "",
        "distance": int(distance_match.group(1)) if distance_match else None,
        "weather": clean_text(weather_match.group(1)) if weather_match else "",
        "weather_raw": weather_match.group(1) if weather_match else "",
        "track_condition": clean_text(condition_match.group(1))
        if condition_match
        else "",
        "track_condition_raw": condition_match.group(1) if condition_match else "",
        "start_time": start_match.group(1) if start_match else "",
        "race_class": _class_from_name(race_name),
        "race_condition": race_data,
        "prize_text": prize_match.group(1).strip() if prize_match else "",
        "source_url": source_url,
        "scraped_at": now_text(),
    }

    entries: list[dict] = []
    table = soup.select_one("table.ShutubaTable")
    header_map, header_width = _card_headers(table)
    # Restrict entries to the semantic shutuba table. PredictRap_Table also
    # uses HorseList rows but has no jockey identity and is not an entry row.
    for row in soup.select("table.ShutubaTable tr.HorseList"):
        horse_link = row.find("a", href=re.compile(r"/horse/([A-Za-z0-9]+)"))
        if not horse_link:
            continue
        cells = [td.get_text(" ", strip=True) for td in row.find_all("td")]
        if len(cells) < 4:
            continue

        horse_name = horse_link.get_text(" ", strip=True)
        horse_id = _id_from_link(row, r"/horse/([A-Za-z0-9]+)")
        jockey_id = _id_from_link(row, r"/jockey/(?:result/recent/)?(\d+)")
        trainer_id = _id_from_link(row, r"/trainer/(?:result/recent/)?(\d+)")

        def declared(label):
            index = header_map.get(label)
            return (
                cells[index] if index is not None and len(cells) == header_width else ""
            )

        waku = _text_by_class(row, "Waku") or declared("枠")
        umaban = _text_by_class(row, "Umaban") or declared("馬番")
        if not str(umaban).strip().isdigit() or not 1 <= int(str(umaban).strip()) <= 18:
            raise ValueError("CARD_SCHEMA_ERROR: missing semantic horse number")
        if not horse_id or not re.fullmatch(r"[A-Za-z0-9]{8,16}", horse_id):
            continue
        if jockey_id and not re.fullmatch(r"\d{5}", jockey_id):
            jockey_id = ""  # safe missing; never infer identity from name
        sex_age = _text_by_class(row, "Barei|Age") or declared("性齢")
        handicap = _text_by_class(row, "Handicap|Kinryo|Futan") or declared("斤量")
        jockey_name = _text_by_class(row, "Jockey")
        trainer_name = _text_by_class(row, "Trainer")
        horse_weight_raw = (
            _text_by_class(row, "HorseWeight")
            or declared("馬体重(増減)")
            or declared("馬体重")
        )
        if handicap and not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", handicap.strip()):
            raise ValueError("CARD_VALUE_ERROR: invalid carried weight")
        if (
            horse_weight_raw
            and horse_weight_raw.strip() not in ("計不", "**", "--", "---")
            and pd.isna(parse_horse_weight(horse_weight_raw)[0])
        ):
            raise ValueError("CARD_VALUE_ERROR: invalid body weight")
        jockey_link = row.find("a", href=re.compile(r"/jockey/"))
        trainer_link = row.find("a", href=re.compile(r"/trainer/"))
        jockey_name = jockey_name or (
            jockey_link.get_text(" ", strip=True) if jockey_link else ""
        )
        trainer_name = trainer_name or (
            trainer_link.get_text(" ", strip=True) if trainer_link else ""
        )

        sex, age = parse_sex_age(sex_age)
        horse_weight, weight_diff = parse_horse_weight(horse_weight_raw)
        row_text = row.get_text(" ", strip=True)
        status = "取消" if "取消" in row_text else "除外" if "除外" in row_text else ""

        entries.append(
            {
                "race_id": race_id,
                "waku": clean_text(waku),
                "umaban": clean_text(umaban),
                "horse_id": horse_id,
                "horse_name": horse_name,
                "sex": sex,
                "age": None if pd.isna(age) else int(age),
                "sex_age": sex_age,
                "handicap": parse_float(handicap),
                "jockey_id": jockey_id,
                "jockey_name": jockey_name,
                "trainer_id": trainer_id,
                "trainer_name": trainer_name,
                "horse_weight": horse_weight,
                "weight_diff": weight_diff,
                "entry_status": status,
                "source_url": source_url,
                "scraped_at": now_text(),
            }
        )

    return info, entries


def _class_from_name(name: str) -> str:
    if "G1" in name or "GI" in name:
        return "G1"
    if "G2" in name or "GII" in name:
        return "G2"
    if "G3" in name or "GIII" in name:
        return "G3"
    if "未勝利" in name:
        return "未勝利"
    if "新馬" in name:
        return "新馬"
    if "1勝" in name:
        return "1勝"
    if "2勝" in name:
        return "2勝"
    if "3勝" in name:
        return "3勝"
    if "オープン" in name:
        return "OP"
    return ""
