"""Explicit prestart queries and verified result-history extension for the fixed P1."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path  # noqa: F401
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

from ..offline_card import _class_from_name, decode_html_payload
from ..result_fields import parse_result_table
from ..utils import JRA_VENUE_NAMES, parse_pass_order
from .classes import parse_class
from .features79 import KEYS, build_features  # noqa: F401


def course_context(condition, distance, direction=""):
    text = unicodedata.normalize("NFKC", str(condition))
    matches = re.findall(
        r"(障|芝|ダート|ダ)([左右外内直線芝ダート・\s-]*)([0-9]{3,4})\s*m(?:\s*\(([^)]+)\))?",
        text,
    )
    if len(matches) != 1:
        raise ValueError("COURSE_SCHEMA_ERROR: explicit course is missing or ambiguous")
    token, prefix, meters, detail = matches[0]
    segment = next(
        part
        for part in text.split("/")
        if re.search(
            r"(?:障|芝|ダート|ダ)[左右外内直線芝ダート・\s-]*[0-9]{3,4}\s*m", part
        )
    )
    course_tail = segment.split("m", 1)[1]
    if int(meters) != int(distance):
        raise ValueError("COURSE_IDENTITY_ERROR: conflicting distance")
    kind = "JUMP" if token == "障" else "FLAT"
    surface = (
        "TURF" if token == "芝" else "DIRT" if token in ("ダ", "ダート") else "UNKNOWN"
    )
    if kind == "JUMP":
        turf = "芝" in prefix + detail
        dirt = "ダ" in prefix + detail
        surface = (
            "TURF_DIRT"
            if turf and dirt
            else "TURF"
            if turf
            else "DIRT"
            if dirt
            else "UNKNOWN"
        )
        actual_direction = ""
    else:
        directions = {
            x for x in ("右", "左", "直線") if x in prefix + detail + course_tail
        }
        if direction in ("右", "左", "直線"):
            directions.add(direction)
        if len(directions) != 1:
            raise ValueError(
                "COURSE_SCHEMA_ERROR: explicit flat direction missing or conflicting"
            )
        actual_direction = next(iter(directions))
    return {
        "race_kind": kind,
        "course_surface": surface,
        "course_domain": kind + "_" + surface,
        "explicit_direction": actual_direction,
        "course_detail": prefix + detail,
        "course_status": "ORIGINAL_PAGE_VERIFIED",
    }


def verified_card_class(html, info, official):
    """Use explicit pre-race JRA class and card condition, never infer by name alone."""
    from .classes import independent_class_check

    soup = BeautifulSoup(html, "html.parser")
    conditions = []
    for node in soup.select(".RaceData02 > span"):
        text = node.get_text(" ", strip=True)
        label = parse_class("", text)
        if label != "UNKNOWN" and re.fullmatch(
            r"(?:新馬|未勝利|[123１２３]勝クラス|オープン|リステッド)", text
        ):
            conditions.append(label)
    original = parse_class(info.get("race_name", ""), info.get("race_class", ""))
    explicit = official.get("race_name", "")
    off = parse_class(explicit)
    if off == "UNKNOWN" or independent_class_check(explicit) != off:
        return None
    labels = set(conditions)
    if original != "UNKNOWN":
        labels.add(original)
    if not labels:
        return None
    labels.add(off)
    if labels.intersection({"G1", "G2", "G3", "LISTED"}):
        labels.discard("OPEN")
    if labels != {off}:
        return None
    return off


def public_targets(info, entries):
    rid = str(info["race_id"])
    if (
        not re.fullmatch("[0-9]{12}", rid)
        or rid[4:6] not in JRA_VENUE_NAMES
        or not 1 <= int(rid[-2:]) <= 12
    ):
        raise ValueError("TARGET_IDENTITY_ERROR: not an ordinary JRA race")
    day = pd.Timestamp(info["race_date"]).normalize()
    if day.year != int(rid[:4]):
        raise ValueError("TARGET_IDENTITY_ERROR: race year/date mismatch")
    context = course_context(
        info["race_condition"], info["distance"], info.get("track_direction", "")
    )
    if context["race_kind"] != "FLAT":
        raise ValueError("WIN profile only supports JRA flat races")
    rows = []
    numbers = set()
    horses = set()
    for entrant in entries:
        if entrant.get("entry_status") in ("取消", "除外"):
            continue
        number = str(int(entrant["umaban"]))
        horse = str(entrant["horse_id"])
        if (
            not 1 <= int(number) <= 18
            or not re.fullmatch("[A-Za-z0-9]{8,16}", horse)
            or number in numbers
            or horse in horses
        ):
            raise ValueError("TARGET_IDENTITY_ERROR: missing or duplicate horse/number")
        if entrant.get("sex") not in ("牡", "牝", "セ") or not entrant.get("age"):
            raise ValueError("TARGET_SCHEMA_ERROR: missing prestart sex/age")
        numbers.add(number)
        horses.add(horse)
        rows.append(
            {
                "race_id": rid,
                "umaban": number,
                "horse_id": horse,
                "race_date": day,
                "horse_name": entrant["horse_name"],
                "jockey_id": entrant.get("jockey_id", ""),
                "jockey_name": entrant.get("jockey_name", ""),
                "trainer_id": entrant.get("trainer_id", ""),
                "trainer_name": entrant.get("trainer_name", ""),
                "sex": entrant["sex"],
                "age": float(entrant["age"]),
                "distance": int(info["distance"]),
                "track_type": context["course_domain"],
                "track_direction": context["explicit_direction"],
                "venue_code": rid[4:6],
                "venue_name": JRA_VENUE_NAMES[rid[4:6]],
                "circuit": "JRA",
                "race_no": int(rid[-2:]),
                "season": {
                    1: "winter",
                    2: "winter",
                    3: "spring",
                    4: "spring",
                    5: "spring",
                    6: "summer",
                    7: "summer",
                    8: "summer",
                    9: "autumn",
                    10: "autumn",
                    11: "autumn",
                    12: "winter",
                }[day.month],
                "handicap": entrant.get("handicap", np.nan),
                "race_kind": "FLAT",
                "class_label": parse_class(
                    info["race_name"], info.get("race_class", "")
                ),
            }
        )
    if not 2 <= len(rows) <= 18:
        raise ValueError("TARGET_SCHEMA_ERROR: incomplete field")
    return (
        pd.DataFrame(rows)
        .sort_values("umaban", key=lambda x: x.astype(int))
        .reset_index(drop=True)
    )


def validate_card_identity(html, rid, entries):
    soup = BeautifulSoup(html, "html.parser")
    declared = []
    for node in soup.select('link[rel="canonical"],meta[property="og:url"]'):
        url = node.get("href") or node.get("content", "")
        declared.extend(parse_qs(urlsplit(url).query).get("race_id", []))
    if not declared or set(declared) != {rid}:
        raise ValueError("CARD_IDENTITY_ERROR: source page race ID mismatch")
    context = soup.select_one(".RaceData02")
    counts = set(
        re.findall(
            r"([0-9]{1,2})\s*頭", context.get_text(" ", strip=True) if context else ""
        )
    )
    if counts != {str(len(entries))}:
        raise ValueError("CARD_IDENTITY_ERROR: declared whole field mismatch")
    keys = {(str(e["umaban"]), str(e["horse_id"])) for e in entries}
    if len(keys) != len(entries) or len({e["horse_id"] for e in entries}) != len(
        entries
    ):
        raise ValueError("CARD_IDENTITY_ERROR: duplicated registered identity")


def live_features(history, targets, contract):
    forbidden = {
        "finish_position",
        "row_num",
        "time",
        "last_3f",
        "pass_order",
        "finish_margin",
    } & set(targets)
    if forbidden:
        raise ValueError(
            "Current outcomes are forbidden in prestart targets: "
            + str(sorted(forbidden))
        )
    if targets.empty:
        raise ValueError("Empty prestart targets")
    return build_features(history, targets, contract)


def result_history(payload, rid, expected_date, roster):
    """Re-use the strict decoder, with source date/course/full-roster binding."""
    html = decode_html_payload(payload)
    soup = BeautifulSoup(html, "html.parser")
    intro = soup.select_one(".data_intro")
    modern = intro is None
    if modern:
        intro = soup.select_one(".RaceList_NameBox")
        if intro is None:
            raise ValueError("HISTORY_SCHEMA_ERROR: race introduction absent")
        description = soup.select_one('meta[name="description"]')
        date_text = (
            (soup.title.get_text(" ", strip=True) if soup.title else "")
            + " "
            + (description.get("content", "") if description else "")
        )
        data = intro.select_one(".RaceData01")
    else:
        small = intro.select_one(".smalltxt")
        date_text = small.get_text(" ", strip=True) if small else ""
        data = intro.select_one("dl.racedata,p.racedata")
    dates = set(re.findall(r"([0-9]{4})年([0-9]{1,2})月([0-9]{1,2})日", date_text))
    day = pd.Timestamp(expected_date).normalize()
    if {f"{int(y):04}-{int(m):02}-{int(d):02}" for y, m, d in dates} != {
        str(day.date())
    }:
        raise ValueError("HISTORY_IDENTITY_ERROR: original date mismatch")
    condition = data.get_text(" ", strip=True) if data else ""
    distances = {int(x) for x in re.findall(r"([0-9]{3,4})\s*m", condition)}
    if len(distances) != 1:
        raise ValueError("HISTORY_SCHEMA_ERROR: ambiguous distance")
    distance = next(iter(distances))
    context = course_context(condition, distance)
    decoded = parse_result_table(html)
    expected = {(str(int(n)), str(h)) for n, h in roster}
    if not expected or expected != {(r["umaban"], r["horse_id"]) for r in decoded}:
        raise ValueError("HISTORY_IDENTITY_ERROR: complete roster mismatch")
    canonical = []
    for node in soup.select('link[rel="canonical"],meta[property="og:url"]'):
        url = node.get("href") or node.get("content", "")
        match = re.search(r"/race/([0-9]{12})", url)
        if match:
            canonical.append(match[1])
        canonical.extend(parse_qs(urlsplit(url).query).get("race_id", []))
    if modern and not canonical:
        raise ValueError("HISTORY_IDENTITY_ERROR: source race ID absent")
    if canonical and set(canonical) != {rid}:
        raise ValueError("HISTORY_IDENTITY_ERROR: source race ID mismatch")
    race_name = intro.find("h1").get_text(" ", strip=True) if intro.find("h1") else ""
    source_hash = hashlib.sha256(payload).hexdigest().upper()
    result = []
    for row in decoded:
        finish = re.fullmatch(r"([1-9][0-9]*)(?:\((?:降|再)\))?", row["row_num"])
        started = bool(finish) or row["row_num"] in {
            "中",
            "失",
            "中止",
            "競走中止",
            "失格",
        }
        first, last = parse_pass_order(row["pass_order"])
        result.append(
            {
                **row,
                "race_id": rid,
                "race_date": day,
                "race_name": race_name,
                "race_class": _class_from_name(race_name),
                "distance": distance,
                "track_type": context["course_domain"],
                "track_direction": context["explicit_direction"],
                "started": started,
                "finish_position": float(finish[1]) if finish else np.nan,
                "repair_source_sha256": source_hash,
                "listed_field_size": len(decoded),
                "pass_first": first,
                "pass_last": last,
                "passage_provenance": "ORIGINAL_PAGE_VERIFIED"
                if row["pass_order"]
                else "MISSING",
                "legacy_passage_candidate": "",
                "legacy_passage_eligible": False,
                "legacy_track_type": "",
                **context,
            }
        )
    return pd.DataFrame(result)
