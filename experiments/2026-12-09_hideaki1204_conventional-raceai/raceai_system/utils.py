from __future__ import annotations


def require_operation_approval(root, operation="legacy"):
    import json
    from pathlib import Path

    flag = Path(root).resolve() / "data/runtime/MAINTENANCE.json"
    if flag.exists():
        policy = json.loads(flag.read_text(encoding="utf-8-sig"))
        if operation in {
            "ui_readonly",
            "win_recovery",
            "operations",
        } and operation in policy.get("allowed_operations", []):
            return
        raise RuntimeError(
            "RaceAI maintenance hold: operation requires explicit user approval; see data/runtime/MAINTENANCE.json"
        )


import math  # noqa: E402
import re  # noqa: E402
import unicodedata  # noqa: E402
from itertools import combinations  # noqa: E402
from typing import Iterable  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

JRA_VENUE_NAMES = {
    "01": "Sapporo",
    "02": "Hakodate",
    "03": "Fukushima",
    "04": "Niigata",
    "05": "Tokyo",
    "06": "Nakayama",
    "07": "Chukyo",
    "08": "Kyoto",
    "09": "Hanshin",
    "10": "Kokura",
}

MARGIN_LENGTHS = {
    "同着": 0.0,
    "ハナ": 0.05,
    "アタマ": 0.10,
    "クビ": 0.25,
    "大差": 10.0,
}


def clean_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).replace("\u3000", " ").strip()


def parse_float(value: object) -> float:
    text = clean_text(value)
    if not text or text in {"**", "---", "nan", "None"}:
        return np.nan
    text = text.replace(",", "")
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(match.group(0)) if match else np.nan


def parse_margin_to_lengths(value: object) -> float:
    """Convert Japanese finish margins to an approximate horse-length value."""
    text = unicodedata.normalize("NFKC", clean_text(value)).replace(" ", "")
    if not text or text in {"-", "--", "---", "nan", "None"}:
        return np.nan
    if text in MARGIN_LENGTHS:
        return MARGIN_LENGTHS[text]
    mixed = re.fullmatch(r"(\d+)[.・](\d+)/(\d+)", text)
    if mixed:
        denominator = int(mixed.group(3))
        return (
            float(mixed.group(1)) + int(mixed.group(2)) / denominator
            if denominator
            else np.nan
        )
    fraction = re.fullmatch(r"(\d+)/(\d+)", text)
    if fraction:
        denominator = int(fraction.group(2))
        return int(fraction.group(1)) / denominator if denominator else np.nan
    try:
        return float(text)
    except ValueError:
        return np.nan


def parse_int(value: object) -> float:
    parsed = parse_float(value)
    return np.nan if pd.isna(parsed) else int(parsed)


def parse_time_to_seconds(value: object) -> float:
    text = clean_text(value)
    if not text or text in {"**", "---"}:
        return np.nan
    if ":" not in text:
        return parse_float(text)
    minutes, seconds = text.split(":", 1)
    try:
        return int(minutes) * 60 + float(seconds)
    except ValueError:
        return np.nan


def parse_sex_age(value: object) -> tuple[str, float]:
    text = clean_text(value)
    match = re.match(r"([牡牝セ騙せ])\s*(\d+)", text)
    if not match:
        return "", np.nan
    sex = "セ" if match.group(1) in {"セ", "騙", "せ"} else match.group(1)
    return sex, float(match.group(2))


def parse_horse_weight(value: object) -> tuple[float, float]:
    text = unicodedata.normalize("NFKC", clean_text(value))
    match = re.fullmatch(
        r"([0-9]{3,4})(?:\.0)?(?:\s*\((?:([+-]?[0-9]+)|前計不)\))?", text
    )
    # Shared with NAR: retain heavy draft horses, but never passage fragments.
    if not match or not 200 <= int(match[1]) <= 1500:
        return np.nan, np.nan
    change = float(match[2]) if match[2] is not None else np.nan
    if not pd.isna(change) and not -199 <= change <= 199:
        return np.nan, np.nan
    return float(match[1]), change


def parse_pass_order(value: object) -> tuple[float, float]:
    text = unicodedata.normalize("NFKC", clean_text(value))
    if not re.fullmatch(r"[0-9]+(?:\s*-\s*[0-9]+)*", text):
        return np.nan, np.nan
    numbers = [int(part) for part in re.split(r"\s*-\s*", text)]
    if not all(1 <= number <= 28 for number in numbers):
        return np.nan, np.nan
    return float(numbers[0]), float(numbers[-1])


def parse_date(value: object) -> pd.Timestamp:
    text = clean_text(value)
    if not text:
        return pd.NaT
    text = text.replace("年", "-").replace("月", "-").replace("日", "")
    try:
        return pd.to_datetime(text, errors="coerce")
    except Exception:
        return pd.NaT


def venue_code_from_race_id(race_id: object) -> str:
    text = clean_text(race_id)
    return text[4:6] if len(text) >= 6 else ""


def race_no_from_race_id(race_id: object) -> float:
    text = clean_text(race_id)
    return parse_int(text[-2:]) if len(text) >= 2 else np.nan


def distance_bin(distance: object) -> str:
    value = parse_float(distance)
    if pd.isna(value):
        return "unknown"
    if value <= 1400:
        return "sprint"
    if value <= 1800:
        return "mile"
    if value <= 2200:
        return "middle"
    return "long"


def season_from_date(value: object) -> str:
    dt = parse_date(value)
    if pd.isna(dt):
        return "unknown"
    month = int(dt.month)
    if month in (3, 4, 5):
        return "spring"
    if month in (6, 7, 8):
        return "summer"
    if month in (9, 10, 11):
        return "autumn"
    return "winter"


def race_class_from_name(value: object) -> str:
    text = clean_text(value)
    if not text:
        return "unknown"
    checks = [
        ("G1", ["G1", "GI", "Ｇ１"]),
        ("G2", ["G2", "GII", "Ｇ２"]),
        ("G3", ["G3", "GIII", "Ｇ３"]),
        ("open", ["オープン", "OP", "L"]),
        ("three_win", ["3勝", "1600万"]),
        ("two_win", ["2勝", "1000万"]),
        ("one_win", ["1勝", "500万"]),
        ("maiden", ["未勝利"]),
        ("newcomer", ["新馬"]),
        ("jump", ["障害"]),
    ]
    for label, needles in checks:
        if any(needle in text for needle in needles):
            return label
    return "other"


def clean_payout(value: object) -> float:
    return parse_float(value)


def normalize_ticket_numbers(numbers: object, ordered: bool = False) -> str:
    text = clean_text(numbers)
    if not text:
        return ""
    parts = re.split(r"\s*(?:-|→|,|/)\s*", text)
    parts = [
        str(int(parse_int(part))) for part in parts if not pd.isna(parse_int(part))
    ]
    if not ordered:
        parts = sorted(parts, key=lambda x: int(x))
    return "-".join(parts)


def ticket_combinations(horses: Iterable[object], size: int) -> list[str]:
    values = [str(int(parse_int(h))) for h in horses if not pd.isna(parse_int(h))]
    return [
        "-".join(pair)
        for pair in combinations(sorted(values, key=lambda x: int(x)), size)
    ]


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator = denominator.replace(0, np.nan)
    return numerator / denominator
