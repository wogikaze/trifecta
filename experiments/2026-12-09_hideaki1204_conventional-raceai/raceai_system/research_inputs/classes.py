"""Conservative, research-only JRA class semantics. No production parser import."""

import math
import re
import unicodedata

LEVELS = {
    "MAIDEN": 0,
    "1_WIN": 1,
    "2_WIN": 2,
    "3_WIN": 3,
    "OPEN": 4,
    "LISTED": 5,
    "G3": 6,
    "G2": 7,
    "G1": 8,
}
LABELS = tuple(LEVELS) + ("OTHER", "UNKNOWN")
CONTRACT = {
    "name": "CLASS_CONTRACT_V1",
    "mutually_exclusive": True,
    "levels": LEVELS,
    "unresolved": "UNKNOWN",
    "newcomer": "OTHER",
    "jump_grades": "UNKNOWN",
    "ambiguity": "UNKNOWN",
    "named_race_without_explicit_class": "UNKNOWN",
    "current_and_historical_race_class_is_static": True,
}


def normalized(value):
    if value is None or str(value).lower() == "nan":
        return ""
    return unicodedata.normalize("NFKC", str(value)).strip().upper()


def parse_class(race_name, explicit_class=""):
    text = " ".join((normalized(race_name), normalized(explicit_class)))
    if "\ufffd" in text or re.search(r"J\s*[.・·-]?\s*G(?:I|II|III|[123])", text):
        return "UNKNOWN"
    found = set()
    for grade, variants in (("G1", "1|I"), ("G2", "2|II"), ("G3", "3|III")):
        if re.search(r"(?<![A-Z0-9])(?:G|JPN)(?:" + variants + r")(?![A-Z0-9])", text):
            found.add(grade)
    for label, pattern in (
        ("MAIDEN", r"未勝利|\bMAIDEN\b"),
        ("1_WIN", r"1勝|500万|\b1_WIN\b"),
        ("2_WIN", r"2勝|1000万|\b2_WIN\b"),
        ("3_WIN", r"3勝|1600万|\b3_WIN\b"),
        ("OPEN", r"オープン|\bOP\b|\bOPEN\b"),
        ("LISTED", r"\(L\)|リステッド|\bLISTED\b"),
        ("OTHER", r"新馬|\bNEWCOMER\b|\bOTHER\b"),
    ):
        if re.search(pattern, text):
            found.add(label)
    # Open is a broad umbrella for a listed/graded race, not a conflicting class.
    if "OPEN" in found and found.intersection({"LISTED", "G1", "G2", "G3"}):
        found.remove("OPEN")
    return next(iter(found)) if len(found) == 1 else "UNKNOWN"


def independent_class_check(race_name, explicit_class=""):
    text = " ".join((normalized(race_name), normalized(explicit_class)))
    tokens = re.findall(r"(?<![A-Z0-9])(?:G|JPN)(?:III|II|I|[123])(?![A-Z0-9])", text)
    if "\ufffd" in text or re.search(r"J\s*[.・·-]?\s*G(?:I|II|III|[123])", text):
        return "UNKNOWN"
    classes = set()
    for token in tokens:
        suffix = token[3:] if token.startswith("JPN") else token[1:]
        classes.add(
            {"I": "G1", "II": "G2", "III": "G3", "1": "G1", "2": "G2", "3": "G3"}[
                suffix
            ]
        )
    tests = {
        "MAIDEN": ("未勝利", "MAIDEN"),
        "1_WIN": ("1勝", "500万", "1_WIN"),
        "2_WIN": ("2勝", "1000万", "2_WIN"),
        "3_WIN": ("3勝", "1600万", "3_WIN"),
        "LISTED": ("(L)", "リステッド", "LISTED"),
        "OTHER": ("新馬", "NEWCOMER", "OTHER"),
    }
    for key, values in tests.items():
        if any(value in text for value in values):
            classes.add(key)
    if "オープン" in text or re.search(r"\b(?:OP|OPEN)\b", text):
        if not classes.intersection({"LISTED", "G1", "G2", "G3"}):
            classes.add("OPEN")
    return next(iter(classes)) if len(classes) == 1 else "UNKNOWN"


def class_level(label):
    return float(LEVELS.get(label, math.nan))
