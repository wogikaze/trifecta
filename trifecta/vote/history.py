"""Verify an IPATGO receipt against a single race's proposed win tickets."""
from __future__ import annotations

import csv
import re
import unicodedata
from collections import Counter
from datetime import datetime
from io import StringIO

VENUES = "札幌 函館 福島 新潟 東京 中山 中京 京都 阪神 小倉".split()
WEEKDAYS = "月火水木金土日"


def read_csv(path):
    content = path.read_bytes()
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("cp932")
    return [line for line in csv.reader(StringIO(text, newline="")) if line]


def number(text):
    if not re.fullmatch(r"[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+", text.strip()):
        raise ValueError("Numeric field is missing or malformed")
    return int(text.replace(",", ""))


def match_receipt(receipts, results, receipt_id, race_key, tickets):
    """Match the exact ticket list in a history snapshot for the race date."""
    day = datetime.strptime(race_key[:8], "%Y%m%d")
    venue = int(race_key[8:10])
    if not 1 <= venue <= len(VENUES):
        raise ValueError("Not a supported JRA race")
    race_number = int(race_key[-2:])
    if not 1 <= race_number <= 12:
        raise ValueError("Not a supported JRA race")
    race_label = re.compile(
        rf"{re.escape(VENUES[venue - 1])}\({WEEKDAYS[day.weekday()]}\)(?:{race_number:02d}|{race_number})R")
    normalized = lambda value: unicodedata.normalize("NFKC", value).strip()
    headers = [row for row in receipts if len(row) == 5 and row[0] == "JRA" and row[1] == receipt_id]
    details = [row for row in results if row[0] == receipt_id]
    if len(headers) != 1 or not details or number(headers[0][3]) != len(details):
        raise ValueError("Receipt is missing, ambiguous or incomplete")
    observed = Counter()
    states = []
    for row in details:
        if (len(row) != 8 or not race_label.fullmatch(normalized(row[2]))
                or normalized(row[3]) not in {"単勝", "単勝 通常"} or number(row[5]) != 1):
            raise ValueError("Receipt includes tickets outside the proposed race")
        observed[(normalized(row[4]), number(row[6]))] += 1
        states.append(number(row[7]))
    if observed != Counter(tickets):
        raise ValueError("Receipt tickets do not match the proposal")
    if set(states) - {1, 5, 6, 7}:
        raise ValueError("Unrecognized ticket status")
    paid = sum(amount * n for (_, amount), n in observed.items())
    return paid, None if 1 in states else number(headers[0][4])


def receipt_for_race(receipts, results, receipt_id, race_key, tickets):
    """Return (purchase, payout), or None while any ticket is pending."""
    paid, returned = match_receipt(receipts, results, receipt_id, race_key, tickets)
    return None if returned is None else (paid, returned)
