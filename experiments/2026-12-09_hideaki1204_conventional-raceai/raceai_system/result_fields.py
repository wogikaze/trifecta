"""Strict result-table decoding. No network, database writes or layout guesses."""

from __future__ import annotations

import math
import re
import unicodedata

from bs4 import BeautifulSoup

from .utils import clean_text, parse_horse_weight, parse_pass_order

HEADER_FIELDS = {
    "\u7740\u9806": "row_num",
    "\u67a0": "waku",
    "\u67a0\u756a": "waku",
    "\u99ac\u756a": "umaban",
    "\u99ac\u540d": "horse_name",
    "\u6027\u9f62": "sex_age",
    "\u65a4\u91cf": "handicap",
    "\u9a0e\u624b": "jockey_name",
    "\u30bf\u30a4\u30e0": "time",
    "\u7740\u5dee": "finish_margin",
    "\u901a\u904e": "pass_order",
    "\u901a\u904e\u9806": "pass_order",
    "\u901a\u904e\u9806\u4f4d": "pass_order",
    "\u30b3\u30fc\u30ca\u30fc\u901a\u904e\u9806": "pass_order",
    "\u4e0a\u308a": "last_3f",
    "\u4e0a\u304c\u308a": "last_3f",
    "\u5f8c3F": "last_3f",
    "\u4e0a\u308a3F": "last_3f",
    "\u4e0a\u304c\u308a3F": "last_3f",
    "\u5358\u52dd": "odds",
    "\u5358\u52dd\u30aa\u30c3\u30ba": "odds",
    "\u4eba\u6c17": "popularity",
    "\u99ac\u4f53\u91cd": "horse_weight",
    "\u99ac\u4f53\u91cd(\u5897\u6e1b)": "horse_weight",
    "\u8abf\u6559\u5e2b": "trainer_name",
    "\u53a9\u820e": "trainer_name",
}
MISSING = {"", "*", "**", "-", "--", "---", "\u2014", "\u2015", "\u8a08\u4e0d"}
NONFINISH = {
    "\u4e2d",
    "\u53d6",
    "\u9664",
    "\u5931",
    "\u4e2d\u6b62",
    "\u7af6\u8d70\u4e2d\u6b62",
    "\u53d6\u6d88",
    "\u51fa\u8d70\u53d6\u6d88",
    "\u9664\u5916",
    "\u7af6\u8d70\u9664\u5916",
    "\u5931\u683c",
}


def validate_result_fields(row):
    """Validate both decoded pages and the database write boundary."""
    row = dict(row)
    for field in (
        "time",
        "pass_order",
        "last_3f",
        "odds",
        "popularity",
        "horse_weight",
        "handicap",
        "waku",
        "umaban",
        "sex_age",
    ):
        value = unicodedata.normalize("NFKC", str(row.get(field) or "")).strip()
        if value in MISSING:
            row[field] = ""
            continue
        if field == "time":
            match = re.fullmatch(r"(?:([0-9]+):)?([0-5]?[0-9](?:\.[0-9]+)?)", value)
            valid = bool(match) and (60 * int(match[1] or 0) + float(match[2])) > 0
        elif field == "pass_order":
            valid = math.isfinite(parse_pass_order(value)[0])
        elif field == "horse_weight":
            valid = math.isfinite(parse_horse_weight(value)[0])
        elif field in ("waku", "umaban", "popularity"):
            valid = bool(re.fullmatch(r"[0-9]+", value)) and 1 <= int(value) <= (
                8 if field == "waku" else 28
            )
        elif field == "sex_age":
            valid = bool(re.fullmatch(r"(?:牡|牝|セ|騸|せん)[1-9][0-9]?", value))
        else:
            valid = (
                bool(re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", value))
                and math.isfinite(float(value))
                and float(value) > 0
            )
        if not valid:
            raise ValueError(f"RESULT_VALUE_ERROR: invalid {field}: {value!r}")
        row[field] = value
    if not row.get("umaban") or not row.get("horse_id"):
        raise ValueError("RESULT_SCHEMA_ERROR: missing runner identity")
    finish = _key(str(row.get("row_num") or ""))
    if (
        not re.fullmatch(r"[1-9][0-9]*(?:\((?:降|再)\))?", finish)
        and finish not in NONFINISH
    ):
        raise ValueError("RESULT_VALUE_ERROR: invalid finish status")
    for field in ("horse_id", "jockey_id", "trainer_id"):
        if row.get(field) and not re.fullmatch(r"[A-Za-z0-9]+", str(row[field])):
            raise ValueError("RESULT_VALUE_ERROR: invalid " + field)
    row["row_num"] = finish
    return row


def _cells(row):
    # Some saved pages wrap cells in a form; nested-table rows are not ours.
    return [
        cell for cell in row.find_all(["th", "td"]) if cell.find_parent("tr") is row
    ]


def _key(value):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", value))


def _link(cell, kind):
    pattern = rf"/{kind}/(?:result/recent/)?([A-Za-z0-9]+)/?(?:[?#].*)?$"
    links = [a for a in cell.find_all("a", href=re.compile(pattern))]
    if len(links) > 1:
        raise ValueError(f"RESULT_SCHEMA_ERROR: ambiguous {kind} identity")
    if not links:
        return "", ""
    return re.search(pattern, links[0]["href"])[1], clean_text(
        links[0].get_text(" ", strip=True)
    )


def parse_result_table(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    condition = " ".join(
        node.get_text(" ", strip=True)
        for node in soup.select("dl.racedata, .RaceData01, .RaceData02")
    )
    jump = bool(re.search(r"障害|障\s*(?:芝|ダート|ダ)?\s*[0-9]{3,4}", condition))
    tables = soup.select("table.RaceTable01, table.race_table_01")
    if len(tables) != 1:
        raise ValueError("RESULT_SCHEMA_ERROR: expected exactly one result table")
    table = tables[0]
    table_rows = [tr for tr in table.find_all("tr") if tr.find_parent("table") is table]
    headers = [(i, _cells(tr)) for i, tr in enumerate(table_rows) if tr.find("th")]
    if len(headers) != 1:
        raise ValueError("RESULT_SCHEMA_ERROR: expected exactly one header row")
    header_index, headers = headers[0]
    columns = {}
    for i, cell in enumerate(headers):
        if str(cell.get("rowspan", "1")) != "1" or str(cell.get("colspan", "1")) != "1":
            raise ValueError("RESULT_SCHEMA_ERROR: unsupported header span")
        field = HEADER_FIELDS.get(_key(cell.get_text(" ")))
        if field:
            if field in columns:
                raise ValueError(f"RESULT_SCHEMA_ERROR: duplicate {field} header")
            columns[field] = i
    required = set(HEADER_FIELDS.values())
    if required - columns.keys():
        raise ValueError(
            f"RESULT_SCHEMA_ERROR: absent headers {sorted(required - columns.keys())}"
        )
    result, numbers, horses = [], set(), set()
    for tr in table_rows[header_index + 1 :]:
        cells = _cells(tr)
        if not cells:
            continue
        if len(cells) != len(headers) or any(
            str(c.get("rowspan", "1")) != "1" or str(c.get("colspan", "1")) != "1"
            for c in cells
        ):
            raise ValueError("RESULT_SCHEMA_ERROR: row/header width or span mismatch")
        row = {
            field: clean_text(cells[i].get_text(" ", strip=True))
            for field, i in columns.items()
        }
        number = _key(row["umaban"])
        if not re.fullmatch(r"[0-9]+", number) or not 1 <= int(number) <= 28:
            raise ValueError("RESULT_SCHEMA_ERROR: invalid horse number")
        row["umaban"] = str(int(number))
        finish = _key(row["row_num"])
        if (
            not re.fullmatch(r"[1-9][0-9]*(?:\((?:降|再)\))?", finish)
            and finish not in NONFINISH
        ):
            raise ValueError("RESULT_SCHEMA_ERROR: invalid finish status")
        row["row_num"] = finish
        for field, kind in [
            ("horse_name", "horse"),
            ("jockey_name", "jockey"),
            ("trainer_name", "trainer"),
        ]:
            identity, name = _link(cells[columns[field]], kind)
            row[kind + "_id"] = identity
            if identity:
                row[field] = name
        if not row["horse_id"] or row["umaban"] in numbers or row["horse_id"] in horses:
            raise ValueError(
                "RESULT_SCHEMA_ERROR: missing or duplicate runner identity"
            )
        numbers.add(row["umaban"])
        horses.add(row["horse_id"])
        for field in ["pass_order", "last_3f", "odds", "popularity", "horse_weight"]:
            text = unicodedata.normalize("NFKC", row[field]).strip()
            if text in MISSING:
                row[field] = ""
                continue
            if field == "pass_order":
                valid = math.isfinite(parse_pass_order(text)[0])
            elif field == "horse_weight":
                valid = math.isfinite(parse_horse_weight(text)[0])
            elif field == "popularity":
                valid = bool(re.fullmatch(r"[0-9]+", text)) and 1 <= int(text) <= 28
            else:
                valid = (
                    bool(re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", text)) and float(text) > 0
                )
            if not valid:
                raise ValueError(f"RESULT_VALUE_ERROR: invalid {field}: {text!r}")
            row[field] = text
        if jump:
            # v3: source's obstacle average1F is not an individual closing600m.
            row["jump_avg_1f_seconds"] = row["last_3f"]
            row["last_3f"] = ""
        result.append(validate_result_fields(row))
    if not result:
        raise ValueError("RESULT_SCHEMA_ERROR: empty result table")
    return result
