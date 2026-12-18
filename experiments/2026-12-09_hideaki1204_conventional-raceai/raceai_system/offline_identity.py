import hashlib

import pandas as pd


def _text(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _stable_id(kind: str, *values: object) -> str:
    raw = "|".join(_text(value) for value in values)
    digest = hashlib.blake2b(raw.encode("utf-8"), digest_size=10).hexdigest()
    return f"nar_{kind}_{digest}"
