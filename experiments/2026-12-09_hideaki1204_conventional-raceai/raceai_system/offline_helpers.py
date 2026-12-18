import json
import math
import os
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np

JST = ZoneInfo("Asia/Tokyo")


def utc_now():
    return datetime.now(timezone.utc)


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")

    def safe(item):
        if isinstance(item, dict):
            return {k: safe(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [safe(v) for v in item]
        if isinstance(item, np.generic):
            item = item.item()
        return None if isinstance(item, float) and not math.isfinite(item) else item

    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(
                safe(value), stream, ensure_ascii=False, allow_nan=False, indent=2
            )
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(8):
            try:
                temporary.replace(path)
                break
            except PermissionError as error:
                if (
                    os.name != "nt"
                    or getattr(error, "winerror", None) not in (5, 32, 33)
                    or attempt == 7
                ):
                    raise
                time.sleep(min(0.05 * 2**attempt, 0.2))
    finally:
        temporary.unlink(missing_ok=True)


def scheduled(info):
    return (
        datetime.fromisoformat(info["race_date"] + "T" + info["start_time"])
        .replace(tzinfo=JST)
        .astimezone(timezone.utc)
    )
