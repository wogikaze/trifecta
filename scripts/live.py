"""当日の判断（お金は賭けない）。速報の記録から発走 10 分前に WFN の馬を選び、判断の台帳に書く。

    uv run python scripts/live.py check-data 20261206      # processed が前日までそろっているか、出走表があるか
    uv run python scripts/live.py decide 20261206          # 当日、最後のレースまで回す（止まったら同じコマンドで再開）
    uv run python scripts/live.py decide 20261129 --retro  # 記録済みの開催日を再生する（検証用、別の台帳）

置き場所は環境変数（trifecta/paths.py）: TRIFECTA_PROCESSED・TRIFECTA_RAW・TRIFECTA_MODELS・TRIFECTA_STATE・TRIFECTA_JV_SPEC。
"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime

import polars as pl

from trifecta import config as C
from trifecta import paths
from trifecta.jvdata.layout import load_layouts
from trifecta.live import parse as P
from trifecta.live.runner import Runner


def git(*a: str) -> str:
    return subprocess.run(["git", *a], cwd=paths.ROOT, capture_output=True, text=True).stdout.strip()


def _date(s: str | None):
    return datetime.strptime(s, "%Y-%m-%d").date() if s else None


def ledger_root(mode: str):
    return paths.STATE / ("ledger" if mode == "live" else "ledger_retro")


def cmd_check(a, cfg) -> None:
    races = pl.read_parquet(paths.PROCESSED / "races.parquet", columns=["date", "data_kubun"])
    last = races.filter(pl.col("data_kubun").is_in(["7", "9"]))["date"].max()
    cards = sorted((paths.RAW / "realtime" / P.CARD_SPEC / a.date).glob(f"{a.date}_*.txt"))
    md = C.model_dir(cfg)
    out = {"date": a.date, "processed_last_result_date": str(last), "n_card_files": len(cards),
           "model_dir": str(md), "model_ready": (md / "meta.json").exists()}
    out["ok"] = bool(out["model_ready"] and cards)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if not out["ok"]:
        raise SystemExit(1)


def cmd_decide(a, cfg) -> None:
    mode = "retro" if a.retro else "live"
    root = ledger_root(mode)
    out = paths.STATE / "work" / a.date
    out.mkdir(parents=True, exist_ok=True)
    dirty = git("status", "--porcelain", "--", "trifecta", "configs")
    meta = {"code_git_hash": git("rev-parse", "HEAD"), "code_dirty": bool(dirty), "config": cfg["name"],
            "recorded_at": datetime.now()}
    log_file = open(out / f"{mode}_log.txt", "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    if dirty and not a.retro:
        log("作業ツリーに未コミットの変更がある。続けるが、台帳に code_dirty=true を記録する")
    fetch_log = paths.RAW.parent / "logs" / f"realtime_{a.date}.jsonl"
    r = Runner(a.date, cfg, paths.PROCESSED, paths.RAW / "realtime", load_layouts(paths.SPEC), root, out / f"{mode}_work",
               C.model_dir(cfg), meta, fetch_log=fetch_log, retro=a.retro, log=log,
               history_until=_date(a.history_until), training_until=_date(a.training_until))
    r.setup()
    if a.retro:
        r.replay(a.races.split(",") if a.races else None)
    else:
        r.run(skip_log=out / "live_skipped.jsonl")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("check-data")
    s.add_argument("date")
    s = sub.add_parser("decide")
    s.add_argument("date")
    s.add_argument("--retro", action="store_true", help="記録済みの開催日を再生する（ledger_retro に書く）")
    s.add_argument("--races", help="retro で再生するレース（race_key をカンマ区切り）")
    s.add_argument("--history-until", help="retro で履歴に入れる結果の最後の日 YYYY-MM-DD（当日に持っていた processed の範囲に合わせる）")
    s.add_argument("--training-until", help="retro で使う調教の最後の日 YYYY-MM-DD（同じく）")
    a = ap.parse_args()
    cfg = C.load(a.config)
    {"check-data": cmd_check, "decide": cmd_decide}[a.cmd](a, cfg)


if __name__ == "__main__":
    main()
