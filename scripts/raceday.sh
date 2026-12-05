#!/usr/bin/env bash
# 開催日の朝に起動する: 出走表（0B15）の記録を待ち、最後のレースまで当日の判断を回す（賭けない。投票は scripts/vote.py run）。
# 止まったら 60 秒後に同じコマンドで再開する（書いた判断は飛ばす）。17:00 を過ぎたら再開しない。
# ログは $TRIFECTA_STATE/logs/<日付>_decide.log。
set -uo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
cd "$(dirname "$0")/.."
TODAY=$(date +%Y%m%d)
STATE=${TRIFECTA_STATE:-data/state}
RAW=${TRIFECTA_RAW:-data/raw/jra-van}
mkdir -p "$STATE/logs"
exec >>"$STATE/logs/${TODAY}_decide.log" 2>&1
echo "== $(date '+%F %T') raceday (git $(git rev-parse --short HEAD))"
for _ in $(seq 30); do ls "$RAW/realtime/0B15/$TODAY" >/dev/null 2>&1 && break; sleep 60; done
if ! ls "$RAW/realtime/0B15/$TODAY" >/dev/null 2>&1; then echo "出走表の記録がない（開催日ではない）"; exit 0; fi
uv run python scripts/live.py check-data "$TODAY" || exit 1
i=0
until uv run python scripts/live.py decide "$TODAY"; do
  i=$((i + 1))
  if [ "$(date +%H%M)" -ge 1700 ]; then echo "再開しない（17:00 を過ぎた。$i 回止まった）"; break; fi
  echo "止まった（$i 回目）。60 秒後に再開"; sleep 60
done
echo "== $(date '+%F %T') done"
