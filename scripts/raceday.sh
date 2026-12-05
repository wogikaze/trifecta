#!/usr/bin/env bash
# 開催日の朝に起動する。出走表（0B15）の記録を待機し、最終レースまで当日推論を実行する（買い目判定のみで投票は行わない。実投票は scripts/vote.py run を使用）。
# 途中で終了した場合は 60 秒後に同じコマンドで再開する（判定済みのレースはスキップされる）。17:00 以降は再開しない。
# ログ出力先: $TRIFECTA_STATE/logs/<日付>_decide.log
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
if ! ls "$RAW/realtime/0B15/$TODAY" >/dev/null 2>&1; then echo "出走表の記録が見つかりません（非開催日として終了します）"; exit 0; fi
uv run python scripts/live.py check-data "$TODAY" || exit 1
i=0
until uv run python scripts/live.py decide "$TODAY"; do
  i=$((i + 1))
  if [ "$(date +%H%M)" -ge 1700 ]; then echo "17:00 を過ぎたため再開を中止します（異常終了 $i 回）"; break; fi
  echo "異常終了しました（$i 回目）。60 秒後に再開します"; sleep 60
done
echo "== $(date '+%F %T') done"
