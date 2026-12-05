# 開催日の速報データ（当日分）を記録する。タスクスケジューラから土日の朝に起動
$root = if ($env:JV_ROOT) { $env:JV_ROOT } else { 'C:\trifecta\jra-van' }   # データ保存先ルート（環境変数 JV_ROOT で変更可能）
$env:PYTHONIOENCODING = 'utf-8'
Set-Location "$root\scripts"
$py = '.venv\Scripts\python.exe'
$d = Get-Date -Format yyyyMMdd
$log = "$root\logs\run_realtime_$d.log"
# --fast: 発走 6〜1 分前は全券種オッズ（0B30）を 15 秒間隔で取得する。無効化する場合は --fast 以降を削除する
& $py -u jv_realtime.py $d --until 1730 --fast --fast-interval 15 --payout-interval 60 2>&1 | Tee-Object -FilePath $log -Append
# 全レース終了後、当日分の時系列オッズを 1 回のみ取得する
& $py -u jv_timeseries.py (Get-Date).Year (Get-Date).Year --since $d --until $d 2>&1 | Tee-Object -FilePath $log -Append
