# 開催日の速報を記録する（当日分）。タスクスケジューラから土日の朝に起動する
$root = if ($env:JV_ROOT) { $env:JV_ROOT } else { 'C:\trifecta\jra-van' }   # 取得の置き場所（環境変数 JV_ROOT で変える）
$env:PYTHONIOENCODING = 'utf-8'
Set-Location "$root\scripts"
$py = '.venv\Scripts\python.exe'
$d = Get-Date -Format yyyyMMdd
$log = "$root\logs\run_realtime_$d.log"
# --fast: 発走 6〜1 分前はオッズ（0B30）を 15 秒おきに取る。やめるときは --fast 以降を消す
& $py -u jv_realtime.py $d --until 1730 --fast --fast-interval 15 --payout-interval 60 2>&1 | Tee-Object -FilePath $log -Append
# レース終了後、当日分の時系列オッズを 1 回だけ取る
& $py -u jv_timeseries.py (Get-Date).Year (Get-Date).Year --since $d --until $d 2>&1 | Tee-Object -FilePath $log -Append
