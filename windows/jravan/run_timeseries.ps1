# 時系列オッズ（0B41、0B42）を新しい年から古い年へ遡って取得する。引数 -StopAt: 終了時刻 HHMM（既定 0730）
param([string]$StopAt = '0730')
$root = if ($env:JV_ROOT) { $env:JV_ROOT } else { 'C:\trifecta\jra-van' }   # データ保存先ルート（環境変数 JV_ROOT で変更可能）
$env:PYTHONIOENCODING = 'utf-8'
# 他の取得処理（初回セットアップ等）との JV-Link 同時利用を防ぐ排他制御。run_day0.ps1 経由時は同一プロセス内なので通過する
$m = New-Object System.Threading.Mutex($false, 'Global\trifecta-jv')
try { $got = $m.WaitOne([TimeSpan]::FromMinutes(40)) } catch [System.Threading.AbandonedMutexException] { $got = $true }
if (-not $got) { "$(Get-Date -Format s) run_timeseries: 別の取得が実行中なので終える" | Add-Content "$root\logs\mutex_skip.log"; exit 0 }
Set-Location "$root\scripts"
$py = '.venv\Scripts\python.exe'
$year = (Get-Date).Year
$log = "$root\logs\run_timeseries_$(Get-Date -Format yyyyMMdd-HHmmss).log"
& $py -u jv_timeseries.py $year 2003 --stop-at $StopAt 2>&1 | Tee-Object -FilePath $log -Append
$m.ReleaseMutex()
