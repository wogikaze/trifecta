# 通常データ（option 1）の日次差分を取得する。月曜 14:00 頃に確定成績、木曜 20:00 頃に出走馬名表とマスタ差分が配信される
$root = if ($env:JV_ROOT) { $env:JV_ROOT } else { 'C:\trifecta\jra-van' }   # データ保存先ルート（環境変数 JV_ROOT で変更可能）
$env:PYTHONIOENCODING = 'utf-8'
Set-Location "$root\scripts"
$m = New-Object System.Threading.Mutex($false, 'Global\trifecta-jv')
try { $got = $m.WaitOne([TimeSpan]::FromMinutes(30)) } catch [System.Threading.AbandonedMutexException] { $got = $true }
if (-not $got) { "$(Get-Date -Format s) run_update: 別の取得が実行中なので終える" | Add-Content "$root\logs\mutex_skip.log"; exit 0 }
$log = "$root\logs\run_update_$(Get-Date -Format yyyyMMdd-HHmmss).log"
& .venv\Scripts\python.exe -u jv_update.py RACE DIFN DIFF BLDN BLOD SNPN SLOP WOOD YSCH HOSN HOSE HOYU MING COMM TOKU 2>&1 | Tee-Object -FilePath $log -Append
$m.ReleaseMutex()
