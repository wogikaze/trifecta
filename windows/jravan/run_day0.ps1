# Day 0: セットアップ（全種別）の後に時系列オッズを取る。タスク trifecta-jv-day0 から 1 回だけ起動する
$root = if ($env:JV_ROOT) { $env:JV_ROOT } else { 'C:\trifecta\jra-van' }   # 取得の置き場所（環境変数 JV_ROOT で変える）
$m = New-Object System.Threading.Mutex($false, 'Global\trifecta-jv')
if (-not $m.WaitOne(0)) { "$(Get-Date -Format s) 別の取得が実行中なので終える" | Add-Content "$root\logs\mutex_skip.log"; exit 0 }
try {
    & "$PSScriptRoot\run_setup_all.ps1"
    & "$PSScriptRoot\run_timeseries.ps1" -StopAt 0730
} finally { $m.ReleaseMutex() }
