# 初回一括取得（Day 0）: 全種別のセットアップ取得に続けて時系列オッズを取得する。タスク trifecta-jv-day0 から 1 回のみ起動
$root = if ($env:JV_ROOT) { $env:JV_ROOT } else { 'C:\trifecta\jra-van' }   # データ保存先ルート（環境変数 JV_ROOT で変更可能）
$m = New-Object System.Threading.Mutex($false, 'Global\trifecta-jv')
if (-not $m.WaitOne(0)) { "$(Get-Date -Format s) 別の取得が実行中なので終える" | Add-Content "$root\logs\mutex_skip.log"; exit 0 }
try {
    & "$PSScriptRoot\run_setup_all.ps1"
    & "$PSScriptRoot\run_timeseries.ps1" -StopAt 0730
} finally { $m.ReleaseMutex() }
