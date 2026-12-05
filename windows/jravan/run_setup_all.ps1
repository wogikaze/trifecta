# 全種別のセットアップデータを順に一括取得する（手順は docs/data-acquisition.md を参照）
$root = if ($env:JV_ROOT) { $env:JV_ROOT } else { 'C:\trifecta\jra-van' }   # データ保存先ルート（環境変数 JV_ROOT で変更可能）
# 取得済み単位はマニフェストでスキップされるため、途中で中断しても再実行すれば続きから再開できる
$ErrorActionPreference = 'Continue'
$env:PYTHONIOENCODING = 'utf-8'
Set-Location "$root\scripts"
$py = '.venv\Scripts\python.exe'
$year = (Get-Date).Year
$oneYearAgo = (Get-Date).AddYears(-1).ToString('yyyyMMdd') + '000000'
$log = "$root\logs\run_setup_all_$(Get-Date -Format yyyyMMdd-HHmmss).log"

function Run($argsList) {
    "=== $(Get-Date -Format s) jv_setup.py $($argsList -join ' ')" | Tee-Object -FilePath $log -Append
    & $py -u jv_setup.py @argsList 2>&1 | Tee-Object -FilePath $log -Append
    "=== exit $LASTEXITCODE" | Tee-Object -FilePath $log -Append
    return $LASTEXITCODE
}

Run @('RACE', '1986', "$year")
Run @('DIFN', '--all')
Run @('DIFF', '--all')
Run @('BLDN', '--all')
Run @('BLOD', '--all')
Run @('SNPN', '2004', "$year")
Run @('SNAP', '2004', "$year")
Run @('SLOP', '2003', "$year")
if ((Run @('WOOD', '--all', '--from', '20210701000000')) -ne 0) {
    # WOOD は option 4 で -301（認証エラー）となる場合があるため、失敗時は option 1 で再取得する
    Run @('WOOD', '--all', '--from', '20210701000000', '--option', '1')
}
Run @('MING', '2001', "$year")
Run @('YSCH', '--all', '--from', '20000101000000')
Run @('HOSN', '--all')
Run @('HOSE', '--all')
Run @('HOYU', '--all')
Run @('COMM', '--all')
Run @('TOKU', '--all', '--from', $oneYearAgo, '--option', '1')
"=== done $(Get-Date -Format s)" | Tee-Object -FilePath $log -Append
