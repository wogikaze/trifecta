# Windows タスクスケジューラへ自動取得タスクを一括登録する（現在のユーザー、ログオン中のみ実行、多重起動抑止）
$root = if ($env:JV_ROOT) { $env:JV_ROOT } else { 'C:\trifecta\jra-van' }   # データ保存先ルート（環境変数 JV_ROOT で変更可能）
$dir = "$root\scripts"
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Days 3) -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
function Act($ps1, $extra = '') { New-ScheduledTaskAction -Execute 'powershell.exe' -Argument "-NoProfile -ExecutionPolicy Bypass -File $dir\$ps1 $extra" -WorkingDirectory $dir }
$tomorrow = (Get-Date).Date.AddDays(1)
$monday = $tomorrow; while ($monday.DayOfWeek -ne 'Monday') { $monday = $monday.AddDays(1) }
$defs = @(
    # trifecta-jv-day0 は初回一括取得タスク。登録直後に開始する（取得済み単位はマニフェストでスキップされるため再登録でも続きから再開）
    @{ n = 'trifecta-jv-day0';     a = (Act 'run_day0.ps1');                    t = (New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1)) },
    @{ n = 'trifecta-jv-realtime'; a = (Act 'run_realtime.ps1');                t = (New-ScheduledTaskTrigger -Weekly -DaysOfWeek Saturday, Sunday -At 7:50) },
    @{ n = 'trifecta-jv-ts-night'; a = (Act 'run_timeseries.ps1' '-StopAt 0730'); t = (New-ScheduledTaskTrigger -Daily -At $tomorrow.AddHours(18).AddMinutes(30)) },
    @{ n = 'trifecta-jv-update';   a = (Act 'run_update.ps1');                  t = (New-ScheduledTaskTrigger -Daily -At $tomorrow.AddHours(18).AddMinutes(5)) },
    @{ n = 'trifecta-jv-ts-day';   a = (Act 'run_timeseries.ps1' '-StopAt 1825'); t = (New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday, Tuesday, Wednesday, Thursday, Friday -At $monday.AddHours(7).AddMinutes(35)) }
)
foreach ($d in $defs) {
    Register-ScheduledTask -TaskName $d.n -Action $d.a -Trigger $d.t -Settings $settings -Principal $principal -Force | Out-Null
}
Get-ScheduledTask -TaskName 'trifecta-jv-*' | ForEach-Object { $i = $_ | Get-ScheduledTaskInfo; '{0}  next={1}  state={2}' -f $_.TaskName, $i.NextRunTime, $_.State }
