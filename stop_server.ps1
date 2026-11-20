# Dung server VieNeu-TTS dang chay ngam
Write-Host "Dang dung tien trinh VieNeu-TTS..." -ForegroundColor Yellow
$found = $false
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "*apps.web_stream*" } | ForEach-Object {
    Stop-Process -Id $_.ProcessId -Force
    Write-Host "Da dung PID: $($_.ProcessId)" -ForegroundColor Green
    $found = $true
}
if (-not $found) {
    Write-Host "Khong co server VieNeu-TTS nao dang chay." -ForegroundColor Gray
}
