# Go bo tu khoi dong VieNeu-TTS
Write-Host "Dang go bo tu khoi dong..." -ForegroundColor Yellow

# Xoa khoi Registry
Remove-ItemProperty -Path "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run" -Name "VieNeu-TTS" -ErrorAction SilentlyContinue

# Xoa khoi Startup folder
$lnk = "$env:APPDATA\Microsoft\Windows\Start Menu\Programs\Startup\VieNeu-TTS.lnk"
if (Test-Path $lnk) { Remove-Item $lnk -Force }

# Dung server neu dang chay
& "$PSScriptRoot\stop_server.ps1"

Write-Host "Da go bo thanh cong khoi khoi dong Windows!" -ForegroundColor Green
