# Script cai dat VieNeu-TTS tu khoi dong ngam cung Windows 11
$ProjectDir = $PSScriptRoot
if (-not $ProjectDir) { $ProjectDir = Get-Location }
$VbsPath = Join-Path $ProjectDir "run_hidden.vbs"

Write-Host "=== Cai dat VieNeu-TTS tu khoi dong cung Windows ===" -ForegroundColor Cyan

# 1. Dang ky vao Registry Run cua User
Set-ItemProperty -Path "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run" -Name "VieNeu-TTS" -Value "wscript.exe `"$VbsPath`""

# 2. Tao shortcut trong thu muc Startup
$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut("$env:APPDATA\Microsoft\Windows\Start Menu\Programs\Startup\VieNeu-TTS.lnk")
$Shortcut.TargetPath = "wscript.exe"
$Shortcut.Arguments = "`"$VbsPath`""
$Shortcut.WorkingDirectory = $ProjectDir
$Shortcut.WindowStyle = 7
$Shortcut.Description = "VieNeu-TTS Background Service"
$Shortcut.Save()

Write-Host "Da cai dat thanh cong! Tu dong chay an moi khi mo may." -ForegroundColor Green
Write-Host "- Tailscale IP:  http://100.113.87.14:18001" -ForegroundColor Yellow
Write-Host "- Localhost:     http://localhost:18001" -ForegroundColor Yellow
Write-Host "- File log theo doi: $ProjectDir\server.log" -ForegroundColor Gray
