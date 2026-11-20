@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
"%~dp0.venv\Scripts\python.exe" -m apps.web_stream >> "%~dp0server.log" 2>&1
