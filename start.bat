@echo off
title ValCoach Launcher
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found. Run setup first - see README.md.
    pause
    exit /b 1
)

echo Starting Valorant Clip Coach on http://127.0.0.1:8765 ...
start "ValCoach Server" cmd /k "cd /d "%~dp0" && .venv\Scripts\python.exe -m app.server"

timeout /t 2 /nobreak >nul
start "" "http://127.0.0.1:8765"
