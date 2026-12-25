@echo off
setlocal
title Stop ValCoach
cd /d "%~dp0"
echo Stopping Valorant Clip Coach (port 8765)...

for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8765" ^| findstr "LISTENING"') do (
    echo Killing PID %%a ...
    taskkill /F /PID %%a >nul 2>&1
)

taskkill /FI "WINDOWTITLE eq ValCoach Server*" /F >nul 2>&1

set "KOKORO_ON=1"
if exist ".venv\Scripts\python.exe" (
    for /f "tokens=1,2 delims==" %%a in ('".venv\Scripts\python.exe" -c "import json,pathlib; p=pathlib.Path('config/ui_settings.json'); d=json.loads(p.read_text()) if p.exists() else {}; print('KOKORO_ON=' + ('1' if d.get('kokoro_enabled', True) else '0'))" 2^>nul') do set "%%a=%%b"
)

if "%KOKORO_ON%"=="1" (
    where docker >nul 2>&1
    if not errorlevel 1 (
        docker ps --format "{{.Names}}" 2>nul | findstr /x "kokoro-tts" >nul 2>&1
        if not errorlevel 1 (
            echo Stopping Kokoro TTS container (kokoro-tts^)...
            docker stop kokoro-tts >nul 2>&1
        ) else (
            docker compose -f docker-compose.kokoro.yml --profile gpu --profile cpu stop >nul 2>&1
        )
    )
)

echo Done.
timeout /t 2 /nobreak >nul
