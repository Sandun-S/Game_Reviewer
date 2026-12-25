@echo off
setlocal
title ValCoach Launcher
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found. Run setup first - see README.md.
    pause
    exit /b 1
)

rem Read kokoro_enabled & kokoro_profile from config\ui_settings.json (defaults: True, gpu)
set "KOKORO_ON=1"
set "KOKORO_PROF=gpu"
for /f "tokens=1,2 delims==" %%a in ('".venv\Scripts\python.exe" -c "import json,pathlib; p=pathlib.Path('config/ui_settings.json'); d=json.loads(p.read_text()) if p.exists() else {}; print('KOKORO_ON=' + ('1' if d.get('kokoro_enabled', True) else '0')); print('KOKORO_PROF=' + str(d.get('kokoro_profile', 'gpu')))" 2^>nul') do set "%%a=%%b"

if "%KOKORO_ON%"=="1" (
    where docker >nul 2>&1
    if not errorlevel 1 (
        docker ps -a --format "{{.Names}}" 2>nul | findstr /x "kokoro-tts" >nul 2>&1
        if not errorlevel 1 (
            echo Starting existing Kokoro TTS container (kokoro-tts^)...
            docker start kokoro-tts >nul 2>&1
        ) else (
            echo Starting Kokoro TTS via docker-compose.kokoro.yml (%KOKORO_PROF%^)...
            docker compose -f docker-compose.kokoro.yml --profile %KOKORO_PROF% up -d
        )
    ) else (
        echo [INFO] Docker not found - skipping Kokoro TTS auto-start.
    )
)

echo Starting Valorant Clip Coach on http://127.0.0.1:8765 ...
start "ValCoach Server" cmd /k "cd /d "%~dp0" && .venv\Scripts\python.exe -m app.server"

timeout /t 2 /nobreak >nul
start "" "http://127.0.0.1:8765"
