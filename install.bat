@echo off
setlocal EnableDelayedExpansion
title ValCoach — First-Time Setup & Onboarding
cd /d "%~dp0"

echo ============================================================
echo   VALCOACH — Valorant Clip Coach Setup ^& Onboarding
echo   https://github.com/Sandun-S/Game_Reviewer
echo ============================================================
echo.

rem 1. Check Python
where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.11+ not found on PATH.
    echo Download from https://www.python.org/downloads/ and check "Add Python to PATH".
    pause
    exit /b 1
)
for /f "tokens=*" %%v in ('python --version 2^>^&1') do echo [OK] %%v

rem 2. Create venv & install Python dependencies
if not exist ".venv\Scripts\python.exe" (
    echo.
    echo Creating Python virtual environment (.venv^)...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv.
        pause
        exit /b 1
    )
)
echo Installing Python packages (requirements.txt^)...
.venv\Scripts\python.exe -m pip install --upgrade pip -q
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] pip install failed. Check your internet connection.
    pause
    exit /b 1
)
echo [OK] Python dependencies installed.

rem 3. Check FFmpeg
echo.
where ffmpeg >nul 2>&1
if errorlevel 1 (
    wsl -e which ffmpeg >nul 2>&1
    if errorlevel 1 (
        echo [WARN] FFmpeg not found. Needed for audio extraction ^& H.264 overlay video.
        set /p "INST_FF=Install FFmpeg via winget now? [Y/n]: "
        if /i not "!INST_FF!"=="n" (
            winget install -e --id Gyan.FFmpeg
        )
    ) else (
        echo [OK] FFmpeg found in WSL ^(automatic fallback enabled^).
    )
) else (
    echo [OK] FFmpeg found on Windows PATH.
)

rem 4. Check Antigravity CLI (agy) for Gemini coaching (default backend)
echo.
where agy >nul 2>&1
if errorlevel 1 (
    echo [WARN] Antigravity CLI ^(agy^) not found on PATH.
    echo        Default Gemini coaching needs agy: https://antigravity.google
    echo        ^(Or switch to Local Ollama inside the Web UI later.^)
) else (
    echo [OK] Antigravity CLI ^(agy^) found.
    set /p "DO_LOGIN=Run 'agy login' now to connect Gemini? (skip if already logged in) [y/N]: "
    if /i "!DO_LOGIN!"=="y" (
        agy login
    )
)

rem 5. Interactive Onboarding — save defaults to config/ui_settings.json
echo.
echo ============================================================
echo   Quick Onboarding ^(press Enter to accept defaults^)
echo ============================================================
echo.

set "DEF_DIR=%USERPROFILE%\Videos\Outplayed\VALORANT"
if exist "D:\Movies\Games\Valorant\Outplayed\VALORANT" set "DEF_DIR=D:\Movies\Games\Valorant\Outplayed\VALORANT"

set /p "U_FOLDER=Clips folder [!DEF_DIR!]: "
if "!U_FOLDER!"=="" set "U_FOLDER=!DEF_DIR!"

set /p "U_IGN=Your Valorant In-Game Name [Player]: "
if "!U_IGN!"=="" set "U_IGN=Player"

set /p "U_RANK=Your current rank [Gold 2]: "
if "!U_RANK!"=="" set "U_RANK=Gold 2"

echo.
echo Enemy Highlight Color in Valorant ^(purple is most accurate for CV^):
echo   1^) purple ^(Recommended^)
echo   2^) yellow
echo   3^) red ^(default in Valorant, noisier^)
set /p "C_CHOICE=Pick 1/2/3 [1]: "
set "U_COLOR=purple"
if "!C_CHOICE!"=="2" set "U_COLOR=yellow"
if "!C_CHOICE!"=="3" set "U_COLOR=red"

echo.
echo Gemini coaching model ^(via agy^):
echo   1^) gemini-helium-low    ^(Fast ^& lightweight — Recommended^)
echo   2^) gemini-helium-medium ^(Balanced^)
echo   3^) gemini-4-hydrogen-low ^(Lightest^)
set /p "M_CHOICE=Pick 1/2/3 [1]: "
set "U_MODEL=gemini-helium-low"
if "!M_CHOICE!"=="2" set "U_MODEL=gemini-helium-medium"
if "!M_CHOICE!"=="3" set "U_MODEL=gemini-4-hydrogen-low"

echo.
set /p "U_KOKORO=Enable Kokoro TTS voice coaching ^(requires Docker^)? [Y/n]: "
set "U_K_ON=1"
set "U_K_PROF=gpu"
if /i "!U_KOKORO!"=="n" (
    set "U_K_ON=0"
) else (
    set /p "K_PROF=Kokoro Docker profile - gpu ^(NVIDIA^) or cpu [gpu]: "
    if /i "!K_PROF!"=="cpu" set "U_K_PROF=cpu"
)

rem Write config\ui_settings.json and sync config\rois.json safely via Python
.venv\Scripts\python.exe -c "import json, pathlib, sys; folder, ign, rank, color, model, kon, kprof = sys.argv[1:8]; p=pathlib.Path('config/ui_settings.json'); d=json.loads(p.read_text()) if p.exists() else {}; d.update({'folder': folder, 'backend': 'gemini', 'agy_model': model, 'enemy_color': color, 'ign': ign, 'rank': rank, 'tts_url': d.get('tts_url','http://localhost:8880/v1/audio/speech'), 'voice': d.get('voice','af_heart'), 'tts_speed': d.get('tts_speed',1.05), 'kokoro_enabled': kon=='1', 'kokoro_profile': kprof}); p.write_text(json.dumps(d, indent=1)); rp=pathlib.Path('config/rois.json'); r=json.loads(rp.read_text()); r['enemy_highlight']['active']=color; rp.write_text(json.dumps(r, indent=2)); print('[OK] Saved config/ui_settings.json (backend=gemini, model=' + model + ', color=' + color + ')')" "!U_FOLDER!" "!U_IGN!" "!U_RANK!" "!U_COLOR!" "!U_MODEL!" "!U_K_ON!" "!U_K_PROF!"

echo.
echo ============================================================
echo   Setup complete!
echo   - Start anytime: double-click start.bat
echo   - Stop anytime:  double-click stop.bat
echo   - Change anything later inside Web UI -^> Settings
echo ============================================================
echo.
set /p "LAUNCH=Launch ValCoach now? [Y/n]: "
if /i not "!LAUNCH!"=="n" (
    call "%~dp0start.bat"
)
