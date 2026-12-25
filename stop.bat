@echo off
title Stop ValCoach
echo Stopping Valorant Clip Coach (port 8765)...

for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8765" ^| findstr "LISTENING"') do (
    echo Killing PID %%a ...
    taskkill /F /PID %%a >nul 2>&1
)

taskkill /FI "WINDOWTITLE eq ValCoach Server*" /F >nul 2>&1
echo Done.
timeout /t 2 /nobreak >nul
