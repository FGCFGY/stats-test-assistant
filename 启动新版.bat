@echo off
chcp 65001 >nul
cd /d %~dp0
set "PATH=C:\Program Files\nodejs;%PATH%"
set "URL=http://127.0.0.1:8000"

if not exist "web\dist\index.html" echo [1/2] web\dist not found, building frontend...
if not exist "web\dist\index.html" call npm --prefix web install --no-fund --no-audit
if not exist "web\dist\index.html" call npm --prefix web run build
if not exist "web\dist\index.html" echo [ERROR] Frontend build failed. Please check Node.js at C:\Program Files\nodejs.
if not exist "web\dist\index.html" pause
if not exist "web\dist\index.html" exit /b 1

echo [2/2] Starting Stat Agent (new UI)...
echo URL: %URL%
echo Close this window or press Ctrl+C to stop.
echo.

if not "%NO_BROWSER%"=="1" start "" powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 3; Start-Process '%URL%'"

python -m uvicorn api.main:app --host 127.0.0.1 --port 8000

echo.
echo Server stopped. If you saw "address already in use", port 8000 is occupied.
pause
