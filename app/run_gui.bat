@echo off
rem Double-click to start the PlantVillage demo and open it in the browser.
rem Optional first argument: port (default 8501).
setlocal
title PlantVillage Demo - keep this window open
cd /d "%~dp0.."
set "PORT=%~1"
if "%PORT%"=="" set "PORT=8501"
set "PY=%USERPROFILE%\.venvs\plantvillage\Scripts\python.exe"
set "URL=http://localhost:%PORT%"
set "TF_CPP_MIN_LOG_LEVEL=3"

if not exist "%PY%" (
  echo Python environment not found: %PY%
  echo Create it with Python 3.11, then: pip install -r app\requirements.txt
  pause
  exit /b 1
)

curl.exe -s -f -m 2 "%URL%/_stcore/health" >nul 2>&1
if not errorlevel 1 (
  echo The demo is already running. Opening %URL%
  if not defined NO_BROWSER start "" "%URL%"
  exit /b 0
)

echo Starting the demo. The browser opens by itself in a few seconds.
echo Keep this window open. Close it to stop the demo.
if not defined NO_BROWSER start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 60;$i++){try{Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 '%URL%/_stcore/health' | Out-Null; Start-Process '%URL%'; break}catch{Start-Sleep 1}}"
"%PY%" -m streamlit run app\app.py --server.port %PORT% --server.address localhost --browser.gatherUsageStats false
pause
