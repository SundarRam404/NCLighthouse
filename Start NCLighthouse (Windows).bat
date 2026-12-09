@echo off
rem Double-click to install everything and open NCLighthouse (Windows).
cd /d "%~dp0"
title NCLighthouse
set "PATH=%USERPROFILE%\.local\bin;%PATH%"

echo.
echo ==^> Python (via uv)
where uv >nul 2>nul || powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
if not exist .venv\Scripts\python.exe uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -q -r requirements.txt
if errorlevel 1 (echo Package install failed. Check your internet and try again. & pause & exit /b 1)

echo.
echo ==^> Gemini API key
findstr /b /r "GEMINI_API_KEY=." .env >nul 2>nul
if errorlevel 1 (
  set /p KEY=Paste your Gemini API key and press Enter: 
  call echo GEMINI_API_KEY=%%KEY%%> .env
)
echo Key is set in .env

echo.
echo ==^> Starting NCLighthouse
start "" cmd /c "timeout /t 5 /nobreak >nul & start http://localhost:8000"
echo Leave this window open while you use the app. Close it to stop.
.venv\Scripts\python -m uvicorn app:app --port 8000
pause
