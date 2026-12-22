@echo off
chcp 65001 >nul
setlocal
cd /d %~dp0
set PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe
if not exist "%PY%" (echo [ERROR] Python not found: %PY% & pause & exit /b 1)

echo === [1/3] create venv ===
"%PY%" -m venv venv || goto :err
call venv\Scripts\activate.bat

echo === [2/3] install requirements ===
pip install --upgrade pip
set HF_ENDPOINT=https://hf-mirror.com
pip install -r requirements.txt || goto :err

echo === [3/3] download speech/translation models ===
python download_models.py || goto :err

echo.
echo ===== DONE! run run.bat to start =====
pause
exit /b 0

:err
echo.
echo ===== SETUP FAILED, check messages above =====
pause
exit /b 1
