@echo off
chcp 65001 >nul
cd /d %~dp0
set HF_ENDPOINT=https://hf-mirror.com
set PYTHONIOENCODING=utf-8
call venv\Scripts\activate.bat
python -X utf8 -u captioner.py %*
pause
