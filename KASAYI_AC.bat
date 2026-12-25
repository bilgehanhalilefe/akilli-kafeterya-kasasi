@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
echo Akilli Kasa aciliyor... Tarayicida http://127.0.0.1:7860
echo Kapatmak icin bu pencereyi kapat.
.venv\Scripts\python.exe app.py > uygulama_log.txt 2>&1
