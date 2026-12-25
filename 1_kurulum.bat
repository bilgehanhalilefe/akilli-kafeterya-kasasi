@echo off
chcp 65001 >nul
cd /d "%~dp0"
set LOG=kurulum_log.txt
set OLLAMA=%LOCALAPPDATA%\Programs\Ollama\ollama.exe
echo KURULUM BASLADI %date% %time% > %LOG%
echo ================================================
echo  Akilli Kasa kurulumu. Bu pencereyi KAPATMA.
echo  15-30 dakika surebilir.
echo ================================================

echo [1/7] Ollama kuruluyor...
echo === 1 OLLAMA KURULUM === >> %LOG%
if exist "%OLLAMA%" (echo Ollama zaten kurulu >> %LOG%) else (winget install -e --id Ollama.Ollama --silent --accept-source-agreements --accept-package-agreements >> %LOG% 2>&1)
if not exist "%OLLAMA%" echo HATA: ollama.exe bulunamadi >> %LOG%
start "" /min "%OLLAMA%" serve
timeout /t 8 >nul

echo [2/7] Dil modeli indiriliyor (qwen3.5:2b, ~2.7 GB)...
echo === 2 OLLAMA PULL === >> %LOG%
"%OLLAMA%" pull qwen3.5:2b >> %LOG% 2>&1
"%OLLAMA%" list >> %LOG% 2>&1

echo [3/7] Python sanal ortami olusturuluyor...
echo === 3 VENV === >> %LOG%
if not exist ".venv\Scripts\python.exe" py -3.12 -m venv .venv >> %LOG% 2>&1
set PY=.venv\Scripts\python.exe
%PY% -m pip install --upgrade pip >> %LOG% 2>&1

echo [4/7] Ekran kartli PyTorch indiriliyor (~3 GB)...
echo === 4 TORCH CUDA === >> %LOG%
%PY% -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 >> %LOG% 2>&1
if errorlevel 1 (echo CUDA torch basarisiz, CPU surumu kuruluyor >> %LOG% & %PY% -m pip install torch torchvision >> %LOG% 2>&1)

echo [5/7] Diger paketler kuruluyor...
echo === 5 REQUIREMENTS === >> %LOG%
%PY% -m pip install -r requirements.txt >> %LOG% 2>&1

echo [6/7] YOLO modelleri indiriliyor...
echo === 6 YOLO AGIRLIKLARI === >> %LOG%
%PY% -c "from ultralytics import YOLO; YOLO('yolo26n.pt'); YOLO('yolo26s.pt'); print('YOLO tamam')" >> %LOG% 2>&1

echo [7/7] Kontrol ediliyor...
echo === 7 KONTROL === >> %LOG%
%PY% -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.__version__)" >> %LOG% 2>&1
%PY% kontrol.py >> %LOG% 2>&1
%PY% llm.py >> %LOG% 2>&1
echo KURULUM_BITTI %date% %time% >> %LOG%
echo.
echo Kurulum bitti. Pencere 30 saniye sonra kapanacak.
timeout /t 30 >nul
