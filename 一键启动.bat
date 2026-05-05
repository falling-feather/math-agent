@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found. Please run the build script first.
    pause
    exit /b 1
)

if not exist ".env" if exist ".env.example" (
    copy /Y ".env.example" ".env" >nul
)

echo Launching the Streamlit app...
start "" powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 4; Start-Process 'http://localhost:8501'"
".\.venv\Scripts\python.exe" -m streamlit run app.py --server.headless true --server.port 8501

echo.
echo The app has stopped. Check the logs above if this was unexpected.
pause
