@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

echo [1/4] Checking Python and virtual environment...
if not exist ".venv\Scripts\python.exe" (
    where py >nul 2>nul
    if %errorlevel%==0 (
        py -3.11 -m venv .venv || goto fail
    ) else (
        python -m venv .venv || goto fail
    )
)

if not exist ".env" if exist ".env.example" (
    copy /Y ".env.example" ".env" >nul
    echo Created .env from .env.example
)

echo [2/4] Upgrading pip...
".\.venv\Scripts\python.exe" -m pip install --upgrade pip || goto fail

echo [3/4] Installing dependencies...
".\.venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail

echo [4/4] Build completed.
echo You can now run the launch script to start the app.
pause
exit /b 0

:fail
echo.
echo Build failed. Please check the logs above.
pause
exit /b 1
