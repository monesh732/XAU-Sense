@echo off
:: =========================================================================
:: DEXTER AI Gold Trading Decision-Support System — Windows Web Startup
:: =========================================================================

setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ========================================================================
echo   DEXTER AI Gold Trading Intelligence Platform
echo ========================================================================
echo.

:: 1. Verify Virtual Environment
if not exist "%~dp0.venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found at .venv\Scripts\python.exe
    echo Please ensure the Python environment is set up.
    pause
    exit /b 1
)

set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"

:: 2. Verify Frontend Dependencies
if not exist "%~dp0frontend\node_modules" (
    echo [1/3] Installing frontend dependencies via npm...
    cd "%~dp0frontend"
    call npm.cmd install
    if errorlevel 1 (
        echo [ERROR] Failed to install frontend dependencies.
        pause
        exit /b 1
    )
    cd /d "%~dp0"
)

:: 3. Launch Services via run_project.py web
echo [2/3] Launching FastAPI backend and Vite frontend...
"%PYTHON_EXE%" "%~dp0run_project.py" web

if errorlevel 1 (
    echo.
    echo [ERROR] Web application exited with an error.
    pause
)
