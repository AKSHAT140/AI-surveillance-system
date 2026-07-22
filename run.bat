@echo off
title AI Surveillance System — Launcher
color 0A

:: ── Resolve project root (where this .bat lives) ───────────────────────────
set "PROJECT_DIR=%~dp0"
set "VENV_DIR=%PROJECT_DIR%venv"
set "ACTIVATE=%VENV_DIR%\Scripts\activate.bat"
set "REQUIREMENTS=%PROJECT_DIR%requirements.txt"
set "MAIN_SCRIPT=%PROJECT_DIR%main_gui.py"

:: ── First-run detection: does the venv exist? ───────────────────────────────
if not exist "%ACTIVATE%" (
    echo ============================================================
    echo   FIRST RUN DETECTED — Setting up environment...
    echo ============================================================
    echo.

    :: Check Python is available
    python --version >nul 2>&1
    if %ERRORLEVEL% neq 0 (
        echo [ERROR] Python is not installed or not in PATH.
        echo         Please install Python 3.9+ from https://python.org
        pause
        exit /b 1
    )

    :: Create virtual environment
    echo [1/3] Creating virtual environment in "%VENV_DIR%"...
    python -m venv "%VENV_DIR%"
    if %ERRORLEVEL% neq 0 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo       Done.

    :: Activate it
    echo [2/3] Activating virtual environment...
    call "%ACTIVATE%"

    :: Install dependencies
    echo [3/3] Installing dependencies from requirements.txt...
    pip install --upgrade pip >nul 2>&1
    pip install -r "%REQUIREMENTS%"
    if %ERRORLEVEL% neq 0 (
        echo [ERROR] Failed to install one or more dependencies.
        echo         Check the output above for details.
        pause
        exit /b 1
    )

    echo.
    echo ============================================================
    echo   Setup complete! Launching application...
    echo ============================================================
    echo.
) else (
    :: ── Returning run: just activate ────────────────────────────────────────
    if defined VIRTUAL_ENV (
        echo [INFO] Virtual environment already active: %VIRTUAL_ENV%
    ) else (
        echo [INFO] Activating virtual environment...
        call "%ACTIVATE%"
    )
)

:: ── Download YOLOv8 weights if missing ──────────────────────────────────────
if not exist "%PROJECT_DIR%yolov8n.pt" (
    echo [INFO] YOLOv8 weights not found. They will be auto-downloaded on first detection run.
)

:: ── Launch the application ──────────────────────────────────────────────────
echo [INFO] Starting AI Surveillance System...
python "%MAIN_SCRIPT%"

:: ── Keep window open on error ───────────────────────────────────────────────
if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] Application exited with error code %ERRORLEVEL%
    pause
)
