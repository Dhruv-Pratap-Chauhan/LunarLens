@echo off
REM LunarLens - launcher for Windows.
REM
REM Unlike start.sh, this performs first-time setup rather than only describing
REM it: it creates the virtual environment and installs dependencies when they
REM are missing, so a fresh clone runs with one command.
REM
REM Usage:
REM   start.bat            launch (sets up first if needed)
REM   start.bat --fresh    stop anything on the port first, then launch

setlocal
cd /d "%~dp0"
set PORT=8501
set URL=http://localhost:%PORT%

echo LunarLens - Windows launch
echo ==========================

REM -- Python present? -------------------------------------------------------
where python >nul 2>&1
if errorlevel 1 (
    echo.
    echo Python was not found on PATH. Install Python 3.10 or newer from
    echo python.org and tick "Add python.exe to PATH" during setup.
    exit /b 1
)

REM -- Fresh restart: free the port ------------------------------------------
if /i "%~1"=="--fresh" goto :freeport
if /i "%~1"=="-f" goto :freeport
goto :portcheck

:freeport
for /f "tokens=5" %%p in ('netstat -ano ^| findstr /r /c:":%PORT% .*LISTENING"') do (
    echo Stopping the existing instance on port %PORT% ^(PID %%p^)...
    taskkill /PID %%p /F >nul 2>&1
)
timeout /t 2 /nobreak >nul

:portcheck
REM -- Already running? Reopen rather than colliding --------------------------
netstat -ano | findstr /r /c:":%PORT% .*LISTENING" >nul 2>&1
if not errorlevel 1 (
    echo LunarLens is already running at %URL%
    echo ^(Run "start.bat --fresh" to restart it cleanly instead.^)
    start "" "%URL%"
    exit /b 0
)

REM -- Virtual environment ---------------------------------------------------
if not exist "venv\Scripts\python.exe" (
    echo Creating virtual environment...
    python -m venv venv
    if errorlevel 1 (
        echo Could not create the virtual environment. Check your Python install.
        exit /b 1
    )
)

REM -- PyTorch ---------------------------------------------------------------
REM Installed separately because the correct wheel depends on the GPU. The CPU
REM build below works everywhere; for an NVIDIA card, get the CUDA command for
REM your driver from https://pytorch.org/get-started/locally/ and run it in this
REM venv instead - src/config.py picks CUDA up automatically, no code change.
venv\Scripts\python.exe -c "import torch" >nul 2>&1
if errorlevel 1 (
    echo Installing PyTorch ^(CPU build - see the note in this script for CUDA^)...
    venv\Scripts\python.exe -m pip install --upgrade pip >nul
    venv\Scripts\python.exe -m pip install torch torchvision
    if errorlevel 1 (
        echo PyTorch installation failed.
        exit /b 1
    )
)

REM -- Everything else -------------------------------------------------------
REM The pinned LightGlue commit is fetched from GitHub, so git must be on PATH.
venv\Scripts\python.exe -c "import streamlit" >nul 2>&1
if errorlevel 1 (
    echo Installing dependencies from requirements.txt...
    where git >nul 2>&1
    if errorlevel 1 (
        echo.
        echo git was not found on PATH. requirements.txt pins LightGlue to a
        echo specific commit and needs git to fetch it. Install Git for Windows,
        echo then run this script again.
        exit /b 1
    )
    venv\Scripts\python.exe -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Dependency installation failed.
        exit /b 1
    )
)

if exist "data\real\isro" (
    echo Real Chandrayaan-2 data: found
) else (
    echo Real Chandrayaan-2 data: none - Mode 1 will use the public NASA/JAXA stand-in
)
echo.
echo Launching - the first run downloads model weights ^(~15-60s^). The browser
echo opens automatically once ready. Press Ctrl+C here to stop.
echo.

venv\Scripts\python.exe -m streamlit run app.py --server.port=%PORT%
endlocal
