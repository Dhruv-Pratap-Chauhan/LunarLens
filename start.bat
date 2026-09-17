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
set PORT=8000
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
REM Installed separately because the correct wheel depends on the GPU, which
REM requirements.txt cannot express. If an NVIDIA card is present the CUDA build
REM is tried first and falls back to CPU on failure, so a driver mismatch costs
REM speed rather than the whole install. src/config.py detects CUDA on its own.
venv\Scripts\python.exe -c "import torch" >nul 2>&1
if errorlevel 1 (
    venv\Scripts\python.exe -m pip install --upgrade pip >nul
    where nvidia-smi >nul 2>&1
    if errorlevel 1 goto :torch_cpu

    REM cu128, not cu126. An RTX 50-series card is Blackwell (sm_120), which
    REM cu126 does not build kernels for -- it installs cleanly, reports
    REM torch.cuda.is_available() as True, then dies on the first real kernel
    REM launch. cu128 covers Blackwell and every older card, so it is the safer
    REM default regardless of what is fitted.
    echo NVIDIA GPU detected - installing the CUDA build of PyTorch ^(cu128^)...
    venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    if errorlevel 1 goto :torch_cpu_msg

    REM Installing is not the same as working. Launch one real kernel and check.
    venv\Scripts\python.exe -c "import torch; x=torch.randn(64,64,device='cuda'); float((x@x).sum().item())" >nul 2>&1
    if not errorlevel 1 (
        echo   CUDA verified - a test kernel ran on the GPU.
        goto :torch_done
    )
    echo   CUDA installed but kernels do not run on this card. Reinstalling for CPU...
    venv\Scripts\python.exe -m pip uninstall -y torch torchvision >nul 2>&1
    goto :torch_cpu

    :torch_cpu_msg
    echo CUDA build failed to install, falling back to the CPU build...

    :torch_cpu
    venv\Scripts\python.exe -m pip install torch torchvision
    if errorlevel 1 (
        echo PyTorch installation failed.
        exit /b 1
    )
    :torch_done
)

REM -- Everything else -------------------------------------------------------
REM The pinned LightGlue commit is fetched from GitHub, so git must be on PATH.
venv\Scripts\python.exe -c "import uvicorn, fastapi" >nul 2>&1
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

REM -- Warm the caches -------------------------------------------------------
REM Model weights are fetched from torch.hub on first use -- about 85 MB, and it
REM is not gated on anything in the repo, so a fresh clone still pays for it.
REM Doing it here rather than on the first click means nobody watches a
REM 60-second pause during a demo.
REM
REM Run unconditionally. Gating this on data/real/manifest.json was wrong: that
REM file is committed, so the check passed on every fresh clone and skipped the
REM download it existed to perform. When the cache is already warm this costs a
REM few seconds; build(force=False) is a no-op against the committed datasets.
echo Warming model and dataset caches ^(first run downloads ~85 MB^)...
venv\Scripts\python.exe -c "from src.pipeline import LunarRegistrationPipeline; LunarRegistrationPipeline(); from src.build_demo_data import build; build(force=False)"
if errorlevel 1 (
    echo   Warm-up did not complete - check the network. The app still starts,
    echo   but the first registration will be slow.
)

venv\Scripts\python.exe -c "from src.config import DEVICE, MODEL_SIZE; print(f'Engine: {DEVICE}   Profile: {MODEL_SIZE}')"
if exist "data\real\isro" (
    echo Real Chandrayaan-2 data: found
) else (
    echo Real Chandrayaan-2 data: none - the quick demo uses the public NASA/JAXA stand-in
)
echo.
echo Launching on %URL% - the page shows "Engine starting" while models load.
echo Press Ctrl+C here to stop.
echo.

REM Open the browser a few seconds after the server starts, without blocking it.
start "" /b cmd /c "timeout /t 4 /nobreak >nul & start "" %URL%"
venv\Scripts\python.exe -m uvicorn server.main:app --host 127.0.0.1 --port %PORT%
endlocal
