@echo off
REM One-time setup: makes the Python environment (.venv) and installs the libraries.
REM Needs Python 3.12 (python.org) and an internet connection. Takes a few minutes (about 1 GB).
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Creating the Python environment...
    py -3.12 -m venv .venv 2>nul || python -m venv .venv
)
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
".venv\Scripts\python.exe" -m pip install -r requirements.txt
echo.
echo Done. Double-click write.bat to start Air Writer.
pause
