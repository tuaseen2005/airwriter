@echo off
REM Rebuilds AirWriter.exe from the Python code (close Air Writer first).
REM Needs PyInstaller once:  .venv\Scripts\python.exe -m pip install pyinstaller
cd /d "%~dp0"
".venv\Scripts\pyinstaller.exe" app.py --name AirWriter --windowed --noconfirm --clean ^
    --icon "%~dp0airwriter.ico" --collect-all mediapipe --exclude-module tkinter ^
    --distpath "%~dp0_build\dist" --workpath "%~dp0_build\work" --specpath "%~dp0_build" || goto :fail
if exist _internal rmdir /s /q _internal
move /y "_build\dist\AirWriter\AirWriter.exe" . >nul || goto :fail
move "_build\dist\AirWriter\_internal" . >nul || goto :fail
echo.
echo Built AirWriter.exe
pause
exit /b 0
:fail
echo.
echo Build failed - see the messages above.
pause
exit /b 1
