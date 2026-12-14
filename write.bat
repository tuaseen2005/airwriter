@echo off
REM Starts Air Writer from the Python source (AirWriter.exe does the same without Python).
REM Options:  write.bat --practice     (start in practice mode, to teach it your writing)
REM           write.bat --mouse         (no webcam)
REM           write.bat --selftest      (check every part, report in logs\selftest.txt)
cd /d "%~dp0"
".venv\Scripts\python.exe" app.py %*
if errorlevel 1 pause
