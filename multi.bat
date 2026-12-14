@echo off
REM Double-click to start Multi Writer (several people write in the air at once).
REM Options:  multi.bat --people 2     (1-4 people, default 3)
REM           multi.bat --sections     (no body tracking: one screen column per person)
cd /d "%~dp0"
".venv\Scripts\python.exe" multi_writer.py %*
pause
