@echo off
cd /d "%~dp0"
if not exist "%~dp0venv\Scripts\pythonw.exe" (
  echo Project Python environment is missing. See README_PHASE4.md for installation.
  pause
  exit /b 1
)
"%~dp0venv\Scripts\pythonw.exe" "%~dp0gui_main.py" %*
