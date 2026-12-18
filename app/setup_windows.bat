@echo off
rem Run once: creates a Python virtual environment (.venv) in this folder and installs the required packages.
cd /d "%~dp0"
where py >nul 2>nul && (py -3 -m venv .venv) || (python -m venv .venv)
if not exist ".venv\Scripts\python.exe" (
  echo Python 3.10 or later was not found. Please install it from https://www.python.org/
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements_app.txt
echo.
echo Setup finished. Double-click run_gui.bat to start the program.
pause
