@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
  start "" ".venv\Scripts\pythonw.exe" restore_gui.py
) else (
  echo Please run setup_windows.bat first.
  pause
)
