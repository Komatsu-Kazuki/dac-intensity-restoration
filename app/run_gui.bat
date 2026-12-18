@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
  start "" ".venv\Scripts\pythonw.exe" restore_gui.py
) else (
  echo 先に setup_windows.bat を実行してください。
  pause
)
