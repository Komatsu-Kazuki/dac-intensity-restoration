@echo off
rem 初回だけ実行: このフォルダに Python の仮想環境 (.venv) を作り、必要なパッケージを入れます。
cd /d "%~dp0"
where py >nul 2>nul && (py -3 -m venv .venv) || (python -m venv .venv)
if not exist ".venv\Scripts\python.exe" (
  echo Python 3.10 以上が見つかりません。https://www.python.org/ からインストールしてください。
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements_app.txt
echo.
echo 準備ができました。run_gui.bat をダブルクリックすると起動します。
pause
