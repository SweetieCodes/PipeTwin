@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist ".venv\Scripts\python.exe" (
  echo Create .venv and install dependencies using the README first.
  exit /b 1
)
".venv\Scripts\python.exe" tools\reproduce.py %*
exit /b %errorlevel%
