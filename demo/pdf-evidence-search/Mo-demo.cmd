@echo off
setlocal
cd /d "%~dp0..\.."
set "PYTHONPATH=%CD%\src"
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
curl.exe --silent --fail --max-time 5 http://127.0.0.1:8766/api/config | findstr /C:"bge_sample" >nul
if not errorlevel 1 (
  start "" "http://127.0.0.1:8766/"
  exit /b 0
)
"%PY%" -B -X utf8 -u -m qpaf.pdf_evidence_demo --data-root . --port 8766 --open-browser
if errorlevel 1 pause
