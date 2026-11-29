@echo off
setlocal
REM One-command start for the PricePulse dashboard (Windows). Needs Python 3.10+.
REM Starts the FastAPI backend in its own window, waits for it, then launches Streamlit.

cd /d "%~dp0"

REM Prefer the backend virtualenv created by run.bat, fall back to system Python.
set "PY=python"
if exist "%~dp0backend\.venv\Scripts\python.exe" set "PY=%~dp0backend\.venv\Scripts\python.exe"

REM Make sure the dashboard's own dependencies exist.
"%PY%" -c "import streamlit, requests" >nul 2>&1
if errorlevel 1 (
  echo ^>^> Installing dashboard dependencies ^(streamlit, requests^)...
  "%PY%" -m pip install -q streamlit requests
)

REM If the API is already up, don't start a second copy.
"%PY%" -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health', timeout=2)" >nul 2>&1
if not errorlevel 1 (
  echo ^>^> API already running at http://localhost:8000
  goto :start_dashboard
)

echo ^>^> Starting backend API at http://localhost:8000 ...
start "PricePulse API" /D "%~dp0backend" cmd /k ""%PY%" -m uvicorn app.main:app --host 0.0.0.0 --port 8000"

echo ^>^> Waiting for API to become ready...
for /l %%i in (1,1,40) do (
  "%PY%" -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health', timeout=2)" >nul 2>&1
  if not errorlevel 1 goto :api_ready
  ping -n 2 127.0.0.1 >nul
)
echo ^>^> WARNING: API did not answer in 40s. Starting the dashboard anyway.

:api_ready
:start_dashboard
echo ^>^> Dashboard running at http://localhost:8501
"%PY%" -m streamlit run streamlit_app.py

endlocal
