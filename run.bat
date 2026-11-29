@echo off
setlocal
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo Creating venv with Python 3.12...
    py -3.12 -m venv venv
    if errorlevel 1 goto :no_python
    echo Installing dependencies...
    venv\Scripts\python.exe -m pip install -r requirements.txt
    if errorlevel 1 exit /b 1
)

venv\Scripts\python.exe main.py %*
exit /b %errorlevel%

:no_python
echo Python 3.12 is required. Install it from python.org, then re-run.
exit /b 2
