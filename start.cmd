@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=..\work\py\Scripts\python.exe"
if not exist "%PY%" (
 echo Install the Python dependencies described in playground\README.md first.
 pause
 exit /b 1
)
"%PY%" -m playground.launch
if errorlevel 1 pause
