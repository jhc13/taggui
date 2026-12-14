@echo off
rem Thin launcher for install.py (stdlib only; runs with the system Python,
rem before the venv exists). All arguments are passed through.
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 install.py %*
) else (
    python install.py %*
)
