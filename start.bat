@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" hand_hello.py %*
) else (
    start "" pythonw hand_hello.py %*
)
