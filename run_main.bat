@echo off
cd /d "%~dp0"

powershell.exe -NoLogo -NoProfile -NoExit -ExecutionPolicy Bypass -Command "$env:PATH = '%CD%\.venv;%CD%\.venv\Scripts;%CD%\.venv\Library\bin;' + $env:PATH; .\.venv\python.exe .\main.py"
