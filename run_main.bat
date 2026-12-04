@echo off
setlocal
cd /d "%~dp0" || exit /b 1

rem 使用项目的 uv 环境，避免继承旧终端中的环境路径。
set "UV_PROJECT_ENVIRONMENT=.venv"
uv run --locked python main.py

set "rc=%ERRORLEVEL%"
pause
exit /b %rc%
