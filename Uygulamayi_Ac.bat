@echo off
chcp 65001 >nul
cd /d "%~dp0kod"
where py >nul 2>nul
if %errorlevel%==0 (
    py uygulama.py
) else (
    python uygulama.py
)
if errorlevel 1 pause
