@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Install-Dory.ps1" %*
if errorlevel 1 (
    if "%~1"=="" pause
    exit /b 1
)
