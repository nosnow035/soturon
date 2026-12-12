@echo off
rem Soroban coach (Python) - remove the installed Python environment
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\launch.ps1" uninstall
