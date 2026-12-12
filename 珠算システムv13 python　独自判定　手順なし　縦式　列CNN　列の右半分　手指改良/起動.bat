@echo off
rem Soroban coach (Python) - start. The first start installs uv, Python and the packages by itself.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\launch.ps1" %*
