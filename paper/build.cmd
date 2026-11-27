@echo off
rem Double-click to build the paper in WSL and open the PDF. Options are passed on, e.g. build.cmd -Clean
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build.ps1" %*
if errorlevel 1 pause
