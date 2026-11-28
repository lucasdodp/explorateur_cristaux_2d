@echo off
rem Launches the application (double-click on Windows).
cd /d "%~dp0"
python main.py
if errorlevel 1 pause
