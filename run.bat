@echo off
REM Run Motion Detection System in VS Code or directly
cd /d %~dp0
python src\app\run_realtime.py
pause
