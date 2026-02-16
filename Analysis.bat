@echo off
cd /d "%~dp0"
python song_analysis_with_accuracy_score.py %*
echo.
echo Finished. Press any key to exit...
pause >nul
