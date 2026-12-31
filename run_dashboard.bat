@echo off
title Solar Cell Defect Classifier
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Python environment not found. Creating it now, this can take a few minutes...
    python -m venv .venv || goto :error
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :error
)

echo Starting the dashboard. It will open in your browser at http://localhost:8501
echo Close this window or press Ctrl+C to stop it.
".venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501 --browser.gatherUsageStats false
pause
exit /b 0

:error
echo.
echo Something went wrong. Check the messages above.
pause
exit /b 1
