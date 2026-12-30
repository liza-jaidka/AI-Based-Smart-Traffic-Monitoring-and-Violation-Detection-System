@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if %errorlevel%==0 (
    set PYTHON=py -3.11
) else (
    set PYTHON=python
)

start "Traffic AI Monitor" cmd /k "%PYTHON% main.py"
timeout /t 3 /nobreak >nul
start "Traffic Exhibition Dashboard" cmd /k "%PYTHON% -m streamlit run dashboard.py --server.address localhost --server.port 8501"
timeout /t 5 /nobreak >nul
start http://localhost:8501

endlocal
