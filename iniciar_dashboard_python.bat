@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo =========================================================
echo   Analitica Bancaria - Dashboard Interactivo (Streamlit)
echo =========================================================
python -m streamlit run python/app.py --server.headless false
pause
