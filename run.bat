@echo off
rem Double-click to start the UET Guidance chatbot.
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist "data\chroma_db\chroma.sqlite3" "venv313\Scripts\python.exe" scripts\build_index.py
"venv313\Scripts\python.exe" -m streamlit run app\main.py --server.address localhost
pause
