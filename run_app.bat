@echo off
rem Installs any missing packages, then starts the app with the same Python.
cd /d "%~dp0"
python -m pip install --quiet --disable-pip-version-check -r requirements.txt
python -m streamlit run app.py
