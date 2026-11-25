@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在启动 风控 EDA Agent 网页...
streamlit run eda_agent/app.py
if errorlevel 1 pause
