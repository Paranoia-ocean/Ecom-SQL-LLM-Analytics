@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在启动电商用户行为与大模型差评挖掘交互看板 (Streamlit)...
python -m streamlit run app.py
pause
