@echo off
chcp 65001 > nul
cd /d "%~dp0"
echo [%date% %time%] 地方競馬AI 自動更新スタート
python update_nar.py
echo.
echo 更新処理が終わったよ!