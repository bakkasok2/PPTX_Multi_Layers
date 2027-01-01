@echo off
chcp 65001 > nul
cd /d "%~dp0"
echo ====================================================
echo   PPTX Magic Layer Studio v11.0.0 서버를 시작합니다...
echo   브라우저 접속 주소: http://127.0.0.1:8765
echo ====================================================
start "" "http://127.0.0.1:8765"
python -m uvicorn app:app --host 127.0.0.1 --port 8765 --reload
pause
