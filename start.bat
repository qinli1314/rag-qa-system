@echo off
chcp 65001 >nul
echo ========================================
echo   京津冀政务文档智能问答系统
echo ========================================
echo.

echo [1/2] 启动数据库...
docker-compose up -d db
if %errorlevel% neq 0 (
    echo 数据库启动失败，请检查 Docker Desktop 是否运行
    pause
    exit /b 1
)
echo 数据库启动成功！
echo.

echo [2/2] 启动 API 服务...
echo 服务地址: http://localhost:8001
echo 前端界面: 双击打开 frontend.html
echo 按 Ctrl+C 可停止服务
echo.
call venv\Scripts\activate.bat
uvicorn app.main:app --reload --host 0.0.0.0 --port 8001
