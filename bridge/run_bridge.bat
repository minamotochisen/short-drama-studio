@echo off
chcp 65001 >nul
REM 启动桥接服务（用项目自己的 .venv，没有的话先运行 setup_env.bat）。
REM 可选参数：--mock 用假客户端，不连 ComfyUI；--port 8190
cd /d "%~dp0.."
set PYTHONIOENCODING=utf-8
.venv\Scripts\python.exe bridge\server.py %*
pause
