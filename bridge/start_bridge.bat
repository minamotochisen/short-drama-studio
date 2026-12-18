@echo off
chcp 65001 >nul
REM 一键启动：开 cpolar 隧道 -> 把公网地址写进 bridge\config.json -> 启动桥接服务。关掉这个窗口，隧道和服务一起停。
REM 不需要公网地址（只在本机用）时双击 run_bridge.bat 就行。可选参数会原样传给桥接服务。
REM 隧道重开后域名会变：窗口里提示「域名变了」时，按提示去 TRAE 轻量版重新添加 MCP（docs/04 第 5 节）。
cd /d "%~dp0.."
set PYTHONIOENCODING=utf-8
.venv\Scripts\python.exe bridge\serve.py %*
pause
