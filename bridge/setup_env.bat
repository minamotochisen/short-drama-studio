@echo off
chcp 65001 >nul
REM 一次性创建桥接服务的运行环境（需要已安装 uv）。装好后用 run_bridge.bat 启动。
cd /d "%~dp0.."
if exist .venv (
    echo .venv 已存在，跳过创建
) else (
    uv venv .venv --python 3.12 || goto :fail
)
uv pip install --python .venv\Scripts\python.exe -r bridge\requirements.txt || goto :fail
echo.
echo 环境就绪。人脸模型在 models\qa\ 下（缺失时见 docs\03 的下载说明）。
pause
exit /b 0
:fail
echo 环境创建失败，请检查是否安装了 uv 以及网络是否正常。
pause
exit /b 1
