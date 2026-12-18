@echo off
chcp 65001 >nul
REM 启动 ComfyUI（界面在 http://127.0.0.1:8188）。
REM 必须带 --disable-dynamic-vram：默认的「动态显存」在这台机器上会把 20GB 模型逐层从文件里读上显卡，
REM 实测 10 分钟跑不完 1 步；关掉以后同一个任务约 45 秒（模型驻留后单张约 25 秒）。
REM 换了机器或显卡可以去掉这个参数对比一下，用 tools\vram_trial.py 计时。
REM 再留 2GB 显存给别的程序（--reserve-vram 2.0）：占满之后，只要后台有录屏、桌面合成、视频解码
REM 在用显卡，Windows 就会不停地把 ComfyUI 的工作区从显存里赶出去再请回来，一张图从 25 秒变成
REM 340 秒到二十多分钟；留出余量后同一个任务 36 秒（见 docs\05 的 2.1）。
set COMFY_DIR=D:\ComfyUI_windows_portable
if not exist "%COMFY_DIR%\python_embeded\python.exe" (
    echo 没找到 %COMFY_DIR%，请先按 docs\03 安装 ComfyUI，或修改本脚本里的 COMFY_DIR。
    pause
    exit /b 1
)
cd /d "%COMFY_DIR%"
python_embeded\python.exe -s ComfyUI\main.py --windows-standalone-build --listen 127.0.0.1 --port 8188 --disable-dynamic-vram --reserve-vram 2.0
pause
