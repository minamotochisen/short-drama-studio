@echo off
chcp 65001 >nul
REM 启动对口型的实验环境（界面在 http://127.0.0.1:8189）。主环境（start_comfy.bat，8188）不用停，但两个不能同时跑任务：
REM 显卡只有 16GB，LatentSync 推理时峰值约 14GB。
REM 这个环境是 tools\setup_lipsync_lab.py 搭的：便携版 ComfyUI 的一份副本 + ComfyUI-LatentSyncWrapper（第三方节点），
REM 模型在插件目录的 checkpoints 下。主环境里不装任何第三方节点。
REM 两个环境变量：HF_HUB_OFFLINE 让 transformers / diffusers 不去联网找模型（这个网络不通 huggingface.co）；
REM PYTORCH_CUDA_ALLOC_CONF=expandable_segments 让显存按需扩展，减少碎片（LatentSync 推理峰值从 15.9GB 降到 14GB 左右）。
set LAB_DIR=D:\ComfyUI_lab
if not exist "%LAB_DIR%\python_embeded\python.exe" (
    echo 没找到 %LAB_DIR%，先运行: python tools\setup_lipsync_lab.py
    pause
    exit /b 1
)
cd /d "%LAB_DIR%"
set HF_ENDPOINT=https://hf-mirror.com
set HF_HUB_OFFLINE=1
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python_embeded\python.exe -s ComfyUI\main.py --windows-standalone-build --listen 127.0.0.1 --port 8189 --disable-dynamic-vram --reserve-vram 2.0
pause
