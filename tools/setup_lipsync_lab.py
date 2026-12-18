# -*- coding: utf-8 -*-
"""
搭对口型的实验环境：把便携版 ComfyUI 复制一份到 D:\\ComfyUI_lab（不带模型，约 4GB），
在里面装 ComfyUI-LatentSyncWrapper 和它缺的依赖，打上兼容性补丁，下载权重。主环境一个字节都不动。

    python tools/setup_lipsync_lab.py                # 全新搭建（已经搭过就会跳过已完成的步骤）
    python tools/setup_lipsync_lab.py --lab-dir E:/ComfyUI_lab --portable D:/ComfyUI_windows_portable

为什么要单独一份：LatentSync 要第三方节点，而这个节点会删 ComfyUI 的 temp 目录、运行时 pip 装包、
依赖的 diffusers 0.30 又和主环境自带的 transformers 5.x 冲突（实验环境里把 transformers 降到 4.57）。
这些只允许发生在实验环境里。搭好后用 start_lab.bat 启动，见 docs/03。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WRAPPER_ZIP = "https://codeload.github.com/ShmuelRonen/ComfyUI-LatentSyncWrapper/zip/refs/heads/main"
# 节点的 requirements.txt 没有钉版本，照它装会把 torch / diffusers 换掉。这里只装推理真正用到的，diffusers 钉在 0.30.2
# （它的代码用了 0.30 才有的接口），transformers 最后装、钉在 4.57.1（diffusers 0.30 和 5.x 不兼容）。
PIP_PACKAGES = ["diffusers==0.30.2", "accelerate", "decord", "onnxruntime", "opencv-python", "soundfile", "librosa",
                "av", "imageio", "imageio-ffmpeg", "ffmpeg-python", "omegaconf", "tiktoken"]
PIP_INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple"


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    print("  > " + " ".join(cmd)[:160], flush=True)
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and result.returncode != 0:
        tail = (result.stderr or result.stdout).strip()[-1500:]
        raise SystemExit(f"命令失败（退出码 {result.returncode}）: {cmd[0]}\n{tail}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="短剧素材工厂 · 搭对口型实验环境")
    parser.add_argument("--lab-dir", default="D:/ComfyUI_lab")
    parser.add_argument("--portable", default="D:/ComfyUI_windows_portable", help="主环境（便携版）的目录，复制它的程序文件")
    parser.add_argument("--skip-models", action="store_true", help="不下权重（tools/download_models.py --group lipsync 另跑）")
    args = parser.parse_args()

    lab = Path(args.lab_dir)
    portable = Path(args.portable)
    python = lab / "python_embeded" / "python.exe"
    comfy = lab / "ComfyUI"
    wrapper = comfy / "custom_nodes" / "ComfyUI-LatentSyncWrapper"

    print("\n== 1/5 复制便携版（不带 models / input / output / user / temp）")
    if python.exists():
        print("   已经有了，跳过")
    else:
        if not (portable / "python_embeded" / "python.exe").exists():
            raise SystemExit(f"找不到便携版: {portable}")
        excluded = [str(portable / "ComfyUI" / name) for name in ("models", "input", "output", "user", "temp")]
        excluded += [str(portable / "ComfyUI" / ".git")]
        result = run(["robocopy", str(portable), str(lab), "/E", "/MT:32", "/NFL", "/NDL", "/NJH", "/XF", "*.log",
                      "/XD", *excluded], check=False)
        if result.returncode >= 8:  # robocopy 的退出码 0–7 都是成功
            raise SystemExit(f"robocopy 失败（退出码 {result.returncode}）")

    print("\n== 2/5 下载 ComfyUI-LatentSyncWrapper")
    if not (wrapper / "nodes.py").exists():
        archive = lab / "_latentsync_wrapper.zip"
        print(f"   {WRAPPER_ZIP}")
        with urllib.request.urlopen(WRAPPER_ZIP, timeout=120) as response:
            archive.write_bytes(response.read())
        with zipfile.ZipFile(archive) as zf:
            top = zf.namelist()[0].split("/")[0]
            zf.extractall(lab / "_latentsync_extract")
        extracted = lab / "_latentsync_extract" / top
        wrapper.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["robocopy", str(extracted), str(wrapper), "/E", "/NFL", "/NDL", "/NJH", "/NJS"],
                       capture_output=True)
        archive.unlink()
        subprocess.run(["rmdir", "/s", "/q", str(lab / "_latentsync_extract")], capture_output=True)
    else:
        print("   已经有了，跳过")

    print("\n== 3/5 装依赖（只装进实验环境的 python_embeded）")
    run([str(python), "-m", "pip", "install", "-q", "-i", PIP_INDEX, *PIP_PACKAGES])
    run([str(python), "-m", "pip", "install", "-q", "--no-deps", "-i", PIP_INDEX, "DeepCache"])
    run([str(python), "-m", "pip", "install", "-q", "-i", PIP_INDEX, "transformers==4.57.1"])

    print("\n== 4/5 替换人脸检测、打补丁")
    target = wrapper / "latentsync" / "utils" / "face_detector.py"
    ours = (ROOT / "tools" / "lab" / "face_detector.py").read_bytes()
    if not target.exists() or target.read_bytes() != ours:
        target.write_bytes(ours)
        print("   换上了不依赖 insightface 的人脸检测（直接跑两个 ONNX）")
    run([sys.executable, str(ROOT / "tools" / "lab" / "patch_wrapper.py"), str(wrapper)])

    print("\n== 5/5 下载权重")
    if args.skip_models:
        print("   跳过")
    else:
        run([sys.executable, str(ROOT / "tools" / "download_models.py"), "--group", "lipsync",
             "--lab-dir", str(wrapper)])
    print(f"\n搭好了。启动实验环境：{ROOT / 'start_lab.bat'}"
          f"（或手动：cd /d {lab} && python_embeded\\\\python.exe -s ComfyUI/main.py --port 8189 --disable-dynamic-vram --reserve-vram 2.0）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
