# -*- coding: utf-8 -*-
"""
模型下载：带断点续传、重试、体积校验。默认走 ModelScope（国内直连快），可用 --mirror hf 切到 hf-mirror。

用法:
    python tools/download_models.py --list              # 只列出清单与本地状态
    python tools/download_models.py --group image       # 下载图像管线的模型（约 31GB）
    python tools/download_models.py --group image --comfy-dir "D:/ComfyUI_windows_portable/ComfyUI"
    python tools/download_models.py --group video       # 视频（可选，约 18GB）
    python tools/download_models.py --group upscale     # 4x-UltraSharp 逐帧超分（67MB，ComfyUI 内置节点直接可用）
    python tools/download_models.py --group seedvr2     # SeedVR2 视频超分（约 12.3GB，ComfyUI 0.28 之后是内置节点）
    python tools/download_models.py --group lipsync     # 对口型 LatentSync 1.6（约 7.1GB，放进实验环境，不进主环境）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path

# (仓库, 仓库内路径, ComfyUI models 下的子目录, 分组, 说明)
MANIFEST = [
    ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors", "vae", "image",
     "Qwen-Image VAE"),
    ("lightx2v/Qwen-Image-Edit-2511-Lightning", "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
     "loras", "image", "Lightning 4 步加速 LoRA"),
    ("fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA", "qwen-image-edit-2511-multiple-angles-lora.safetensors",
     "loras", "image", "多角度 LoRA（一张主图转三视图用）"),
    ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
     "text_encoders", "image", "文本编码器 (fp8)"),
    ("Comfy-Org/Qwen-Image-Edit_ComfyUI", "split_files/diffusion_models/qwen_image_edit_2511_int8_convrot.safetensors",
     "diffusion_models", "image", "Qwen-Image-Edit-2511 主模型 (int8, 约 20.5GB)"),
    # 视频（本地图生视频草稿），约 18GB
    ("Comfy-Org/Wan_2.2_ComfyUI_repackaged", "split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors",
     "diffusion_models", "video", "Wan 2.2 TI2V-5B 主模型"),
    ("Comfy-Org/Wan_2.2_ComfyUI_repackaged", "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
     "text_encoders", "video", "Wan 文本编码器 (umt5 fp8)"),
    ("Comfy-Org/Wan_2.2_ComfyUI_repackaged", "split_files/vae/wan2.2_vae.safetensors",
     "vae", "video", "Wan 2.2 VAE"),
    # 人脸质检（OpenCV YuNet + SFace），放在项目自己的 models/qa 下（子目录以 @ 开头表示相对项目根）
    ("xuzhiguo/video-face-onnx", "face_detection_yunet_2023mar.onnx", "@models/qa", "qa", "人脸检测 YuNet"),
    ("xuzhiguo/video-face-onnx", "face_recognition_sface_2021dec.onnx", "@models/qa", "qa", "人脸识别 SFace"),
    # 超分放大：4x ESRGAN 结构，用 ComfyUI 内置的 UpscaleModelLoader / ImageUpscaleWithModel，不需要第三方节点
    ("lokCX/4x-UltraSharp", "4x-UltraSharp.pth", "upscale_models", "upscale", "4x-UltraSharp 超分模型（67MB）"),
    # SeedVR2 视频超分：整段视频一起采样，帧间一致。ComfyUI 0.28 之后是内置节点，不需要第三方节点
    ("Comfy-Org/SeedVR2", "diffusion_models/seedvr2_3b_int8_convrot.safetensors", "diffusion_models", "seedvr2",
     "SeedVR2 3B（视频超分用，3.46GB）"),
    ("Comfy-Org/SeedVR2", "diffusion_models/seedvr2_7b_int8_convrot.safetensors", "diffusion_models", "seedvr2",
     "SeedVR2 7B（关键帧超分用，8.33GB）"),
    ("Comfy-Org/SeedVR2", "vae/seedvr2_ema_vae_fp16.safetensors", "vae", "seedvr2", "SeedVR2 VAE（0.5GB）"),
    # 对口型（LatentSync 1.6）：要第三方节点，所以不进主环境，放进实验环境的插件目录
    # （子目录以 lab:// 开头，表示相对实验环境里 ComfyUI-LatentSyncWrapper 的目录）
    ("ByteDance/LatentSync-1.6", "latentsync_unet.pt", "lab://checkpoints", "lipsync", "LatentSync 1.6 主模型（5.07GB）"),
    ("ByteDance/LatentSync-1.6", "whisper/tiny.pt", "lab://checkpoints/whisper", "lipsync", "Whisper tiny（从配音里提音频特征，76MB）"),
    ("ByteDance/LatentSync-1.6", "stable_syncnet.pt", "lab://checkpoints", "lipsync", "StableSyncNet（口型同步评测用，1.6GB）"),
    ("stabilityai/sd-vae-ft-mse", "config.json", "lab://checkpoints/vae", "lipsync", "LatentSync 用的 VAE 配置"),
    ("stabilityai/sd-vae-ft-mse", "diffusion_pytorch_model.safetensors", "lab://checkpoints/vae", "lipsync",
     "LatentSync 用的 VAE（sd-vae-ft-mse，335MB）"),
    ("public-data/insightface", "models/buffalo_l/det_10g.onnx", "lab://checkpoints/auxiliary/models/buffalo_l", "lipsync",
     "人脸检测 det_10g（17MB）"),
    ("public-data/insightface", "models/buffalo_l/2d106det.onnx", "lab://checkpoints/auxiliary/models/buffalo_l", "lipsync",
     "106 点关键点 2d106det（5MB）"),
]

# 只在 HuggingFace 上有、ModelScope 没有的仓库：固定走 hf-mirror
HF_ONLY = {"lokCX/4x-UltraSharp", "Comfy-Org/SeedVR2", "ByteDance/LatentSync-1.6", "stabilityai/sd-vae-ft-mse",
           "public-data/insightface"}

MIRRORS = {
    "modelscope": "https://www.modelscope.cn/models/{repo}/resolve/master/{path}",
    "hf": "https://hf-mirror.com/{repo}/resolve/main/{path}",
}


def expected_size(repo: str, path: str, mirror: str = "modelscope") -> tuple[int | None, str | None]:
    """查文件的字节数与 sha256（查不到就返回 None，不阻断下载）。"""
    if mirror == "hf":  # hf-mirror 的响应头里带 LFS 的体积和 sha256
        url = MIRRORS["hf"].format(repo=repo, path=urllib.parse.quote(path))
        try:
            with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as resp:
                size = int(resp.headers.get("X-Linked-Size") or 0) or None
                return size, (resp.headers.get("X-Linked-Etag") or "").strip('"') or None
        except Exception as exc:
            print(f"    (查询文件信息失败，跳过体积校验: {exc})")
        return None, None
    try:
        url = f"https://www.modelscope.cn/api/v1/models/{repo}/repo/files?Recursive=true"
        with urllib.request.urlopen(url, timeout=30) as resp:
            files = (json.load(resp).get("Data") or {}).get("Files") or []
        for item in files:
            if item.get("Path") == path and item.get("Type") == "blob":
                return int(item.get("Size") or 0) or None, item.get("Sha256")
    except Exception as exc:  # 网络抖动时退化成只看本地文件
        print(f"    (查询文件信息失败，跳过体积校验: {exc})")
    return None, None


def download(url: str, dest: Path, want_size: int | None, max_rounds: int = 200) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    for round_no in range(1, max_rounds + 1):
        have = dest.stat().st_size if dest.exists() else 0
        if want_size and have >= want_size:
            return
        if have > 0 and want_size and have > want_size:
            dest.unlink()  # 本地文件比远端大，说明残留了坏数据，重来
        cmd = ["curl", "-L", "-sS", "--connect-timeout", "20", "--retry", "5", "--retry-delay", "3",
               "--retry-all-errors", "-C", "-", "-o", str(dest), url]
        try:
            subprocess.run(cmd, check=False, timeout=3600)
        except subprocess.TimeoutExpired:
            pass
        now = dest.stat().st_size if dest.exists() else 0
        if want_size is None and now > 0 and now == have and round_no > 1:
            return  # 远端没有体积信息且不再增长，视为完成
        if want_size and now >= want_size:
            return
        print(f"    续传第 {round_no} 轮: {now / 1e9:.2f} GB")
        time.sleep(3)
    raise RuntimeError(f"下载仍未完成: {dest}")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--comfy-dir", default="D:/ComfyUI_windows_portable/ComfyUI", help="主环境 ComfyUI 目录")
    parser.add_argument("--lab-dir", default="D:/ComfyUI_lab/ComfyUI/custom_nodes/ComfyUI-LatentSyncWrapper",
                        help="实验环境里 ComfyUI-LatentSyncWrapper 的目录（对口型的模型放这里）")
    parser.add_argument("--group", choices=sorted({item[3] for item in MANIFEST}), help="要下载的分组，不填则全部")
    parser.add_argument("--mirror", choices=sorted(MIRRORS), default="modelscope")
    parser.add_argument("--list", action="store_true", help="只列出清单与本地状态")
    args = parser.parse_args()

    models_dir = Path(args.comfy_dir) / "models"
    todo = [item for item in MANIFEST if not args.group or item[3] == args.group]
    if not todo:
        print("该分组暂无条目")
        return 0

    def dest_of(repo, path, sub) -> Path:
        if sub.startswith("@"):  # 放在项目目录下，而不是 ComfyUI 的 models
            return Path(__file__).resolve().parents[1] / sub[1:] / Path(path).name
        if sub.startswith("lab://"):  # 实验环境里 LatentSyncWrapper 插件的目录
            return Path(args.lab_dir) / sub[len("lab://"):] / Path(path).name
        return models_dir / sub / Path(path).name

    if args.list:
        for repo, path, sub, group, note in todo:
            dest = dest_of(repo, path, sub)
            state = f"已存在 {dest.stat().st_size / 1e9:.2f}GB" if dest.exists() else "未下载"
            print(f"[{group}] {note}\n      -> {dest}  ({state})")
        return 0

    started = time.time()
    for repo, path, sub, group, note in todo:
        dest = dest_of(repo, path, sub)
        print(f"\n== {note}\n   {repo} / {path}", flush=True)
        mirror = "hf" if repo in HF_ONLY else args.mirror
        want_size, want_sha = expected_size(repo, path, mirror)
        if dest.exists() and want_size and dest.stat().st_size >= want_size:
            print(f"   已完成，跳过 ({want_size / 1e9:.2f} GB)")
            continue
        url = MIRRORS[mirror].format(repo=repo, path=urllib.parse.quote(path))
        t0 = time.time()
        download(url, dest, want_size)
        got = dest.stat().st_size
        # 小文件再核对一次 sha256（大文件算一遍太慢，只看体积）。.pth 是 pickle 格式，来源要卡严一点
        if want_sha and got <= 500_000_000:
            actual = sha256_of(dest)
            if actual != want_sha.lower():
                dest.unlink()
                raise RuntimeError(f"sha256 不符，已删除: {dest}\n   期望 {want_sha}\n   实际 {actual}")
            print("   sha256 核对通过")
        dt = time.time() - t0
        print(f"   完成 {got / 1e9:.2f} GB，用时 {dt / 60:.1f} 分钟"
              + (f"，均速 {got / 1e6 / dt:.1f} MB/s" if dt > 0 else ""), flush=True)
    print(f"\n全部结束，总用时 {(time.time() - started) / 60:.1f} 分钟")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
