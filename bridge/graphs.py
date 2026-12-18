# -*- coding: utf-8 -*-
"""
ComfyUI 工作流图（API 格式）的构造器。

每条管线对应一个 build_* 函数，返回可以直接 POST 到 ComfyUI /prompt 的 dict。
连线与参数照搬 ComfyUI 官方 Qwen-Image-Edit-2511 模板：
  UNETLoader → ModelSamplingAuraFlow(3.1) → CFGNorm → LoraLoaderModelOnly(Lightning)
  LoadImage → FluxKontextImageScale → TextEncodeQwenImageEditPlus(image1/2/3)
  → FluxKontextMultiReferenceLatentMethod(index_timestep_zero) → KSampler(euler, simple)
"""
from __future__ import annotations

from dataclasses import dataclass, field

# 官方模板的默认值；可在 config.json 的 "qwen" 段里覆盖
QWEN_DEFAULTS = {
    "unet": "qwen_image_edit_2511_int8_convrot.safetensors",
    "clip": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
    "vae": "qwen_image_vae.safetensors",
    "lightning": "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
    "angles": "qwen-image-edit-2511-multiple-angles-lora.safetensors",
    "shift": 3.1,
    "steps": 4,
    "cfg": 1.0,
}
# 定妆图的浅灰底 #E6E8EC
BACKDROP_GRAY = 0xE6E8EC


@dataclass
class Graph:
    """API 格式：{"节点ID": {"class_type": ..., "inputs": {...}}}，引用写作 ["节点ID", 输出序号]。"""
    nodes: dict = field(default_factory=dict)

    def add(self, class_type: str, **inputs) -> str:
        node_id = str(len(self.nodes) + 1)
        self.nodes[node_id] = {"class_type": class_type, "inputs": inputs}
        return node_id

    @staticmethod
    def ref(node_id: str, slot: int = 0) -> list:
        return [node_id, slot]


def _drop_none(inputs: dict) -> dict:
    return {k: v for k, v in inputs.items() if v is not None}


# ---------------------------------------------------------------- 通用零件

def qwen_loaders(g: Graph, qwen: dict) -> tuple[str, str, str]:
    """返回 (model, clip, vae) 三个节点 ID。"""
    unet = g.add("UNETLoader", unet_name=qwen["unet"], weight_dtype="default")
    shift = g.add("ModelSamplingAuraFlow", model=Graph.ref(unet), shift=qwen["shift"])
    norm = g.add("CFGNorm", model=Graph.ref(shift), strength=1.0)
    model = g.add("LoraLoaderModelOnly", model=Graph.ref(norm),
                  lora_name=qwen["lightning"], strength_model=1.0)
    clip = g.add("CLIPLoader", clip_name=qwen["clip"], type="qwen_image", device="default")
    vae = g.add("VAELoader", vae_name=qwen["vae"])
    return model, clip, vae


def add_lora(g: Graph, model: str, name: str, strength: float = 1.0) -> str:
    return g.add("LoraLoaderModelOnly", model=Graph.ref(model), lora_name=name,
                 strength_model=strength)


def load_image(g: Graph, image: str, scale: bool = True) -> str:
    """LoadImage → FluxKontextImageScale。image 是 ComfyUI input 目录下的文件名（可带子目录）。"""
    loader = g.add("LoadImage", image=image)
    if not scale:
        return loader
    return g.add("FluxKontextImageScale", image=Graph.ref(loader))


def blank_canvas(g: Graph, vae: str, width: int, height: int, color: int = BACKDROP_GRAY) -> str:
    """空白画布 → VAEEncode，得到与目标分辨率一致的 latent。"""
    canvas = g.add("EmptyImage", width=width, height=height, batch_size=1, color=color)
    return g.add("VAEEncode", pixels=Graph.ref(canvas), vae=Graph.ref(vae))


def image_latent(g: Graph, image: str, vae: str) -> str:
    return g.add("VAEEncode", pixels=Graph.ref(image), vae=Graph.ref(vae))


def qwen_edit(g: Graph, ctx: tuple[str, str, str], *, images: list, prompt: str, latent: str,
              seed: int, steps: int, cfg: float) -> str:
    """一次「参考图 + 提示词 → 新图」的采样。images 依次占用 image1/2/3（None 表示空位）。返回 IMAGE 节点。"""
    model, clip, vae = ctx
    slots = {f"image{i + 1}": Graph.ref(img) for i, img in enumerate(images) if img is not None}
    positive = g.add("TextEncodeQwenImageEditPlus", clip=Graph.ref(clip), prompt=prompt,
                     vae=Graph.ref(vae), **slots)
    negative = g.add("TextEncodeQwenImageEditPlus", clip=Graph.ref(clip), prompt="",
                     vae=Graph.ref(vae), **slots)
    pos_c = g.add("FluxKontextMultiReferenceLatentMethod", conditioning=Graph.ref(positive),
                  reference_latents_method="index_timestep_zero")
    neg_c = g.add("FluxKontextMultiReferenceLatentMethod", conditioning=Graph.ref(negative),
                  reference_latents_method="index_timestep_zero")
    sampler = g.add("KSampler", model=Graph.ref(model), seed=seed, steps=steps, cfg=cfg,
                    sampler_name="euler", scheduler="simple",
                    positive=Graph.ref(pos_c), negative=Graph.ref(neg_c),
                    latent_image=Graph.ref(latent), denoise=1.0)
    return g.add("VAEDecode", samples=Graph.ref(sampler), vae=Graph.ref(vae))


def save(g: Graph, image: str, prefix: str) -> str:
    return g.add("SaveImage", images=Graph.ref(image), filename_prefix=prefix)


def finish(g: Graph) -> dict:
    for node in g.nodes.values():
        node["inputs"] = _drop_none(node["inputs"])
    return g.nodes


# ---------------------------------------------------------------- 各条管线

def build_character_main(qwen: dict, *, prompt: str, seed: int, width: int = 720, height: int = 1280,
                         prefix: str = "drama/_tmp/main") -> dict:
    """角色全身母版：空白浅灰画布 + 完整身份描述。此时没有参考图，身份层需要写全。

    画幅用 9:16：竖幅更容易把全身放进去（3:4 时模型常把人截在大腿）。"""
    g = Graph()
    ctx = qwen_loaders(g, qwen)
    latent = blank_canvas(g, ctx[2], width, height)
    canvas_node = g.nodes[latent]["inputs"]["pixels"][0]
    image = qwen_edit(g, ctx, images=[canvas_node], prompt=prompt, latent=latent,
                      seed=seed, steps=qwen["steps"], cfg=qwen["cfg"])
    save(g, image, prefix)
    return finish(g)


def build_portrait(qwen: dict, *, ref_image: str, prompt: str, seed: int, width: int = 960, height: int = 1280,
                   prefix: str = "drama/_tmp/portrait") -> dict:
    """正脸特写：参考图是主图的头肩裁切（构图已被锁定），让模型把这个特写画清晰。

    正脸锚点和表情库都从这张图派生，所以它是整套角色资产里最关键的一张。"""
    g = Graph()
    ctx = qwen_loaders(g, qwen)
    ref = load_image(g, ref_image)
    latent = blank_canvas(g, ctx[2], width, height)
    image = qwen_edit(g, ctx, images=[ref], prompt=prompt, latent=latent,
                      seed=seed, steps=qwen["steps"], cfg=qwen["cfg"])
    save(g, image, prefix)
    return finish(g)


def build_character_sheet(qwen: dict, *, main_prompt: str, portrait_prompt: str, side_prompt: str,
                          expr_prompts: list[tuple[str, str]], seed: int, main_width: int = 720, main_height: int = 1280,
                          width: int = 960, height: int = 1280, prefix: str = "drama/character") -> dict:
    """给人在 ComfyUI 界面里用的「一张图做完定妆卡」版本：
    全身主图 → 正脸特写 → 全身侧面 → 与主图拼成定妆卡 → 表情库（从特写派生）。

    桥接服务跑的时候会拆成几个任务（方便看进度和质检），这里合在一张图里，连线与参数完全相同。
    界面版不做「头肩裁切」这一步（需要人脸检测），特写直接以主图为参考，构图偶尔会跑成全身，重跑一次即可。
    """
    g = Graph()
    ctx = qwen_loaders(g, qwen)
    latent = blank_canvas(g, ctx[2], main_width, main_height)
    canvas = g.nodes[latent]["inputs"]["pixels"][0]
    main = qwen_edit(g, ctx, images=[canvas], prompt=main_prompt, latent=latent,
                     seed=seed, steps=qwen["steps"], cfg=qwen["cfg"])
    save(g, main, f"{prefix}/main")

    latent = blank_canvas(g, ctx[2], width, height)
    portrait = qwen_edit(g, ctx, images=[main], prompt=portrait_prompt, latent=latent,
                         seed=seed + 1, steps=qwen["steps"], cfg=qwen["cfg"])
    save(g, portrait, f"{prefix}/portrait")

    plain = qwen_loaders(g, qwen)               # 表情库不需要多角度 LoRA
    angles = (add_lora(g, plain[0], qwen["angles"]), plain[1], plain[2])
    side = qwen_edit(g, angles, images=[main], prompt=side_prompt, latent=image_latent(g, main, angles[2]),
                     seed=seed + 2, steps=qwen["steps"], cfg=qwen["cfg"])
    sheet = g.add("ImageStitch", image1=Graph.ref(main), image2=Graph.ref(side),
                  direction="right", match_image_size=True, spacing_width=0, spacing_color="white")
    save(g, sheet, f"{prefix}/turnaround")
    save(g, side, f"{prefix}/full_side")

    for index, (label, prompt) in enumerate(expr_prompts):
        image = qwen_edit(g, plain, images=[portrait], prompt=prompt,
                          latent=image_latent(g, portrait, plain[2]),
                          seed=seed + 10 + index, steps=qwen["steps"], cfg=qwen["cfg"])
        save(g, image, f"{prefix}/expr_{label}")
    return finish(g)


def build_scene(qwen: dict, *, prompt: str, seed: int, width: int = 720, height: int = 1280,
                prefix: str = "drama/scene") -> dict:
    """场景空镜：空白画布 + 环境描述，画面里没有人物。"""
    g = Graph()
    ctx = qwen_loaders(g, qwen)
    latent = blank_canvas(g, ctx[2], width, height)
    canvas = g.nodes[latent]["inputs"]["pixels"][0]
    image = qwen_edit(g, ctx, images=[canvas], prompt=prompt, latent=latent,
                      seed=seed, steps=qwen["steps"], cfg=qwen["cfg"])
    save(g, image, prefix)
    return finish(g)


def build_upscale(*, image: str = "example.png", out_width: int = 1080, out_height: int = 1920,
                  method: str = "lanczos", prefix: str = "drama/upscaled") -> dict:
    """轻量放大：lanczos 插值到成片尺寸。不需要模型，任何显卡都能跑。"""
    g = Graph()
    source = load_image(g, image, scale=False)
    scaled = g.add("ImageScale", image=Graph.ref(source), upscale_method=method,
                   width=out_width, height=out_height, crop="disabled")
    save(g, scaled, prefix)
    return finish(g)


def build_turnaround(qwen: dict, *, main_image: str, prompt_side: str,
                     seed: int, prefix: str = "drama/_tmp/turn") -> dict:
    """定妆卡：主图本身就是全身正面，这里只补一张全身 90° 侧面，再和主图横向拼成两张图。

    多角度 LoRA 叠在 Lightning 之后，与官方「一键多角度」模板一致。
    """
    g = Graph()
    ctx = qwen_loaders(g, qwen)
    model = add_lora(g, ctx[0], qwen["angles"])
    ctx = (model, ctx[1], ctx[2])
    raw = load_image(g, main_image, scale=False)
    main = g.add("FluxKontextImageScale", image=Graph.ref(raw))
    side = qwen_edit(g, ctx, images=[main], prompt=prompt_side, latent=image_latent(g, main, ctx[2]),
                     seed=seed, steps=qwen["steps"], cfg=qwen["cfg"])
    stitched = g.add("ImageStitch", image1=Graph.ref(raw), image2=Graph.ref(side),
                     direction="right", match_image_size=True, spacing_width=0, spacing_color="white")
    save(g, stitched, prefix + "_sheet")
    save(g, side, prefix + "_side")
    return finish(g)


def build_expressions(qwen: dict, *, source_image: str, prompts: list[tuple[str, str]], seed: int,
                      prefix: str = "drama/_tmp/expr") -> dict:
    """表情库：正脸特写 → 每种表情一张，只改表情、其余不动。prompts 为 [(标签, 提示词), ...]。"""
    g = Graph()
    ctx = qwen_loaders(g, qwen)
    source = load_image(g, source_image)
    for index, (label, prompt) in enumerate(prompts):
        image = qwen_edit(g, ctx, images=[source], prompt=prompt, latent=image_latent(g, source, ctx[2]),
                          seed=seed + index, steps=qwen["steps"], cfg=qwen["cfg"])
        save(g, image, f"{prefix}_{label}")
    return finish(g)


def build_edit(qwen: dict, *, image: str, prompt: str, seed: int, width: int = 720, height: int = 1280,
               out_width: int = 1080, out_height: int = 1920, prefix: str = "drama/_tmp/edit") -> dict:
    """局部返工：原图既是参考图也是起点，只按指令改要改的地方（去掉雨丝、擦掉多出来的道具）。

    和 build_expressions 是同一种做法。整张重出（build_shot）从空白画布开始，构图会跟着变；
    这里构图、人物、光线都由原图兜底。编辑在原生分辨率上做；out_width 为 0 表示不放大（场景底图用）。
    """
    g = Graph()
    ctx = qwen_loaders(g, qwen)
    raw = load_image(g, image, scale=False)
    source = g.add("ImageScale", image=Graph.ref(raw), upscale_method="lanczos",
                   width=width, height=height, crop="disabled")
    edited = qwen_edit(g, ctx, images=[source], prompt=prompt, latent=image_latent(g, source, ctx[2]),
                       seed=seed, steps=qwen["steps"], cfg=qwen["cfg"])
    if out_width > 0 and out_height > 0:
        edited = g.add("ImageScale", image=Graph.ref(edited), upscale_method="lanczos",
                       width=out_width, height=out_height, crop="disabled")
    save(g, edited, prefix)
    return finish(g)


def build_upscale_frames(*, model: str, images: list[str], out_width: int = 1080, out_height: int = 1920,
                         prefix: str = "drama/_tmp/sr") -> dict:
    """超分放大一批帧：4x-UltraSharp 先放大 4 倍，再缩到成片尺寸。只用内置节点，不需要第三方节点。

    比直接 lanczos 插值清晰，但每一帧是独立处理的，帧与帧之间不保证一致，放完要检查有没有闪烁。
    """
    g = Graph()
    loader = g.add("UpscaleModelLoader", model_name=model)
    batch = None
    for name in images:
        image = load_image(g, name, scale=False)
        batch = image if batch is None else g.add("ImageBatch", image1=Graph.ref(batch), image2=Graph.ref(image))
    upscaled = g.add("ImageUpscaleWithModel", upscale_model=Graph.ref(loader), image=Graph.ref(batch))
    scaled = g.add("ImageScale", image=Graph.ref(upscaled), upscale_method="lanczos",
                   width=out_width, height=out_height, crop="disabled")
    save(g, scaled, prefix)
    return finish(g)


# SeedVR2 是 ComfyUI 0.28 之后的内置节点；文件名可在 config.json 的 "seedvr2" 段里覆盖
SEEDVR2_DEFAULTS = {
    "video_model": "seedvr2_3b_int8_convrot.safetensors",
    "image_model": "seedvr2_7b_int8_convrot.safetensors",
    "vae": "seedvr2_ema_vae_fp16.safetensors",
}


def build_seedvr2(images: list[str], *, width: int, height: int, model: str, vae: str, seed: int = 1,
                  color_fix: str = "lab", temporal_size: int = 17, overlap: int = 0, chunked: bool = True,
                  prefix: str = "drama/_tmp/seedvr2") -> dict:
    """SeedVR2 超分放大：一批图（一段视频的帧）过一遍扩散模型，一步采样。只用内置节点。

    照搬官方模板：lanczos 放大到目标尺寸 → SeedVR2Preprocess（补边到 16 的倍数）→ 分块 VAE 编码
    → [SeedVR2TemporalChunk → SeedVR2Conditioning → KSampler → SeedVR2TemporalMerge]
    → 分块 VAE 解码 → SeedVR2PostProcessing。方括号里的切段只对视频（多帧）做，单张图直接采样。

    切段是 16GB 显卡上能跑 65 帧的关键。采样时的激活显存和「latent 帧数 × 像素面积」成正比（ComfyUI 源码里的
    经验公式：每百万像素每帧 0.55GB）。按这个公式，1080×1920 的片段 49 帧（13 个 latent 帧）激活就要约 15GB，
    65 帧（17 个 latent 帧）约 19GB，都放不进一张 16GB 的卡。实测：49 帧的片段约 175 秒跑完；65 帧的片段显存
    溢到系统共享内存（共享显存占用 3.5GB），显卡 100% 占用、功耗却只有 66W，15 分钟没出帧，连中断都停不下来，
    只能重启 ComfyUI。官方视频模板的做法是按时间切成小段（auto 模式按当时的空闲显存算每段几帧，16GB 上约
    13 帧），每段单独采样，再按顺序拼回去。

    temporal_size 是 VAE 一次编解码几帧：默认值 64 在 16GB 显卡上会把显存占满，所以这里默认 17。
    overlap 是相邻两段重叠的 latent 帧数，重叠的部分合并时做淡入淡出；0 是官方默认值（硬接）。
    color_fix 是把生成结果的颜色拉回原图：lab 最忠实，none 不处理。
    """
    g = Graph()
    batch = None
    for name in images:
        image = load_image(g, name, scale=False)
        batch = image if batch is None else g.add("ImageBatch", image1=Graph.ref(batch), image2=Graph.ref(image))
    resized = g.add("ImageScale", image=Graph.ref(batch), upscale_method="lanczos", width=width, height=height, crop="disabled")
    pre = g.add("SeedVR2Preprocess", resized_images=Graph.ref(resized))
    loader = g.add("VAELoader", vae_name=vae)
    tile = dict(tile_size=512, overlap=128, temporal_size=temporal_size, temporal_overlap=min(8, temporal_size // 2))
    latent = g.add("VAEEncodeTiled", pixels=Graph.ref(pre), vae=Graph.ref(loader), **tile)
    unet = g.add("UNETLoader", unet_name=model, weight_dtype="default")
    if len(images) > 1 and chunked:
        chunk = g.add("SeedVR2TemporalChunk", latent=Graph.ref(latent), temporal_overlap=overlap, chunking_mode="auto")
        cond = g.add("SeedVR2Conditioning", model=Graph.ref(unet), vae_conditioning=Graph.ref(chunk))
        sample = g.add("KSampler", model=Graph.ref(unet), positive=Graph.ref(cond), negative=Graph.ref(cond, 1),
                       latent_image=Graph.ref(chunk), seed=seed, steps=1, cfg=1.0,
                       sampler_name="euler", scheduler="simple", denoise=1.0)
        sampled = g.add("SeedVR2TemporalMerge", latents=Graph.ref(sample), temporal_overlap=Graph.ref(chunk, 1))
    else:
        cond = g.add("SeedVR2Conditioning", model=Graph.ref(unet), vae_conditioning=Graph.ref(latent))
        sampled = g.add("KSampler", model=Graph.ref(unet), positive=Graph.ref(cond), negative=Graph.ref(cond, 1),
                        latent_image=Graph.ref(latent), seed=seed, steps=1, cfg=1.0,
                        sampler_name="euler", scheduler="simple", denoise=1.0)
    decoded = g.add("VAEDecodeTiled", samples=Graph.ref(sampled), vae=Graph.ref(loader), **tile)
    post = g.add("SeedVR2PostProcessing", images=Graph.ref(decoded), original_resized_images=Graph.ref(resized),
                 color_correction_method=color_fix)
    save(g, post, prefix)
    return finish(g)


def build_shot(qwen: dict, *, refs: list[str], prompt: str, seed: int, width: int = 720, height: int = 1280,
               out_width: int = 1080, out_height: int = 1920, prefix: str = "drama/_tmp/shot") -> dict:
    """分镜关键帧：参考图依次占 image1/2/3，画布是目标分辨率的空白 latent，出图后放大到成片尺寸。

    负面提示词留空、与官方模板一致（Lightning 下 CFG=1，负面词不起作用）。
    """
    g = Graph()
    ctx = qwen_loaders(g, qwen)
    images = [load_image(g, ref) for ref in refs[:3]]
    latent = blank_canvas(g, ctx[2], width, height)
    image = qwen_edit(g, ctx, images=images, prompt=prompt, latent=latent,
                      seed=seed, steps=qwen["steps"], cfg=qwen["cfg"])
    scaled = g.add("ImageScale", image=Graph.ref(image), upscale_method="lanczos",
                   width=out_width, height=out_height, crop="disabled")
    save(g, scaled, prefix)
    return finish(g)


def build_wan_i2v(wan: dict, *, image: str, prompt: str, seed: int, width: int = 704, height: int = 1280,
                  length: int = 81, fps: int = 16, prefix: str = "drama/_tmp/video") -> dict:
    """本地图生视频草稿：Wan 2.2 TI2V-5B。长度需满足 4n+1；81 帧 @16fps ≈ 5 秒。"""
    g = Graph()
    model = g.add("UNETLoader", unet_name=wan["unet"], weight_dtype="default")
    model = g.add("ModelSamplingSD3", model=Graph.ref(model), shift=wan.get("shift", 8.0))
    clip = g.add("CLIPLoader", clip_name=wan["clip"], type="wan", device="default")
    vae = g.add("VAELoader", vae_name=wan["vae"])
    positive = g.add("CLIPTextEncode", text=prompt, clip=Graph.ref(clip))
    negative = g.add("CLIPTextEncode", text=wan.get("negative", ""), clip=Graph.ref(clip))
    start = load_image(g, image)
    latent = g.add("Wan22ImageToVideoLatent", vae=Graph.ref(vae), width=width, height=height,
                   length=length, batch_size=1, start_image=Graph.ref(start))
    sampler = g.add("KSampler", model=Graph.ref(model), seed=seed, steps=wan.get("steps", 20),
                    cfg=wan.get("cfg", 5.0), sampler_name="uni_pc", scheduler="simple",
                    positive=Graph.ref(positive), negative=Graph.ref(negative),
                    latent_image=Graph.ref(latent), denoise=1.0)
    frames = g.add("VAEDecode", samples=Graph.ref(sampler), vae=Graph.ref(vae))
    video = g.add("CreateVideo", images=Graph.ref(frames), fps=float(fps))
    g.add("SaveVideo", video=Graph.ref(video), filename_prefix=prefix, format="mp4", codec="h264")
    return finish(g)
