from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional


IMAGE_ATTENTION_RELATIONS = (
    "image->text",
    "text->image",
    "image->image",
    "text->text",
)

VIDEO_ATTENTION_RELATIONS = (
    "video->text",
    "text->video",
    "video->video",
)

ALL_ATTENTION_RELATIONS = IMAGE_ATTENTION_RELATIONS + VIDEO_ATTENTION_RELATIONS


@dataclass(frozen=True)
class DemoModelConfig:
    key: str
    pipeline_class: str
    model_id: str
    torch_dtype: str
    prompt: str
    output_name: str
    default_steps: int = 15
    default_height: Optional[int] = None
    default_width: Optional[int] = None
    guidance_scale: Optional[float] = None
    extra_from_pretrained_kwargs: Dict[str, object] = field(default_factory=dict)
    extra_call_kwargs: Dict[str, object] = field(default_factory=dict)
    relations: tuple[str, ...] = IMAGE_ATTENTION_RELATIONS
    modality: str = "image"
    default_num_frames: Optional[int] = None
    fps: int = 8
    default_large_relation_query_indices: str = "all"
    default_max_visual_items: Optional[int] = None


MODEL_CONFIGS: Dict[str, DemoModelConfig] = {
    "flux3-klein": DemoModelConfig(
        "flux3-klein", "ModularPipeline", "black-forest-labs/flux-3-image-klein",
        "bfloat16", "A red fox in a snowy forest.", "flux3-klein", 16, 1024, 1024,
    ),
    "minimax-h3-image": DemoModelConfig(
        "minimax-h3-image", "ModularPipeline", "MiniMaxAI/MiniMax-H3-Image",
        "bfloat16", "A red fox in a snowy forest.", "minimax-h3-image", 6, 1024, 1024,
    ),
    "qwen-image": DemoModelConfig(
        "qwen-image", "QwenImagePipeline", "Qwen/Qwen-Image",
        "bfloat16", "A red fox in a snowy forest.", "qwen-image", 50, 1024, 1024,
    ),
    "qwen-image-2.1": DemoModelConfig(
        "qwen-image-2.1", "QwenImage21Pipeline", "Qwen/Qwen-Image-2.1",
        "bfloat16", "A red fox in a snowy forest.", "qwen-image-2.1", 40, 1024, 1024,
        relations=("image->text", "image->image", "text->text"),
    ),
    "sd": DemoModelConfig(
        key="sd",
        pipeline_class="DiffusionPipeline",
        # model_id="stabilityai/stable-diffusion-2-1",
        model_id="sd2-community/stable-diffusion-2-1",
        torch_dtype="float16",
        prompt="A photo of a puppy wearing a hat.",
        output_name="sd2-1",
        default_steps=15,
        default_height=768,
        default_width=768,
        guidance_scale=None,
        relations=("image->text", "image->image"),
    ),
    "sdxl": DemoModelConfig(
        key="sdxl",
        pipeline_class="DiffusionPipeline",
        model_id="stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype="float16",
        prompt="A photo of a puppy wearing a hat.",
        output_name="sdxl",
        default_steps=15,
        default_height=1024,
        default_width=1024,
        guidance_scale=None,
        relations=("image->text", "image->image"),
    ),
    "sd3": DemoModelConfig(
        key="sd3",
        pipeline_class="StableDiffusion3Pipeline",
        model_id="stabilityai/stable-diffusion-3-medium-diffusers",
        torch_dtype="bfloat16",
        prompt="A capybara holding a sign that reads Hello World.",
        output_name="sd3",
        default_steps=15,
        default_height=1024,
        default_width=1024,
        guidance_scale=4.5,
    ),
    "sd3-5": DemoModelConfig(
        key="sd3-5",
        pipeline_class="StableDiffusion3Pipeline",
        model_id="stabilityai/stable-diffusion-3.5-medium",
        torch_dtype="bfloat16",
        prompt="A capybara holding a sign that reads Hello World.",
        output_name="sd3-5",
        default_steps=15,
        default_height=1024,
        default_width=1024,
        guidance_scale=4.5,
    ),
    "flux-schnell": DemoModelConfig(
        key="flux-schnell",
        pipeline_class="FluxPipeline",
        model_id="black-forest-labs/FLUX.1-schnell",
        torch_dtype="bfloat16",
        prompt="A capybara holding a sign that reads Hello World.",
        output_name="flux-schnell",
        default_steps=4,
        default_height=1024,
        default_width=1024,
        guidance_scale=0.0,
    ),
    "flux-dev": DemoModelConfig(
        key="flux-dev",
        pipeline_class="FluxPipeline",
        model_id="black-forest-labs/FLUX.1-dev",
        torch_dtype="bfloat16",
        prompt="A capybara holding a sign that reads Hello World.",
        output_name="flux-dev",
        default_steps=15,
        default_height=1024,
        default_width=1024,
        guidance_scale=4.5,
    ),
    "flux2-klein": DemoModelConfig(
        key="flux2-klein",
        pipeline_class="Flux2KleinPipeline",
        model_id="black-forest-labs/FLUX.2-klein-4B",
        torch_dtype="bfloat16",
        prompt="A cat holding a sign that says Hello World.",
        output_name="flux2-klein-4b",
        default_steps=4,
        default_height=1024,
        default_width=1024,
        guidance_scale=1.0,
    ),
    "z-image-turbo": DemoModelConfig(
        key="z-image-turbo",
        pipeline_class="ZImagePipeline",
        model_id="Tongyi-MAI/Z-Image-Turbo",
        torch_dtype="bfloat16",
        prompt="A cinematic portrait of a red fox in a snowy forest at sunrise.",
        output_name="z-image-turbo",
        default_steps=9,
        default_height=1024,
        default_width=1024,
        guidance_scale=0.0,
        extra_from_pretrained_kwargs={"low_cpu_mem_usage": False},
    ),
    "prx-pixel": DemoModelConfig(
        key="prx-pixel",
        pipeline_class="PRXPixelPipeline",
        model_id="Photoroom/prxpixel-t2i",
        torch_dtype="bfloat16",
        prompt="A front-facing portrait of a lion in the golden savanna at sunset.",
        output_name="prx-pixel",
        default_steps=28,
        default_height=1024,
        default_width=1024,
        guidance_scale=5.0,
        extra_call_kwargs={"use_resolution_binning": False},
        relations=("image->text", "image->image"),
    ),
    "sana": DemoModelConfig(
        key="sana",
        pipeline_class="SanaPipeline",
        model_id="Efficient-Large-Model/Sana_1600M_1024px_diffusers",
        torch_dtype="float16",
        prompt="a cyberpunk cat with a neon sign that says Sana",
        output_name="sana",
        default_steps=20,
        default_height=1024,
        default_width=1024,
        guidance_scale=5.0,
        extra_from_pretrained_kwargs={"variant": "fp16"},
        relations=("image->text", "image->image"),
    ),
    "cogvideox-2b": DemoModelConfig(
        key="cogvideox-2b",
        pipeline_class="CogVideoXPipeline",
        model_id="THUDM/CogVideoX-2b",
        torch_dtype="float16",
        prompt="A red fox runs through fresh snow while the camera follows smoothly.",
        output_name="cogvideox-2b",
        default_steps=50,
        default_height=480,
        default_width=720,
        default_num_frames=49,
        guidance_scale=6.0,
        relations=("video->text", "text->video", "video->video", "text->text"),
        modality="video",
        fps=8,
        default_large_relation_query_indices="center",
        default_max_visual_items=16,
    ),
    "wan2.2-t2v-a14b": DemoModelConfig(
        key="wan2.2-t2v-a14b",
        pipeline_class="WanPipeline",
        model_id="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        torch_dtype="bfloat16",
        prompt="A red fox runs through fresh snow while the camera follows smoothly.",
        output_name="wan2-2-t2v-a14b",
        default_steps=50,
        default_height=480,
        default_width=832,
        default_num_frames=81,
        guidance_scale=5.0,
        relations=("video->text", "video->video"),
        modality="video",
        fps=16,
        default_large_relation_query_indices="center",
        default_max_visual_items=16,
    ),
    "wan2.1-t2v-1.3b": DemoModelConfig(
        key="wan2.1-t2v-1.3b",
        pipeline_class="WanPipeline",
        model_id="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        torch_dtype="bfloat16",
        prompt="A red fox runs through fresh snow while the camera follows smoothly.",
        output_name="wan2-1-t2v-1-3b",
        default_steps=50,
        default_height=480,
        default_width=832,
        default_num_frames=81,
        guidance_scale=5.0,
        relations=("video->text", "video->video"),
        modality="video",
        fps=16,
        default_large_relation_query_indices="center",
        default_max_visual_items=16,
    ),
    "hunyuan-video-1.5": DemoModelConfig(
        key="hunyuan-video-1.5",
        pipeline_class="HunyuanVideo15Pipeline",
        model_id="hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v",
        torch_dtype="bfloat16",
        prompt="A red fox runs through fresh snow while the camera follows smoothly.",
        output_name="hunyuan-video-1-5",
        default_steps=50,
        default_height=480,
        default_width=832,
        default_num_frames=121,
        guidance_scale=None,
        relations=("video->text", "text->video", "video->video", "text->text"),
        modality="video",
        fps=15,
        default_large_relation_query_indices="center",
        default_max_visual_items=16,
    ),
}


def model_keys(selection: str) -> List[str]:
    if selection == "all":
        return list(MODEL_CONFIGS)
    keys = [item.strip() for item in selection.split(",") if item.strip()]
    unknown = [key for key in keys if key not in MODEL_CONFIGS]
    if unknown:
        raise ValueError(f"Unknown model key(s): {', '.join(unknown)}")
    return keys


def relation_list(config: DemoModelConfig, selection: str) -> List[str]:
    if selection == "all":
        return list(config.relations)
    selected = [item.strip() for item in selection.split(",") if item.strip()]
    return [relation for relation in selected if relation in config.relations]


def parse_indices(value: Optional[str]):
    if value is None or value == "all":
        return None
    value = value.strip()
    if value == "center":
        return value
    if value.startswith("sample:"):
        try:
            count = int(value.split(":", 1)[1])
        except ValueError as exc:
            raise ValueError("index samples must use 'sample:N' with a positive integer") from exc
        if count <= 0:
            raise ValueError("index samples must use 'sample:N' with a positive integer")
        return value
    indices = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not indices:
        raise ValueError("indices must be 'all', 'center', 'sample:N', or a comma-separated list")
    return indices


def parse_heads(value: str):
    """Parse the CLI head selector into the capture API's expected type."""
    value = value.strip().lower()
    if value in {"all", "mean"}:
        return value
    heads = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not heads or any(head < 0 for head in heads):
        raise ValueError("heads must be 'mean', 'all', or a comma-separated list of non-negative indices")
    return list(dict.fromkeys(heads))


def load_pipeline(config, device, *, cpu_offload=False):
    import diffusers
    import torch
    from packaging.version import Version

    dtype = getattr(torch, config.torch_dtype)
    cls = getattr(diffusers, config.pipeline_class)
    if config.pipeline_class == "ModularPipeline":
        manager = diffusers.ComponentsManager()
        pipe = cls.from_pretrained(config.model_id, components_manager=manager)
        pipe.load_components(dtype={"vae": torch.float32, "default": dtype}
                             if config.key == "flux3-klein" else dtype)
        if cpu_offload:
            manager.enable_auto_cpu_offload(device=device)
            return pipe
    else:
        dtype_arg = "dtype" if Version(diffusers.__version__) >= Version("0.43") else "torch_dtype"
        pipe = cls.from_pretrained(config.model_id, **{dtype_arg: dtype}, **config.extra_from_pretrained_kwargs)
        if cpu_offload:
            pipe.enable_model_cpu_offload(device=device)
            return pipe
    return pipe.to(device)


def generate(pipe, config, prompt, **kwargs):
    from types import SimpleNamespace

    if config.pipeline_class != "ModularPipeline":
        return pipe(prompt=[prompt], **kwargs), prompt
    output = "latents" if kwargs.pop("output_type", None) == "latent" else "images"
    if config.key == "minimax-h3-image":
        if kwargs.pop("num_inference_steps", 6) != 6:
            raise ValueError("MiniMax-H3-Image uses its fixed six-step schedule")
    state = pipe(prompt=prompt, output=[output, "prompt"], **kwargs)
    return SimpleNamespace(images=state[output]), state["prompt"]
