#!/usr/bin/env python
"""PixArt-alpha baseline vs radially-graded, time-gated replacement.

One click generates TWO images with exactly the same seed and the same
initial noise tensor:

    left  = original PixArt-alpha (native-gate-init checkpoint, semantic
            conditioning switched off -> the gate is an identity)
    right = the recipe of the 2026-09-27 draft "沿半径渐变与按时间门控的
            交叉注意力替换": the TP-SCDA token-pair branch (no-distill
            checkpoint) plus, inside the DiT cross-attention, a
            radially-graded content-target field (t_center=0.9,
            t_edge=0.1) applied only for denoising progress p in a chosen
            window of the four-point temporal sweep.

The intervention follows diffusion/model/nets/lcar.py (replace_graded) and
results/_work/gen_compbench.py (cross_attn_pair_replace_mode='reweight').
Style presets, samplers, negative prompts and the width/height sliders are
ported from app/app_512.py so the demo keeps its original controls.
"""
from __future__ import annotations

import os
import random
import sys
import time
from pathlib import Path

current_file_path = Path(__file__).resolve()
ROOT = current_file_path.parent.parent
sys.path.insert(0, str(ROOT))

import gradio as gr
import numpy as np
import spacy
import torch
from diffusers.models import AutoencoderKL
from PIL import Image
from transformers import AutoTokenizer

from diffusion import DPMS, SASolverSampler
from diffusion.data.datasets import ASPECT_RATIO_512_TEST
import diffusion.model.nets.lcar as lcar_module
from diffusion.model.nets import PixArt_XL_2
from diffusion.model.nets.lcar import LCARConfig, attach as attach_lcar
from diffusion.model.t5 import T5Embedder
from diffusion.model.utils import resize_and_crop_img
from tools.prepare_semantic_masks import build_semantic_edges, build_semantic_masks

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
BASE_IMAGE_SIZE = 512              # the checkpoint's training resolution
LATENT_SIZE = BASE_IMAGE_SIZE // 8
MODEL_MAX_LENGTH = 120
CFG_SCALE_DEFAULT = 4.0
STEPS_DEFAULT = 20
MAX_IMAGE_SIZE = 1024
PORT = int(os.getenv("DEMO_PORT", "15432"))

BASELINE_CKPT = Path(
    os.getenv(
        "PIXART_BASELINE_CKPT",
        str(ROOT / "output/pretrained_models/PixArt-XL-2-512x512-native-gate-init.pth"),
    )
)
IMPROVED_CKPT = Path(
    os.getenv(
        "PIXART_IMPROVED_CKPT",
        str(
            ROOT
            / "output/coco2017_token_pair_learnable_layers_nodistill/checkpoints/epoch_1_step_14786.pth"
        ),
    )
)
T5_CACHE = ROOT / "output/pretrained_models/t5_ckpts"
VAE_PATH = ROOT / "output/pretrained_models/sd-vae-ft-ema"

MAX_SEMANTIC_EDGES = 24
REPLACE_T_CENTER = 0.9
REPLACE_T_EDGE = 0.1
# The four windows of the temporal sweep (paper Table 2), plus "full".
TIME_WINDOW_CHOICES = [
    ("[0, 0.25] 最早期", (0.0, 0.25)),
    ("[0.25, 0.5] 中期偏前", (0.25, 0.5)),
    ("[0.5, 0.75] 中期偏后", (0.5, 0.75)),
    ("[0.75, 1] 最末期", (0.75, 1.0)),
    ("全程（关闭时间门控）", None),
]
TIME_WINDOW_MAP = dict(TIME_WINDOW_CHOICES)
TIME_WINDOW_LABELS = [label for label, _ in TIME_WINDOW_CHOICES]

# Style presets copied from app/app_512.py so the demo keeps the same look.
STYLE_LIST = [
    {"name": "(No style)", "prompt": "{prompt}", "negative_prompt": ""},
    {"name": "Cinematic", "prompt": "cinematic still {prompt} . emotional, harmonious, vignette, highly detailed, high budget, bokeh, cinemascope, moody, epic, gorgeous, film grain, grainy", "negative_prompt": "anime, cartoon, graphic, text, painting, crayon, graphite, abstract, glitch, deformed, mutated, ugly, disfigured"},
    {"name": "Photographic", "prompt": "cinematic photo {prompt} . 35mm photograph, film, bokeh, professional, 4k, highly detailed", "negative_prompt": "drawing, painting, crayon, sketch, graphite, impressionist, noisy, blurry, soft, deformed, ugly"},
    {"name": "Anime", "prompt": "anime artwork {prompt} . anime style, key visual, vibrant, studio anime,  highly detailed", "negative_prompt": "photo, deformed, black and white, realism, disfigured, low contrast"},
    {"name": "Manga", "prompt": "manga style {prompt} . vibrant, high-energy, detailed, iconic, Japanese comic style", "negative_prompt": "ugly, deformed, noisy, blurry, low contrast, realism, photorealistic, Western comic style"},
    {"name": "Digital Art", "prompt": "concept art {prompt} . digital artwork, illustrative, painterly, matte painting, highly detailed", "negative_prompt": "photo, photorealistic, realism, ugly"},
    {"name": "Pixel art", "prompt": "pixel-art {prompt} . low-res, blocky, pixel art style, 8-bit graphics", "negative_prompt": "sloppy, messy, blurry, noisy, highly detailed, ultra textured, photo, realistic"},
    {"name": "Fantasy art", "prompt": "ethereal fantasy concept art of  {prompt} . magnificent, celestial, ethereal, painterly, epic, majestic, magical, fantasy art, cover art, dreamy", "negative_prompt": "photographic, realistic, realism, 35mm film, dslr, cropped, frame, text, deformed, glitch, noise, noisy, off-center, deformed, cross-eyed, closed eyes, bad anatomy, ugly, disfigured, sloppy, duplicate, mutated, black and white"},
    {"name": "Neonpunk", "prompt": "neonpunk style {prompt} . cyberpunk, vaporwave, neon, vibes, vibrant, stunningly beautiful, crisp, detailed, sleek, ultramodern, magenta highlights, dark purple shadows, high contrast, cinematic, ultra detailed, intricate, professional", "negative_prompt": "painting, drawing, illustration, glitch, deformed, mutated, cross-eyed, ugly, disfigured"},
    {"name": "3D Model", "prompt": "professional 3d model {prompt} . octane render, highly detailed, volumetric, dramatic lighting", "negative_prompt": "ugly, deformed, noisy, low poly, blurry, painting"},
]
STYLES = {item["name"]: (item["prompt"], item["negative_prompt"]) for item in STYLE_LIST}
STYLE_NAMES = list(STYLES.keys())
DEFAULT_STYLE_NAME = "(No style)"
SAMPLER_NAMES = ["DPM-Solver", "SA-Solver"]
DEFAULT_SAMPLER = "DPM-Solver"

DESCRIPTION = """# PixArt-α vs 半径渐变 + 时间门控替换 · 同噪声对比
一次生成两张图：**同一个 seed、同一份初始噪声**，两个模型各自走完整的采样链。
左侧为原始 PixArt-α；右侧为 2026-09-27 稿的方法：TP-SCDA token-pair 支路 +
半径渐变交叉注意力替换（t_center=0.9, t_edge=0.1），时间门控可选论文表 2 的四个阶段。
风格、采样器、分辨率、负向提示词与原 demo 保持一致。提示词请使用英文。

> ⚠️ **声明（重要）**：本页仅用于机制可视化与调试。生成效果**高度依赖底座模型自身的生成质量与注意力质量**。
> 实测中，注意力探针与 YOLO 框锚点等锚点方案**效果均不理想**：锚点可能漂移、半径可能过大或过小，
> 不同 seed/提示词差异明显。请勿将本页结果当作论文或方法的最终结论；正式结论以项目文档与离线评测为准。
>
> 🔭 **后续方向**：需要进一步使用**带标注（对象框 / 属性 / 关系）的文生图数据集**训练模型，
> 让模型自身学到对象—属性绑定与空间定位，再看能否改善当前锚点漂移、属性错配的问题。
"""


def randomize_seed_fn(seed: int, randomize_seed: bool) -> int:
    if randomize_seed:
        seed = random.randint(0, 2147483647)
    return int(seed)


def apply_style(style_name, positive, negative=""):
    prompt_tpl, neg_tpl = STYLES.get(style_name, STYLES[DEFAULT_STYLE_NAME])
    return prompt_tpl.replace("{prompt}", positive), neg_tpl + (negative or "")


def classify_height_width_bin(height: int, width: int, ratios: dict):
    ar = float(height / width)
    closest_ratio = min(ratios.keys(), key=lambda ratio: abs(float(ratio) - ar))
    default_hw = ratios[closest_ratio]
    return int(default_hw[0]), int(default_hw[1])


def build_model(checkpoint: Path, semantic: bool, pair_replace: bool = False) -> PixArt_XL_2:
    model_kwargs = {}
    if pair_replace:
        model_kwargs.update(
            cross_attn_pair_replace=True,
            cross_attn_pair_replace_mode="reweight",
        )
    model = PixArt_XL_2(
        input_size=LATENT_SIZE,
        lewei_scale=1.0,
        semantic_conditioning=semantic,
        semantic_adapter_dim=64,
        semantic_dropout=0,
        semantic_residual_scale=0.0 if semantic else 1.0,
        semantic_token_attention=semantic,
        semantic_token_gate_max=0.08 if semantic else 1.0,
        **model_kwargs,
    ).to(DEVICE, dtype=DTYPE).eval()
    state = torch.load(str(checkpoint), map_location="cpu")
    state = state.get("state_dict", state)
    state.pop("pos_embed", None)
    missing, unexpected = model.load_state_dict(state, strict=False)
    # timm's PatchEmbed asserts a fixed input size; the demo interpolates the
    # positional table instead, so drop the fixed-size check.
    if getattr(model.x_embedder, "img_size", None) is not None:
        model.x_embedder.img_size = None
    print(
        f"[load] {checkpoint.name} semantic={semantic} pair_replace={pair_replace} "
        f"missing={len(missing)} unexpected={len(unexpected)}",
        flush=True,
    )
    del state
    return model


print("Loading VAE ...", flush=True)
vae = AutoencoderKL.from_pretrained(str(VAE_PATH)).to(DEVICE, dtype=DTYPE).eval()

print("Loading T5-XXL ...", flush=True)
t5 = T5Embedder(
    device=DEVICE,
    local_cache=True,
    cache_dir=str(T5_CACHE),
    torch_dtype=torch.float,
    model_max_length=MODEL_MAX_LENGTH,
)
tokenizer = AutoTokenizer.from_pretrained(
    str(T5_CACHE / "t5-v1_1-xxl"), use_fast=True, local_files_only=True
)
nlp = spacy.load("en_core_web_sm")

print("Loading baseline PixArt-alpha ...", flush=True)
baseline_model = build_model(BASELINE_CKPT, semantic=False)

print("Loading TP-SCDA branch + radial/time-gated replacement ...", flush=True)
improved_model = build_model(IMPROVED_CKPT, semantic=True, pair_replace=True)
# Scalar fallback used when the radius gate is switched off (paper's rw80).
improved_model.cross_attn_pair_replace_content_target = 0.8

LCAR_CFG = LCARConfig(
    enable=False,               # graded replacement only; no LCAR suppression delta
    rho=1.0,                    # radius multiplier, as in the 09-27 draft
    replace_graded=True,
    replace_t_center=REPLACE_T_CENTER,
    replace_t_edge=REPLACE_T_EDGE,
    replace_window=(0.25, 0.5),
    # The target field is computed once per sampling chain, so it must be
    # built even when the very first (p < 0.25) steps are outside the window.
    calc_ratio=1.0,
    replace_additive=False,
)
lcar_modules, lcar_state = attach_lcar(improved_model, LCAR_CFG)
print(
    f"[lcar] attached to {lcar_modules} branch modules; "
    f"t_center={REPLACE_T_CENTER} t_edge={REPLACE_T_EDGE} rho={LCAR_CFG.rho}",
    flush=True,
)
print("All models loaded.", flush=True)


def to_pil(image: torch.Tensor) -> Image.Image:
    """Match torchvision save_image(normalize=True, value_range=(-1, 1))."""
    array = (
        image.float()
        .add(1.0)
        .div(2.0)
        .clamp(0.0, 1.0)
        .mul(255.0)
        .add_(0.5)
        .clamp_(0, 255)
        .to(torch.uint8)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    return Image.fromarray(array)


# ---------------------------------------------------------------------------
# Per-word attention heatmaps
# ---------------------------------------------------------------------------
def capture_attention_maps(model, emb, text_mask, data_info, t_value, use_pair_box):
    """One forward, returning the cross-attention maps of every block.

    Mirrors tpscda_export_20260922/03_脚本/测量/capture_mech.py: the model's own
    computation is untouched and the weights are recorded separately.
    """
    import diffusion.model.nets.PixArt_blocks as PB

    box = {"on": False, "maps": []}
    orig_sdpa = torch.nn.functional.scaled_dot_product_attention

    def sdpa(q, k, v, dropout_p=0.0, attn_mask=None, *args, **kwargs):
        if box["on"] and attn_mask is not None and q.shape[-2] != k.shape[-2]:
            scale = q.shape[-1] ** -0.5
            logits = (q.float() @ k.float().transpose(-2, -1)) * scale
            logits = logits.masked_fill(~attn_mask.bool(), float("-inf"))
            box["maps"].append(torch.softmax(logits, dim=-1).detach().cpu())
        return orig_sdpa(q, k, v, dropout_p=dropout_p, attn_mask=attn_mask,
                         *args, **kwargs)

    prev_pair = PB._PAIR_BOX.get("on", False)
    torch.nn.functional.scaled_dot_product_attention = sdpa
    try:
        if use_pair_box:
            PB._PAIR_BOX["on"] = True
            PB._PAIR_BOX["maps"] = []
        box["on"] = True
        generator = torch.Generator(device=DEVICE).manual_seed(43)
        hw = data_info["img_hw"][0].tolist()
        latent_h, latent_w = int(hw[0]) // 8, int(hw[1]) // 8
        x = torch.randn(1, 4, latent_h, latent_w, generator=generator,
                        device=DEVICE, dtype=DTYPE)
        timestep = torch.full((1,), float(t_value), device=DEVICE, dtype=DTYPE)
        with torch.inference_mode():
            model(x, timestep, emb, mask=text_mask, data_info=data_info)
        return PB._PAIR_BOX["maps"] if use_pair_box else box["maps"]
    finally:
        box["on"] = False
        torch.nn.functional.scaled_dot_product_attention = orig_sdpa
        if use_pair_box:
            PB._PAIR_BOX["on"] = prev_pair


def word_groups(prompt, mask_row):
    """Group T5 sub-tokens into display words, preserving order."""
    ids = tokenizer(prompt, max_length=MODEL_MAX_LENGTH, padding="max_length",
                    truncation=True)["input_ids"]
    tokens = tokenizer.convert_ids_to_tokens(ids)
    groups = []
    for i, tok in enumerate(tokens):
        if i >= len(mask_row) or not mask_row[i]:
            continue
        if tok in tokenizer.all_special_tokens:
            continue
        display = tok.replace("▁", "").strip()
        if not display:
            continue
        if tok.startswith("▁") or not groups:
            groups.append((display, [i]))
        else:
            word, idxs = groups[-1]
            groups[-1] = (word + display, idxs + [i])
    return groups


def _word_maps(maps, groups, patches_h, patches_w):
    """Average heads and sub-token columns -> one (patches_h, patches_w) map."""
    if not maps:
        return []
    middle = maps[len(maps) // 2].float()
    if middle.dim() == 4:
        middle = middle[0]
    if middle.dim() == 3:
        middle = middle.mean(0)          # [patches, tokens]
    out = []
    for word, idxs in groups:
        valid = [i for i in idxs if 0 <= i < middle.shape[1]]
        if not valid:
            continue
        value = middle[:, valid].mean(dim=1)
        if value.numel() != patches_h * patches_w:
            continue
        out.append((word, value.reshape(patches_h, patches_w).numpy()))
    return out


def _collect_anchor_circles(state, patches_h, patches_w):
    """Median LCAR anchor + support radius per token index, across blocks."""
    from diffusion.model.nets.lcar import _grid_coords, support_radius

    coords = _grid_coords(patches_h * patches_w, grid=(patches_h, patches_w),
                          device="cpu", dtype=torch.float32)
    per_pair = {}
    for wrapped in state.anchors.values():
        alist = wrapped[0] if wrapped and isinstance(wrapped[0], list) else wrapped
        for entry in alist:
            key = (int(entry["o"]), int(entry["a"]))
            anchor = int(entry["anchor"])
            radius = float(support_radius(coords, entry["omega"].cpu(), anchor, 1.0))
            per_pair.setdefault(key, []).append((anchor, radius))

    circles = {}
    for (obj, attr), values in per_pair.items():
        anchors = [a for a, _ in values]
        mode = max(set(anchors), key=anchors.count)
        radius = float(np.median([r for _, r in values]))
        row, col = mode // patches_w, mode % patches_w
        for token in {obj, attr}:
            circles.setdefault(token, set()).add((row, col, round(radius, 2)))
    return circles


def _render_overlay(image, attention, circles=None, alpha=0.45, dim_outside=False):
    from matplotlib import cm

    values = attention.astype(np.float32)
    values = (values - values.min()) / max(float(values.max() - values.min()), 1e-9)
    upscaled = np.asarray(
        Image.fromarray((values * 255).astype(np.uint8)).resize(image.size, Image.BICUBIC)
    ).astype(np.float32) / 255.0
    heat = cm.jet(upscaled)[..., :3] * 255.0
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    blended = np.clip(base * (1.0 - alpha) + heat * alpha, 0, 255)
    out = Image.fromarray(blended.astype(np.uint8))
    if circles:
        from PIL import ImageDraw

        patches_h, patches_w = attention.shape
        if dim_outside:
            rows = np.arange(patches_h)[:, None]
            cols = np.arange(patches_w)[None, :]
            inside = np.zeros((patches_h, patches_w), dtype=bool)
            for row, col, radius in circles:
                inside |= ((rows - row) ** 2 + (cols - col) ** 2) <= radius ** 2
            mask = np.asarray(Image.fromarray((inside * 255).astype(np.uint8))
                              .resize(image.size, Image.BICUBIC)) > 0
            arr = np.asarray(out, dtype=np.float32)
            arr[~mask] *= 0.35
            out = Image.fromarray(arr.astype(np.uint8))
        scale_x = image.width / patches_w
        scale_y = image.height / patches_h
        draw = ImageDraw.Draw(out)
        for row, col, radius in circles:
            cx = (col + 0.5) * scale_x
            cy = (row + 0.5) * scale_y
            rx = radius * scale_x
            ry = radius * scale_y
            box = [cx - rx, cy - ry, cx + rx, cy + ry]
            draw.ellipse(box, outline=(0, 0, 0), width=5)
            draw.ellipse(box, outline=(255, 255, 0), width=2)
            draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3],
                         fill=(255, 255, 0), outline=(0, 0, 0))
    return out


DETERMINERS = {"a", "an", "the", ""}


def _token_strings(prompt):
    ids = tokenizer(prompt, max_length=MODEL_MAX_LENGTH, padding="max_length",
                    truncation=True)["input_ids"]
    return tokenizer.convert_ids_to_tokens(ids)


def _capture_attention_records(model, emb, text_mask, cond_mask, data_info,
                               noise, steps, cfg_scale, unconditional):
    """Probe pass: sample with the replacement window disabled, recording the
    branch's per-step object attention (H) and logits (S) for every block."""
    records = []
    original_build = lcar_module._build_anchors

    def wrapped(b, S_pre, object_attention, pair, object_mask, attribute_mask,
                coords, cfg, edge_pairs, edge_count):
        anchors = original_build(b, S_pre, object_attention, pair, object_mask,
                                 attribute_mask, coords, cfg, edge_pairs, edge_count)
        records.append({
            "t": current["t"],
            "b": b,
            "H": object_attention[b].detach().float().cpu(),
            "S": S_pre[b].detach().float().cpu(),
        })
        return anchors

    current = {"t": None}
    lcar_module._build_anchors = wrapped

    def model_fn(x, t, y, mask=None, **kwargs):
        lcar_state.target_field.clear()
        current["t"] = float(t.flatten()[0])
        return model.forward_with_dpmsolver(x, t, y, mask=mask, **kwargs)

    try:
        solver = DPMS(model_fn, condition=emb, uncondition=unconditional,
                      cfg_scale=float(cfg_scale),
                      model_kwargs={"data_info": data_info, "mask": cond_mask})
        solver.sample(noise.clone(), steps=steps, order=2,
                      skip_type="time_uniform", method="multistep")
    finally:
        lcar_module._build_anchors = original_build
    return records


def _build_control_field(records, prompt, pair_list, patches_h, patches_w,
                         probe_t, radius_cap):
    """One anchor + radius per (object, attribute) pair from the probe step,
    turned into a fixed [P] radial control field."""
    if not records:
        return None, [], None
    ts = sorted({r["t"] for r in records})
    t_sel = min(ts, key=lambda t: abs(t - probe_t))
    selected = [r for r in records if r["t"] == t_sel and r["b"] == 1]
    if not selected:
        return None, [], t_sel
    H = torch.stack([r["H"] for r in selected]).mean(0)
    S = torch.stack([r["S"] for r in selected]).mean(0)
    tokens = _token_strings(prompt)
    coords = lcar_module._grid_coords(patches_h * patches_w,
                                      grid=(patches_h, patches_w),
                                      device="cpu", dtype=torch.float32)
    field = torch.zeros(patches_h * patches_w)
    anchors = []
    # Object tokens that survive the determiner filter; used to build the
    # object-vs-others contrast (the per-object attention alone is identical
    # for both objects at every timestep).
    valid_objects = []
    for o, _ in pair_list:
        wo = tokens[o].replace("▁", "").strip()
        if wo.lower() not in DETERMINERS and o not in valid_objects:
            valid_objects.append(o)
    for o, a in pair_list:
        wo = tokens[o].replace("▁", "").strip()
        wa = tokens[a].replace("▁", "").strip()
        if wo.lower() in DETERMINERS or wa.lower() in DETERMINERS:
            continue
        others = [x for x in valid_objects if x != o]
        if others:
            contrast = H[:, o] - torch.stack([H[:, x] for x in others]).mean(0)
        else:
            contrast = H[:, o]
        k = min(20, contrast.numel())
        top = torch.topk(contrast, k).indices
        rows = (top // patches_w).float().mean()
        cols = (top % patches_w).float().mean()
        centre = int(rows.round()) * patches_w + int(cols.round())
        omega = torch.zeros_like(contrast, dtype=torch.bool)
        omega[top] = True
        radius = min(float(lcar_module.support_radius(coords, omega, centre, 1.0)),
                     float(radius_cap))
        distance = torch.linalg.norm(coords - coords[centre], dim=-1)
        profile = REPLACE_T_CENTER - (REPLACE_T_CENTER - REPLACE_T_EDGE) * (
            distance / max(radius, 1e-6)).clamp(0, 1)
        profile = torch.where(distance <= radius, profile, torch.zeros_like(profile))
        field = torch.maximum(field, profile)
        anchors.append({
            "o": int(o), "a": int(a), "word_o": wo, "word_a": wa,
            "row": centre // patches_w, "col": centre % patches_w,
            "radius": radius,
        })
    return field, anchors, t_sel


def _field_to_image(field, patches_h, patches_w, size=512, boxes=None, gen_size=None):
    from matplotlib import cm

    grid = field.reshape(patches_h, patches_w).numpy()
    grid = (grid - grid.min()) / max(float(grid.max() - grid.min()), 1e-9)
    rgb = (cm.jet(grid)[..., :3] * 255).astype(np.uint8)
    image = Image.fromarray(rgb).resize((size, size), Image.BICUBIC)
    if boxes and gen_size:
        from PIL import ImageDraw

        draw = ImageDraw.Draw(image)
        gw, gh = gen_size
        for box in boxes:
            x0, y0, x1, y1 = box
            draw.rectangle(
                [x0 / gw * size, y0 / gh * size, x1 / gw * size, y1 / gh * size],
                outline=(255, 255, 255), width=4,
            )
    return image


_DETECTOR = None


def _get_detector():
    global _DETECTOR
    if _DETECTOR is None:
        from torchvision.models.detection import (
            fasterrcnn_mobilenet_v3_large_320_fpn,
            FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
        )
        weights = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
        _DETECTOR = (
            fasterrcnn_mobilenet_v3_large_320_fpn(weights=weights).eval(),
            list(weights.meta["categories"]),
        )
    return _DETECTOR


def _detect_objects(image, threshold=0.4):
    model, categories = _get_detector()
    import torchvision.transforms.functional as TF

    tensor = TF.pil_to_tensor(image).float() / 255.0
    with torch.inference_mode():
        output = model([tensor])[0]
    detections = []
    for box, label, score in zip(output["boxes"], output["labels"], output["scores"]):
        if float(score) < threshold:
            break
        detections.append({
            "label": categories[int(label)],
            "score": float(score),
            "box": [float(v) for v in box],
        })
    return detections


def _normalise_word(word):
    w = word.lower().strip()
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    return w


def _match_category(word, categories):
    target = _normalise_word(word)
    for category in categories:
        name = category.lower()
        tokens = name.split()
        if target == name or target in tokens or _normalise_word(tokens[-1]) == target:
            return category
    return None


def _field_from_boxes(detections, pair_list, tokens, gen_w, gen_h,
                      patches_w, patches_h, radius_cap):
    categories = sorted({d["label"] for d in detections})
    by_category = {}
    for detection in sorted(detections, key=lambda d: -d["score"]):
        by_category.setdefault(detection["label"], []).append(detection)
    used = {}
    field = torch.zeros(patches_h * patches_w)
    anchors = []
    matched_boxes = []
    for o, a in pair_list:
        wo = tokens[o].replace("▁", "").strip()
        wa = tokens[a].replace("▁", "").strip()
        if wo.lower() in DETERMINERS or wa.lower() in DETERMINERS:
            continue
        category = _match_category(wo, categories)
        if category is None:
            continue
        index = used.get(category, 0)
        candidates = by_category.get(category, [])
        if index >= len(candidates):
            continue
        detection = candidates[index]
        used[category] = index + 1
        x0, y0, x1, y1 = detection["box"]
        col = min(patches_w - 0.5, max(0.5, (x0 + x1) / 2 / gen_w * patches_w))
        row = min(patches_h - 0.5, max(0.5, (y0 + y1) / 2 / gen_h * patches_h))
        centre = int(round(row)) * patches_w + int(round(col))
        box_w = (x1 - x0) / gen_w * patches_w
        box_h = (y1 - y0) / gen_h * patches_h
        radius = min(0.5 * min(box_w, box_h), float(radius_cap))
        coords = lcar_module._grid_coords(patches_w * patches_h,
                                          grid=(patches_h, patches_w),
                                          device="cpu", dtype=torch.float32)
        distance = torch.linalg.norm(coords - coords[centre], dim=-1)
        profile = REPLACE_T_CENTER - (REPLACE_T_CENTER - REPLACE_T_EDGE) * (
            distance / max(radius, 1e-6)).clamp(0, 1)
        profile = torch.where(distance <= radius, profile, torch.zeros_like(profile))
        field = torch.maximum(field, profile)
        matched_boxes.append(detection["box"])
        anchors.append({
            "o": int(o), "a": int(a), "word_o": wo, "word_a": wa,
            "row": centre // patches_w, "col": centre % patches_w,
            "radius": radius, "label": detection["label"],
            "score": detection["score"],
        })
    return field, anchors, matched_boxes


@torch.inference_mode()
def generate(prompt: str, negative_prompt: str, style: str, use_negative_prompt: bool,
             sampler: str, width: int, height: int, use_resolution_binning: bool,
             seed: int, steps: int, cfg_scale: float, randomize_seed: bool,
             use_radius: bool, time_window: str, make_heatmaps: bool,
             control_mode: str = "链内锚点（现状）", probe_t: float = 550.0,
             radius_cap: float = 8.0, dim_outside: bool = True):
    prompt = (prompt or "").strip()
    if not prompt:
        raise gr.Error("请先填写英文提示词。")
    seed = randomize_seed_fn(seed, randomize_seed)
    steps = int(steps)
    width = max(256, (int(width) // 32) * 32)
    height = max(256, (int(height) // 32) * 32)

    negative = (negative_prompt or "").strip() if use_negative_prompt else ""
    styled_prompt, styled_negative = apply_style(style, prompt, negative)
    if not use_negative_prompt:
        styled_negative = ""

    window = TIME_WINDOW_MAP.get(time_window)
    LCAR_CFG.replace_graded = bool(use_radius)
    LCAR_CFG.replace_window = window

    if use_resolution_binning:
        out_w, out_h = width, height
        gen_h, gen_w = classify_height_width_bin(height, width, ASPECT_RATIO_512_TEST)
    else:
        out_w, out_h = width, height
        gen_w, gen_h = width, height
    latent_h, latent_w = gen_h // 8, gen_w // 8
    # Patch grid for LCAR's anchor coordinates (supports non-square outputs).
    LCAR_CFG.grid = (gen_h // 16, gen_w // 16)

    start = time.perf_counter()

    emb, text_mask = t5.get_text_embeddings([styled_prompt])
    emb = emb[:, None].to(device=DEVICE, dtype=DTYPE)
    text_mask = text_mask.to(DEVICE)
    if styled_negative:
        neg_emb, neg_mask = t5.get_text_embeddings([styled_negative])
        neg_emb = neg_emb[:, None].to(device=DEVICE, dtype=DTYPE)
        cond_mask = torch.cat([neg_mask.to(DEVICE), text_mask], dim=0)
    else:
        neg_emb = None
        cond_mask = text_mask

    hw = torch.tensor([[gen_h, gen_w]], device=DEVICE, dtype=DTYPE)
    ar = torch.tensor([[gen_h / gen_w]], device=DEVICE, dtype=DTYPE)
    base_info = {"img_hw": hw, "aspect_ratio": ar}
    masks = torch.stack(
        [torch.from_numpy(build_semantic_masks(styled_prompt, nlp, tokenizer, emb.shape[2]))]
    ).to(device=DEVICE, dtype=DTYPE)
    edges, n_edges = build_semantic_edges(
        styled_prompt, nlp, tokenizer, emb.shape[2], MAX_SEMANTIC_EDGES
    )
    improved_info = dict(
        base_info,
        semantic_token_masks=masks,
        semantic_edges=torch.from_numpy(np.stack([edges])).to(device=DEVICE),
        semantic_edge_count=torch.from_numpy(np.asarray([n_edges])).to(device=DEVICE),
    )

    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    noise = torch.randn(1, 4, latent_h, latent_w, generator=generator,
                        device=DEVICE, dtype=DTYPE)

    pair_list = []
    seen_pairs = set()
    for k in range(int(n_edges)):
        o, a = int(edges[k, 0]), int(edges[k, 1])
        if o >= 0 and a >= 0 and (o, a) not in seen_pairs:
            seen_pairs.add((o, a))
            pair_list.append((o, a))

    probe_mode = control_mode.startswith("预计算") and use_radius
    yolo_mode = control_mode.startswith("YOLO") and use_radius
    control_field = None
    control_anchors = []
    probe_used_t = None
    if probe_mode:
        if styled_negative:
            probe_uncond = neg_emb
        else:
            probe_uncond = improved_model.y_embedder.y_embedding[None].repeat(
                1, 1, 1)[:, None].to(DTYPE)
        saved_window = LCAR_CFG.replace_window
        # An impossible window zeroes the field in PixArt.forward, so the probe
        # does not alter the sampling trajectory; the branch still computes the
        # per-step attention that we record.
        LCAR_CFG.replace_window = (2.0, 2.0)
        lcar_state.reset()
        try:
            records = _capture_attention_records(
                improved_model, emb, text_mask, cond_mask, improved_info,
                noise, steps, cfg_scale, probe_uncond,
            )
        finally:
            LCAR_CFG.replace_window = saved_window
        lcar_state.reset()
        control_field, control_anchors, probe_used_t = _build_control_field(
            records, styled_prompt, pair_list, gen_h // 16, gen_w // 16,
            float(probe_t), float(radius_cap),
        )

    def run_model(model, data_info, run_steps=None):
        run_steps = int(run_steps or steps)
        if neg_emb is not None:
            uncondition = neg_emb
        else:
            uncondition = model.y_embedder.y_embedding[None].repeat(1, 1, 1)[:, None].to(DTYPE)
        model_kwargs = {"data_info": data_info, "mask": cond_mask}
        if sampler == "SA-Solver":
            solver = SASolverSampler(model.forward_with_dpmsolver, device=DEVICE)
            latents = solver.sample(
                S=run_steps, batch_size=1, shape=(4, latent_h, latent_w), eta=1,
                conditioning=emb, unconditional_conditioning=uncondition,
                unconditional_guidance_scale=float(cfg_scale),
                model_kwargs=model_kwargs, x_T=noise.clone(),
            )[0]
        else:
            solver = DPMS(
                model.forward_with_dpmsolver,
                condition=emb,
                uncondition=uncondition,
                cfg_scale=float(cfg_scale),
                model_kwargs=model_kwargs,
            )
            latents = solver.sample(
                noise.clone(), steps=run_steps, order=2, skip_type="time_uniform",
                method="multistep",
            )
        image = vae.decode((latents / 0.18215).to(DTYPE)).sample
        return to_pil(image[0])

    yolo_boxes = []
    if yolo_mode:
        # A cheap draft from the frozen baseline gives the detector something to
        # localise; the control field is then frozen for the real generation.
        lcar_state.reset()
        draft_steps = max(4, min(8, steps))
        draft_image = run_model(baseline_model, base_info, run_steps=draft_steps)
        detections = _detect_objects(draft_image)
        control_field, yolo_anchors, yolo_boxes = _field_from_boxes(
            detections, pair_list, _token_strings(styled_prompt),
            gen_w, gen_h, gen_w // 16, gen_h // 16, float(radius_cap),
        )
        control_anchors = yolo_anchors
        lcar_state.reset()

    lcar_state.reset()
    base_result = run_model(baseline_model, base_info)
    if (probe_mode or yolo_mode) and control_field is not None:
        original_sct = lcar_module.spatial_content_target
        fixed_field = control_field

        def _fixed_field(*args, **kwargs):
            reference = args[0]
            batch = reference.shape[0]
            return fixed_field.to(device=reference.device, dtype=reference.dtype
                                  ).expand(batch, -1).clone()

        lcar_module.spatial_content_target = _fixed_field
        try:
            improved_result = run_model(improved_model, improved_info)
        finally:
            lcar_module.spatial_content_target = original_sct
    else:
        lcar_state.reset()
        improved_result = run_model(improved_model, improved_info)
    results = [base_result, improved_result]
    if use_resolution_binning and (out_w != gen_w or out_h != gen_h):
        results = [resize_and_crop_img(img, out_w, out_h) for img in results]

    # Per-word attention heatmaps: one forward per model at the centre of the
    # active window (p=0.5 for the full trajectory), same noise for both.
    heat_items = []
    t_cap = None
    if make_heatmaps:
        lo, hi = window if window is not None else (0.0, 1.0)
        centre_p = 0.5 * (lo + hi)
        t_cap = max(1.0, min(999.0, (1.0 - centre_p) * 1000.0))
        base_maps = capture_attention_maps(
            baseline_model, emb, text_mask, base_info, t_cap, use_pair_box=False
        )
        lcar_state.reset()
        if (probe_mode or yolo_mode) and control_field is not None:
            # Capture the improved maps under the SAME frozen control field used
            # for generation, otherwise the displayed attention comes from the
            # inline anchor path and looks like it spills outside the circles.
            original_sct_cap = lcar_module.spatial_content_target
            fixed_field_cap = control_field

            def _fixed_field_cap(*args, **kwargs):
                reference = args[0]
                return fixed_field_cap.to(device=reference.device,
                                          dtype=reference.dtype
                                          ).expand(reference.shape[0], -1).clone()

            lcar_module.spatial_content_target = _fixed_field_cap
            try:
                imp_maps = capture_attention_maps(
                    improved_model, emb, text_mask, improved_info, t_cap,
                    use_pair_box=True,
                )
            finally:
                lcar_module.spatial_content_target = original_sct_cap
        else:
            imp_maps = capture_attention_maps(
                improved_model, emb, text_mask, improved_info, t_cap,
                use_pair_box=True,
            )
        patches_h, patches_w = gen_h // 16, gen_w // 16
        mask_row = text_mask[0].bool().cpu().tolist()
        groups = word_groups(styled_prompt, mask_row)
        base_words = _word_maps(base_maps, groups, patches_h, patches_w)
        imp_words = _word_maps(imp_maps, groups, patches_h, patches_w)
        # Radius-gating anchors: in probe mode use the frozen precomputed
        # anchors, otherwise the per-block median of the inline anchors.
        if (probe_mode or yolo_mode) and control_anchors:
            anchor_circles = {}
            for info in control_anchors:
                for token in {info["o"], info["a"]}:
                    anchor_circles.setdefault(token, set()).add(
                        (info["row"], info["col"], round(info["radius"], 2))
                    )
        else:
            anchor_circles = (
                _collect_anchor_circles(lcar_state, patches_h, patches_w)
                if use_radius else {}
            )
        group_circles = []
        for _, idxs in groups:
            hit = set()
            for i in idxs:
                hit |= anchor_circles.get(i, set())
            group_circles.append(sorted(hit))
        for idx, ((word, base_map), (_, imp_map)) in enumerate(zip(base_words, imp_words)):
            circles = group_circles[idx] if idx < len(group_circles) else []
            heat_items.append(
                (_render_overlay(results[0], base_map, circles), f"{word} · 原图")
            )
            heat_items.append(
                (_render_overlay(results[1], imp_map, circles,
                                 dim_outside=bool(dim_outside and circles)),
                 f"{word} · 改进")
            )

    elapsed = time.perf_counter() - start
    gate_desc = (
        ("半径渐变" if use_radius else "标量替换")
        + " · "
        + (f"时间窗 {time_window}" if window is not None else "全程施加")
    )
    neg_desc = "负向提示词" if styled_negative else "无负向"
    heat_desc = f" · 热力图 t={int(t_cap)}" if t_cap else ""
    if yolo_mode:
        labels = sorted({a["label"] for a in control_anchors})
        mode_desc = "YOLO 框锚点" + (f"({', '.join(labels)})" if labels else "(无匹配对象)")
    elif probe_mode:
        mode_desc = "预计算控制图"
        if probe_used_t is not None:
            mode_desc += f"(探针 t={int(probe_used_t)}, r≤{radius_cap:.0f})"
    else:
        mode_desc = "链内锚点"
    status = (
        f"seed `{seed}` · {sampler} · {steps} 步 · cfg `{cfg_scale}` · "
        f"{gen_w}×{gen_h}→{out_w}×{out_h} · {style} · {neg_desc} · "
        f"{mode_desc} · {gate_desc}{heat_desc} · 耗时 `{elapsed:.1f}s` · 两模型共用同一初始噪声"
    )
    control_image = None
    if (probe_mode or yolo_mode) and control_field is not None:
        control_image = _field_to_image(
            control_field, gen_h // 16, gen_w // 16, size=max(out_w, out_h),
            boxes=yolo_boxes if yolo_mode else None,
            gen_size=(gen_w, gen_h) if yolo_mode else None,
        )
    return results[0], results[1], seed, status, heat_items, control_image


EXAMPLES = [
    "a brown dog and a white cat",
    "a white dog and a brown cat",
    "a blue cup and a brown elephant",
    "a brown cup and a blue elephant",
    "a red chair and a blue dining table",
    "a green apple and a red bowl",
    "a yellow vase and a blue book",
    "a black cat and a white dog on a sofa",
    "a red car and a blue bicycle",
    "a brown horse and a white sheep",
    "a pink backpack and a black handbag",
    "A small cactus with a happy face in the Sahara desert.",
    "a red cube on top of a blue sphere, studio product photo",
    "a photo of a brown dog and a white cat on a wooden floor",
]

# ---------------------------------------------------------------------------
# Historical results browser: <run_root>/<method>/seed_XX/group_YY/*.png
# ---------------------------------------------------------------------------
HISTORY_ROOTS = [
    ROOT / "output/multiseed_eval_fixed",
    ROOT / "output/coco2017_eval",
    ROOT / "output/multiseed_eval",
    ROOT / "output/coco2017_eval_learnable_layers",
    ROOT / "output/coco2017_eval_token_pair",
    ROOT / "output/coco2017_eval_fullspan_final",
    ROOT / "output/coco2017_eval_distill2500",
    ROOT / "output/multiseed_eval_improved",
]
FALLBACK_PROMPT_DIR = ROOT / "output/coco2017_eval/prompt_groups_64"


def discover_history_runs():
    runs, seen = [], set()
    for root in HISTORY_ROOTS:
        if not root.is_dir():
            continue
        for seed_dir in sorted(root.glob("*/seed_*")):
            if not seed_dir.is_dir() or not any(seed_dir.glob("group_*")):
                continue
            try:
                label = str(seed_dir.relative_to(ROOT / "output"))
            except ValueError:
                label = str(seed_dir)
            if label not in seen:
                seen.add(label)
                runs.append((label, seed_dir))
    return sorted(runs)


HISTORY_RUN_MAP = dict(discover_history_runs())


def history_groups(label: str):
    seed_dir = HISTORY_RUN_MAP.get(label)
    if seed_dir is None:
        return []
    return sorted(p.name for p in seed_dir.glob("group_*") if p.is_dir())


def _prompt_file_for(seed_dir: Path, group: str):
    for ancestor in (seed_dir, *seed_dir.parents):
        candidate = ancestor / "prompt_groups_64" / f"{group}.txt"
        if candidate.is_file():
            return candidate
        if ancestor == ROOT:
            break
    candidate = FALLBACK_PROMPT_DIR / f"{group}.txt"
    return candidate if candidate.is_file() else None


def history_gallery(label: str, group: str):
    seed_dir = HISTORY_RUN_MAP.get(label)
    if seed_dir is None or not group:
        return []
    files = sorted((seed_dir / group).glob("*.png"))
    prompt_file = _prompt_file_for(seed_dir, group)
    prompts = []
    if prompt_file is not None:
        prompts = [line.strip() for line in
                   prompt_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_stem = {p[:100].replace("/", "_"): p for p in prompts}
    return [(str(f), by_stem.get(f.stem, f.stem)) for f in files]


_HISTORY_LABELS = [label for label, _ in discover_history_runs()]
_DEFAULT_RUN = _HISTORY_LABELS[0] if _HISTORY_LABELS else None
_DEFAULT_GROUPS = history_groups(_DEFAULT_RUN) if _DEFAULT_RUN else []
_DEFAULT_GROUP = _DEFAULT_GROUPS[0] if _DEFAULT_GROUPS else None


def on_history_run_change(label):
    groups = history_groups(label)
    first = groups[0] if groups else None
    items = history_gallery(label, first) if first else []
    note = f"`{label}` · {first or '—'} · 共 {len(items)} 张" if items else "没有找到图片"
    return gr.update(choices=groups, value=first), items, note


def on_history_load(label, group):
    items = history_gallery(label, group)
    note = f"`{label}` · `{group}` · 共 {len(items)} 张" if items else "没有找到图片"
    return items, note


with gr.Blocks(title="PixArt-α vs 半径+时间门控") as demo:
    gr.Markdown(DESCRIPTION)
    with gr.Tabs():
        with gr.TabItem("生成对比"):
            with gr.Row():
                with gr.Column(scale=3):
                    prompt = gr.Textbox(
                        label="Prompt (英文)", lines=3,
                        placeholder="a blue cup and a brown elephant",
                    )
                    negative_prompt = gr.Textbox(
                        label="Negative prompt (英文)", lines=2, value="",
                        placeholder="留空即可；勾选下方开关后生效",
                    )
                    with gr.Row():
                        style = gr.Dropdown(
                            choices=STYLE_NAMES, value=DEFAULT_STYLE_NAME,
                            label="风格",
                        )
                        sampler = gr.Dropdown(
                            choices=SAMPLER_NAMES, value=DEFAULT_SAMPLER,
                            label="采样器",
                        )
                    with gr.Row():
                        width = gr.Slider(label="Width", minimum=256,
                                          maximum=MAX_IMAGE_SIZE, step=32, value=512)
                        height = gr.Slider(label="Height", minimum=256,
                                           maximum=MAX_IMAGE_SIZE, step=32, value=512)
                with gr.Column(scale=2):
                    run_button = gr.Button("生成对比图", variant="primary")
                    with gr.Row():
                        seed = gr.Number(label="Seed", value=43, precision=0)
                        randomize_seed = gr.Checkbox(label="随机 seed", value=True)
                    steps = gr.Slider(label="采样步数", minimum=6, maximum=50, step=1,
                                      value=STEPS_DEFAULT)
                    cfg_scale = gr.Slider(label="CFG scale", minimum=1.0, maximum=10.0,
                                          step=0.5, value=CFG_SCALE_DEFAULT)
                    use_negative_prompt = gr.Checkbox(
                        label="使用负向提示词", value=False,
                        info="开启后使用输入框 + 当前风格自带的负向词",
                    )
                    use_resolution_binning = gr.Checkbox(
                        label="分辨率分桶", value=True,
                        info="与 app_512 相同：先按宽高比生成，再裁切回目标尺寸",
                    )

            with gr.Row():
                use_radius = gr.Checkbox(
                    label="半径渐变（空间门控）", value=True,
                    info="关闭后退化为全图统一标量替换（rw80）",
                )
                time_window = gr.Dropdown(
                    choices=TIME_WINDOW_LABELS,
                    value="[0.25, 0.5] 中期偏前",
                    label="时间门控（四阶段）",
                    info="论文表 2 的四点时间谱；选「全程」即关闭时间门控",
                )
                make_heatmaps = gr.Checkbox(
                    label="生成逐词注意力热力图", value=True,
                    info="每个词两张：左原图 / 右改进",
                )

            with gr.Row():
                control_mode = gr.Radio(
                    choices=["链内锚点（现状）", "预计算控制图（探针）", "YOLO 框锚点（检测）"],
                    value="YOLO 框锚点（检测）", label="锚点模式",
                    info="探针：从注意力预计算；YOLO：先用基线草稿图检测框，再按框定锚点/半径",
                )
                probe_t = gr.Slider(
                    label="探针时刻 t", minimum=300, maximum=800, step=25,
                    value=550, info="实测 t≈550（p≈0.45）对象注意力已定位",
                )
                radius_cap = gr.Slider(
                    label="半径上限（patch）", minimum=2, maximum=16, step=1,
                    value=8, info="探针/YOLO 模式半径 = min(外接半径/框半径, 上限)",
                )
                dim_outside = gr.Checkbox(
                    label="圆外变暗（仅改进图）", value=True,
                    info="圆外注意力仍在，但干预强度为 0；变暗用于突出干预范围",
                )

            with gr.Row():
                out_baseline = gr.Image(
                    label="原图 · PixArt-α (baseline)", type="pil", height=512,
                    interactive=False,
                )
                out_improved = gr.Image(
                    label="改进版 · 半径+时间门控", type="pil", height=512,
                    interactive=False,
                )
            status_box = gr.Markdown("准备就绪。")
            control_view = gr.Image(
                label="预计算控制图（探针模式）", type="pil", height=256,
                interactive=False,
            )

            heat_view = gr.Gallery(
                label="逐词注意力热力图（两栏：左原图 / 右改进；黄色圆圈 = 干预半径，圈外干预强度为 0；圈外仍有注意力属模型自身响应）",
                columns=2, height=640, object_fit="contain", preview=False,
            )

            gr.Examples(examples=[[p] for p in EXAMPLES], inputs=[prompt], label="示例")

            gr.on(
                triggers=[prompt.submit, run_button.click],
                fn=generate,
                inputs=[prompt, negative_prompt, style, use_negative_prompt, sampler,
                        width, height, use_resolution_binning, seed, steps, cfg_scale,
                        randomize_seed, use_radius, time_window, make_heatmaps,
                        control_mode, probe_t, radius_cap, dim_outside],
                outputs=[out_baseline, out_improved, seed, status_box, heat_view,
                         control_view],
                api_name="run",
            )

        with gr.TabItem("历史结果"):
            with gr.Row():
                history_run = gr.Dropdown(
                    choices=_HISTORY_LABELS, value=_DEFAULT_RUN,
                    label="结果集（方法 / seed）", scale=3,
                )
                history_group = gr.Dropdown(
                    choices=_DEFAULT_GROUPS, value=_DEFAULT_GROUP,
                    label="提示词组", scale=1,
                )
                history_load = gr.Button("加载", scale=0)
            history_note = gr.Markdown(
                f"`{_DEFAULT_RUN}` · `{_DEFAULT_GROUP}` · 共 "
                f"{len(history_gallery(_DEFAULT_RUN, _DEFAULT_GROUP))} 张"
                if _DEFAULT_RUN and _DEFAULT_GROUP else "没有找到历史结果"
            )
            history_view = gr.Gallery(
                value=history_gallery(_DEFAULT_RUN, _DEFAULT_GROUP)
                if _DEFAULT_RUN and _DEFAULT_GROUP else [],
                label="历史生成（图注为对应提示词）",
                columns=4, height=560, object_fit="contain", preview=False,
            )

            history_run.change(
                fn=on_history_run_change,
                inputs=[history_run],
                outputs=[history_group, history_view, history_note],
            )
            history_group.change(
                fn=on_history_load,
                inputs=[history_run, history_group],
                outputs=[history_view, history_note],
                api_name=False,
            )
            history_load.click(
                fn=on_history_load,
                inputs=[history_run, history_group],
                outputs=[history_view, history_note],
                api_name=False,
            )


if __name__ == "__main__":
    print(f"Launching on 0.0.0.0:{PORT}", flush=True)
    demo.queue(max_size=10, default_concurrency_limit=1).launch(
        server_name="0.0.0.0", server_port=PORT, share=False, debug=False
    )
