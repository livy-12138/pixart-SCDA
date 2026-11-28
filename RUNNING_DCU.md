# Hygon DCU environment (verified 2026-11-27)

This repository runs on one Hygon K500SM_AI DCU (~68.7 GB VRAM) with DTK
6.3 (HIP 6.3.26113).  The environment is a Python 3.11 virtualenv that reuses
the system DTK build of PyTorch and adds the PixArt dependencies.

## Environment

| Component | Version | Notes |
|---|---|---|
| Python | 3.11.9 | `/root/private_data/pixart-dcu` |
| torch | 2.9.0+das.opt1.dtk2604 | system-wide DCU build, reused (not reinstalled) |
| torchvision | 0.24.0+cpu | CPU wheel; the CUDA wheel cannot load `libtorch_cuda.so` because the DCU build ships `libtorch_hip.so` |
| diffusers | 0.25.0 | |
| transformers | 4.36.0 | |
| accelerate | 0.25.0 | |
| timm | 0.9.16 | 0.6.12 is incompatible with Python 3.11 |
| mmengine / mmcv-lite | 0.10.7 / 2.1.0 | mmcv 1.x cannot build against torch 2.9; the code falls back to mmengine |
| gradio | 4.44.1 | |
| xformers | not installed | CUDA-only wheel; the code uses SDPA instead |

Activate the environment:

```bash
source /root/private_data/pixart-dcu/activate.sh
```

`diffusion/utils/dcu_attention.py` disables the flash SDPA backend when
`flash_attn_2_cuda*.so` is absent (the DCU torch raises instead of falling
back).  It is called automatically by `import diffusion`.

## Generation

Local Diffusers-format weights live in `models/PixArt-XL-2-512x512`.

Gradio demo (local URL only):

```bash
source /root/private_data/pixart-dcu/activate.sh
cd /root/private_data/PixArt-alpha-attentiongate
DEMO_PORT=7860 GRADIO_SHARE=0 CACHE_EXAMPLES=0 python app/app_512.py
```

Fully offline demo using the same local weights:

```bash
DEMO_PORT=7860 GRADIO_SHARE=0 CACHE_EXAMPLES=0 python app/app_offline.py
```

Programmatic generation:

```python
import torch
torch.backends.cuda.enable_flash_sdp(False)  # automatic when diffusion is imported
from diffusers import PixArtAlphaPipeline

pipe = PixArtAlphaPipeline.from_pretrained(
    "models/PixArt-XL-2-512x512", torch_dtype=torch.float16,
    local_files_only=True,
).to("cuda")
image = pipe("a photo of a red bicycle next to a wooden bench",
             num_inference_steps=20, guidance_scale=4.5,
             height=512, width=512).images[0]
image.save("output/sample.png")
```

## Training data

Prepared COCO 2014 subset (10,036 captions with T5 and 512px VAE features):

```text
data/coco2014/COCO2014Prepared10K -> /root/private_data/data/COCO2014Prepared10K
  partition/data_info.json
  partition/data_info_smoke32.json
  caption_feature_wmask/*.npz          # T5, 120 x 4096
  img_vae_features/512resolution/noflip/*.npy
  img_vae_features_512resolution -> img_vae_features/512resolution   # InternalData naming
data/coco2014/images -> /root/private_data/pixart/coco2014/images
```

To rebuild from the raw COCO 2014 archive:

```bash
python tools/prepare_coco2014.py \
  --annotations /root/private_data/pixart/coco2014/annotations/annotations/captions_train2014.json \
  --image-root /root/private_data/pixart/coco2014/images \
  --output-root data/coco2014/COCO2014Prepared10K \
  --max-items 11650 --verify-images

python tools/extract_vae_features_batched.py \
  --json-path data/coco2014/COCO2014Prepared10K/partition/data_info.json \
  --dataset-root /root/private_data/pixart/coco2014/images \
  --vae-path output/pretrained_models/sd-vae-ft-ema \
  --output-root data/coco2014/COCO2014Prepared10K/img_vae_features \
  --image-size 512 --batch-size 16 --num-workers 8

# T5 features: extract_features.py runs both T5 and (single-threaded) VAE;
# use extract_caption_t5() from it when VAE features already exist.
```

## Fine-tuning

Smoke test (32 records, 20 optimizer steps, checkpoints every 10 steps):

```bash
cd /root/private_data/PixArt-alpha-attentiongate
./train_finetune_512_smoke.sh
```

Full training (10K records, 512px, full-model fine-tuning from the native
PixArt-XL-2 checkpoint):

```bash
./train_finetune_512.sh
```

Outputs go to `output/smoke_finetune_512/` and `output/coco2014_finetune_512/`
(`train_log.log`, `checkpoints/`, `experiment_tables/`).

Equivalent direct command:

```bash
accelerate launch --num_processes 1 train_scripts/train.py \
    configs/PixArt_xl2_coco2014_finetune_512.py
```

## Known limitations

- The SDPA math kernel is used on DCU (no flash/mem-efficient backend), so
  attention is slower than an xformers build.
- torchvision is a CPU build; GPU-only ops (`torchvision.ops.nms`, ROI align)
  are unavailable.  The training and inference paths in this repository use
  only transforms/datasets/utils and are unaffected.
- mmcv-lite provides no compiled ops.  `diffusion/utils/dist_utils.py` imports
  `mmcv` only for `all_gather_cpu`, which is unused by single-DCU training.
