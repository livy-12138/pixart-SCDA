"""Full PixArt-XL/2 512 fine-tuning on the prepared COCO 2014 subset.

All model parameters are trained (``train_semantic_only = False``), starting
from the native PixArt-XL-2-512x512 checkpoint.  The dataset is the 10K-image
subset produced by ``tools/prepare_coco2014.py`` together with T5 caption
features and 512px VAE posterior features produced by
``tools/extract_features.py`` / ``tools/extract_vae_features_batched.py``.

Run with (from the repository root, after sourcing env.sh):

    accelerate launch --num_processes 1 train_scripts/train.py \
        configs/PixArt_xl2_coco2014_finetune_512.py
"""

data_root = '/root/private_data/PixArt-alpha-attentiongate/data/coco2014'
data = dict(
    type='InternalData',
    root='COCO2014Prepared10K',
    image_root='images',
    image_list_json=['data_info.json'],
    transform='default_train',
    load_vae_feat=True,
)
image_size = 512
train_batch_size = 4
eval_batch_size = 2
use_fsdp = False
valid_num = 0
model = 'PixArt_XL_2'
aspect_ratio_type = None
multi_scale = False
window_block_indexes = []
window_size = 0
use_rel_pos = False
fp32_attention = False
lewei_scale = 1.0
num_workers = 8
train_sampling_steps = 1000
eval_sampling_steps = 250
model_max_length = 120
num_epochs = 5
gradient_accumulation_steps = 8
# Recompute transformer blocks to fit a 512px batch on one 64GB DCU.
grad_checkpointing = True
gradient_clip = 1.0
gc_step = 1
auto_lr = None
optimizer = dict(type='AdamW', lr=2e-5, weight_decay=3e-2, eps=1e-8)
lr_schedule = 'constant'
lr_schedule_args = dict(num_warmup_steps=200)
save_image_epochs = 1
save_model_epochs = 1
save_model_steps = 500
sample_posterior = True
mixed_precision = 'fp16'
scale_factor = 0.18215
ema_rate = 0.9999
log_interval = 20
cfg_scale = 4
mask_type = 'null'
num_group_tokens = 0
mask_loss_coef = 0.
load_mask_index = False
vae_pretrained = '/root/private_data/PixArt-alpha-attentiongate/output/pretrained_models/sd-vae-ft-ema'
load_from = '/root/private_data/PixArt-alpha-attentiongate/output/pretrained_models/PixArt-XL-2-512x512-native-gate-init.pth'
resume_from = dict(checkpoint=None, load_ema=False, resume_optimizer=True, resume_lr_scheduler=True)
snr_loss = False
work_dir = '/root/private_data/PixArt-alpha-attentiongate/output/coco2014_finetune_512'
s3_work_dir = None
seed = 43

# Standard PixArt backbone, no semantic conditioning branch.
semantic_conditioning = False
train_semantic_only = False
# Keep the native condition gate used by the released checkpoint.
time_condition_gate = True
condition_gate_scale = 0.05
