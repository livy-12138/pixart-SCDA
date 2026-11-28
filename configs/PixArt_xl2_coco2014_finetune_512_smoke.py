"""Short smoke test for the COCO 2014 512 fine-tuning pipeline.

Trains on 32 records for ``max_train_steps`` optimizer steps and saves
checkpoints every 10 steps.  Intended to verify the environment end to end,
not to produce a useful model.

    accelerate launch --num_processes 1 train_scripts/train.py \
        configs/PixArt_xl2_coco2014_finetune_512_smoke.py
"""

data_root = '/root/private_data/PixArt-alpha-attentiongate/data/coco2014'
data = dict(
    type='InternalData',
    root='COCO2014Prepared10K',
    image_root='images',
    image_list_json=['data_info_smoke32.json'],
    transform='default_train',
    load_vae_feat=True,
)
image_size = 512
train_batch_size = 2
eval_batch_size = 1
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
num_workers = 2
train_sampling_steps = 1000
eval_sampling_steps = 250
model_max_length = 120
num_epochs = 1
gradient_accumulation_steps = 1
grad_checkpointing = True
gradient_clip = 1.0
gc_step = 1
auto_lr = None
optimizer = dict(type='AdamW', lr=2e-5, weight_decay=3e-2, eps=1e-8)
lr_schedule = 'constant'
lr_schedule_args = dict(num_warmup_steps=2)
save_image_epochs = 1
save_model_epochs = 1
save_model_steps = 10
max_train_steps = 20
sample_posterior = True
mixed_precision = 'fp16'
scale_factor = 0.18215
ema_rate = 0.9999
log_interval = 1
cfg_scale = 4
mask_type = 'null'
num_group_tokens = 0
mask_loss_coef = 0.
load_mask_index = False
vae_pretrained = '/root/private_data/PixArt-alpha-attentiongate/output/pretrained_models/sd-vae-ft-ema'
load_from = '/root/private_data/PixArt-alpha-attentiongate/output/pretrained_models/PixArt-XL-2-512x512-native-gate-init.pth'
resume_from = dict(checkpoint=None, load_ema=False, resume_optimizer=True, resume_lr_scheduler=True)
snr_loss = False
work_dir = '/root/private_data/PixArt-alpha-attentiongate/output/smoke_finetune_512'
s3_work_dir = None
seed = 43

semantic_conditioning = False
train_semantic_only = False
time_condition_gate = True
condition_gate_scale = 0.05
