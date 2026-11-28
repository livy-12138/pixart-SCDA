# This node exposes one Hygon DCU only.
CUDA_VISIBLE_DEVICES=0 DCU_VISIBLE_DEVICES=0 python -m torch.distributed.launch --nproc_per_node=1 \
    --master_port=26662 train_scripts/train_controlnet.py \
    configs/pixart_app_config/PixArt_xl2_img1024_controlHed_Half.py \
    --work-dir output/debug
